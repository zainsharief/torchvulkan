#include "autotuner.h"
#include "device_context.h"
#include "generated/shader_registry.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>

namespace {

// bump it when a stored config's values change meaning
constexpr uint64_t TUNE_SCHEMA_VERSION = 2;

// a search starts from the configs this shader's earlier searches settled on, for any shape, or from a spread of samples
constexpr size_t MAX_KNOWN_STARTS = 8;
constexpr size_t SAMPLES = 16;
constexpr size_t SAMPLES_WITH_KNOWN = 2;
static_assert((SAMPLES & (SAMPLES - 1)) == 0, "samples are taken in bit-reversed order");
// a kernel is searched if one of its first KERNEL_TRIAL starts comes within KERNEL_FACTOR of the best, and dropped if it's
// still LOSING_FACTOR behind after one round. One with FAMILIAR_KNOWN earlier picks that didn't win the last search is
// dropped at LOSING_FACTOR before its first round
constexpr size_t KERNEL_TRIAL = 8;
constexpr double KERNEL_FACTOR = 3.0;
constexpr double LOSING_FACTOR = 1.15;
constexpr size_t FAMILIAR_KNOWN = 2;
// each round times the neighbours of one config; a search ends after this many in a row without a config MIN_GAIN faster
constexpr int PATIENCE = 2;
constexpr double MIN_GAIN = 0.01;
// recording a dispatch this short costs more than a faster config would save
constexpr double SHORT_DISPATCH_NS = 10e3;

// a full timing is the median of up to MAX_TIMING_SPANS spans, sized to about FULL_TIMING_TARGET_NS of GPU time
constexpr size_t MAX_TIMING_SPANS = 5;
constexpr double FULL_TIMING_TARGET_NS = 100e6;
// only configs estimated within this factor of the best are timed in full
constexpr double FULL_TIMING_FACTOR = 1.5;
// timed before all else, so a config whose workgroups each run long can't trip a GPU watchdog. So few leave most of a GPU
// idle and read several times too slow, but a config past HOPELESS_FACTOR even so is out
constexpr uint64_t FIRST_LOOK_WORKGROUPS = 64;
constexpr double HOPELESS_FACTOR = 8.0;
constexpr double MAX_PROBE_NS = 50e6;

// cuts the grid to at most max_groups (keeping z, then y, whole) and returns the fraction kept
double shrink(TuneDispatch& d, uint64_t max_groups)
{
    const uint64_t full = uint64_t(d.groupX) * d.groupY * d.groupZ;
    if (full <= max_groups) return 1.0;
    d.groupZ = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(d.groupZ, max_groups)));
    d.groupY = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(d.groupY, max_groups / d.groupZ)));
    d.groupX = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(d.groupX, max_groups / (uint64_t(d.groupY) * d.groupZ))));
    return static_cast<double>(uint64_t(d.groupX) * d.groupY * d.groupZ) / full;
}

double env_number(const char* name, double fallback)
{
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    char* end = nullptr;
    double parsed = std::strtod(value, &end);
    return end != value ? parsed : fallback;
}

std::string describe(const TuneSpace& space, const TuneConfig& config)
{
    std::ostringstream text;
    for (size_t i = 0; i < config.values.size() && i < space.params.size(); i++) {
        text << (i ? " " : "") << space.params[i].name << '=' << config.values[i];
    }
    return text.str();
}

uint64_t fnv(uint64_t hash, const void* data, size_t size)
{
    for (size_t i = 0; i < size; i++) hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001b3ull;
    return hash;
}

// every config one param away under the same kernel, as params mean nothing to another one
std::vector<TuneConfig> neighbours(const TuneSpace& space, const TuneConfig& config)
{
    std::optional<size_t> kernel = space.kernel_param();
    std::vector<TuneConfig> result;
    for (size_t i = 0; i < space.params.size(); i++) {
        if (i == kernel) continue;
        for (uint32_t option : space.params[i].options) {
            TuneConfig changed = config;
            changed.values[i] = option;
            if (option != config.values[i] && space.admits(changed)) result.push_back(changed);
        }
    }
    return result;
}

// count configs spread over all of them, in bit-reversed order, so any first few are spread out too
std::vector<TuneConfig> spread(const std::vector<TuneConfig>& configs, size_t count)
{
    std::vector<TuneConfig> result;
    for (size_t k = 0; k < count; k++) {
        size_t reversed = 0;
        for (size_t b = 1; b < count; b <<= 1) reversed = (reversed << 1) | ((k & b) ? 1 : 0);
        const TuneConfig& config = configs[reversed * configs.size() / count];
        if (result.empty() || result.back().values != config.values) result.push_back(config);
    }
    return result;
}

} // namespace

uint32_t TuneConfig::operator[](std::string_view name) const
{
    TORCH_INTERNAL_ASSERT(names && names->size() == values.size(), "torchvulkan [ERROR]: a tuning config without its param names.");
    for (size_t i = 0; i < values.size(); i++) {
        if ((*names)[i] == name) return values[i];
    }
    TORCH_INTERNAL_ASSERT(false, "torchvulkan [ERROR]: no tuning param named ", name, ".");
    return 0;
}

TuneKey& TuneKey::add(std::string_view name, uint64_t value)
{
    id_ = fnv(id_, name.data(), name.size());
    id_ = fnv(id_, "=", 1);
    id_ = fnv(id_, &value, sizeof(value));
    return *this;
}

std::optional<size_t> TuneSpace::kernel_param() const
{
    for (size_t i = 0; i < params.size(); i++) {
        if (params[i].name == "kernel") return i;
    }
    return std::nullopt;
}

std::shared_ptr<const std::vector<std::string>> TuneSpace::names() const
{
    auto names = std::make_shared<std::vector<std::string>>();
    for (const TuneParam& p : params) names->push_back(p.name);
    return names;
}

bool TuneSpace::admits(const TuneConfig& config) const
{
    if (config.values.size() != params.size()) return false;
    std::optional<size_t> kernel = kernel_param();
    for (size_t i = 0; i < config.values.size(); i++) {
        const TuneParam& p = params[i];
        if (std::find(p.options.begin(), p.options.end(), config.values[i]) == p.options.end()) return false;
        if (kernel && !p.kernels.empty() && config.values[i] != p.options.front() &&
            std::find(p.kernels.begin(), p.kernels.end(), config.values[*kernel]) == p.kernels.end())
            return false;
    }
    return !valid || valid(config);
}

Autotuner::Autotuner(DeviceContext* device)
    : device(device),
      budget_seconds_(env_number("TORCHVULKAN_TUNE_BUDGET_S", 20.0)),
      log_(env_number("TORCHVULKAN_TUNE_LOG", 0) != 0),
      threads_(std::clamp<unsigned>(std::thread::hardware_concurrency() / 2, 1u, 8u))
{
    TuneKey binaries;
    for (size_t i = 0; i < torchvulkan::NUM_SHADER_BINARIES; i++) binaries.add("binary", torchvulkan::SHADER_BINARIES[i].hash);
    routes_hash_ = binaries.id();
}

std::vector<TuneConfig> TuneSpace::configs() const
{
    std::vector<TuneConfig> result;
    if (params.empty()) return result;

    for (const TuneParam& p : params) {
        if (p.options.empty()) return result;
    }

    std::vector<size_t> index(params.size(), 0);
    TuneConfig config;
    config.values.resize(params.size());
    config.names = names();

    while (true)
    {
        for (size_t i = 0; i < params.size(); i++) config.values[i] = params[i].options[index[i]];
        if (admits(config)) result.push_back(config);

        size_t i = params.size();
        while (i > 0 && ++index[i - 1] == params[i - 1].options.size()) index[--i] = 0;
        if (i == 0) return result;
    }
}

const TuneConfig& Autotuner::select(ShaderKey shader, const TuneKey& tuned, MakeSpace make_space, BuildDispatch build)
{
    const uint32_t binary = device->shader_manager->resolveBinary(shader);
    const std::pair<uint32_t, uint64_t> key{binary, tuned.id()};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = results_.find(key);
        if (it != results_.end()) return it->second;
    }

    TuneSpace space = make_space();
    uint64_t tuned_id = fnv(tuned.id(), &TUNE_SCHEMA_VERSION, sizeof(TUNE_SCHEMA_VERSION));
    for (const TuneParam& p : space.params) tuned_id = fnv(tuned_id, p.name.data(), p.name.size() + 1);

    const uint64_t hash = torchvulkan::SHADER_BINARIES[binary].hash;
    TuneConfig cached;
    std::vector<TuneConfig> known;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!loaded_) load();
        auto stored = stored_.find({hash, tuned_id});
        if (stored != stored_.end()) {
            TuneConfig config = stored->second;
            config.names = space.names();
            if (space.admits(config)) {
                if (config.ns > 0 || !device->shader_manager->supportsTimestamps()) return results_.emplace(key, std::move(config)).first->second;
                cached = std::move(config);
            }
        }
        for (TuneConfig config : known_[hash]) {
            config.names = space.names();
            if (space.admits(config)) known.push_back(std::move(config));
        }
    }

    TuningScratch scratch(device);

    // cached before its time was recorded: estimate the time, so a dispatch too long for one submission is still split
    if (!cached.empty()) {
        try {
            TuneDispatch d = build(cached);
            cached.ns = estimate(d, FIRST_LOOK_WORKGROUPS) + d.extra_ns;
        } catch (const c10::Error&) {
            // left unknown
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto [it, inserted] = results_.emplace(key, std::move(cached));
        if (inserted && it->second.ns > 0) save(hash, tuned_id, it->second);
        return it->second;
    }

    const std::vector<TuneConfig> found = fastest(space, known, build);
    if (!found.empty() && found.front().ns > 0) {
        TuneDispatch winner = build(found.front());
        device->shader_manager->prepare(winner.key, winner.subgroupSize, winner.spd, /* tuning = */ false);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto [it, inserted] = results_.emplace(key, found.empty() ? TuneConfig{} : found.front());
    // the fastest last, as a later line wins and the newest pick is the next search's first start
    for (size_t i = found.size(); inserted && i-- > 0;) {
        remember(hash, found[i]);
        save(hash, tuned_id, found[i]);
    }
    return it->second;
}

size_t Autotuner::choose(const TuneKey& key, const std::vector<std::function<bool()>>& routes)
{
    const uint64_t tuned_id = key.id();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = chosen_.find(tuned_id);
        if (it != chosen_.end()) return it->second;
        if (!loaded_) load();
        auto stored = stored_.find({routes_hash_, tuned_id});
        if (stored != stored_.end() && stored->second.values.size() == 1 && stored->second.values[0] < routes.size()) {
            return chosen_.emplace(tuned_id, stored->second.values[0]).first->second;
        }
    }
    if (routes.size() <= 1 || !device->shader_manager->supportsTimestamps()) {
        std::lock_guard<std::mutex> lock(mutex_);
        return chosen_.emplace(tuned_id, 0).first->second;
    }

    TuningScratch scratch(device);
    const auto start = std::chrono::steady_clock::now();

    // the first run of each tunes its own kernels
    std::vector<bool> runs(routes.size());
    for (size_t i = 0; i < routes.size(); i++) runs[i] = routes[i]();
    if (std::count(runs.begin(), runs.end(), true) <= 1) {
        const size_t only = std::find(runs.begin(), runs.end(), true) - runs.begin();
        std::lock_guard<std::mutex> lock(mutex_);
        return chosen_.emplace(tuned_id, only < routes.size() ? only : 0).first->second;
    }

    // in rounds over the routes, so drift through the timing falls on each alike
    std::vector<std::vector<double>> spans(routes.size());
    double total = 0;
    for (size_t round = 0; round < MAX_TIMING_SPANS && (round == 0 || total < FULL_TIMING_TARGET_NS); round++) {
        for (size_t i = 0; i < routes.size(); i++) {
            if (!runs[i]) continue;
            // a route of many small kernels can take longer to record than to run
            double recorded = 0;
            const double ran = device->shader_manager->timeSpan([&]() {
                const auto begin = std::chrono::steady_clock::now();
                routes[i]();
                recorded = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count();
            });
            spans[i].push_back(std::max(ran, recorded));
            total += spans[i].back();
        }
    }

    TuneConfig best{.values = {0}, .ns = std::numeric_limits<double>::infinity()};
    for (size_t i = 0; i < routes.size(); i++) {
        if (spans[i].empty()) continue;
        std::nth_element(spans[i].begin(), spans[i].begin() + spans[i].size() / 2, spans[i].end());
        const double time = spans[i][spans[i].size() / 2];
        if (log_) std::cerr << "torchvulkan tune: route " << i << " " << time / 1e6 << " ms\n";
        if (time < best.ns) best = TuneConfig{.values = {static_cast<uint32_t>(i)}, .ns = time};
    }
    if (log_)
        std::cerr << "torchvulkan tune: chose route " << best.values[0] << " after "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";

    std::lock_guard<std::mutex> lock(mutex_);
    auto [it, inserted] = chosen_.emplace(tuned_id, best.values[0]);
    if (inserted && std::isfinite(best.ns)) save(routes_hash_, tuned_id, best);
    return it->second;
}

void Autotuner::load()
{
    // assume active mutex
    loaded_ = true;
    path_ = device->cache.cachePath("tuning", "txt");
    if (path_.empty()) return;

    // one line per result: binary hash, tuned id, the config's values, then ns=<its time>; a later line wins
    std::ifstream file(path_);
    std::string line;
    while (std::getline(file, line))
    {
        std::istringstream fields(line);
        uint64_t hash = 0, tuned_id = 0;
        if (!(fields >> std::hex >> hash >> tuned_id)) continue;
        TuneConfig config;
        for (uint32_t value; fields >> std::dec >> value;) config.values.push_back(value);
        fields.clear();
        std::string ns;
        if (fields >> ns && ns.rfind("ns=", 0) == 0) config.ns = std::strtod(ns.c_str() + 3, nullptr);
        remember(hash, config);
        stored_[{hash, tuned_id}] = std::move(config);
    }
}

void Autotuner::remember(uint64_t hash, const TuneConfig& config)
{
    // assume active mutex
    std::vector<TuneConfig>& known = known_[hash];
    std::erase_if(known, [&](const TuneConfig& c) { return c.values == config.values; });
    known.insert(known.begin(), config);
}

void Autotuner::save(uint64_t hash, uint64_t tuned_id, const TuneConfig& config)
{
    // assume active mutex
    if (path_.empty()) return;

    std::ostringstream line;
    line << std::hex << hash << ' ' << tuned_id << std::dec;
    for (uint32_t value : config.values) line << ' ' << value;
    if (config.ns > 0 && std::isfinite(config.ns)) line << " ns=" << static_cast<uint64_t>(config.ns);
    line << '\n';

    // appended in one write, so processes tuning at the same time interleave whole lines
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path_).parent_path(), ec);
    std::ofstream(path_, std::ios::app) << line.str() << std::flush;
}

void Autotuner::compile(const std::vector<TuneConfig>& configs, BuildDispatch build)
{
    if (configs.size() <= 1 || threads_ <= 1) return; // compiled on first use

    struct Pipeline { ShaderKey key; uint32_t subgroup; SpecializationBuilder spd; };
    std::vector<Pipeline> pipelines;
    std::set<std::tuple<uint32_t, uint32_t, std::string>> seen;

    for (const TuneConfig& c : configs)
    {
        try {
            TuneDispatch d = build(c);
            if (!seen.emplace(device->shader_manager->resolveBinary(d.key), d.subgroupSize, std::string(d.spd.build().key)).second) continue;
            pipelines.push_back({d.key, d.subgroupSize, d.spd});
        } catch (const c10::Error&) {
            // reported when timed
        }
    }

    const auto start = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i; (i = next++) < pipelines.size();) {
            try {
                device->shader_manager->prepare(pipelines[i].key, pipelines[i].subgroup, pipelines[i].spd, /* tuning = */ true);
            } catch (...) {
                // fails again when timed, and is skipped there
            }
        }
    };
    std::vector<std::thread> pool;
    for (size_t t = 1; t < std::min(pipelines.size(), threads_); t++) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
    if (log_)
        std::cerr << "torchvulkan tune: compiled " << pipelines.size() << " pipelines in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
}

double Autotuner::span(const TuneDispatch& d, uint32_t runs)
{
    return device->shader_manager->getTimestamp(d.key, d.subgroupSize, d.spd, d.pcs, d.groupX, d.groupY, d.groupZ, runs);
}

double Autotuner::estimate(const TuneDispatch& d, uint64_t max_groups)
{
    TuneDispatch part = d;
    const double share = shrink(part, max_groups);
    span(part, 1); // the first run also loads the pipeline and touches new memory
    return span(part, 1) / share;
}

double Autotuner::time(const TuneDispatch& d, double best)
{
    double ns = estimate(d, FIRST_LOOK_WORKGROUPS);
    if (ns + d.extra_ns > HOPELESS_FACTOR * best) return ns + d.extra_ns;

    const uint64_t groups = uint64_t(d.groupX) * d.groupY * d.groupZ;
    ns = estimate(d, std::max(FIRST_LOOK_WORKGROUPS, static_cast<uint64_t>(groups * std::min(1.0, MAX_PROBE_NS / ns))));
    // too long to run whole, the estimate stands; the caller splits the dispatch
    if (ns + d.extra_ns > FULL_TIMING_FACTOR * best || ns > MAX_DISPATCH_NS) return ns + d.extra_ns;

    // short kernels get 3 runs per span against noise; long ones fewer spans
    ns = std::clamp(ns, 1.0, FULL_TIMING_TARGET_NS);
    const uint32_t runs = ns * 3 * MAX_TIMING_SPANS <= FULL_TIMING_TARGET_NS ? 3 : 1;
    std::vector<double> spans(std::clamp<size_t>(static_cast<size_t>(FULL_TIMING_TARGET_NS / (ns * runs)), 1, MAX_TIMING_SPANS));
    for (double& s : spans) s = span(d, runs);
    std::nth_element(spans.begin(), spans.begin() + spans.size() / 2, spans.end());
    return spans[spans.size() / 2] + d.extra_ns;
}

// every kernel's fastest config, the fastest kernel first: a best-first search that times the neighbours of the fastest
// config not expanded yet, over and over. Compiling is most of its cost, so configs are timed in groups compiled together
std::vector<TuneConfig> Autotuner::fastest(const TuneSpace& space, const std::vector<TuneConfig>& known, BuildDispatch build)
{
    const std::vector<TuneConfig> configs = space.configs();
    if (configs.empty()) return {};
    if (configs.size() == 1 || !device->shader_manager->supportsTimestamps()) return {configs.front()};

    // not a TORCH_WARN, as Python holds those back until the op, and so its tuning, is over
    static std::atomic_flag warned;
    if (!warned.test_and_set())
        std::cerr << "torchvulkan [WARNING]: Tuning kernels for this device, so this run may be slower. Later runs reuse the results.\n";

    const auto start = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };

    using Values = std::vector<uint32_t>;
    constexpr double NEVER = std::numeric_limits<double>::infinity();
    std::map<Values, double> times;
    TuneConfig best{.values = {}, .ns = NEVER, .names = space.names()};
    std::exception_ptr first_error;
    auto over_budget = [&]() { return budget_seconds_ > 0 && !best.empty() && elapsed() > budget_seconds_; };

    auto time_all = [&](std::vector<TuneConfig> candidates) {
        if (over_budget()) return;
        std::erase_if(candidates, [&](const TuneConfig& c) { return times.count(c.values) > 0; });
        compile(candidates, build);
        for (const TuneConfig& c : candidates) {
            if (over_budget()) return;
            auto [entry, added] = times.emplace(c.values, NEVER);
            if (!added) continue;
            try {
                entry->second = time(build(c), best.ns);
            } catch (const c10::Error&) {
                if (!first_error) first_error = std::current_exception();
            }
            if (log_) std::cerr << "torchvulkan tune: " << describe(space, c) << " " << entry->second / 1e6 << " ms\n";
            if (entry->second < best.ns) {
                best.values = c.values;
                best.ns = entry->second;
            }
        }
    };

    // each kernel is searched apart, as no change of one param leads from one to another
    std::optional<size_t> kernel_param = space.kernel_param();
    auto kernel_of = [&](const Values& values) { return kernel_param ? values[*kernel_param] : 0; };
    auto fastest_of = [&](uint32_t kernel, const std::set<Values>& except) {
        TuneConfig fastest{.values = {}, .ns = NEVER, .names = best.names};
        for (const auto& [values, ns] : times) {
            if (ns >= fastest.ns || kernel_of(values) != kernel || except.count(values)) continue;
            fastest.values = values;
            fastest.ns = ns;
        }
        return fastest;
    };

    std::map<uint32_t, std::vector<TuneConfig>> by_kernel;
    for (const TuneConfig& c : configs) by_kernel[kernel_of(c.values)].push_back(c);

    struct Kernel {
        uint32_t id;
        std::vector<TuneConfig> starts;
        size_t known = 0;
        double ns = 0;
    };
    std::vector<Kernel> kernels;
    for (const auto& [id, own] : by_kernel) {
        Kernel kernel{id, {}};
        for (const TuneConfig& c : known) {
            if (kernel_of(c.values) == id && kernel.starts.size() < MAX_KNOWN_STARTS) kernel.starts.push_back(c);
        }
        kernel.known = kernel.starts.size();
        for (const TuneConfig& c : spread(own, kernel.known ? SAMPLES_WITH_KNOWN : SAMPLES)) kernel.starts.push_back(c);
        kernels.push_back(std::move(kernel));
    }

    // a few of every kernel's starts say which are worth searching; one is enough to show a short dispatch
    for (size_t trial : {size_t(1), KERNEL_TRIAL}) {
        if (best.ns < SHORT_DISPATCH_NS) break;
        std::vector<TuneConfig> starts;
        for (const Kernel& k : kernels) starts.insert(starts.end(), k.starts.begin(), k.starts.begin() + std::min(trial, k.starts.size()));
        time_all(starts);
    }
    for (Kernel& k : kernels) k.ns = fastest_of(k.id, {}).ns;
    std::stable_sort(kernels.begin(), kernels.end(), [](const Kernel& a, const Kernel& b) { return a.ns < b.ns; });

    for (const Kernel& kernel : kernels) {
        if (best.ns < SHORT_DISPATCH_NS) break;
        const bool keeps_losing = kernel.known >= FAMILIAR_KNOWN && kernel_of(known.front().values) != kernel.id;
        if (kernel.ns > (keeps_losing ? LOSING_FACTOR : KERNEL_FACTOR) * best.ns) continue;
        time_all(kernel.starts);

        std::set<Values> expanded;
        for (int stale = 0; stale < PATIENCE && best.ns >= SHORT_DISPATCH_NS && !over_budget();) {
            const double before = fastest_of(kernel.id, {}).ns;
            const TuneConfig next = fastest_of(kernel.id, expanded);
            if (next.empty() || (!expanded.empty() && before > LOSING_FACTOR * best.ns)) break;
            expanded.insert(next.values);
            time_all(neighbours(space, next));
            stale = fastest_of(kernel.id, {}).ns < (1 - MIN_GAIN) * before ? 0 : stale + 1;
        }
    }
    if (best.empty() && first_error) std::rethrow_exception(first_error);

    std::vector<TuneConfig> found;
    for (const Kernel& kernel : kernels) found.push_back(fastest_of(kernel.id, {}));
    std::erase_if(found, [](const TuneConfig& c) { return c.empty(); });
    std::sort(found.begin(), found.end(), [](const TuneConfig& a, const TuneConfig& b) { return a.ns < b.ns; });

    if (log_)
        std::cerr << "torchvulkan tune: chose " << describe(space, best) << " " << best.ns / 1e6 << " ms after " << elapsed() << " s, " << times.size()
                  << " configs\n";
    return found;
}
