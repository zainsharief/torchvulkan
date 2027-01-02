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

// spaces up to this size try every config; larger ones descend from a spread of samples
constexpr size_t EXHAUSTIVE_LIMIT = 32;
constexpr size_t SEARCH_SAMPLES = 16;
static_assert((SEARCH_SAMPLES & (SEARCH_SAMPLES - 1)) == 0, "samples are taken in bit-reversed order");

// a full timing is the median of up to MAX_TIMING_SPANS spans, sized to about FULL_TIMING_TARGET_NS of GPU time
constexpr size_t MAX_TIMING_SPANS = 5;
constexpr double FULL_TIMING_TARGET_NS = 250e6;

// only configs probing within this factor of the best full timing are timed in full
constexpr double FULL_TIMING_FACTOR = 4.0;
// a kernel still over HOPELESS_FACTOR after this many configs is abandoned; also the compile batch size
constexpr size_t HOPELESS_AFTER = 4;
constexpr double HOPELESS_FACTOR = 8.0;
// a kernel whose samples all stay over this far behind another kernel's best isn't searched further
constexpr double DESCENT_FACTOR = 3.0;
// a kernel whose first config probes this far over the best is skipped
constexpr double KERNEL_DROP_FACTOR = 20.0;
// enough workgroups to fill a large GPU, few enough that an emulated kernel can't run for seconds
constexpr uint64_t PROBE_MAX_WORKGROUPS = 512;
// timed before each probe, so a probe whose workgroups each run long can't trip a GPU watchdog
constexpr uint64_t FIRST_LOOK_WORKGROUPS = 64;

// cuts the grid to at most max_groups (keeping z, then y, whole) and returns the fraction kept;
double shrink_to_probe(TuneDispatch& d, uint64_t max_groups = PROBE_MAX_WORKGROUPS)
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
        if (it != results_.end()) {
            // Shapes sharing a tuning bucket can have different validity constraints.
            if (it->second.empty() || in_space(space, it->second)) return it->second;
            results_.erase(it);
        }
    }

    TuneSpace space = make_space();
    uint64_t tuned_id = fnv(tuned.id(), &TUNE_SCHEMA_VERSION, sizeof(TUNE_SCHEMA_VERSION));
    for (const TuneParam& p : space.params) tuned_id = fnv(tuned_id, p.name.data(), p.name.size() + 1);

    const uint64_t hash = torchvulkan::SHADER_BINARIES[binary].hash;
    TuneConfig cached;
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
    }

    TuningScratch scratch(device);

    // cached before its time was recorded: estimate the time, so a dispatch too long for one submission is still split
    if (!cached.empty()) {
        try {
            TuneDispatch d = build(cached);
            cached.ns = first_look(d) + d.extra_ns;
        } catch (const c10::Error&) {
            // left unknown
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto [it, inserted] = results_.emplace(key, std::move(cached));
        if (inserted && it->second.ns > 0) save(hash, tuned_id, it->second);
        return it->second;
    }

    TuneConfig best = fastest(space, build);
    if (!best.empty() && best.ns > 0) {
        TuneDispatch winner = build(best);
        device->shader_manager->prepare(winner.key, winner.subgroupSize, winner.spd, /* tuning = */ false);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto [it, inserted] = results_.emplace(key, std::move(best));
    if (inserted && !it->second.empty()) save(hash, tuned_id, it->second);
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
            spans[i].push_back(device->shader_manager->timeSpan([&]() { routes[i](); }));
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
        stored_[{hash, tuned_id}] = std::move(config);
    }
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
}

// times a slice of the grid and scales it to the whole, so a config whose workgroups each run long can't trip a GPU watchdog
double Autotuner::first_look(const TuneDispatch& d)
{
    TuneDispatch first = d;
    double share = shrink_to_probe(first, FIRST_LOOK_WORKGROUPS);
    return device->shader_manager->getTimestamp(first.key, first.subgroupSize, first.spd, first.pcs, first.groupX, first.groupY, first.groupZ, 1) / share;
}

TuneConfig Autotuner::fastest(const TuneSpace& space, BuildDispatch build)
{
    const std::vector<TuneConfig> configs = space.configs();
    if (configs.empty()) return {};
    if (configs.size() == 1 || !device->shader_manager->supportsTimestamps()) return configs.front();

    const auto start = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };

    // every config timed so far (probe or full), and the best full timing over all kernels
    struct Timing { double time; bool full; };
    std::map<std::vector<uint32_t>, Timing> timed;
    double best_time = std::numeric_limits<double>::infinity();
    auto over_budget = [&]() { return budget_seconds_ > 0 && !std::isinf(best_time) && elapsed() > budget_seconds_; };

    std::exception_ptr first_error;

    auto span_of = [&](const TuneDispatch& d, uint32_t runs) {
        return device->shader_manager->getTimestamp(d.key, d.subgroupSize, d.spd, d.pcs, d.groupX, d.groupY, d.groupZ, runs);
    };

    auto time_of = [&](const TuneConfig& c, bool probe) {
        double time = std::numeric_limits<double>::infinity();
        auto known = timed.find(c.values);
        if (known != timed.end() && (known->second.full || known->second.time > FULL_TIMING_FACTOR * best_time)) return known->second.time;
        try {
            TuneDispatch d = build(c);
            if (known != timed.end()) {
                time = known->second.time;
            } else {
                TuneDispatch part = d;
                double share = shrink_to_probe(part);
                double estimate = first_look(d);
                if (2 * estimate * share > MAX_DISPATCH_NS) {
                    time = estimate + d.extra_ns;
                } else {
                    span_of(part, 1);
                    time = span_of(part, 2) / share + d.extra_ns;
                }
                timed[c.values] = {time, false};
            }
            if (!probe && time <= FULL_TIMING_FACTOR * best_time && time - d.extra_ns > MAX_DISPATCH_NS) {
                // too long to run whole, so the probe's estimate stands; the caller splits the dispatch
                timed[c.values] = {time, true};
                best_time = std::min(best_time, time);
            } else if (!probe && time <= FULL_TIMING_FACTOR * best_time) {
                // short kernels get 3 runs per span against noise; long ones fewer spans
                const double estimate = std::clamp(time - d.extra_ns, 1.0, FULL_TIMING_TARGET_NS);
                const uint32_t runs = estimate * 3 * MAX_TIMING_SPANS <= FULL_TIMING_TARGET_NS ? 3 : 1;
                const size_t span_count = std::clamp<size_t>(static_cast<size_t>(FULL_TIMING_TARGET_NS / (estimate * runs)), 1, MAX_TIMING_SPANS);
                std::vector<double> spans(span_count);
                for (double& span : spans) span = span_of(d, runs);
                std::nth_element(spans.begin(), spans.begin() + spans.size() / 2, spans.end());
                time = spans[spans.size() / 2] + d.extra_ns;
                timed[c.values] = {time, true};
                best_time = std::min(best_time, time);
            }
        } catch (const c10::Error&) {
            // a config the driver cannot build is skipped
            if (!first_error) first_error = std::current_exception();
            timed[c.values] = {time, true};
        }
        if (log_) std::cerr << "torchvulkan tune: " << describe(space, c) << (probe ? " probe " : " ") << time / 1e6 << " ms\n";
        return time;
    };

    auto compile_new = [&](const std::vector<TuneConfig>& batch) {
        std::vector<TuneConfig> todo;
        for (const TuneConfig& c : batch) if (!timed.count(c.values)) todo.push_back(c);
        if (todo.empty()) return;
        const double t0 = elapsed();
        compile(todo, build);
        if (log_) std::cerr << "torchvulkan tune: compiled " << todo.size() << " pipelines in " << elapsed() - t0 << " s\n";
    };

    auto search = [&](const TuneSpace& part) {
        const std::vector<TuneConfig> own = part.configs();
        TuneConfig best;
        double best_own = std::numeric_limits<double>::infinity();
        std::set<std::vector<uint32_t>> considered;

        // times a config once; returns whether it is this kernel's fastest so far
        auto consider = [&](const TuneConfig& c)
        {
            if (!considered.insert(c.values).second) return false;
            double time = time_of(c, false);
            if (time >= best_own) return false;
            best_own = time;
            best = c;
            return true;
        };
        auto hopeless = [&]() { return considered.size() >= HOPELESS_AFTER && best_own > HOPELESS_FACTOR * best_time; };

        // samples in bit-reversed order, so each batch spreads over the whole space rather than covering one stretch of
        // it (configs() varies the last param fastest, so a stretch mostly differs in the last params)
        std::vector<TuneConfig> samples;
        if (own.size() <= EXHAUSTIVE_LIMIT) samples = own;
        else for (size_t k = 0; k < SEARCH_SAMPLES; k++)
        {
            size_t reversed = 0;
            for (size_t b = 1; b < SEARCH_SAMPLES; b <<= 1) reversed = (reversed << 1) | ((k & b) ? 1 : 0);
            samples.push_back(own[reversed * own.size() / SEARCH_SAMPLES]);
        }

        // in batches, so a hopeless kernel stops before compiling everything
        for (size_t i = 0; i < samples.size(); i += HOPELESS_AFTER)
        {
            std::vector<TuneConfig> batch(samples.begin() + i, samples.begin() + std::min(i + HOPELESS_AFTER, samples.size()));
            compile_new(batch);
            for (const TuneConfig& c : batch) consider(c);
            if (hopeless() || over_budget()) return std::pair{best, best_own};
        }
        if (own.size() <= EXHAUSTIVE_LIMIT || best_own > DESCENT_FACTOR * best_time) return std::pair{best, best_own};

        // coordinate descent: try every option of one param at a time, keep the fastest, until a pass finds nothing faster
        bool improved = !best.empty();
        while (improved && !over_budget())
        {
            improved = false;
            for (size_t i = 0; i < part.params.size() && !over_budget(); i++)
            {
                std::vector<TuneConfig> candidates;
                for (uint32_t option : part.params[i].options)
                {
                    TuneConfig candidate = best;
                    candidate.values[i] = option;
                    if (!considered.count(candidate.values) && part.admits(candidate)) candidates.push_back(candidate);
                }
                compile_new(candidates);
                for (const TuneConfig& c : candidates) if (consider(c)) improved = true;
            }
        }
        return std::pair{best, best_own};
    };

    // kernels' params don't connect, so a descent can't cross kernels: search each separately
    struct Part { TuneSpace space; uint32_t kernel; double probe; };
    std::vector<Part> parts;
    std::optional<size_t> kernel_param = space.kernel_param();
    if (!kernel_param) parts.push_back({space, 0, 0.0});
    else {
        for (uint32_t kernel : space.params[*kernel_param].options) {
            TuneSpace part = space;
            part.params[*kernel_param].options = {kernel};
            if (!part.configs().empty()) parts.push_back({part, kernel, 0.0});
        }
    }

    // probe each kernel's first config and search the fastest kernel first, so it sets the bar for the rest
    if (parts.size() > 1) {
        std::vector<TuneConfig> probes;
        for (const Part& p : parts) probes.push_back(p.space.configs().front());
        compile_new(probes);
        for (size_t i = 0; i < parts.size(); i++) parts[i].probe = time_of(probes[i], true);
        std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.probe < b.probe; });
    }

    TuneConfig best;
    double best_overall = std::numeric_limits<double>::infinity();
    for (const Part& part : parts)
    {
        if (&part != &parts.front() && part.probe > KERNEL_DROP_FACTOR * best_time) {
            if (log_) std::cerr << "torchvulkan tune: dropping kernel " << part.kernel << " (probe " << part.probe / best_time << "x the best)\n";
            continue;
        }
        auto [config, time] = search(part.space);
        if (time < best_overall) {
            best = config;
            best_overall = time;
        }
    }

    if (log_) std::cerr << "torchvulkan tune: chose " << describe(space, best) << " " << best_overall / 1e6 << " ms after " << elapsed() << " s, "
                              << timed.size() << " configs\n";
    if (best.empty() && first_error) std::rethrow_exception(first_error);
    best.ns = best_overall;
    return best;
}
