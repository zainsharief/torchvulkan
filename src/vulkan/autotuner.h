#pragma once
#include <ATen/ATen.h>
#include <c10/util/FunctionRef.h>
#include <bit>
#include <map>
#include <memory>
#include <optional>
#include <string_view>

#include "builders.h"
#include "shader.h"

struct DeviceContext;

// a dispatch tuned slower than this is split, so no submission runs long enough to trip a GPU watchdog
constexpr double MAX_DISPATCH_NS = 250e6;

// one value per param of the space it came from, read by name
struct TuneConfig
{
    std::vector<uint32_t> values;
    double ns = 0; // one dispatch at the tuned size; 0 when unknown (an entry cached before it was recorded)
    std::shared_ptr<const std::vector<std::string>> names;
    uint32_t operator[](std::string_view name) const;
    uint32_t operator[](size_t) const = delete;
    bool empty() const { return values.empty(); }
};

struct TuneParam
{
    std::string name;
    std::vector<uint32_t> options;
    // the kernels that read it (empty: all); under the others it takes its first option
    std::vector<uint32_t> kernels = {};
};

struct TuneSpace
{
    std::vector<TuneParam> params;
    std::function<bool(const TuneConfig&)> valid;
    std::vector<TuneConfig> configs() const;
    bool admits(const TuneConfig& config) const;
    std::optional<size_t> kernel_param() const;
    std::shared_ptr<const std::vector<std::string>> names() const;
};

class TuneKey {
public:
    TuneKey& add(std::string_view name, uint64_t value);
    // a problem size, tuned once per power of two
    TuneKey& add_log2(std::string_view name, uint64_t value) { return add(name, std::bit_width(std::max<uint64_t>(value, 1) - 1)); }
    uint64_t id() const { return id_; }

private:
    uint64_t id_ = 0xcbf29ce484222325ull;
};

struct TuneMetadata {
    MetadataBuilder builder;
    Metadata block{};
};

struct TuneDispatch
{
    ShaderKey key{};
    uint32_t subgroupSize = 0;
    SpecializationBuilder spd;
    PushConstantBuilder pcs;
    uint32_t groupX = 1, groupY = 1, groupZ = 1;
    uint32_t baseX = 0; // first workgroup along x, for a slice of a larger grid
    double extra_ns = 0; // work the config adds outside this dispatch, added to its time
    std::shared_ptr<TuneMetadata> metadata; // shared, so copies of the dispatch keep pcs' pointer valid
};

class Autotuner
{
public:
    explicit Autotuner(DeviceContext* device);

    using MakeSpace = c10::function_ref<TuneSpace()>;
    using BuildDispatch = c10::function_ref<TuneDispatch(const TuneConfig&)>;

    // `space` and `build` run only when there is no result yet
    const TuneConfig& select(ShaderKey shader, const TuneKey& tuned, MakeSpace space, BuildDispatch build);

    // the fastest of several ways to run an op that no one config covers; a route returns false when it can't run
    size_t choose(const TuneKey& key, const std::vector<std::function<bool()>>& routes);

private:
    DeviceContext* device = nullptr;
    std::mutex mutex_;
    std::map<std::pair<uint32_t, uint64_t>, TuneConfig> results_; // (shader binary, TuneKey id)
    std::map<std::pair<uint64_t, uint64_t>, TuneConfig> stored_; // (binary hash, TuneKey id and param names)
    std::map<uint64_t, std::vector<TuneConfig>> known_; // a binary's distinct picks over all shapes, newest first
    std::map<uint64_t, size_t> chosen_;
    uint64_t routes_hash_; // of every binary, as a route can run any kernel
    std::string path_;
    bool loaded_ = false;

    double budget_seconds_; // a search settles for its best so far after this long; 0 for no limit
    bool log_;
    size_t threads_;        // compiling pipelines; GPU timing stays serial

    void load();
    void save(uint64_t hash, uint64_t tuned_id, const TuneConfig& config);
    void remember(uint64_t hash, const TuneConfig& config);

    double span(const TuneDispatch& d, uint32_t runs);
    double estimate(const TuneDispatch& d, uint64_t max_groups);
    double time(const TuneDispatch& d, double best);
    std::vector<TuneConfig> fastest(const TuneSpace& space, const std::vector<TuneConfig>& known, BuildDispatch build);
    void compile(const std::vector<TuneConfig>& configs, BuildDispatch build);
};
