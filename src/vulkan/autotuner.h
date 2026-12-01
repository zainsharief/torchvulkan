#pragma once
#include <ATen/ATen.h>
#include <map>
#include <optional>

#include "builders.h"
#include "shader.h"

struct DeviceContext;

// a dispatch tuned slower than this is split, so no submission runs long enough to trip a GPU watchdog
constexpr double MAX_DISPATCH_NS = 250e6;

struct TuneConfig
{
    std::vector<uint32_t> values;
    double ns = 0; // one dispatch at the tuned size; 0 when unknown (an entry cached before it was recorded)
    uint32_t operator[](size_t i) const { return values[i]; }
    bool empty() const { return values.empty(); }
};

struct TuneParam
{
    std::string name;
    std::vector<uint32_t> options;
    size_t size() const { return options.size(); }
};

struct TuneSpace
{
    std::vector<TuneParam> params;
    std::function<bool(const TuneConfig&)> valid;
    std::optional<size_t> kernel_param;
    // Coupled parameter choices worth trying before the sparse sampling pass.
    // Invalid seeds are ignored for the current shape/device/kernel.
    std::vector<TuneConfig> seeds;
    std::vector<TuneConfig> configs() const;
};

struct TuneDispatch
{
    ShaderKey key{};
    uint32_t subgroupSize = 0;
    SpecializationBuilder spd;
    PushConstantBuilder pcs;
    std::vector<at::Tensor> read;
    std::vector<at::Tensor> write;
    uint32_t groupX = 1, groupY = 1, groupZ = 1;
    uint32_t baseX = 0; // first workgroup along x, for a slice of a larger grid
    double extra_ns = 0; // work the config adds outside this dispatch, added to its time
};

class Autotuner
{
public:
    explicit Autotuner(DeviceContext* device);

    const TuneConfig& select(
        ShaderKey shader,
        uint64_t tuned_id,
        const TuneSpace& space,
        const std::function<TuneDispatch(const TuneConfig&)>& build
    );

private:
    DeviceContext* device = nullptr;
    std::mutex mutex_;
    std::map<std::pair<uint32_t, uint64_t>, TuneConfig> results_; // (shader binary, tuned_id)
    std::map<std::pair<uint64_t, uint64_t>, TuneConfig> stored_;  // (binary hash, tuned_id)
    std::string path_;
    bool loaded_ = false;

    double budget_seconds_; // a search settles for its best so far after this long; 0 for no limit
    bool log_;
    size_t threads_;        // compiling pipelines; GPU timing stays serial

    void load();
    void save(uint64_t hash, uint64_t tuned_id, const TuneConfig& config);

    double first_look(const TuneDispatch& d);
    TuneConfig fastest(const TuneSpace& space, const std::function<TuneDispatch(const TuneConfig&)>& build);
    void compile(const std::vector<TuneConfig>& configs, const std::function<TuneDispatch(const TuneConfig&)>& build);
};
