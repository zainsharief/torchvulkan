#pragma once
#include <volk.h>
#include <ATen/ATen.h>

#include "generated/shader_kernels.h"
#include "builders.h"
#include "dispatch.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct DeviceContext;
class VulkanBuffer;

// largest power of two under the maximum vulkan workgroup size of 65535 (must match indexing.slang)
constexpr uint32_t GROUP_ROW = 32768;

struct ShaderKey {
    torchvulkan::Kernel kernel;
    c10::ScalarType dtype;
    c10::ScalarType dtype2 = c10::ScalarType::Undefined;
};

struct ShaderSubmitInfo {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    bool tuning = false; // only the tuner has used it
};

struct SpecializationKeyHash {
    using is_transparent = void;
    size_t operator()(std::string_view key) const { return std::hash<std::string_view>{}(key); }
};

struct MemoryRange {
    uint64_t base_addr;
    size_t byte_offset;
    size_t byte_size;
};

enum OpType {
    COMPUTE,
    COPY
};

struct OpInfo {
    OpType type = OpType::COMPUTE;
    const char* name = "copy";

    // compute
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    std::array<uint8_t, MAX_PUSH_CONSTANT_BYTES> pushConstantData{};
    size_t pushConstantSize = 0;
    uint32_t groupX = 1, groupY = 1, groupZ = 1;
    uint32_t baseX = 0;

    // copy
    VkBuffer srcBuffer = VK_NULL_HANDLE;
    VkBuffer dstBuffer = VK_NULL_HANDLE;
    VkBufferCopy region{};

    std::vector<MemoryRange> inputs;
    std::vector<MemoryRange> outputs;
};

class VulkanShaderManager
{
public:
    explicit VulkanShaderManager(DeviceContext* device);
    ~VulkanShaderManager();

    // the tensors the kernel reads and writes are the ones `pushConstants` bound with read() and write()
    void dispatchShader(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants, const PushConstantBuilder& pushConstants,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ, uint32_t baseX = 0);

    void dispatchCopy(
        VulkanBuffer* src, uint64_t srcOffset,
        VulkanBuffer* dst, uint64_t dstOffset,
        size_t count,
        VulkanBuffer* release_after = nullptr
    );

    double getTimestamp(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants, const PushConstantBuilder& pushConstants,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ, uint32_t runs);

    // the GPU time of every batch work submits, for timing a whole op rather than one dispatch; spans nest
    double timeSpan(const std::function<void()>& work);

    // builds the pipeline without recording anything (thread-safe)
    void prepare(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants, bool tuning);

    // the pipelines only the tuner used are freed once no thread is tuning
    void beginTuning();
    void endTuning();

    bool supportsTimestamps() const { return timestampValidBits > 0; }
    uint32_t resolveBinary(ShaderKey key) const;
    std::optional<uint32_t> tryResolveBinary(ShaderKey key) const;
    bool canDispatch(ShaderKey key) const { return tryResolveBinary(key).has_value(); }

    void flush();

    // submits pending work and keeps recording locked: no cached buffer is in use while the lock is held
    [[nodiscard]] std::unique_lock<std::mutex> flushAndLock();

private:
    DeviceContext* device = nullptr;
    DAGDispatcher dispatcher;

    std::mutex record_mutex_;
    std::vector<std::unique_ptr<OpInfo>> operations;
    std::vector<VulkanBuffer*> release_after_flush;

    static const uint64_t METADATA_BUFFER_SIZE = 1024 * 1024; // 1MB
    std::unique_ptr<VulkanBuffer> metadata_buffer;
    uint64_t metadata_offset = 0;

    static constexpr size_t MIN_PENDING_BYTES_FLUSH_THRESHOLD = 256ull << 20;
    static constexpr size_t MAX_PENDING_OPS = 512;
    std::unordered_set<uint64_t> pending_buffers;
    size_t pending_bytes = 0;

    VkQueryPool timestampPool = VK_NULL_HANDLE;
    uint32_t timestampValidBits = 0;
    std::vector<double> spans_; // each open span's time so far

    VkQueryPool timestampQueries();
    double readTimestamps(uint32_t runs);

    OpInfo* buildComputeOp(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants, const PushConstantBuilder& pushConstants,
        uint32_t groupX, uint32_t groupY, uint32_t groupZ, uint32_t baseX = 0, bool tuning = false);
    // that the builders match the variant's reflected layout; each layout a call site builds is checked once
    void checkLayout(uint32_t binary, const SpecializationBuilder& specConstants, const PushConstantBuilder* pushConstants);
    std::mutex layout_mutex_;
    std::vector<std::vector<uint64_t>> checkedLayouts;
    void submit();
    uint64_t registerMetadata(const Metadata& metadata);
    void trackPending(const MemoryRange& range);
    void flushIfPending();

    std::mutex cache_mutex_;
    uint32_t tuning_scopes_ = 0;
    std::unordered_map<uint64_t, uint32_t> binaryIndex;
    std::vector<std::unordered_map<uint32_t, std::unordered_map<std::string, ShaderSubmitInfo, SpecializationKeyHash, std::equal_to<>>>> shaderCache;
    std::vector<std::unordered_map<uint32_t, std::unordered_map<std::string, ShaderSubmitInfo, SpecializationKeyHash, std::equal_to<>>>> dispatchBaseCache;
    std::vector<VkShaderModule> shaderModuleCache;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;

    ShaderSubmitInfo allocateShader(uint32_t binary, uint32_t subgroupSize, const SpecializationArgs& spec, bool dispatchBase, bool tuning);
    VkShaderModule allocateShaderModule(uint32_t binary);
    
    VkPipeline createPipeline(uint32_t binary, VkShaderModule shaderModule, uint32_t subgroupSize, const SpecializationArgs& spec, bool dispatchBase);
    void clearCache();
};