#pragma once
#include <ATen/core/Generator.h>
#include <c10/core/Device.h>
#include <volk.h>

#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "vk_mem_alloc.h"
#include "cache.h"
#include "os_memory.h"
#include "generated/shader_kernels.h"

class VulkanShaderManager;
class Autotuner;

struct CoopMatShape {
    c10::ScalarType a;
    c10::ScalarType b;
    c10::ScalarType c;
    c10::ScalarType result;
    uint32_t m;
    uint32_t n;
    uint32_t k;
};

// while one is alive on a thread, the device buffers that thread creates are tuning scratch (a candidate's outputs,
// workspaces sized per split count or chunk): they stay cached for reuse within the search, and are freed when the
// outermost scope ends, so the sizes a search tried don't stay cached until they fill the device's memory
struct TuningScratch
{
    explicit TuningScratch(DeviceContext* device);
    ~TuningScratch();
    static bool active();

    TuningScratch(const TuningScratch&) = delete;
    TuningScratch& operator=(const TuningScratch&) = delete;

private:
    DeviceContext* device_;
};

struct DeviceContext {
    c10::DeviceIndex index = -1;
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    uint32_t computeQueueFamily = UINT32_MAX;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    std::vector<uint32_t> vram_heaps; // the heaps device buffers use
    VolkDeviceTable device_table{};
    VkPhysicalDeviceProperties properties{};
    VkDriverId driver_id = static_cast<VkDriverId>(0);
    std::string driver_info;
    VulkanShaderManager* shader_manager = nullptr;
    Autotuner* tuner = nullptr;
    VulkanCache cache;
    at::Generator generator;
    bool valid = true;

    bool support_float64 = false;
    bool support_int64 = false;
    bool support_float16 = false;
    bool support_bfloat16 = false;
    bool support_int16 = false;
    bool support_int8 = false;

    // how each dtype runs on this device: natively, or as its emulated type (chooseModes in vulkan_context.cpp)
    std::array<torchvulkan::DtypeMode, static_cast<size_t>(c10::ScalarType::NumOptions)> dtype_mode{};

    bool support_coopmat = false;
    bool support_dot2_f16_f32 = false; // VK_VALVE_shader_mixed_float_dot_product: float16 pair dot products into float32
    std::vector<CoopMatShape> coopmat_shapes;
    bool support_bfloat16_coopmat = false;
    bool support_float32_atomic_add = false;
    bool support_subgroup_control = false;
    bool support_subgroup_extended_types = false;
    bool support_subgroup_arithmetic = false;
    bool support_subgroup_shuffle_vote = false;
    bool support_memory_budget = false;
    OsMemory os_memory; // discrete GPUs only
    bool support_external_memory_host = false;
    uint64_t host_pointer_alignment = 0;
    uint64_t host_import_max_size = 0;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    uint32_t default_subgroup_size = 0;
    uint32_t max_workgroup_subgroups = 0;

    std::atomic<size_t> allocated_bytes{0};
    std::atomic<size_t> peak_allocated_bytes{0};
    std::atomic<size_t> total_allocated_bytes{0};
    std::atomic<size_t> total_freed_bytes{0};
    std::atomic<size_t> peak_reserved_bytes{0};

    // for torch.accelerator.memory_stats(): tensor allocations, and the device buffers that hold them (cached ones too)
    std::atomic<size_t> requested_bytes{0};
    std::atomic<size_t> peak_requested_bytes{0};
    std::atomic<size_t> total_requested_bytes{0};
    std::atomic<size_t> total_requested_freed_bytes{0};
    std::atomic<int64_t> allocation_count{0};
    std::atomic<int64_t> peak_allocation_count{0};
    std::atomic<int64_t> total_allocation_count{0};
    std::atomic<int64_t> total_free_count{0};
    std::atomic<int64_t> buffer_count{0};
    std::atomic<int64_t> peak_buffer_count{0};
    std::atomic<int64_t> total_buffer_count{0};
    std::atomic<int64_t> total_buffer_free_count{0};
    std::atomic<size_t> total_buffer_bytes{0};
    std::atomic<size_t> total_buffer_freed_bytes{0};
    std::atomic<int64_t> alloc_retries{0}; // device allocations that freed cached buffers and tried again
    std::atomic<int64_t> ooms{0};

    DeviceContext() { cache.setOwner(this); }
    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    ~DeviceContext();

    size_t memoryBudget();
    size_t memoryUsage();
    size_t memoryTotal();
    size_t memoryFree();
    
    bool releaseCachedBuffers(size_t size, MemoryUsage usage);
    void releaseTuningBuffers();
    bool overBudget();
    void trimToBudget();
    size_t reservedBytes() { return allocated_bytes.load() + cache.cachedDeviceBytes(); }
    void recordAllocation(size_t bytes, size_t requested);
    void recordFree(size_t bytes, size_t requested);
    void flush();

    void trackBuffer(VulkanBuffer* buffer);
    void recordBufferFree(VulkanBuffer* buffer);
    void untrackBuffer(VulkanBuffer* buffer);
    void destroy();

private:
    std::mutex live_mutex;
    std::unordered_set<VulkanBuffer*> live_buffers;
    std::atomic<int64_t> budget_read_at{0}; // steady-clock ns
    std::atomic<uint64_t> resident_limit{UINT64_MAX};
    void refreshBudget();
    VmaBudget vramBudget();
    size_t largestHeapRoom();
    size_t allocatedBlockBytes();
    bool budgetExhausted();
    void waitForFreedMemory(size_t budget, size_t block_bytes, bool exhausted);
};