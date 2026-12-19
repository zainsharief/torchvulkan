#pragma once
#include <ATen/core/Generator.h>
#include <c10/core/Device.h>
#include <volk.h>

#include <array>
#include <atomic>
#include <mutex>
#include <string>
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
    // the heaps a device allocation may be served from: every device-local heap the adapter
    // exposes (it may expose more than one), plus the host-visible system-memory heap when the
    // driver offers one. Counting a single heap hides the memory the device can really use.
    struct DeviceHeap {
        uint32_t index;
        bool local; // device-local VRAM: the OS can move it out, so it has a hard limit
    };
    std::vector<DeviceHeap> device_heaps;
    // whether a device allocation may fall back to the shared system-memory heap
    bool allow_host_memory = true;
    // the host-visible heap the staging buffers come from, when the adapter has one. The device
    // may allocate from it too, but only when allow_host_memory says so.
    uint32_t shared_heap_index = UINT32_MAX;
    // the memory types of the shared system-memory heap, so an allocation can be steered to
    // it once the VRAM ceiling is reached
    uint32_t shared_memory_type_bits = 0;
    // the ceilings the user set for the two pools, in bytes; 0 means "not set"
    uint64_t vram_budget_limit = 0;
    uint64_t shared_budget_limit = 0;
    // the machine's physical memory, read fresh but not on every call
    std::atomic<uint64_t> system_memory_available{0};
    std::atomic<uint64_t> system_memory_total{0};
    std::atomic<int64_t> system_memory_read_at{0}; // steady-clock ns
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
    bool support_subgroup_control = false;
    bool support_subgroup_extended_types = false;
    bool support_subgroup_arithmetic = false;
    bool support_subgroup_shuffle_vote = false;
    bool support_pipeline_statistics = false;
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
    // the device-local VRAM only: the shared system-memory heap is not VRAM
    size_t localMemoryTotal();
    size_t memoryFree();
    // the ceilings for the two pools: the device-local VRAM and the shared system-memory heap
    size_t localBudget();
    size_t sharedBudget();
    // what we hold in each pool
    size_t localUsage();
    size_t sharedUsage();
    // whether an allocation of this size has room in the pool it would come from
    bool hasRoom(size_t size, MemoryUsage usage);
    // whether the device-local pool has reached its ceiling
    bool localPoolAtCeiling();
    // waits for the machine to hand memory back, for an allocation that failed for lack of it
    bool waitForSystemMemory(size_t size);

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
    VulkanBuffer* live_head = nullptr;
    std::atomic<int64_t> budget_read_at{0}; // steady-clock ns
    std::atomic<uint64_t> resident_limit{UINT64_MAX};
    void refreshBudget();
    size_t allocatedBlockBytes();
    bool budgetExhausted();
    void waitForFreedMemory(size_t budget, size_t block_bytes, bool exhausted);
    // the machine's physical memory, read at most once a millisecond
    void refreshSystemMemory(bool force = false);
    // the ceilings for the two pools, and what we hold in them
    void poolBudgets(uint64_t& local, uint64_t& shared, uint64_t& local_used, uint64_t& shared_used);
    // whether the shared heap is one of the heaps we count
    bool sharedHeapCounted();
};