#include "device_context.h"
#include "shader.h"
#include "autotuner.h"

#include <algorithm>
#include <chrono>
#include <thread>

static constexpr double VRAM_USAGE_LIMIT = 0.95;
static constexpr auto FREED_MEMORY_TIMEOUT = std::chrono::seconds(2);
// how long an allocation waits for the machine to hand memory back before it gives up
static constexpr auto SYSTEM_MEMORY_TIMEOUT = std::chrono::seconds(5);
static constexpr auto SYSTEM_MEMORY_POLL = std::chrono::milliseconds(50);

void DeviceContext::flush()
{
    shader_manager->flush();
}

// the ceilings for the two pools, and what we hold in them: the device-local VRAM, which the
// OS moves out to system memory past its budget, and the shared system-memory heap, which the
// machine's free RAM limits
void DeviceContext::poolBudgets(uint64_t& local, uint64_t& shared, uint64_t& local_used, uint64_t& shared_used)
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    uint64_t local_raw = 0;
    uint64_t shared_raw = 0;
    local_used = 0;
    shared_used = 0;
    for (const DeviceHeap& heap : device_heaps)
    {
        if (heap.local)
        {
            local_raw += budgets[heap.index].budget;
            local_used += budgets[heap.index].usage;
        }
        else
        {
            shared_raw += budgets[heap.index].budget;
            shared_used += budgets[heap.index].usage;
        }
    }
    // the staging buffers come from the shared heap even when the device may not allocate from it
    if (!sharedHeapCounted() && shared_heap_index != UINT32_MAX)
    {
        shared_raw += budgets[shared_heap_index].budget;
        shared_used += budgets[shared_heap_index].usage;
    }

    // the OS moves VRAM out to system memory past its budget, so it has a hard limit
    local_raw = std::min<uint64_t>(local_raw, resident_limit.load());
    double limit = support_memory_budget ? VRAM_USAGE_LIMIT : 1.0;
    local = static_cast<uint64_t>(local_raw * limit);
    shared = static_cast<uint64_t>(shared_raw * limit);

    // the ceilings the user set, in bytes; 0 means "not set"
    if (vram_budget_limit != 0) local = std::min(local, vram_budget_limit);
    if (shared_budget_limit != 0) shared = std::min(shared, shared_budget_limit);

    // the shared heap is system memory, so the machine's free RAM says how much of it we may
    // still take. The OS's figure leaves out what we hold ourselves, so ours goes back in:
    // our own allocations must not shrink our own budget.
    refreshSystemMemory();
    if (system_memory_total.load() != 0)
    {
        uint64_t headroom = system_memory_available.load() + shared_used;
        shared = std::min(shared, headroom);
    }
}

// whether the shared heap is one of the heaps we count
bool DeviceContext::sharedHeapCounted()
{
    if (shared_heap_index == UINT32_MAX) return false;
    for (const DeviceHeap& heap : device_heaps) if (heap.index == shared_heap_index) return true;
    return false;
}

// the machine's physical memory, read at most once a millisecond: the figure moves as other
// programs take and release memory, and it says what a new allocation can still take
void DeviceContext::refreshSystemMemory(bool force)
{
    int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t last = system_memory_read_at.load();
    if (!force && now - last < 1000000) return;
    if (!system_memory_read_at.compare_exchange_strong(last, now)) return;
    SystemMemory memory = querySystemMemory();
    if (memory.total == 0) return; // the OS does not say
    system_memory_total.store(memory.total);
    system_memory_available.store(memory.available);
}

// the machine may be out of memory, and the OS may hand some back when the program that took
// it exits, so wait for it
bool DeviceContext::waitForSystemMemory(size_t size)
{
    refreshSystemMemory(true);
    if (system_memory_total.load() == 0) return false; // the OS does not say
    auto deadline = std::chrono::steady_clock::now() + SYSTEM_MEMORY_TIMEOUT;
    while (true)
    {
        if (system_memory_available.load() >= size) return true;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(SYSTEM_MEMORY_POLL);
        refreshSystemMemory(true);
    }
}

// the budget for the whole device: both pools, each with its own ceiling
size_t DeviceContext::memoryBudget()
{
    uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
    poolBudgets(local, shared, local_used, shared_used);
    return static_cast<size_t>(local + shared);
}

size_t DeviceContext::localBudget()
{
    uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
    poolBudgets(local, shared, local_used, shared_used);
    return static_cast<size_t>(local);
}

size_t DeviceContext::sharedBudget()
{
    uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
    poolBudgets(local, shared, local_used, shared_used);
    return static_cast<size_t>(shared);
}

// whether an allocation of this size has room in the pool it would come from: a device buffer
// comes from the local heaps, or from the shared heap when the user allows it, and a staging
// buffer always comes from the shared heap
bool DeviceContext::hasRoom(size_t size, MemoryUsage usage)
{
    uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
    poolBudgets(local, shared, local_used, shared_used);
    uint64_t local_free = local > local_used ? local - local_used : 0;
    uint64_t shared_free = shared > shared_used ? shared - shared_used : 0;
    if (usage != MemoryUsage::DEVICE_ONLY) return true; // a staging buffer is small and cached
    if (size <= local_free) return true;
    return allow_host_memory && size <= shared_free;
}

// whether the device-local pool has reached its ceiling: past it, an allocation has to come
// from the shared heap rather than take more VRAM
bool DeviceContext::localPoolAtCeiling()
{
    uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
    poolBudgets(local, shared, local_used, shared_used);
    return local == 0 || local_used >= local;
}

// VMA reads the budget again, and the OS says how much VRAM is really left
void DeviceContext::refreshBudget()
{
    vmaSetCurrentFrameIndex(allocator, 0);
    if (std::optional<uint64_t> limit = os_memory.residentLimit()) resident_limit = *limit;
}

// a driver may report a budget no lower than our usage however far past it we are (NVIDIA on Windows does), so a budget we
// have reached says only that we are over it by an unknown amount
bool DeviceContext::budgetExhausted()
{
    if (!support_memory_budget) return false;
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    uint64_t budget = 0;
    uint64_t usage = 0;
    for (const DeviceHeap& heap : device_heaps)
    {
        budget += budgets[heap.index].budget;
        usage += budgets[heap.index].usage;
    }
    return budget <= usage;
}

size_t DeviceContext::allocatedBlockBytes()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    size_t bytes = 0;
    for (const DeviceHeap& heap : device_heaps) bytes += budgets[heap.index].statistics.blockBytes;
    return bytes;
}

void DeviceContext::waitForFreedMemory(size_t budget, size_t block_bytes, bool exhausted)
{
    if (exhausted || properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return;
    refreshBudget();
    size_t freed = block_bytes - std::min(block_bytes, allocatedBlockBytes());
    size_t target = std::min(budget, memoryBudget() + freed);
    auto deadline = std::chrono::steady_clock::now() + FREED_MEMORY_TIMEOUT;
    while (memoryBudget() < target && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        refreshBudget();
    }
}

// an OS takes back VRAM a process holds past its budget (Windows moves it to system memory, where shaders can run slowly
// enough to trip the GPU watchdog), so a discrete GPU's budget is read fresh, at most once a millisecond, rather than VMA's
// cached value
bool DeviceContext::overBudget()
{
    int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t last = budget_read_at.load();
    bool refresh = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && now - last >= 1000000 && 
                   budget_read_at.compare_exchange_strong(last, now);
    if (refresh) refreshBudget();
    uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
    poolBudgets(local, shared, local_used, shared_used);
    return local_used > local || shared_used > shared;
}

// called once submitted work has finished, so no cached buffer is in use
void DeviceContext::trimToBudget()
{
    if (!overBudget()) return;
    size_t budget = memoryBudget();
    size_t block_bytes = allocatedBlockBytes();
    bool freed = false;
    while (true)
    {
        uint64_t local = 0, shared = 0, local_used = 0, shared_used = 0;
        poolBudgets(local, shared, local_used, shared_used);
        bool local_over = local_used > local;
        bool shared_over = shared_used > shared;
        if (!local_over && !shared_over && !budgetExhausted()) break;
        // the device buffers fill both pools on most adapters, so they go first; the staging
        // buffers are what the shared heap holds once they are gone
        bool released = cache.releaseOldestBuffer(MemoryUsage::DEVICE_ONLY);
        if (!released && shared_over)
            released = cache.releaseOldestBuffer(MemoryUsage::HOST_TO_DEVICE) ||
                       cache.releaseOldestBuffer(MemoryUsage::DEVICE_TO_HOST);
        if (!released) break; // pool empty
        freed = true;
    }
    if (freed) waitForFreedMemory(budget, block_bytes, budgetExhausted());
}

bool DeviceContext::releaseCachedBuffers(size_t size, MemoryUsage usage)
{
    // no cached buffer is in use once pending work has run
    shader_manager->flush();
    refreshBudget();
    size_t budget = memoryBudget();
    size_t block_bytes = allocatedBlockBytes();
    bool exhausted = budgetExhausted();

    bool freed = false;
    // a pool over its ceiling is freed first: the device buffers fill the local heaps, and on an
    // integrated adapter they fill the shared heap as well
    while (exhausted || overBudget() || size > budget || memoryUsage() > budget - size) {
        if (!cache.releaseOldestBuffer(usage)) break; // pool empty
        freed = true;
    }
    if (freed) waitForFreedMemory(budget, block_bytes, exhausted);

    return freed;
}

void DeviceContext::releaseTuningBuffers()
{
    // no cached buffer is in use once pending work has run
    shader_manager->flush();
    refreshBudget();
    size_t budget = memoryBudget();
    size_t block_bytes = allocatedBlockBytes();
    bool exhausted = budgetExhausted();
    if (cache.releaseTuningBuffers()) waitForFreedMemory(budget, block_bytes, exhausted);
}

namespace {
thread_local int tuning_depth = 0;
}

TuningScratch::TuningScratch(DeviceContext* device) : device_(device) { tuning_depth++; }

TuningScratch::~TuningScratch()
{
    if (--tuning_depth > 0) return;
    try {
        device_->releaseTuningBuffers();
    } catch (...) {
        // a lost device fails the next call anyway; the buffers stay cached until then
    }
}

bool TuningScratch::active() { return tuning_depth > 0; }

size_t DeviceContext::memoryUsage()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    size_t usage = 0;
    for (const DeviceHeap& heap : device_heaps) usage += budgets[heap.index].usage;
    // the staging buffers come from the shared heap even when the device may not allocate from it
    if (!sharedHeapCounted() && shared_heap_index != UINT32_MAX) usage += budgets[shared_heap_index].usage;
    return usage;
}

size_t DeviceContext::localUsage()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    size_t usage = 0;
    for (const DeviceHeap& heap : device_heaps) if (heap.local) usage += budgets[heap.index].usage;
    return usage;
}

size_t DeviceContext::sharedUsage()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    size_t usage = 0;
    for (const DeviceHeap& heap : device_heaps) if (!heap.local) usage += budgets[heap.index].usage;
    if (!sharedHeapCounted() && shared_heap_index != UINT32_MAX) usage += budgets[shared_heap_index].usage;
    return usage;
}

size_t DeviceContext::memoryTotal()
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator, &props);
    size_t total = 0;
    for (const DeviceHeap& heap : device_heaps) total += props->memoryHeaps[heap.index].size;
    if (!sharedHeapCounted() && shared_heap_index != UINT32_MAX) total += props->memoryHeaps[shared_heap_index].size;
    return total;
}

size_t DeviceContext::localMemoryTotal()
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator, &props);
    size_t total = 0;
    for (const DeviceHeap& heap : device_heaps)
    {
        if (heap.local) total += props->memoryHeaps[heap.index].size;
    }
    return total;
}

size_t DeviceContext::memoryFree()
{
    refreshBudget();
    size_t budget = memoryBudget();
    size_t used = memoryUsage();
    return budget > used ? budget - used : 0;
}

namespace {
template <typename T>
void raise_peak(std::atomic<T>& peak, T now)
{
    T old = peak.load();
    while (now > old && !peak.compare_exchange_weak(old, now)) {}
}
}

void DeviceContext::recordAllocation(size_t bytes, size_t requested)
{
    raise_peak(peak_requested_bytes, requested_bytes.fetch_add(requested) + requested);
    total_requested_bytes.fetch_add(requested);
    raise_peak(peak_allocation_count, allocation_count.fetch_add(1) + 1);
    total_allocation_count.fetch_add(1);
    size_t now = allocated_bytes.fetch_add(bytes) + bytes;
    total_allocated_bytes.fetch_add(bytes);
    size_t peak = peak_allocated_bytes.load();
    while (now > peak && !peak_allocated_bytes.compare_exchange_weak(peak, now)) {}
    size_t reserved = reservedBytes();
    size_t peak_reserved = peak_reserved_bytes.load();
    while (reserved > peak_reserved && !peak_reserved_bytes.compare_exchange_weak(peak_reserved, reserved)) {}
}

void DeviceContext::recordFree(size_t bytes, size_t requested)
{
    requested_bytes.fetch_sub(requested);
    total_requested_freed_bytes.fetch_add(requested);
    allocation_count.fetch_sub(1);
    total_free_count.fetch_add(1);
    allocated_bytes.fetch_sub(bytes);
    total_freed_bytes.fetch_add(bytes);
}

void DeviceContext::trackBuffer(VulkanBuffer* buffer)
{
    if (buffer->usage() == MemoryUsage::DEVICE_ONLY && !buffer->imported()) {
        raise_peak(peak_buffer_count, buffer_count.fetch_add(1) + 1);
        total_buffer_count.fetch_add(1);
        total_buffer_bytes.fetch_add(buffer->size());
    }
    std::lock_guard<std::mutex> lock(live_mutex);
    buffer->live_next_ = live_head;
    if (live_head != nullptr) live_head->live_prev_ = buffer;
    live_head = buffer;
}

void DeviceContext::recordBufferFree(VulkanBuffer* buffer)
{
    buffer_count.fetch_sub(1);
    total_buffer_free_count.fetch_add(1);
    total_buffer_freed_bytes.fetch_add(buffer->size());
}

void DeviceContext::untrackBuffer(VulkanBuffer* buffer)
{
    if (buffer->usage() == MemoryUsage::DEVICE_ONLY && !buffer->imported()) recordBufferFree(buffer);
    std::lock_guard<std::mutex> lock(live_mutex);
    if (buffer->live_prev_ != nullptr) buffer->live_prev_->live_next_ = buffer->live_next_;
    else live_head = buffer->live_next_;
    if (buffer->live_next_ != nullptr) buffer->live_next_->live_prev_ = buffer->live_prev_;
    buffer->live_prev_ = buffer->live_next_ = nullptr;
}

void DeviceContext::destroy()
{
    // finish in-flight work before freeing anything it may still use
    if (device != VK_NULL_HANDLE) device_table.vkDeviceWaitIdle(device);

    delete tuner;
    tuner = nullptr;
    delete shader_manager;
    shader_manager = nullptr;

    cache.clear();

    // buffers still alive here belong to tensors Python never freed
    {
        std::lock_guard<std::mutex> lock(live_mutex);
        for (VulkanBuffer* buffer = live_head; buffer != nullptr;) 
        {
            VulkanBuffer* next = buffer->live_next_;
            buffer->live_prev_ = buffer->live_next_ = nullptr;
            buffer->release();
            buffer = next;
        }
        live_head = nullptr;
    }

    if (commandPool != VK_NULL_HANDLE) device_table.vkDestroyCommandPool(device, commandPool, nullptr);
    commandPool = VK_NULL_HANDLE;
    if (allocator != VK_NULL_HANDLE) vmaDestroyAllocator(allocator);
    allocator = VK_NULL_HANDLE;
    if (device != VK_NULL_HANDLE) device_table.vkDestroyDevice(device, nullptr);
    device = VK_NULL_HANDLE;
}

DeviceContext::~DeviceContext()
{
    destroy();
}
