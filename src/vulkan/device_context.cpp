#include "device_context.h"
#include "shader.h"
#include "autotuner.h"

#include <algorithm>
#include <chrono>
#include <thread>

static constexpr double VRAM_USAGE_LIMIT = 0.95;
static constexpr auto FREED_MEMORY_TIMEOUT = std::chrono::seconds(2);

void DeviceContext::flush()
{
    shader_manager->flush();
}

// the sum over vram_heaps
VmaBudget DeviceContext::vramBudget()
{
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    VmaBudget total{};
    for (uint32_t heap : vram_heaps) {
        total.budget += budgets[heap].budget;
        total.usage += budgets[heap].usage;
        total.statistics.blockBytes += budgets[heap].statistics.blockBytes;
    }
    return total;
}

// a buffer can't span heaps, so it may not fit even when their free memory adds up to enough
size_t DeviceContext::largestHeapRoom()
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator, &props);
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(allocator, budgets);
    size_t room = 0;
    for (uint32_t heap : vram_heaps) room = std::max<size_t>(room, props->memoryHeaps[heap].size - budgets[heap].statistics.blockBytes);
    return room;
}

size_t DeviceContext::memoryBudget()
{
    double limit = support_memory_budget ? VRAM_USAGE_LIMIT : 1.0;
    uint64_t budget = std::min<uint64_t>(vramBudget().budget, resident_limit.load());
    return static_cast<size_t>(budget * limit);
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
    VmaBudget vram = vramBudget();
    return support_memory_budget && vram.budget <= vram.usage;
}

size_t DeviceContext::allocatedBlockBytes() { return vramBudget().statistics.blockBytes; }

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
    return memoryUsage() > memoryBudget();
}

// called once submitted work has finished, so no cached buffer is in use
void DeviceContext::trimToBudget()
{
    if (!overBudget()) return;
    size_t budget = memoryBudget();
    size_t block_bytes = allocatedBlockBytes();
    bool exhausted = budgetExhausted();
    bool freed = false;
    while ((exhausted || memoryUsage() > budget) && cache.releaseOldestBuffer(MemoryUsage::DEVICE_ONLY)) freed = true;
    if (freed) waitForFreedMemory(budget, block_bytes, exhausted);
}

bool DeviceContext::releaseCachedBuffers(size_t size, MemoryUsage usage)
{
    // a dropped tensor's buffer is cached before the work on it runs, so other threads can't record until the buffers are freed
    std::unique_lock<std::mutex> recording = shader_manager->flushAndLock();
    refreshBudget();
    size_t budget = memoryBudget();
    size_t block_bytes = allocatedBlockBytes();
    bool exhausted = budgetExhausted();

    bool freed = false;
    while (exhausted || size > budget || memoryUsage() > budget - size || size > largestHeapRoom()) {
        if (!cache.releaseOldestBuffer(usage)) break; // pool empty
        freed = true;
    }
    recording.unlock();
    if (freed) waitForFreedMemory(budget, block_bytes, exhausted);

    budget = memoryBudget();
    return size <= budget && memoryUsage() <= budget - size;
}

void DeviceContext::releaseTuningBuffers()
{
    std::unique_lock<std::mutex> recording = shader_manager->flushAndLock();
    refreshBudget();
    size_t budget = memoryBudget();
    size_t block_bytes = allocatedBlockBytes();
    bool exhausted = budgetExhausted();
    bool freed = cache.releaseTuningBuffers();
    recording.unlock();
    if (freed) waitForFreedMemory(budget, block_bytes, exhausted);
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

size_t DeviceContext::memoryUsage() { return vramBudget().usage; }

size_t DeviceContext::memoryTotal()
{
    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(allocator, &props);
    size_t total = 0;
    for (uint32_t heap : vram_heaps) total += props->memoryHeaps[heap].size;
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
