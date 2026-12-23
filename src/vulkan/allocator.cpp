#include "allocator.h"
#include "shader.h"

#include <cstring>
#include <memory>

VulkanAllocator globalVulkanAllocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &globalVulkanAllocator);

bool VulkanAllocator::initialized()
{
    return VulkanContext::IsInitialized();
}

void VulkanAllocator::emptyCache(c10::MempoolId_t /* mempool_id */)
{
    for (DeviceContext* device : VulkanContext::Instance().devices) {
        for (MemoryUsage usage : {MemoryUsage::DEVICE_ONLY, MemoryUsage::HOST_TO_DEVICE, MemoryUsage::DEVICE_TO_HOST}) device->releaseCachedBuffers(SIZE_MAX, usage);
    }
}

void VulkanAllocator::recordStream(const c10::DataPtr& /* ptr */, c10::Stream /* stream */) {}

c10::CachingDeviceAllocator::DeviceStats VulkanAllocator::getDeviceStats(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    c10::CachingDeviceAllocator::DeviceStats stats;
    auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    auto set = [&](c10::CachingAllocator::StatArray& stat, int64_t current, int64_t peak, int64_t allocated, int64_t freed) {
        stat[aggregate] = {current, std::max(current, peak), allocated, freed};
    };
    // each tensor allocation is its own buffer (no block splitting), so active equals allocated and nothing is inactive
    for (c10::CachingAllocator::StatArray* stat : {&stats.allocated_bytes, &stats.active_bytes}) {
        set(*stat, static_cast<int64_t>(device->allocated_bytes.load()), static_cast<int64_t>(device->peak_allocated_bytes.load()),
            static_cast<int64_t>(device->total_allocated_bytes.load()), static_cast<int64_t>(device->total_freed_bytes.load()));
    }
    set(stats.requested_bytes, static_cast<int64_t>(device->requested_bytes.load()), static_cast<int64_t>(device->peak_requested_bytes.load()),
        static_cast<int64_t>(device->total_requested_bytes.load()), static_cast<int64_t>(device->total_requested_freed_bytes.load()));
    for (c10::CachingAllocator::StatArray* stat : {&stats.allocation, &stats.active}) {
        set(*stat, device->allocation_count.load(), device->peak_allocation_count.load(), device->total_allocation_count.load(),
            device->total_free_count.load());
    }
    // a segment is a device buffer, in use or cached
    set(stats.segment, device->buffer_count.load(), device->peak_buffer_count.load(), device->total_buffer_count.load(),
        device->total_buffer_free_count.load());
    set(stats.reserved_bytes, static_cast<int64_t>(device->reservedBytes()), static_cast<int64_t>(device->peak_reserved_bytes.load()),
        static_cast<int64_t>(device->total_buffer_bytes.load()), static_cast<int64_t>(device->total_buffer_freed_bytes.load()));
    stats.num_alloc_retries = device->alloc_retries.load();
    stats.num_ooms = device->ooms.load();
    stats.num_device_alloc = device->total_buffer_count.load();
    stats.num_device_free = device->total_buffer_free_count.load();
    return stats;
}

void VulkanAllocator::resetAccumulatedStats(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    device->total_allocated_bytes.store(0);
    device->total_freed_bytes.store(0);
    device->total_requested_bytes.store(0);
    device->total_requested_freed_bytes.store(0);
    device->total_allocation_count.store(0);
    device->total_free_count.store(0);
    device->total_buffer_count.store(0);
    device->total_buffer_free_count.store(0);
    device->total_buffer_bytes.store(0);
    device->total_buffer_freed_bytes.store(0);
    device->alloc_retries.store(0);
    device->ooms.store(0);
}

void VulkanAllocator::resetPeakStats(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    device->peak_allocated_bytes.store(device->allocated_bytes.load());
    device->peak_reserved_bytes.store(device->reservedBytes());
    device->peak_requested_bytes.store(device->requested_bytes.load());
    device->peak_allocation_count.store(device->allocation_count.load());
    device->peak_buffer_count.store(device->buffer_count.load());
}

std::pair<size_t, size_t> VulkanAllocator::getMemoryInfo(c10::DeviceIndex index)
{
    DeviceContext* device = VulkanContext::Instance().GetDeviceContext(index);
    return {device->memoryFree(), device->memoryTotal()};
}

c10::DataPtr VulkanAllocator::allocate(size_t nbytes)
{
    c10::Device device(c10::DeviceType::PrivateUse1, VulkanContext::CurrentDevice());
    if (nbytes == 0) return {nullptr, nullptr, &VulkanAllocator::deleter, device};

    DeviceContext* context = VulkanContext::Instance().CurrentDeviceContext();
    VulkanBuffer* buffer = allocateBuffer(context, nbytes, MemoryUsage::DEVICE_ONLY);
    buffer->setRequested(nbytes);
    context->recordAllocation(buffer->size(), nbytes);
    c10::reportMemoryUsageToProfiler(buffer, static_cast<int64_t>(buffer->size()), context->allocated_bytes.load(), context->reservedBytes(), device);
    return {buffer, buffer, &VulkanAllocator::deleter, device};
}

void VulkanAllocator::deleter(void* ptr)
{
    // after shutdown the owning device is gone; the process is exiting, so leave the memory to it
    if (ptr == nullptr || VulkanContext::IsInBadFork() || VulkanContext::IsShutDown()) return;
    VulkanBuffer* buffer = static_cast<VulkanBuffer*>(ptr);
    DeviceContext* owner = buffer->owner();
    owner->recordFree(buffer->size(), buffer->requested());
    c10::reportMemoryUsageToProfiler(buffer, -static_cast<int64_t>(buffer->size()), owner->allocated_bytes.load(), owner->reservedBytes(),
                                     c10::Device(c10::DeviceType::PrivateUse1, owner->index));
    owner->cache.deleteBuffer(buffer);
}

void VulkanAllocator::copy_data(void* dest, const void* src, std::size_t count) const
{
    copy_device_to_device(dest, /* dest_offset = */ 0, src, /* src_offset = */ 0, count);
}

void VulkanAllocator::copy_host_to_device(void* dest, uint64_t dest_offset, const void* src, std::size_t count) const
{
    if (count == 0) return;
    TORCH_CHECK(src != nullptr, "torchvulkan [ERROR]: Source tensor cannot be null.");
    TORCH_CHECK(dest != nullptr, "torchvulkan [ERROR]: Destination tensor cannot be null.");
    VulkanBuffer* dstBuffer = static_cast<VulkanBuffer*>(dest);
    DeviceContext* device = dstBuffer->owner();

    if (device->support_external_memory_host && count >= HOST_IMPORT_MIN_BYTES) 
    {
        auto host = std::make_unique<VulkanBuffer>(device);
        if (host->importHostPointer(const_cast<void*>(src), count) == VK_SUCCESS) 
        {
            try {
                device->shader_manager->dispatchCopy(host.get(), host->hostOffset(), dstBuffer, dest_offset, count);
                device->flush();
            } catch (...) {
                host.release();
                throw;
            }
            return;
        }
    }

    VulkanBuffer* stagingBuffer = allocateBuffer(device, count, MemoryUsage::HOST_TO_DEVICE);
    std::memcpy(stagingBuffer->data(), src, count);
    stagingBuffer->flush();

    device->shader_manager->dispatchCopy(stagingBuffer, /* srcOffset = */ 0, dstBuffer, dest_offset, count, /* release_after = */ stagingBuffer);
}

void VulkanAllocator::copy_device_to_host(void* dest, const void* src, uint64_t src_offset, std::size_t count) const
{
    if (count == 0) return;
    TORCH_CHECK(src != nullptr, "torchvulkan [ERROR]: Source tensor cannot be null.");
    TORCH_CHECK(dest != nullptr, "torchvulkan [ERROR]: Destination tensor cannot be null.");
    VulkanBuffer* srcBuffer = static_cast<VulkanBuffer*>(const_cast<void*>(src));
    DeviceContext* device = srcBuffer->owner();

    if (device->support_external_memory_host && count >= HOST_IMPORT_MIN_BYTES) 
    {
        auto host = std::make_unique<VulkanBuffer>(device);
        if (host->importHostPointer(dest, count) == VK_SUCCESS) 
        {
            try {
                device->shader_manager->dispatchCopy(srcBuffer, src_offset, host.get(), host->hostOffset(), count);
                device->flush();
            } catch (...) {
                host.release();
                throw;
            }
            return;
        }
    }

    VulkanBuffer* stagingBuffer = allocateBuffer(device, count, MemoryUsage::DEVICE_TO_HOST);
    device->shader_manager->dispatchCopy(srcBuffer, src_offset, stagingBuffer, /* dstOffset = */ 0, count);
    device->flush();

    stagingBuffer->invalidate();
    std::memcpy(dest, stagingBuffer->data(), count);
    device->cache.deleteBuffer(stagingBuffer);
}

void VulkanAllocator::copy_device_to_device(void* dest, uint64_t dest_offset, const void* src, uint64_t src_offset, std::size_t count) const
{
    if (count == 0) return;
    TORCH_CHECK(src != nullptr, "torchvulkan [ERROR]: Source tensor cannot be null.");
    TORCH_CHECK(dest != nullptr, "torchvulkan [ERROR]: Destination tensor cannot be null.");
    VulkanBuffer* srcBuffer = static_cast<VulkanBuffer*>(const_cast<void*>(src));
    VulkanBuffer* dstBuffer = static_cast<VulkanBuffer*>(dest);
    DeviceContext* srcDevice = srcBuffer->owner();
    DeviceContext* dstDevice = dstBuffer->owner();

    if (srcDevice == dstDevice)
    {
        dstBuffer->owner()->shader_manager->dispatchCopy(srcBuffer, src_offset, dstBuffer, dest_offset, count);
        return;
    }

    // TODO: upgrade this to VK_EXT_external_memory_host if supported by the device
    VulkanBuffer* download = allocateBuffer(srcDevice, count, MemoryUsage::DEVICE_TO_HOST);
    srcDevice->shader_manager->dispatchCopy(srcBuffer, src_offset, download, /* dstOffset = */ 0, count);
    srcDevice->flush();

    VulkanBuffer* upload = nullptr;
    try {
        download->invalidate();

        upload = allocateBuffer(dstDevice, count, MemoryUsage::HOST_TO_DEVICE);
        std::memcpy(upload->data(), download->data(), count);
        upload->flush();
    } catch (...) {
        srcDevice->cache.deleteBuffer(download);
        throw;
    }

    srcDevice->cache.deleteBuffer(download);
    dstDevice->shader_manager->dispatchCopy(upload, /* srcOffset = */ 0, dstBuffer, dest_offset, count, /* release_after = */ upload);
}

VulkanBuffer* VulkanAllocator::createBuffer(DeviceContext* device, size_t size, MemoryUsage usage, VkResult* result)
{
    auto buffer = std::make_unique<VulkanBuffer>(device);
    VkResult status = buffer->createBuffer(size, usage);
    if (result != nullptr) *result = status;
    if (status != VK_SUCCESS) return nullptr;
    buffer->setTuning(usage == MemoryUsage::DEVICE_ONLY && TuningScratch::active());
    return buffer.release();
}

VulkanBuffer* VulkanAllocator::allocateBuffer(DeviceContext* device, size_t size, MemoryUsage usage)
{
    size = VulkanCache::roundBufferSize(size);
    if (usage == MemoryUsage::DEVICE_ONLY && device->overBudget()) device->releaseCachedBuffers(0, usage);
    if (VulkanBuffer* buffer = device->cache.allocateBuffer(size, usage)) return buffer;

    VkResult result = VK_SUCCESS;
    if (device->hasRoom(size, usage))
    {
        if (VulkanBuffer* buffer = createBuffer(device, size, usage, &result)) return buffer;
    }

    bool retried = false;
    auto countRetry = [&]() {
        if (usage == MemoryUsage::DEVICE_ONLY && !retried) device->alloc_retries.fetch_add(1);
        retried = true;
    };

    // free what we can and try again
    device->releaseCachedBuffers(size, usage);
    if (device->hasRoom(size, usage))
    {
        countRetry();
        if (VulkanBuffer* buffer = createBuffer(device, size, usage, &result)) return buffer;
    }

    // on unified memory staging buffers share the heap, so freeing the other pools can make room too
    // this is bad for discrete GPUs, but should only happen on an OOM so acceptable
    for (const MemoryUsage& m : {MemoryUsage::DEVICE_ONLY, MemoryUsage::DEVICE_TO_HOST, MemoryUsage::HOST_TO_DEVICE})
    {
        if (m == usage) continue;
        device->releaseCachedBuffers(size, m);
        if (device->hasRoom(size, usage))
        {
            countRetry();
            if (VulkanBuffer* buffer = createBuffer(device, size, usage, &result)) return buffer;
        }
    }

    // the machine may be out of memory: the OS may hand some back when the program that took it
    // exits, so wait for it and try once more
    bool outOfMemory = result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY;
    bool canUseSystemMemory = usage != MemoryUsage::DEVICE_ONLY || device->allow_host_memory;
    if (outOfMemory && canUseSystemMemory && device->waitForSystemMemory(size))
    {
        countRetry();
        // the ceiling still holds: memory coming back does not raise the cap the user set
        if (device->hasRoom(size, usage))
        {
            if (VulkanBuffer* buffer = createBuffer(device, size, usage, &result)) return buffer;
        }
    }

    if (usage == MemoryUsage::DEVICE_ONLY) device->ooms.fetch_add(1);
    TORCH_CHECK_WITH(OutOfMemoryError, false, "torchvulkan [ERROR]: Out of memory on ", device->properties.deviceName, ". Tried to allocate ",
        size, " bytes with ", device->memoryUsage(), " of ", device->memoryBudget(), " bytes in use.",
        " [VRAM ", device->localUsage(), " of ", device->localBudget(), " B, system memory ",
        device->sharedUsage(), " of ", device->sharedBudget(), " B, Vulkan result ", static_cast<int>(result), "]"
    );
}