#include "shader.h"
#include "generated/shader_registry.h"
#include "allocator.h"
#include <c10/core/impl/COW.h>
#include "vulkan_context.h"
#include <algorithm>
#include <cstring>
#include <iostream>

namespace {

constexpr uint64_t NUM_SCALAR_TYPES = static_cast<uint64_t>(c10::ScalarType::NumOptions);
constexpr uint64_t NUM_MODES = static_cast<uint64_t>(torchvulkan::DtypeMode::COUNT);

uint64_t keySlot(torchvulkan::Kernel kernel, c10::ScalarType dtype, torchvulkan::DtypeMode mode, c10::ScalarType dtype2, torchvulkan::DtypeMode mode2)
{
    uint64_t slot = static_cast<uint64_t>(kernel);
    slot = slot * NUM_SCALAR_TYPES + static_cast<uint64_t>(dtype);
    slot = slot * NUM_MODES + static_cast<uint64_t>(mode);
    slot = slot * NUM_SCALAR_TYPES + static_cast<uint64_t>(dtype2);
    return slot * NUM_MODES + static_cast<uint64_t>(mode2);
}

void slice_grid(const GroupGrid& grid, double ns, std::vector<GroupGrid>& slices, int depth = 0)
{
    constexpr int MAX_DEPTH = 8;
    size_t side = std::max_element(grid.size.begin(), grid.size.end()) - grid.size.begin();
    if (ns <= MAX_DISPATCH_NS || grid.size[side] <= 1 || depth == MAX_DEPTH) {
        slices.push_back(grid);
        return;
    }
    GroupGrid low = grid, high = grid;
    low.size[side] = grid.size[side] / 2;
    high.size[side] = grid.size[side] - low.size[side];
    high.base[side] += low.size[side];
    slice_grid(low, ns * low.size[side] / grid.size[side], slices, depth + 1);
    slice_grid(high, ns * high.size[side] / grid.size[side], slices, depth + 1);
}

} // namespace

VulkanShaderManager::VulkanShaderManager(DeviceContext* device)
    : device(device), dispatcher(device)
{
    binaryIndex.reserve(torchvulkan::NUM_SHADER_INDEX);
    for (size_t i = 0; i < torchvulkan::NUM_SHADER_INDEX; i++) {
        const torchvulkan::ShaderIndexEntry& entry = torchvulkan::SHADER_INDEX[i];
        binaryIndex[keySlot(entry.kernel, entry.dtype, entry.mode, entry.dtype2, entry.mode2)] = entry.binary;
    }

    shaderCache.resize(torchvulkan::NUM_SHADER_BINARIES);
    dispatchBaseCache.resize(torchvulkan::NUM_SHADER_BINARIES);
    shaderModuleCache.assign(torchvulkan::NUM_SHADER_BINARIES, VK_NULL_HANDLE);
    checkedLayouts.resize(torchvulkan::NUM_SHADER_BINARIES);

    metadata_buffer = std::make_unique<VulkanBuffer>(device);
    VkResult result = metadata_buffer->createBuffer(METADATA_BUFFER_SIZE, MemoryUsage::HOST_TO_DEVICE);
    TORCH_CHECK(result == VK_SUCCESS, "torchvulkan [ERROR]: Failed to allocate the metadata buffer.");

    VkPushConstantRange pushConstant{};
    pushConstant.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstant.offset = 0;
    pushConstant.size = MAX_PUSH_CONSTANT_BYTES;

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstant;
    VK_CHECK(device->device_table.vkCreatePipelineLayout(device->device, &pipelineLayoutInfo, nullptr, &pipelineLayout));

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device->physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device->physicalDevice, &familyCount, families.data());
    if (device->computeQueueFamily < familyCount) timestampValidBits = families[device->computeQueueFamily].timestampValidBits;

}

VulkanShaderManager::~VulkanShaderManager()
{
    clearCache();
}

uint64_t VulkanShaderManager::registerMetadata(const Metadata& metadata)
{
    // assume active mutex
    metadata_offset = (metadata_offset + 7) & ~uint64_t(7);
    if (metadata_offset + metadata.size > METADATA_BUFFER_SIZE) submit();

    uint64_t block_offset = metadata_offset;
    uint8_t* block = static_cast<uint8_t*>(metadata_buffer->data()) + block_offset;
    std::memcpy(block, metadata.data, metadata.size);
    metadata_offset += metadata.size;

    // the trailing table holds each section's offset in the block; turn those into device addresses
    size_t table_offset = metadata.size - metadata.count * sizeof(uint64_t);
    const uint64_t* offsets = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(metadata.data) + table_offset);

    uint64_t addresses[MAX_METADATA_SECTIONS] = {0};
    for (uint32_t i = 0; i < metadata.count; i++) addresses[i] = metadata_buffer->bufferAddress() + block_offset + offsets[i];
    std::memcpy(block + table_offset, addresses, metadata.count * sizeof(uint64_t));

    return metadata_buffer->bufferAddress() + block_offset + table_offset;
}

void VulkanShaderManager::flush()
{
    std::lock_guard<std::mutex> lock(record_mutex_);
    submit();
}

void VulkanShaderManager::submit()
{
    // assume active mutex
    if (metadata_offset > 0) metadata_buffer->flush();
    metadata_offset = 0;
    if (operations.empty()) return;

    std::vector<std::unique_ptr<OpInfo>> batch = std::move(operations);
    std::vector<VulkanBuffer*> release = std::move(release_after_flush);
    operations.clear();
    release_after_flush.clear();
    pending_buffers.clear();
    pending_bytes = 0;

    // if this throws the GPU may still be using the staging buffers, so they are leaked rather than reused
    pacer.submitted(dispatcher.dispatch(batch));

    for (VulkanBuffer* buffer : release) device->cache.deleteBuffer(buffer);
    device->trimToBudget();
}

std::unique_ptr<OpInfo> VulkanShaderManager::buildComputeOp(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants,
    const PushConstantBuilder& pushConstants, uint32_t groupX, uint32_t groupY, uint32_t groupZ)
{
    const VkPhysicalDeviceLimits& limits = device->properties.limits;
    if (groupX > limits.maxComputeWorkGroupCount[0] && groupY == 1 && groupZ == 1) {
        groupY = (groupX + GROUP_ROW - 1) / GROUP_ROW;
        groupX = GROUP_ROW;
    }
    TORCH_CHECK(groupX <= limits.maxComputeWorkGroupCount[0] && groupY <= limits.maxComputeWorkGroupCount[1] && groupZ <= limits.maxComputeWorkGroupCount[2],
        "torchvulkan [ERROR]: ", torchvulkan::KERNEL_NAMES[static_cast<size_t>(key.kernel)], " needs ", groupX, " x ", groupY, " x ", groupZ,
        " workgroups, but the device allows at most ", limits.maxComputeWorkGroupCount[0], " x ", limits.maxComputeWorkGroupCount[1], " x ",
        limits.maxComputeWorkGroupCount[2], ".");
    uint32_t binary = resolveBinary(key);
    checkLayout(binary, specConstants, &pushConstants);
    ShaderSubmitInfo submit = allocateShader(binary, subgroupSize, specConstants.build());

    auto info = std::make_unique<OpInfo>();
    info->type = OpType::COMPUTE;
    info->pipeline = submit.pipeline;
    info->pipelineLayout = submit.pipelineLayout;
    info->grid.size = {groupX, groupY, groupZ};
    info->pushConstantSize = pushConstants.size();
    if (pushConstants.size() > 0) std::memcpy(info->pushConstantData.data(), pushConstants.data(), pushConstants.size());

    auto range_of = [](const at::Tensor& t) 
    {
        return MemoryRange{
            reinterpret_cast<uint64_t>(extract_buffer(t.storage())),
            static_cast<size_t>(extract_buffer_offset(t.storage()) + t.storage_offset() * t.element_size()),
            t.nbytes()
        };
    };

    at::TensorList readTensors = pushConstants.read_tensors();
    at::TensorList writeTensors = pushConstants.write_tensors();
    info->inputs.reserve(readTensors.size());
    for (const at::Tensor& in : readTensors) info->inputs.push_back(range_of(in));
    info->outputs.reserve(writeTensors.size());
    for (const at::Tensor& out : writeTensors) info->outputs.push_back(range_of(out));
    return info;
}

void VulkanShaderManager::dispatchShader(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants,
    const PushConstantBuilder& pushConstants, uint32_t groupX, uint32_t groupY, uint32_t groupZ, const DispatchCost& cost)
{
    std::unique_ptr<OpInfo> op = buildComputeOp(key, subgroupSize, specConstants, pushConstants, groupX, groupY, groupZ);
    uint64_t bytes = 0;
    for (const MemoryRange& range : op->inputs) bytes += range.byte_size;
    for (const MemoryRange& range : op->outputs) bytes += range.byte_size;

    std::unique_lock<std::mutex> lock(record_mutex_);
    SubmitPacer::Estimate whole = pacer.dispatch(key.kernel, cost, bytes);
    if (whole.ns <= MAX_DISPATCH_NS || op->grid.groups() <= 1) {
        record(std::move(op), whole, &pushConstants);
        flushIfPending();
        return;
    }

    // the flagged pipeline is slower on MoltenVK, so only slices with a base use it
    lock.unlock();
    VkPipeline sliced = allocateShader(resolveBinary(key), subgroupSize, specConstants.build(), /*dispatchBase=*/true).pipeline;
    lock.lock();
    std::vector<GroupGrid> slices;
    slice_grid(op->grid, whole.ns, slices);
    for (const GroupGrid& grid : slices) {
        auto slice = std::make_unique<OpInfo>(*op);
        slice->grid = grid;
        if (!grid.first()) slice->pipeline = sliced;
        record(std::move(slice), {whole.ns * grid.groups() / op->grid.groups(), whole.slot}, &pushConstants);
        flushIfPending();
    }
}

void VulkanShaderManager::record(std::unique_ptr<OpInfo> op, const SubmitPacer::Estimate& estimate, const PushConstantBuilder* pushConstants)
{
    // assume active mutex
    if (pacer.full(estimate)) submit();
    if (pushConstants != nullptr && pushConstants->metadata() != nullptr) {
        uint64_t address = registerMetadata(*pushConstants->metadata());
        std::memcpy(op->pushConstantData.data() + pushConstants->metadata_offset(), &address, sizeof(address));
    }
    for (const MemoryRange& range : op->inputs) trackPending(range);
    for (const MemoryRange& range : op->outputs) trackPending(range);
    operations.push_back(std::move(op));
    pacer.add(estimate);
}

double VulkanShaderManager::getTimestamp(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants,
    const PushConstantBuilder& pushConstants, uint32_t groupX, uint32_t groupY, uint32_t groupZ, uint32_t runs)
{
    TORCH_CHECK(timestampValidBits > 0, "torchvulkan [ERROR]: the compute queue of '", device->properties.deviceName, "' does not support timestamps.");

    std::unique_ptr<OpInfo> op = buildComputeOp(key, subgroupSize, specConstants, pushConstants, groupX, groupY, groupZ);

    std::lock_guard<std::mutex> lock(record_mutex_);
    submit();

    if (pushConstants.metadata() != nullptr) {
        uint64_t address = registerMetadata(*pushConstants.metadata());
        std::memcpy(op->pushConstantData.data() + pushConstants.metadata_offset(), &address, sizeof(address));
        metadata_buffer->flush();
    }

    if (timestampPool == VK_NULL_HANDLE)
    {
        VkQueryPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        poolInfo.queryCount = 2;
        VK_CHECK(device->device_table.vkCreateQueryPool(device->device, &poolInfo, nullptr, &timestampPool));
    }

    VkCommandBuffer cmd = device->cache.allocateCommandBuffer();
    device->device_table.vkCmdResetQueryPool(cmd, timestampPool, 0, 2);

    VkMemoryBarrier2 before{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    before.srcStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    before.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    before.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    before.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo beforeDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    beforeDep.memoryBarrierCount = 1;
    beforeDep.pMemoryBarriers = &before;
    device->device_table.vkCmdPipelineBarrier2(cmd, &beforeDep);

    device->device_table.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op->pipeline);
    if (op->pushConstantSize > 0) {
        device->device_table.vkCmdPushConstants(cmd, op->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, op->pushConstantSize, op->pushConstantData.data());
    }

    VkMemoryBarrier2 between{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    between.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    between.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    between.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    between.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo betweenDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    betweenDep.memoryBarrierCount = 1;
    betweenDep.pMemoryBarriers = &between;

    device->device_table.vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampPool, 0);
    for (uint32_t run = 0; run < runs; run++)
    {
        if (run > 0) device->device_table.vkCmdPipelineBarrier2(cmd, &betweenDep);
        device->device_table.vkCmdDispatch(cmd, op->grid.size[0], op->grid.size[1], op->grid.size[2]);
    }
    device->device_table.vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestampPool, 1);

    VkMemoryBarrier2 after{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    after.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    after.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    after.dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT;
    after.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo afterDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    afterDep.memoryBarrierCount = 1;
    afterDep.pMemoryBarriers = &after;
    device->device_table.vkCmdPipelineBarrier2(cmd, &afterDep);

    VK_CHECK(device->device_table.vkEndCommandBuffer(cmd));

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;

    VkFence fence = device->cache.allocateFence();
    VkResult submit_result = device->device_table.vkQueueSubmit(device->computeQueue, 1, &submitInfo, fence);
    if (submit_result != VK_SUCCESS) {
        device->cache.deleteCommandBuffer(cmd);
        device->cache.deleteFence(fence);
        TORCH_CHECK(submit_result != VK_ERROR_DEVICE_LOST, "torchvulkan [ERROR]: '", device->properties.deviceName, "' was lost (VK_ERROR_DEVICE_LOST). It may have run out of memory, or a shader ran past the GPU watchdog timeout.");
        TORCH_CHECK(false, "torchvulkan [ERROR]: vkQueueSubmit failed with VkResult ", submit_result, ".");
    }

    VkResult wait_result = device->device_table.vkWaitForFences(device->device, 1, &fence, VK_TRUE, UINT64_MAX);
    TORCH_CHECK(wait_result != VK_ERROR_DEVICE_LOST, "torchvulkan [ERROR]: '", device->properties.deviceName, "' was lost (VK_ERROR_DEVICE_LOST). It may have run out of memory, or a shader ran past the GPU watchdog timeout.");
    TORCH_CHECK(wait_result == VK_SUCCESS, "torchvulkan [ERROR]: Wait for fence failed with VkResult ", wait_result, ".");
    device->cache.deleteCommandBuffer(cmd);
    device->cache.deleteFence(fence);
    metadata_offset = 0;

    uint64_t ticks[2] = {0, 0};
    VK_CHECK(device->device_table.vkGetQueryPoolResults(device->device, timestampPool, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
    );

    const uint64_t mask = timestampValidBits >= 64 ? ~uint64_t(0) : (uint64_t(1) << timestampValidBits) - 1;
    const uint64_t elapsed = (ticks[1] - ticks[0]) & mask;
    return static_cast<double>(elapsed) / runs * device->properties.limits.timestampPeriod;
}

void VulkanShaderManager::trackPending(const MemoryRange& range)
{
    // assume active mutex
    if (range.base_addr == 0) return; // an empty tensor has no buffer behind it
    if (!pending_buffers.insert(range.base_addr).second) return;

    pending_bytes += reinterpret_cast<VulkanBuffer*>(range.base_addr)->size();
}

void VulkanShaderManager::flushIfPending()
{
    // assume active mutex
    bool too_many_bytes = pending_bytes > MIN_PENDING_BYTES_FLUSH_THRESHOLD && pending_bytes > device->memoryBudget() / 4;
    if (too_many_bytes || operations.size() >= MAX_PENDING_OPS) submit();
}

void VulkanShaderManager::dispatchCopy(
    VulkanBuffer* src, uint64_t srcOffset,
    VulkanBuffer* dst, uint64_t dstOffset,
    size_t count,
    VulkanBuffer* release_after)
{
    auto info = std::make_unique<OpInfo>();
    info->type = OpType::COPY;
    info->srcBuffer = src->buffer();
    info->dstBuffer = dst->buffer();
    info->region.srcOffset = srcOffset;
    info->region.dstOffset = dstOffset;
    info->region.size = count;
    info->inputs.push_back(MemoryRange{reinterpret_cast<uint64_t>(src), srcOffset, count});
    info->outputs.push_back(MemoryRange{reinterpret_cast<uint64_t>(dst), dstOffset, count});

    std::lock_guard<std::mutex> lock(record_mutex_);
    record(std::move(info), pacer.copy(count));
    if (release_after != nullptr) release_after_flush.push_back(release_after);
    flushIfPending();
}

std::optional<uint32_t> VulkanShaderManager::tryResolveBinary(ShaderKey key) const
{
    // each dtype in the mode this device runs it in; an unused second dtype is Undefined, in the native mode
    torchvulkan::DtypeMode mode = device->dtype_mode[static_cast<size_t>(key.dtype)];
    torchvulkan::DtypeMode mode2 = key.dtype2 == c10::ScalarType::Undefined ? torchvulkan::DtypeMode::NATIVE : device->dtype_mode[static_cast<size_t>(key.dtype2)];
    auto it = binaryIndex.find(keySlot(key.kernel, key.dtype, mode, key.dtype2, mode2));
    if (it == binaryIndex.end()) return std::nullopt;
    return it->second;
}

uint32_t VulkanShaderManager::resolveBinary(ShaderKey key) const
{
    if (std::optional<uint32_t> binary = tryResolveBinary(key)) return *binary;

    const char* kernel = torchvulkan::KERNEL_NAMES[static_cast<size_t>(key.kernel)];
    if (key.dtype2 == c10::ScalarType::Undefined) {
        TORCH_CHECK(false, "torchvulkan [ERROR]: no ", kernel, " shader was compiled for ", key.dtype, " on this device.");
    }
    TORCH_CHECK(false, "torchvulkan [ERROR]: no ", kernel, " shader was compiled for ", key.dtype, " -> ", key.dtype2, " on this device.");
}

ShaderSubmitInfo VulkanShaderManager::allocateShader(uint32_t binary, uint32_t subgroupSize, const SpecializationArgs& spec, bool dispatchBase)
{
    auto& cache = dispatchBase ? dispatchBaseCache : shaderCache;
    VkShaderModule shaderModule;
    {
        std::lock_guard<std::mutex> lock(cache_mutex_);
        auto& shaderMap = cache[binary][subgroupSize];
        auto it = shaderMap.find(spec.key);
        if (it != shaderMap.end()) return it->second;
        shaderModule = allocateShaderModule(binary);
    }

    // the driver compiles outside the lock, so pipelines can be built on several threads at once
    VkPipeline pipeline = createPipeline(binary, shaderModule, subgroupSize, spec, dispatchBase);

    std::lock_guard<std::mutex> lock(cache_mutex_);
    auto [it, inserted] = cache[binary][subgroupSize].try_emplace(std::string(spec.key), ShaderSubmitInfo{pipeline, pipelineLayout});
    // another thread built the same pipeline meanwhile: keep theirs
    if (!inserted) device->device_table.vkDestroyPipeline(device->device, pipeline, nullptr);
    return it->second;
}

void VulkanShaderManager::prepare(ShaderKey key, uint32_t subgroupSize, const SpecializationBuilder& specConstants)
{
    uint32_t binary = resolveBinary(key);
    checkLayout(binary, specConstants, nullptr);
    allocateShader(binary, subgroupSize, specConstants.build());
}

void VulkanShaderManager::checkLayout(uint32_t binary, const SpecializationBuilder& spec, const PushConstantBuilder* pcs)
{
    // the layout a call site builds: its names are string literals, so their addresses stand for them
    uint64_t signature = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { signature = (signature ^ v) * 1099511628211ull; };
    for (uint32_t i = 0; i < spec.numConstants(); i++) {
        mix(reinterpret_cast<uintptr_t>(spec.names()[i]));
        mix(spec.ids()[i]);
        mix(spec.sizes()[i]);
    }
    mix(pcs == nullptr ? 0 : 1);
    if (pcs != nullptr) {
        for (uint32_t i = 0; i < pcs->num_fields(); i++) {
            mix(reinterpret_cast<uintptr_t>(pcs->fields()[i].name));
            mix(pcs->fields()[i].offset);
            mix(pcs->fields()[i].size);
        }
    }
    {
        std::lock_guard<std::mutex> lock(layout_mutex_);
        const std::vector<uint64_t>& checked = checkedLayouts[binary];
        if (std::find(checked.begin(), checked.end(), signature) != checked.end()) return;
    }

    const torchvulkan::ShaderLayout& layout = torchvulkan::SHADER_LAYOUTS[binary];
    const char* shader = torchvulkan::SHADER_BINARIES[binary].name;
    for (uint32_t i = 0; i < spec.numConstants(); i++) {
        const char* name = spec.names()[i];
        uint32_t id = spec.ids()[i];
        const torchvulkan::ShaderLayoutField* declared =
            std::find_if(layout.spec, layout.spec + layout.num_spec, [&](const auto& f) { return f.offset == id; });
        TORCH_CHECK(declared != layout.spec + layout.num_spec, "torchvulkan [ERROR]: ", shader, " has no specialization constant ", id,
            ", which the host sets as ", name, ".");
        TORCH_CHECK(std::strcmp(declared->name, name) == 0, "torchvulkan [ERROR]: ", shader, "'s specialization constant ", id, " is ", declared->name,
            ", but the host sets it as ", name, ".");
        TORCH_CHECK(declared->size == spec.sizes()[i], "torchvulkan [ERROR]: ", shader, "'s specialization constant ", name, " is ", declared->size,
            " bytes, but the host sets ", spec.sizes()[i], ".");
    }
    if (pcs != nullptr) {
        uint32_t fields = std::max(pcs->num_fields(), layout.num_push);
        for (uint32_t i = 0; i < fields; i++) {
            TORCH_CHECK(i < pcs->num_fields(), "torchvulkan [ERROR]: ", shader, " takes push constant ", layout.push[i].name, ", which the host doesn't push.");
            const PushConstantField& pushed = pcs->fields()[i];
            TORCH_CHECK(i < layout.num_push, "torchvulkan [ERROR]: the host pushes ", pushed.name, ", but ", shader, " takes no more push constants.");
            const torchvulkan::ShaderLayoutField& declared = layout.push[i];
            TORCH_CHECK(std::strcmp(declared.name, pushed.name) == 0 && declared.offset == pushed.offset && declared.size == pushed.size,
                "torchvulkan [ERROR]: ", shader, "'s push constant ", i, " is ", declared.name, " (", declared.size, " bytes at ", declared.offset,
                "), but the host pushes ", pushed.name, " (", pushed.size, " bytes at ", pushed.offset, ").");
        }
    }

    std::lock_guard<std::mutex> lock(layout_mutex_);
    checkedLayouts[binary].push_back(signature);
}

VkShaderModule VulkanShaderManager::allocateShaderModule(uint32_t binary)
{
    // assume active mutex
    if (shaderModuleCache[binary] != VK_NULL_HANDLE) return shaderModuleCache[binary];

    const torchvulkan::ShaderBinary& shader = torchvulkan::SHADER_BINARIES[binary];

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = shader.size;
    shaderInfo.pCode = shader.code;

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkResult result = device->device_table.vkCreateShaderModule(device->device, &shaderInfo, nullptr, &shaderModule);
    TORCH_CHECK(result == VK_SUCCESS, "torchvulkan [ERROR]: Failed to create shader module for ", shader.name, " (VkResult ", result, ").");
    shaderModuleCache[binary] = shaderModule;
    return shaderModule;
}

VkPipeline VulkanShaderManager::createPipeline(uint32_t binary, VkShaderModule shaderModule, uint32_t subgroupSize, const SpecializationArgs& spec, bool dispatchBase)
{
    std::vector<VkSpecializationMapEntry> mapEntries(spec.numConstants);
    size_t totalSize = 0;
    for (size_t i = 0; i < spec.numConstants; i++)
    {
        mapEntries[i].constantID = spec.ids[i];
        mapEntries[i].offset = static_cast<uint32_t>(spec.offsets[i]);
        mapEntries[i].size = spec.sizes[i];
        totalSize += spec.sizes[i];
    }

    VkSpecializationInfo specInfo{};
    specInfo.mapEntryCount = static_cast<uint32_t>(mapEntries.size());
    specInfo.pMapEntries = mapEntries.data();
    specInfo.dataSize = totalSize;
    specInfo.pData = spec.data;

    VkPipelineShaderStageCreateInfo stageInfo{};
    stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = shaderModule;
    stageInfo.pName = "main";
    stageInfo.pSpecializationInfo = &specInfo;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo requiredSize{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (device->support_subgroup_control)
    {
        requiredSize.requiredSubgroupSize = subgroupSize;
        stageInfo.pNext = &requiredSize;
    }

    VkPipelineCreateFlags flags = dispatchBase ? VK_PIPELINE_CREATE_DISPATCH_BASE_BIT : 0;
    const bool capturePipelineStatistics = device->support_pipeline_statistics && VulkanContext::Instance().profilingEnabled();
    if (capturePipelineStatistics) flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = stageInfo;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.flags = flags;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult result = device->device_table.vkCreateComputePipelines(device->device, device->cache.pipelineCache(), 1, &pipelineInfo, nullptr, &pipeline);
    TORCH_CHECK(result == VK_SUCCESS, "torchvulkan [ERROR]: Failed to create compute pipeline for ",
        torchvulkan::SHADER_BINARIES[binary].name, " (VkResult ", result, ")."
    );
    device->cache.markPipelineCacheDirty();

    if (capturePipelineStatistics) displayPipelineStatistics(pipeline);
    return pipeline;
}

void VulkanShaderManager::displayPipelineStatistics(VkPipeline pipeline)
{
    VkPipelineExecutableInfoKHR pipelineExecInfo{};
    pipelineExecInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
    pipelineExecInfo.pipeline = pipeline;
    pipelineExecInfo.executableIndex = 0;

    uint32_t statisticCount = 0;
    VK_CHECK(device->device_table.vkGetPipelineExecutableStatisticsKHR(device->device, &pipelineExecInfo, &statisticCount, nullptr));

    if (statisticCount == 0) {
        std::cerr << "torchvulkan: no pipeline statistics available." << std::endl;
        return;
    }

    std::vector<VkPipelineExecutableStatisticKHR> statistics(statisticCount);
    for (auto& stat : statistics) {
        stat.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        stat.pNext = nullptr;
    }
    VK_CHECK(device->device_table.vkGetPipelineExecutableStatisticsKHR(device->device, &pipelineExecInfo, &statisticCount, statistics.data()));

    for (const auto& stat : statistics)
    {
        std::cerr << "Metric: " << stat.name << " (" << stat.description << ") = ";
        switch (stat.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::cerr << (stat.value.b32 ? "true" : "false"); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::cerr << stat.value.i64; break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::cerr << stat.value.u64; break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: std::cerr << stat.value.f64; break;
            default: std::cerr << "Unknown format"; break;
        }
        std::cerr << " | ";
    }
    std::cerr << "\n";
}

void VulkanShaderManager::clearCache()
{
    for (auto* cache : {&shaderCache, &dispatchBaseCache})
    {
        for (auto& bySubgroup : *cache)
        {
            for (auto& [size, shaderMap] : bySubgroup) {
                for (auto& [key, info] : shaderMap) device->device_table.vkDestroyPipeline(device->device, info.pipeline, nullptr);
            }
            bySubgroup.clear();
        }
    }

    for (VkShaderModule shaderModule : shaderModuleCache) {
        if (shaderModule != VK_NULL_HANDLE) device->device_table.vkDestroyShaderModule(device->device, shaderModule, nullptr);
    }
    shaderModuleCache.assign(shaderModuleCache.size(), VK_NULL_HANDLE);

    if (pipelineLayout != VK_NULL_HANDLE) device->device_table.vkDestroyPipelineLayout(device->device, pipelineLayout, nullptr);
    pipelineLayout = VK_NULL_HANDLE;
    if (timestampPool != VK_NULL_HANDLE) device->device_table.vkDestroyQueryPool(device->device, timestampPool, nullptr);
    timestampPool = VK_NULL_HANDLE;
}
