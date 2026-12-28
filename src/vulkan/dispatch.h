#pragma once
#include <volk.h>
#include <memory>
#include <vector>

struct DeviceContext;
struct OpInfo;

class DAGDispatcher
{
public:
    explicit DAGDispatcher(DeviceContext* device) : device(device) {}
    // span: a pool of two timestamp queries to write before the batch's first op and after its last
    void dispatch(const std::vector<std::unique_ptr<OpInfo>>& operations, VkQueryPool span = VK_NULL_HANDLE);

private:
    DeviceContext* device = nullptr;

    void recordOp(VkCommandBuffer cmd, const OpInfo* op);
    void recordCompute(VkCommandBuffer cmd, const OpInfo* op);
    void recordCopy(VkCommandBuffer cmd, const OpInfo* op);
    void recordBarrier(VkCommandBuffer cmd);
    void recordHostBarrier(VkCommandBuffer cmd);
};
