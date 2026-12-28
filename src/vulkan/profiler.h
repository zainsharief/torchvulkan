#pragma once
#include <c10/core/Device.h>

struct OpInfo;

// GPU times for torch.profiler. While a profile runs, each dispatch is submitted on its own: MoltenVK gives all the
// time of a command buffer to its first dispatch.
class Profiler {
public:
    static bool active();
    // an op that has just finished on the GPU, recorded by the aten op running on this thread
    static void record(const OpInfo& op, c10::DeviceIndex device, double ns);
};
