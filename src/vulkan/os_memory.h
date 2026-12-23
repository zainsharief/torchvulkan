#pragma once
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

// The machine's physical memory, as the OS reports it: how much it has, and how much is free right now.
// The free figure moves as other programs allocate and release, so it says what a new allocation can
// still take without the machine having to page.
struct SystemMemory {
    uint64_t total = 0;
    uint64_t available = 0;
};

// The OS's own numbers. Empty where the OS does not report them.
SystemMemory querySystemMemory();

// The Vulkan budget is a share of VRAM, not a reservation: when another process holds memory the OS can't move (CUDA's),
// Windows moves ours to system memory even under our budget, where shaders run slowly enough to trip the GPU watchdog.
// Linux drivers can evict our memory to system memory too. The OS's own statistics say how much VRAM is really left.
class OsMemory
{
public:
    // Windows: VkPhysicalDeviceIDProperties::deviceLUID
    void openAdapter(const uint8_t* luid);
    // Linux: VkPhysicalDeviceDrmPropertiesEXT's render node
    void openRenderNode(int64_t major, int64_t minor);

    // our bytes the OS keeps in VRAM plus the VRAM no process holds: how far our usage can grow before the OS moves some of
    // it out. Empty where the OS doesn't say
    std::optional<uint64_t> residentLimit();

private:
    // Windows
    uint8_t luid_[8] = {};
    std::vector<uint32_t> local_segments_;

    // Linux
    std::mutex mutex_;
    uint64_t render_node_ = 0;
    std::string sysfs_;
    uint64_t vram_total_ = 0;
    std::vector<int> fds_;
    std::optional<uint64_t> ourVram();
};
