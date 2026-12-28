#include "profiler.h"
#include "shader.h"
#include "vulkan_context.h"

#include <atomic>
#include <chrono>
#include <set>

// torch's wheels are built with Kineto, but its CMake files don't say so
#ifndef USE_KINETO
#define USE_KINETO
#endif
#include <torch/csrc/profiler/standalone/privateuse1_profiler.h>
#include <libkineto.h>
#include <output_base.h>

#ifdef _WIN32
// torch_cpu.dll doesn't export these, and GenericTraceActivity's vtable needs them
namespace libkineto {
void GenericTraceActivity::log(ActivityLogger& logger) const { logger.handleGenericActivity(*this); }
const std::string GenericTraceActivity::metadataJson() const { return ""; }
const std::string GenericTraceActivity::getMetadataValue(const std::string&) const { return ""; }
} // namespace libkineto
#endif

namespace {

using libkineto::ActivityType;

struct Event {
    ActivityType type;
    const char* name;
    c10::DeviceIndex device;
    int64_t start, end; // ns since the epoch
    uint64_t correlation;
};

std::atomic<bool> profiling{false};
std::mutex eventsMutex;
std::vector<Event> events;
thread_local std::vector<uint64_t> correlations; // of the aten ops running on this thread

class ProfilerSession : public libkineto::IActivityProfilerSession {
public:
    void start() override
    {
        if (VulkanContext::IsInitialized()) {
            for (DeviceContext* device : VulkanContext::Instance().devices) {
                device->flush();
                if (!device->shader_manager->supportsTimestamps())
                    TORCH_WARN("torchvulkan [WARNING]: '", device->properties.deviceName, "' does not support timestamps, so its GPU times are not profiled.");
            }
        }
        std::lock_guard<std::mutex> lock(eventsMutex);
        events.clear();
        profiling = true;
    }

    void stop() override { profiling = false; }

    void processTrace(libkineto::ActivityLogger& logger) override
    {
        processTrace(logger, [](int32_t) { return nullptr; }, 0, 0);
    }

    void processTrace(libkineto::ActivityLogger& logger, libkineto::getLinkedActivityCallback linked, int64_t startTime, int64_t) override
    {
        std::lock_guard<std::mutex> lock(eventsMutex);
        trace_ = std::make_unique<libkineto::CpuTraceBuffer>();
        trace_->gpuOpCount = static_cast<int>(events.size());
        std::set<c10::DeviceIndex> used;
        for (const Event& event : events) {
            trace_->emplace_activity(trace_->span, event.type, event.name);
            libkineto::GenericTraceActivity& activity = *trace_->activities.back();
            activity.startTime = event.start;
            activity.endTime = event.end;
            activity.device = event.device;
            activity.id = static_cast<int32_t>(event.correlation);
            activity.linked = linked(activity.id);
            logger.handleGenericActivity(activity);
            used.insert(event.device);
        }
        for (c10::DeviceIndex index : used) {
            const std::string name = VulkanContext::Instance().devices[index]->properties.deviceName;
            logger.handleDeviceInfo({index, libkineto::kExceedMaxPid + index, name, "vulkan:" + std::to_string(index)}, startTime);
            logger.handleResourceInfo({0, 0, index, "dispatches"}, startTime);
        }
        events.clear();
    }

    std::vector<std::string> errors() override { return {}; }
    std::unique_ptr<libkineto::DeviceInfo> getDeviceInfo() override { return nullptr; }
    std::vector<libkineto::ResourceInfo> getResourceInfos() override { return {}; }
    std::unique_ptr<libkineto::CpuTraceBuffer> getTraceBuffer() override { return std::move(trace_); }

    void pushCorrelationId(uint64_t id) override { correlations.push_back(id); }
    void popCorrelationId() override
    {
        if (!correlations.empty()) correlations.pop_back();
    }

private:
    std::unique_ptr<libkineto::CpuTraceBuffer> trace_;
};

class VulkanActivityProfiler : public libkineto::IActivityProfiler {
public:
    const std::string& name() const override { return name_; }
    const std::set<ActivityType>& availableActivities() const override { return activities_; }

    std::unique_ptr<libkineto::IActivityProfilerSession> configure(const std::set<ActivityType>&, const libkineto::Config& config) override
    {
        if (!config.deviceTracingEnabled()) return nullptr;
        return std::make_unique<ProfilerSession>();
    }

    std::unique_ptr<libkineto::IActivityProfilerSession> configure(
        int64_t, int64_t, const std::set<ActivityType>& types, const libkineto::Config& config) override
    {
        return configure(types, config);
    }

private:
    std::string name_ = "vulkan";
    std::set<ActivityType> activities_ = {ActivityType::CONCURRENT_KERNEL, ActivityType::GPU_MEMCPY};
};

REGISTER_PRIVATEUSE1_PROFILER(VulkanActivityProfiler);

} // namespace

bool Profiler::active() { return profiling; }

void Profiler::record(const OpInfo& op, c10::DeviceIndex device, double ns)
{
    const int64_t end = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    const ActivityType type = op.type == OpType::COPY ? ActivityType::GPU_MEMCPY : ActivityType::CONCURRENT_KERNEL;
    std::lock_guard<std::mutex> lock(eventsMutex);
    events.push_back({type, op.name, device, end - static_cast<int64_t>(ns), end, correlations.empty() ? 0 : correlations.back()});
}
