#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#elif defined(__linux__)
#include <dirent.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <cstdlib>
#include <fstream>
#endif

#include "os_memory.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#ifdef _WIN32

// the OS's own count of the machine's physical memory: what it has, and what a new allocation
// can still take without the machine having to page
SystemMemory querySystemMemory()
{
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    SystemMemory memory;
    if (GlobalMemoryStatusEx(&status)) {
        memory.total = status.ullTotalPhys;
        memory.available = status.ullAvailPhys;
    }
    return memory;
}

#elif defined(__linux__)

// /proc/meminfo: MemTotal and MemAvailable, in kB
SystemMemory querySystemMemory()
{
    SystemMemory memory;
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
        uint64_t value = 0;
        if (std::sscanf(line.c_str(), "MemTotal: %" SCNu64 " kB", &value) == 1) memory.total = value * 1024;
        else if (std::sscanf(line.c_str(), "MemAvailable: %" SCNu64 " kB", &value) == 1) memory.available = value * 1024;
    }
    return memory;
}

#else

SystemMemory querySystemMemory() { return SystemMemory(); }

#endif

#ifdef _WIN32

static bool queryStatistics(D3DKMT_QUERYSTATISTICS& query, const uint8_t* luid, D3DKMT_QUERYSTATISTICS_TYPE type)
{
    query.Type = type;
    std::memcpy(&query.AdapterLuid, luid, sizeof(LUID));
    return D3DKMTQueryStatistics(&query) == 0;
}

void OsMemory::openAdapter(const uint8_t* luid)
{
    std::memcpy(luid_, luid, sizeof(luid_));
    D3DKMT_QUERYSTATISTICS adapter{};
    if (!queryStatistics(adapter, luid_, D3DKMT_QUERYSTATISTICS_ADAPTER)) return;
    for (ULONG id = 0; id < adapter.QueryResult.AdapterInformation.NbSegments; id++) {
        D3DKMT_QUERYSTATISTICS segment{};
        segment.QuerySegment.SegmentId = id;
        if (queryStatistics(segment, luid_, D3DKMT_QUERYSTATISTICS_SEGMENT) && !segment.QueryResult.SegmentInformation.Aperture)
            local_segments_.push_back(id);
    }
}

void OsMemory::openRenderNode(int64_t, int64_t) {}

std::optional<uint64_t> OsMemory::residentLimit()
{
    if (local_segments_.empty()) return std::nullopt;

    // the process's local segment group: its bytes in VRAM, not counting those moved to system memory
    D3DKMT_QUERYSTATISTICS group{};
    group.hProcess = GetCurrentProcess();
    group.QueryProcessSegmentGroup = D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL;
    if (!queryStatistics(group, luid_, D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP)) return std::nullopt;
    uint64_t limit = group.QueryResult.ProcessSegmentGroupInformation.Usage;

    for (uint32_t id : local_segments_) {
        D3DKMT_QUERYSTATISTICS segment{};
        segment.QuerySegment.SegmentId = id;
        if (!queryStatistics(segment, luid_, D3DKMT_QUERYSTATISTICS_SEGMENT)) return std::nullopt;
        const auto& info = segment.QueryResult.SegmentInformation;
        limit += info.CommitLimit - std::min(info.CommitLimit, info.BytesResident);
    }
    return limit;
}

#elif defined(__linux__)

void OsMemory::openAdapter(const uint8_t*) {}

// amdgpu reports the VRAM all processes hold in sysfs, and each open file's in fdinfo; other drivers leave the Vulkan budget
// as all there is
void OsMemory::openRenderNode(int64_t major, int64_t minor)
{
    render_node_ = makedev(major, minor);
    std::string dir = "/sys/dev/char/" + std::to_string(major) + ":" + std::to_string(minor) + "/device/";
    std::ifstream total(dir + "mem_info_vram_total");
    if (total >> vram_total_) sysfs_ = dir;
}

static bool isRenderNode(int fd, uint64_t node)
{
    struct stat st;
    return fstat(fd, &st) == 0 && S_ISCHR(st.st_mode) && static_cast<uint64_t>(st.st_rdev) == node;
}

// "drm-resident-vram:\t12 MiB"; the unit is the largest that divides the size
static uint64_t fdinfoBytes(const std::string& line)
{
    char* unit = nullptr;
    uint64_t value = std::strtoull(line.c_str() + line.find(':') + 1, &unit, 10);
    std::string suffix(unit);
    if (suffix.find("GiB") != std::string::npos) return value << 30;
    if (suffix.find("MiB") != std::string::npos) return value << 20;
    if (suffix.find("KiB") != std::string::npos) return value << 10;
    return value;
}

// the VRAM our files on the render node hold now, from the kernel's per-file statistics
std::optional<uint64_t> OsMemory::ourVram()
{
    bool stale = fds_.empty();
    for (int fd : fds_) stale = stale || !isRenderNode(fd, render_node_);
    if (stale) {
        fds_.clear();
        if (DIR* dir = opendir("/proc/self/fd")) {
            while (dirent* entry = readdir(dir)) {
                if (entry->d_name[0] != '.' && isRenderNode(std::atoi(entry->d_name), render_node_)) fds_.push_back(std::atoi(entry->d_name));
            }
            closedir(dir);
        }
    }
    if (fds_.empty()) return std::nullopt;

    uint64_t total = 0;
    for (int fd : fds_) {
        std::ifstream info("/proc/self/fdinfo/" + std::to_string(fd));
        std::optional<uint64_t> resident, legacy;
        for (std::string line; std::getline(info, line);) {
            if (line.rfind("drm-resident-vram:", 0) == 0) resident = fdinfoBytes(line);
            else if (line.rfind("drm-memory-vram:", 0) == 0) legacy = fdinfoBytes(line); // amdgpu before drm-resident-*
        }
        if (!resident && !legacy) return std::nullopt;
        total += resident ? *resident : *legacy;
    }
    return total;
}

std::optional<uint64_t> OsMemory::residentLimit()
{
    if (sysfs_.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t used = 0;
    std::ifstream file(sysfs_ + "mem_info_vram_used");
    if (!(file >> used)) return std::nullopt;
    std::optional<uint64_t> ours = ourVram();
    if (!ours) return std::nullopt;
    return *ours + vram_total_ - std::min(vram_total_, used);
}

#else

void OsMemory::openAdapter(const uint8_t*) {}
void OsMemory::openRenderNode(int64_t, int64_t) {}
std::optional<uint64_t> OsMemory::residentLimit() { return std::nullopt; }

#endif
