// src/platform/memory.cpp - see include/slender/platform/memory.hpp.
#include "slender/platform/memory.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <algorithm>
#include <cstring>
#else
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace slender::platform {

#if defined(_WIN32)
namespace {
// Grow the process minimum working set to cover `target_bytes` plus a 512 MiB headroom margin.
// On quota / resource refusal (ERROR_WORKING_SET_QUOTA, ERROR_NO_SYSTEM_RESOURCES, etc.), step the
// requested lock size down in 1 GiB increments (down to a 512 MiB floor) so we lock as much of the
// RAM tail as Windows allows instead of giving up with locked_bytes == 0.
bool grow_working_set_resilient(HANDLE self, SIZE_T min_ws, SIZE_T max_ws, uint64_t target_bytes,
                                uint64_t& granted_bytes, DWORD& last_err) {
    constexpr SIZE_T kMargin = (SIZE_T) 512 << 20;
    constexpr uint64_t kStep = 1ull << 30;
    constexpr uint64_t kMinLock = 512ull << 20;
    constexpr DWORD kWsFlags = QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE;
    auto is_quota_err = [](DWORD e) {
        return e == ERROR_WORKING_SET_QUOTA || e == ERROR_NO_SYSTEM_RESOURCES ||
               e == ERROR_NOT_ENOUGH_MEMORY || e == ERROR_NOT_ENOUGH_QUOTA ||
               e == ERROR_COMMITMENT_LIMIT || e == ERROR_INVALID_PARAMETER;
    };
    auto try_size = [&](uint64_t want) -> bool {
        const SIZE_T new_min = min_ws + (SIZE_T) want + kMargin;
        const SIZE_T new_max = max_ws > new_min + kMargin ? max_ws : new_min + kMargin;
        if (SetProcessWorkingSetSizeEx(self, new_min, new_max, kWsFlags)) {
            granted_bytes = want;
            return true;
        }
        last_err = GetLastError();
        return false;
    };
    if (try_size(target_bytes)) return true;
    if (!is_quota_err(last_err)) {
        granted_bytes = 0;
        return false;
    }
    uint64_t want = target_bytes;
    while (want > kMinLock) {
        want = (want > kStep && want - kStep >= kMinLock) ? (want - kStep) : kMinLock;
        if (try_size(want)) return true;
        if (!is_quota_err(last_err)) break;
    }
    granted_bytes = 0;
    return false;
}
}  // namespace

LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        r.note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    // Locked pages count against the minimum working set, so it must grow by the region plus headroom for the
    // rest of the process. Soft limits: the maximum is not enforced, only the minimum is raised.
    uint64_t granted = 0;
    DWORD ws_err = 0;
    if (!grow_working_set_resilient(self, min_ws, max_ws, bytes, granted, ws_err)) {
        const SIZE_T req_min = min_ws + (SIZE_T) bytes + ((SIZE_T) 512 << 20);
        r.note = "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (req_min >> 20)) +
                 " MiB) failed even after step-down (error " + std::to_string(ws_err) + ")";
        return r;
    }
    const uint64_t chunk = 256ull << 20;
    uint8_t* base = (uint8_t*) p;
    for (uint64_t off = 0; off < granted; off += chunk) {
        const uint64_t n = granted - off < chunk ? granted - off : chunk;
        if (!VirtualLock(base + off, (SIZE_T) n)) {
            r.note = "VirtualLock stopped at " + std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;
            return r;
        }
        r.locked_bytes = off + n;
    }
    r.ok = r.locked_bytes > 0;
    if (granted < bytes) {
        r.note = "locked " + std::to_string((unsigned long long) (r.locked_bytes >> 20)) + " of " +
                 std::to_string((unsigned long long) (bytes >> 20)) +
                 " MiB via stepped working-set minimum + VirtualLock (quota-limited)";
    } else {
        r.note = "locked " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB via working-set minimum + VirtualLock";
    }
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    uint64_t total = 0;
    for (const auto& g : regions) total += g.second;
    if (total == 0) { r.note = "nothing to lock"; return r; }
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        r.note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    // same growth as lock_resident, but for the sum of the regions and with ONE margin
    uint64_t granted = 0;
    DWORD ws_err = 0;
    if (!grow_working_set_resilient(self, min_ws, max_ws, total, granted, ws_err)) {
        const SIZE_T req_min = min_ws + (SIZE_T) total + ((SIZE_T) 512 << 20);
        r.note = "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (req_min >> 20)) +
                 " MiB) failed even after step-down (error " + std::to_string(ws_err) + ")";
        return r;
    }
    const uint64_t chunk = 256ull << 20;
    for (const auto& g : regions) {
        if (r.locked_bytes >= granted) break;
        if (g.first == nullptr || g.second == 0) continue;
        const uint64_t region_cap = std::min<uint64_t>(g.second, granted - r.locked_bytes);
        uint8_t* base = (uint8_t*) g.first;
        for (uint64_t off = 0; off < region_cap; off += chunk) {
            const uint64_t n = region_cap - off < chunk ? region_cap - off : chunk;
            if (!VirtualLock(base + off, (SIZE_T) n)) {
                r.note = "VirtualLock stopped after " + std::to_string((unsigned long long) (r.locked_bytes >> 20)) +
                         " of " + std::to_string((unsigned long long) (total >> 20)) + " MiB (error " +
                         std::to_string(GetLastError()) + ")";
                r.ok = r.locked_bytes > 0;
                return r;
            }
            r.locked_bytes += n;
        }
    }
    r.ok = r.locked_bytes > 0;
    if (granted < total) {
        r.note = "locked " + std::to_string((unsigned long long) (r.locked_bytes >> 20)) + " of " +
                 std::to_string((unsigned long long) (total >> 20)) + " MiB in " +
                 std::to_string(regions.size()) + " regions via stepped working-set minimum + VirtualLock (quota-limited)";
    } else {
        r.note = "locked " + std::to_string((unsigned long long) (total >> 20)) + " MiB in " +
                 std::to_string(regions.size()) + " regions via working-set minimum + VirtualLock";
    }
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const uint64_t chunk = 1ull << 30;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock((uint8_t*) p + off, (SIZE_T) (bytes - off < chunk ? bytes - off : chunk));
}

static bool gpu_dxgi_memory_budget(const void* luid, DXGI_MEMORY_SEGMENT_GROUP group,
                                   uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    // dxgi.dll is loaded when asked, not linked: a start that never needs this keeps the imports it had
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { why = "dxgi.dll not found"; return false; }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = (CreateFactory) (void*) GetProcAddress(dxgi, "CreateDXGIFactory1");
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory)) || factory == nullptr) {
        why = "CreateDXGIFactory1 failed";
        FreeLibrary(dxgi);
        return false;
    }
    bool ok = false;
    why = "no DXGI adapter has the CUDA device's LUID";
    for (UINT i = 0; !ok; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &a3)) && a3 != nullptr &&
                SUCCEEDED(a3->QueryVideoMemoryInfo(0, group, &info))) {
                budget = info.Budget;
                usage = info.CurrentUsage;
                ok = budget > 0;
                why = ok ? "" : "the adapter reports no memory budget";
            } else {
                why = "QueryVideoMemoryInfo failed";
            }
            if (a3 != nullptr) a3->Release();
            a->Release();
            break;
        }
        a->Release();
    }
    factory->Release();
    FreeLibrary(dxgi);
    return ok;
}

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    return gpu_dxgi_memory_budget(luid, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, budget, usage, why);
}

bool gpu_local_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    return gpu_dxgi_memory_budget(luid, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, budget, usage, why);
}

uint64_t total_physical_memory() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
}

bool read_ahead_enabled() { return false; }
void advise_willneed(const void*, uint64_t) {}
void advise_willneed(int, uint64_t, uint64_t) {}
#else
LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    if (mlock(p, bytes) != 0) {
        r.note = "mlock failed (" + std::string(std::strerror(errno)) + "; raise ulimit -l unlimited)";
        return r;
    }
    r.ok = true;
    r.locked_bytes = bytes;
    r.note = "mlock";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (mlock(g.first, g.second) != 0) {
            r.note = "mlock failed (" + std::string(std::strerror(errno)) + "; raise ulimit -l unlimited)";
            r.ok = r.locked_bytes > 0;
            return r;
        }
        r.locked_bytes += g.second;
    }
    r.ok = r.locked_bytes > 0;
    r.note = r.ok ? "mlock of " + std::to_string(regions.size()) + " regions" : "nothing to lock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p != nullptr && bytes != 0) munlock(p, bytes);
}

bool gpu_shared_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

bool gpu_local_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

uint64_t total_physical_memory() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
}

namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_READ_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096, end = (uintptr_t) p + bytes;
    for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kAdviseStep)
        (void) madvise((void*) a, (size_t) std::min<uintptr_t>(kAdviseStep, end - a), MADV_WILLNEED);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || !read_ahead_enabled()) return;
    for (uint64_t at = 0; at < bytes; at += kAdviseStep)
#if defined(__APPLE__)   // macOS: F_RDADVISE is the read-ahead hint
    {
        radvisory ra{(off_t) (offset + at), (int) std::min(kAdviseStep, bytes - at)};
        (void) fcntl(fd, F_RDADVISE, &ra);
    }
#else
        (void) posix_fadvise(fd, (off_t) (offset + at), (off_t) std::min(kAdviseStep, bytes - at), POSIX_FADV_WILLNEED);
#endif
}
#endif

ProcIo proc_io_sample() {
    ProcIo r;
#if defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/self/io", "r")) {
        char key[64];
        unsigned long long v;
        while (std::fscanf(f, "%63[^:]: %llu\n", key, &v) == 2)
            if (std::strcmp(key, "read_bytes") == 0) { r.read_bytes = v; r.valid = true; }
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        if (const char* p = std::strrchr(buf, ')')) {   // fields after the command: state ppid ... minflt cminflt majflt
            unsigned long long minflt = 0, cminflt = 0, majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %llu %llu %llu", &minflt, &cminflt, &majflt) == 3)
                r.major_faults = majflt;
        }
    }
#endif
    return r;
}

}  // namespace slender::platform
