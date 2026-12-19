// src/core/expert_cache.cpp - R4's slot storage and residency table.  Read the header first.
#include "slender/core/expert_cache.hpp"

// #533's segmented cache uses CUDA's virtual memory management (cuMem*): not on HIP, neither the RDNA backend nor
// the gfx906 compat build (PR #638), which compiles this file as HIP without SLENDER_USE_HIP
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
#define SLENDER_EC_NO_VMM 1
#endif

#include <thread>
#include <mutex>
#include <unordered_map>
#include <cuda_runtime.h>
#include "slender/core/dma_batch.hpp"
#include "slender/kernels/exl3_la.hpp"
#if !defined(SLENDER_EC_NO_VMM)
#include <cuda.h>   // #533: the virtual memory management types (the functions come through the runtime's entry points)
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <utility>
#include <cstring>

// (not in a SYCL build: its CUDA names are a compatibility layer without the PCI ids NVML is matched by)
#if defined(_WIN32) && !defined(SLENDER_EC_NO_VMM) && !defined(SYCL_LANGUAGE_VERSION)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "slender/platform/memory.hpp"
#define SLENDER_EC_NVML_FREE 1
#endif

namespace slender::core {

#if defined(SLENDER_EC_NVML_FREE)
namespace {

// SLENDER_VRAM_FREE=device (default ON on Windows + NVIDIA CUDA; SLENDER_VRAM_FREE=process or 0 opts out).  Under WDDM
// cudaMemGetInfo answers for THIS process: memory another process holds on the card (the image encoder, a browser,
// desktop compositor, another engine) is not in its free figure.  Measured on an RTX 5090, driver 610.88: with 6 GiB
// written by another process, cudaMemGetInfo in a second process still read 30,994 MiB free where NVML read 24,348.
// NVML (nvml.dll, installed with every driver) counts the whole card.  The library is loaded from the system directory
// only, at first use; false when it cannot answer (gracefully falling back to cudaMemGetInfo).
bool nvml_device_free(size_t& out) {
    struct Memory { unsigned long long total, free, used; };
    typedef int (*InitFn)(void);
    typedef int (*ByBusFn)(const char*, void**);
    typedef int (*MemFn)(void*, Memory*);
    struct Lib {
        ByBusFn by_bus = nullptr;
        MemFn mem = nullptr;
        Lib() {
            HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (h == nullptr) return;
            const auto init = (InitFn) (void*) GetProcAddress(h, "nvmlInit_v2");
            const auto bus = (ByBusFn) (void*) GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2");
            const auto m = (MemFn) (void*) GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
            if (init == nullptr || bus == nullptr || m == nullptr || init() != 0) return;
            by_bus = bus;
            mem = m;
        }
    };
    static const Lib lib;
    if (lib.mem == nullptr) return false;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    char bus[32];
    std::snprintf(bus, sizeof bus, "%08X:%02X:%02X.0", (unsigned) prop.pciDomainID, (unsigned) prop.pciBusID,
                  (unsigned) prop.pciDeviceID);
    void* handle = nullptr;
    Memory m{};
    if (lib.by_bus(bus, &handle) != 0 || lib.mem(handle, &m) != 0) return false;
    out = (size_t) m.free;
    return true;
}

}  // namespace
#endif

namespace {
// SLENDER_EXPERT_NIBBLE: a write into a sealed cache (see ExpertCache::seal).  Says which call and stops: the slots hold
// 4-bit codes the GGUF bytes would overwrite, or a GGUF expert where a 4-bit one is expected - a wrong reply, not an error.
[[noreturn]] void sealed_write(const char* call, int32_t slot) {
    std::fprintf(stderr, "slenderengine: SLENDER_EXPERT_NIBBLE: ExpertCache::%s(slot %d) after the cache was sealed - a GGUF "
                         "blob would be written into the 4-bit expert slots: stopping\n", call, (int) slot);
    std::fflush(stderr);
    std::abort();
}
}  // namespace

namespace {
std::atomic<bool> g_dxgi_budget_active{false};
}  // namespace

bool dxgi_budget_active() noexcept {
    return g_dxgi_budget_active.load(std::memory_order_acquire);
}

// See the header.  NVIDIA's DGX Spark Porting Guide (section 5.5, "Memory reporting on UMA systems") recommends the same:
// not to rely on cudaMemGetInfo alone but to count the memory the OS can reclaim.  Swap is not counted here (unlike
// NVIDIA's reference snippet): an expert cache that pushes the system into swap would be far slower than a smaller one.
size_t device_free_bytes() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
#if defined(__linux__) && !defined(SLENDER_HIP_GFX906)   // (the gfx906 compat layer has no cudaDevAttrIntegrated; that GPU is discrete)
    // per device: a box can mix an integrated GPU (an APU) with a discrete one, and the answer is the CURRENT device's
    static std::atomic<int> uma_cache[64];   // 0 unknown, 1 integrated (unified memory), 2 discrete
    bool unified_memory = false;
    {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            int c = uma_cache[dev].load(std::memory_order_acquire);
            if (c == 0) {
                c = cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess && v ? 1 : 2;
                uma_cache[dev].store(c, std::memory_order_release);
            }
            unified_memory = c == 1;
        }
    }
    if (unified_memory) {
        if (FILE* m = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            unsigned long long kb = 0;
            while (std::fgets(line, sizeof line, m))
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
            std::fclose(m);
            // SLENDER_UMA_HEADROOM_GIB: a whole number of GiB, 0..1024; anything else keeps the default 6 (said once)
            static const long gib = [] {
                const char* h = std::getenv("SLENDER_UMA_HEADROOM_GIB");
                if (h == nullptr) return 6L;
                char* end = nullptr;
                const long v = std::strtol(h, &end, 10);
                if (end != h && *end == '\0' && v >= 0 && v <= 1024) return v;
                std::fprintf(stderr, "slenderengine: SLENDER_UMA_HEADROOM_GIB=%s is not a whole number of GiB (0-1024): using 6\n", h);
                return 6L;
            }();
            const unsigned long long head = (unsigned long long) gib << 30;
            const unsigned long long avail = kb << 10;
            if (avail > head && avail - head > free_b) free_b = (size_t) (avail - head);
        }
    }
#endif
#if defined(SLENDER_EC_NVML_FREE)
    static const bool device_wide = [] {
        const char* v = std::getenv("SLENDER_VRAM_FREE");
        if (v == nullptr || v[0] == '\0') return true;   // default ON on Windows NVIDIA CUDA (WDDM VRAM safety)
        if (std::strcmp(v, "process") == 0 || std::strcmp(v, "0") == 0 ||
            std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0)
            return false;
        return std::strcmp(v, "device") == 0 || std::strcmp(v, "1") == 0;
    }();
    if (device_wide) {
        size_t nvml_b = 0;
        const bool got = nvml_device_free(nvml_b);
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            if (got)
                std::fprintf(stderr, "slenderengine: SLENDER_VRAM_FREE=device: free VRAM is read for the whole card "
                                     "(NVML: %lld MiB now; CUDA's figure for this process alone: %lld MiB; "
                                     "SLENDER_VRAM_FREE=process opts out)\n",
                             (long long) (nvml_b >> 20), (long long) (free_b >> 20));
            else
                std::fprintf(stderr, "slenderengine: SLENDER_VRAM_FREE=device: NVML did not answer (nvml.dll); free "
                                     "VRAM stays CUDA's figure for this process\n");
        }
        if (got) free_b = (std::min)(free_b, nvml_b);
    }
    // Windows WDDM: clamp against DXGI LOCAL budget headroom so auto expert-cache sizing never crosses the
    // OS desktop/WDDM local VRAM budget and triggers silent VRAM->system-RAM paging (SLENDER_WDDM_BUDGET=0 opts out).
    static const bool wddm_budget_on = [] {
        const char* v = std::getenv("SLENDER_WDDM_BUDGET");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (wddm_budget_on) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            uint64_t budget = 0, usage = 0;
            std::string why;
            if (slender::platform::gpu_local_memory_budget(prop.luid, budget, usage, why) && budget > 0) {
                g_dxgi_budget_active.store(true, std::memory_order_release);
                const size_t dxgi_headroom = budget > usage ? (size_t) (budget - usage) : 0;
                static std::atomic<bool> said_dxgi{false};
                if (!said_dxgi.exchange(true)) {
                    std::fprintf(stderr, "slenderengine: Windows WDDM local VRAM budget: %lld MiB budget, %lld MiB used "
                                         "(%lld MiB headroom; SLENDER_WDDM_BUDGET=0 opts out)\n",
                                 (long long) (budget >> 20), (long long) (usage >> 20),
                                 (long long) (dxgi_headroom >> 20));
                }
                const size_t before_clamp = free_b;
                free_b = (std::min)(free_b, dxgi_headroom);
                if (before_clamp > dxgi_headroom && (before_clamp - dxgi_headroom) > (size_t{512} << 20)) {
                    static std::atomic<bool> said_dxgi_clamp{false};
                    if (!said_dxgi_clamp.exchange(true)) {
                        std::fprintf(stderr, "slenderengine: Windows WDDM DXGI local budget clamps free VRAM by %lld MiB "
                                             "(CUDA/NVML free %lld MiB -> DXGI headroom %lld MiB of %lld MiB budget; "
                                             "SLENDER_WDDM_BUDGET=0 overrides)\n",
                                     (long long) ((before_clamp - dxgi_headroom) >> 20),
                                     (long long) (before_clamp >> 20),
                                     (long long) (dxgi_headroom >> 20),
                                     (long long) (budget >> 20));
                    }
                }
            } else {
                g_dxgi_budget_active.store(false, std::memory_order_release);
            }
        } else {
            g_dxgi_budget_active.store(false, std::memory_order_release);
            (void) cudaGetLastError();
        }
    } else {
        g_dxgi_budget_active.store(false, std::memory_order_release);
    }
#endif
    // Optional VRAM budget cap (GiB), e.g. SLENDER_VRAM_BUDGET_GIB=11.5 to simulate a 12 GB GPU on a 16 GB card.
    static const size_t vram_budget_cap_b = []() -> size_t {
        const char* v = std::getenv("SLENDER_VRAM_BUDGET_GIB");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_VRAM_BUDGET_GIB");
        if (v == nullptr || v[0] == '\0') return 0;
        const double gib = std::atof(v);
        return (gib > 0.0 && std::isfinite(gib)) ? (size_t) (gib * 1073741824.0) : 0;
    }();
    if (vram_budget_cap_b > 0 && total_b > vram_budget_cap_b) {
        const size_t used_b = total_b > free_b ? (total_b - free_b) : 0;
        const size_t cap_free = vram_budget_cap_b > used_b ? (vram_budget_cap_b - used_b) : 0;
        static std::atomic<bool> said_budget_cap{false};
        if (!said_budget_cap.exchange(true)) {
            std::fprintf(stderr, "slenderengine: SLENDER_VRAM_BUDGET_GIB=%.2f: clamping effective VRAM budget "
                                 "(%lld MiB free -> %lld MiB under %.2f GiB cap)\n",
                         (double) vram_budget_cap_b / 1073741824.0, (long long) (free_b >> 20),
                         (long long) (cap_free >> 20), (double) vram_budget_cap_b / 1073741824.0);
        }
        free_b = (std::min)(free_b, cap_free);
    }
    return free_b;
}

bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 5, f) != 5) {
        std::fclose(f);
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    // the version comes first: the fields after it are only known to be these in a version 1 file, so a later
    // format is refused by its number rather than read as if it were this one
    if (version != 1) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is a version %u profile but this engine reads version 1 - it was "
                      "written by a different release's tools/make_profile.py or --expert-profile-save",
                      path.c_str(), version);
        err = buf;
        return false;
    }
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        std::fclose(f);
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, (size_t) n_ranked * 2, f) != (size_t) n_ranked * 2) {
        std::fclose(f);
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    std::fclose(f);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    return true;
}

std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<int64_t> prior_rank(n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == INT64_MAX) pr = (int64_t) r;
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
    auto ht = [&](int64_t i) { return (size_t) i < heat.size() ? heat[(size_t) i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        table[(size_t) (l * n_expert + e)] = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian (make_profile.py's "<"): so is every machine this engine runs on
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

double resolve_cache_recency_frac(int64_t usable_slots, bool per_layer_admission, bool sealed, bool batch) {
    (void) per_layer_admission;
    if (sealed || usable_slots < 2) return 0.0;
    const char* v = std::getenv("SLENDER_CACHE_RECENCY_FRAC");
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const double parsed = std::strtod(v, &end);
        if (end == v || !std::isfinite(parsed) || parsed <= 0.0) return 0.0;
        return std::clamp(parsed, 0.0, 0.30);
    }
    // Opt-in (0.0 default). Set SLENDER_CACHE_RECENCY_FRAC=0.10 to enable Segmented SLRU.
    (void) batch;
    return 0.0;
}

bool resolve_write_through_tail(bool recency_active) {
    if (!recency_active) return false;
    const char* v = std::getenv("SLENDER_WRITE_THROUGH_TAIL");
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

ExpertCache::~ExpertCache() { close(); }

// ---- #533: the segmented arena (--vram-elastic).  The driver API's virtual memory functions, looked up through the
// runtime (no link against the driver library): one address range for the whole arena, backed by physical segments,
// and the tail's segments unmapped / mapped again later.  Nothing here runs unless a segment size was set.
#if !defined(SLENDER_EC_NO_VMM)
namespace {
struct Vmm {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                               unsigned long long) = nullptr;
    CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

const Vmm& vmm() {
    static const Vmm v = [] {
        Vmm x;
        x.ok = entry("cuDeviceGet", x.device_get) && entry("cuDeviceGetAttribute", x.attribute) &&
               entry("cuMemGetAllocationGranularity", x.granularity) && entry("cuMemAddressReserve", x.reserve) &&
               entry("cuMemAddressFree", x.address_free) && entry("cuMemCreate", x.create) &&
               entry("cuMemRelease", x.release) && entry("cuMemMap", x.map) && entry("cuMemUnmap", x.unmap) &&
               entry("cuMemSetAccess", x.set_access);
        return x;
    }();
    return v;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    return prop;
}

// one segment: a physical allocation mapped at `va`, readable and writable by this device
bool map_segment(const Vmm& v, int dev, CUdeviceptr va, size_t bytes, unsigned long long& handle) {
    const CUmemAllocationProp prop = device_prop(dev);
    CUmemGenericAllocationHandle h = 0;
    if (v.create(&h, bytes, &prop, 0) != CUDA_SUCCESS) return false;
    if (v.map(va, bytes, 0, h, 0) != CUDA_SUCCESS) {
        v.release(h);
        return false;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.set_access(va, bytes, &access, 1) != CUDA_SUCCESS) {
        v.unmap(va, bytes);
        v.release(h);
        return false;
    }
    handle = (unsigned long long) h;
    return true;
}
}  // namespace
#endif

#if !defined(SLENDER_EC_NO_VMM)
// the driver and this GPU offer the virtual memory functions the segmented arena needs (the check open_segmented makes first)
static bool segmented_supported() {
    const Vmm& v = vmm();
    int dev = 0, supported = 0;
    CUdevice cu = 0;
    return v.ok && cudaGetDevice(&dev) == cudaSuccess && v.device_get(&cu, dev) == CUDA_SUCCESS &&
           v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS && supported;
}
#endif

bool ExpertCache::open_segmented(uint64_t want, std::string& err) {
#if defined(SLENDER_EC_NO_VMM)
    (void) want;
    err = "ExpertCache: --vram-elastic (a segmented expert cache) is CUDA-only for now";
    return false;
#else
    const Vmm& v = vmm();
    int dev = 0, supported = 0;
    CUdevice cu = 0;
    if (!v.ok || cudaGetDevice(&dev) != cudaSuccess || v.device_get(&cu, dev) != CUDA_SUCCESS ||
        v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) != CUDA_SUCCESS ||
        !supported) {
        err = "ExpertCache: --vram-elastic needs the driver's virtual memory management, which this GPU or driver "
              "does not offer";
        return false;
    }
    const CUmemAllocationProp prop = device_prop(dev);
    size_t gran = 0;
    if (v.granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || gran == 0) {
        err = "ExpertCache: cannot read the driver's allocation granularity";
        return false;
    }
    const uint64_t g = (uint64_t) gran;
    const uint64_t total = (want + g - 1) / g * g;
    seg_ = (int64_t) (((uint64_t) seg_req_ + g - 1) / g * g);
    CUdeviceptr va = 0;
    if (v.reserve(&va, (size_t) total, 0, 0, 0) != CUDA_SUCCESS) {
        err = "ExpertCache: cannot reserve the address range of the segmented expert cache";
        return false;
    }
    base_ = reinterpret_cast<uint8_t*>(va);
    reserved_ = total;
    for (uint64_t at = 0; at < total; at += (uint64_t) seg_) {
        segs_.push_back(0);
        seg_size_.push_back((int64_t) std::min<uint64_t>((uint64_t) seg_, total - at));
    }
    for (size_t i = 0; i < segs_.size(); ++i) {
        if (!map_segment(v, dev, va + (CUdeviceptr) ((uint64_t) i * (uint64_t) seg_), (size_t) seg_size_[i],
                         segs_[i])) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc failed: segment %zu of %zu (%.2f GiB) of the "
                          "segmented cache could not be allocated", i + 1, segs_.size(),
                          (double) seg_size_[i] / 1073741824.0);
            err = buf;   // "cudaMalloc failed": the auto cache's smaller-retry path reads it as an allocation failure
            release_segmented();
            return false;
        }
        mapped_segs_ = (int64_t) i + 1;
    }
    return true;
#endif
}

void ExpertCache::release_segmented() {
#if !defined(SLENDER_EC_NO_VMM)
    const Vmm& v = vmm();
    if (base_ != nullptr) cudaDeviceSynchronize();
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_);
    for (size_t i = 0; i < segs_.size(); ++i)
        if (segs_[i] != 0) {
            v.unmap(va + (CUdeviceptr) ((uint64_t) i * (uint64_t) seg_), (size_t) seg_size_[i]);
            v.release((CUmemGenericAllocationHandle) segs_[i]);
        }
    if (base_ != nullptr && reserved_ > 0) v.address_free(va, (size_t) reserved_);
#endif
    segs_.clear();
    seg_size_.clear();
    mapped_segs_ = 0;
    reserved_ = 0;
    base_ = nullptr;
}

int64_t ExpertCache::mapped_bytes() const {
    if (segs_.empty()) return base_ != nullptr ? full_bytes() : 0;
    int64_t b = 0;
    for (int64_t i = 0; i < mapped_segs_; ++i) b += seg_size_[(size_t) i];
    return b;
}

int64_t ExpertCache::slots_within(int64_t bytes) const {
    if (bytes >= full_bytes()) return slots_;
    if (bytes <= 0) return 0;
    if (off_.empty()) return blob_ > 0 ? bytes / blob_ : 0;
    // off_[i + 1] is slot i's end: count the slots whose end is at most `bytes`
    return (int64_t) (std::upper_bound(off_.begin() + 1, off_.end(), (uint64_t) bytes) - (off_.begin() + 1));
}

bool ExpertCache::shrink(int64_t keep_bytes, std::string& err) {
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
#if defined(SLENDER_EC_NO_VMM)
    (void) keep_bytes;
    return false;
#else
    const Vmm& v = vmm();
    int64_t keep = 0, at = 0;   // the segments [0, keep) hold the first keep_bytes
    while (keep < (int64_t) segs_.size() && at < keep_bytes) at += seg_size_[(size_t) keep++];
    if (keep >= mapped_segs_) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("the device failed before the cache shrank: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_);
    for (int64_t i = mapped_segs_ - 1; i >= keep; --i) {
        const CUdeviceptr p = va + (CUdeviceptr) ((uint64_t) i * (uint64_t) seg_);
        if (v.unmap(p, (size_t) seg_size_[(size_t) i]) != CUDA_SUCCESS ||
            v.release((CUmemGenericAllocationHandle) segs_[(size_t) i]) != CUDA_SUCCESS) {
            err = "the driver refused to release an expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());
            clamp_slru_usable(live_slots_);
            return false;
        }
        segs_[(size_t) i] = 0;
        mapped_segs_ = i;
    }
    live_slots_ = slots_within(mapped_bytes());
    clamp_slru_usable(live_slots_);
    return true;
#endif
}

bool ExpertCache::grow(int64_t want_bytes, std::string& err) {
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
#if defined(SLENDER_EC_NO_VMM)
    (void) want_bytes;
    return false;
#else
    const Vmm& v = vmm();
    int dev = 0;
    cudaGetDevice(&dev);
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(base_);
    int64_t at = mapped_bytes();
    while (mapped_segs_ < (int64_t) segs_.size() && at + seg_size_[(size_t) mapped_segs_] <= want_bytes) {
        const size_t i = (size_t) mapped_segs_;
        if (!map_segment(v, dev, va + (CUdeviceptr) ((uint64_t) i * (uint64_t) seg_), (size_t) seg_size_[i],
                         segs_[i])) {
            (void) cudaGetLastError();
            err = "the driver has no VRAM for another expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());
            return false;
        }
        at += seg_size_[i];
        ++mapped_segs_;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
#endif
}

#if defined(SLENDER_USE_HIP)
bool ExpertCache::ensure_blocking_staging(std::size_t bytes, std::string& err) {
    if (bytes <= blocking_staging_bytes_) return true;
    void* next = nullptr;
    const cudaError_t status = cudaHostAlloc(&next, bytes, cudaHostAllocDefault);
    if (status != cudaSuccess) {
        err = std::string("ExpertCache: HIP blocking staging allocation: ") + cudaGetErrorString(status);
        return false;
    }
    if (blocking_staging_) (void) cudaFreeHost(blocking_staging_);
    blocking_staging_ = static_cast<uint8_t*>(next);
    blocking_staging_bytes_ = bytes;
    return true;
}
#endif

namespace {
bool g_cache_vmm = false;   // set_vmm

#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
// Pillar S02: active ExpertCache device arena table for transparent EXL3-LA H2D repack & safe D2H unpack.
struct CacheArenaEntry {
    const ExpertCache* owner = nullptr;
    uintptr_t lo = 0;
    uintptr_t hi = 0;
};

struct CacheArenaTable {
    std::mutex mu;
    std::vector<CacheArenaEntry> entries;
    std::atomic<bool> any_exl3_la{false};

    void add(const ExpertCache* owner, const void* base, uint64_t bytes) {
        if (owner == nullptr || base == nullptr || bytes == 0) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t hi = lo + static_cast<uintptr_t>(bytes);
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.owner == owner) { e.lo = lo; e.hi = hi; return; }
        }
        entries.push_back({owner, lo, hi});
    }

    void remove(const ExpertCache* owner) {
        std::lock_guard<std::mutex> lk(mu);
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [owner](const CacheArenaEntry& e) { return e.owner == owner; }),
                      entries.end());
    }

    bool contains(const void* dev_ptr) {
        if (dev_ptr == nullptr) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dev_ptr);
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& e : entries) {
            if (addr >= e.lo && addr < e.hi) return true;
        }
        return false;
    }
};

CacheArenaTable& cache_arena_table() {
    static CacheArenaTable tbl;
    return tbl;
}

bool host_blob_needs_exl3_la(const void* host_blob, size_t nbytes) noexcept {
    slender::kernels::Exl3ExpertHeader hdr{};
    if (!slender::kernels::exl3_la_is_valid_blob_header(host_blob, nbytes, &hdr)) return false;
    return (hdr.flags & slender::kernels::kExl3FlagLaneAligned) == 0u;
}

cudaError_t exl3_la_dma_h2d_post(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                                 cudaStream_t stream) {
    if (n == 0 || !slender::kernels::exl3_la_enabled()) return cudaSuccess;
    CacheArenaTable& tbl = cache_arena_table();
    std::vector<uint8_t*> rep_ptrs;
    std::vector<size_t> rep_bytes;
    for (size_t i = 0; i < n; ++i) {
        if (host_blob_needs_exl3_la(src[i], bytes[i]) && tbl.contains(dst[i])) {
            rep_ptrs.push_back(static_cast<uint8_t*>(dst[i]));
            rep_bytes.push_back(bytes[i]);
        }
    }
    if (rep_ptrs.empty()) return cudaSuccess;
    tbl.any_exl3_la.store(true, std::memory_order_release);
    if (!slender::kernels::exl3_la_repack_blobs_inplace_gpu(rep_ptrs.data(), rep_bytes.data(), rep_ptrs.size(), stream)) {
        const cudaError_t e = cudaGetLastError();
        return e != cudaSuccess ? e : cudaErrorUnknown;
    }
    return cudaSuccess;
}

bool exl3_la_dma_d2h_intercept(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                               cudaStream_t stream, cudaError_t& out_err) {
    CacheArenaTable& tbl = cache_arena_table();
    if (n == 0 || !tbl.any_exl3_la.load(std::memory_order_acquire)) return false;
    bool any_in_cache = false;
    for (size_t i = 0; i < n; ++i) {
        if (tbl.contains(src[i])) { any_in_cache = true; break; }
    }
    if (!any_in_cache) return false;
    if (!slender::kernels::exl3_la_d2h_unpack_blobs_gpu(dst, src, bytes, n, stream)) {
        const cudaError_t e = cudaGetLastError();
        out_err = (e != cudaSuccess) ? e : cudaErrorUnknown;
        return true;
    }
    out_err = cudaSuccess;
    return true;
}

void ensure_exl3_la_dma_hooks() {
    if (!slender::kernels::exl3_la_enabled()) return;
    static std::once_flag once;
    std::call_once(once, [] {
        dma_set_h2d_post_hook(&exl3_la_dma_h2d_post);
        dma_set_d2h_intercept_hook(&exl3_la_dma_d2h_intercept);
    });
}
#endif
}  // namespace

void ExpertCache::set_vmm(bool enabled) { g_cache_vmm = enabled; }

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes,
                       std::string& err) {
    close();
    if (n_slots <= 0) {
        err = "ExpertCache: n_slots must be positive";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
        err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
        return false;
    }

    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;

    // ---- **THE ALLOCATION IS CHECKED AGAINST THE CARD, NOT AGAINST THE REQUEST.**
    //
    // `cudaMalloc` failing is the easy case. The one that matters is a machine where the weights already own
    // most of VRAM: the cache then takes what is left and `slots()` would report the number ASKED FOR while
    // `device_slot()` walks off the end. So the free-VRAM figure is read and compared BEFORE the allocation,
    // and the two numbers are named in the refusal.
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        free_b = device_free_bytes();   // unified memory: what the OS can give back counts (see the header)
        if ((uint64_t) free_b < want) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache: %lld slots x %lld B = %.2f GiB, but only %.2f GiB of VRAM is free "
                          "(%.2f GiB of %.2f GiB total). Lower --expert-cache.",
                          (long long) n_slots, (long long) blob_bytes, (double) want / 1073741824.0,
                          (double) free_b / 1073741824.0, (double) (total_b - free_b) / 1073741824.0,
                          (double) total_b / 1073741824.0);
            err = buf;
            return false;
        }
    }

#if !defined(SLENDER_EC_NO_VMM)
    if (seg_req_ > 0 && !segmented_supported()) {   // a driver without them: one block, the engine starts all the same
        std::fprintf(stderr, "ExpertCache: --vram-elastic is off: the driver or this GPU offers no virtual memory management; "
                             "the cache is one block\n");
        seg_req_ = 0;
    }
#endif
    if (seg_req_ > 0) {   // #533: --vram-elastic: physical segments behind one address range (zeroed below)
        if (!open_segmented(want, err)) return false;
    } else if (g_cache_vmm && vmm_available()) {
        // the elastic K/V: every chunk mapped now; the K/V may later take some of them (and give them back)
        auto r = std::make_unique<VmmRange>();
        if (!r->reserve(want) || !r->map_range(0, r->chunks(), [] { return (VmmChunk) 0; })) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "ExpertCache: mapping %.2f GiB of VRAM failed: out of memory",
                          (double) want / 1073741824.0);
            err = buf;
            return false;
        }
        base_ = r->base();
        vmm_ = std::move(r);
    } else if (cudaMalloc((void**) &base_, (size_t) want) != cudaSuccess) {
        base_ = nullptr;
        char buf[256];
        std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc(%.2f GiB) failed: %s",
                      (double) want / 1073741824.0, cudaGetErrorString(cudaGetLastError()));
        err = buf;
        return false;
    }
    // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
    // allocator handed back.  A stale block of a previous process's memory would still sum to finite floats.
    if (cudaMemset(base_, 0, (size_t) want) != cudaSuccess) {
        err = "ExpertCache: cudaMemset of the slot arena failed";
        close();
        return false;
    }

    residency_.assign((size_t) (n_layers * n_expert), kNotResident);
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
#if defined(SLENDER_USE_HIP)
    if (!ensure_blocking_staging((std::size_t) blob_, err)) {
        close();
        return false;
    }
#endif
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    // R4.2g: each layer starts at the bottom of its own range.  Built here rather than lazily so `admit`
    // stays allocation-free on the token path.
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    ensure_exl3_la_dma_hooks();
    cache_arena_table().add(this, base_, want);
#endif
    return true;
}

bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert,
                             std::string& err) {
    if (slot_bytes.empty()) { err = "ExpertCache: no slots"; return false; }
    int64_t mx = 0;
    std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
    for (size_t i = 0; i < slot_bytes.size(); ++i) {
        // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it (and the
        // SLENDER_MMQ_DIRECT guard after each blob, 0 by default)
        off[i + 1] = off[i] + (uint64_t) slot_stride(slot_bytes[i], guard_req_);
        mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
    }
    // one allocation of the summed size, through the uniform path's checks: n "slots" of 1 byte
    if (!open((int64_t) off.back(), n_layers, n_expert, 1, err)) return false;
    slots_ = (int64_t) slot_bytes.size();
    live_slots_ = slots_;
    blob_ = mx;
    off_ = std::move(off);
    guard_ = guard_req_;
#if defined(SLENDER_USE_HIP)
    if (!ensure_blocking_staging((std::size_t) blob_, err)) {
        close();
        return false;
    }
#endif
    // #369: each layer's cursor at the bottom of its own range, as open() seeds it - open() above ran on byte-sized
    // "slots", so its seeds are not slot indices
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

namespace {
bool flush_queued_refill(const ExpertCache* cache, bool wait_prev, std::string& err, bool destroy_events = false,
                         bool sync_stream = false);
}  // namespace

void ExpertCache::close() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    cache_arena_table().remove(this);
#endif
    // Flush any queued refill copies and destroy per-cache batch events before freeing the arena.
    {
        std::string ignored;
        (void) flush_queued_refill(this, false, ignored, /*destroy_events=*/true);
    }
#if defined(SLENDER_USE_HIP)
    if (blocking_staging_) (void) cudaFreeHost(blocking_staging_);
    blocking_staging_ = nullptr;
    blocking_staging_bytes_ = 0;
#endif
    off_.clear();
    guard_ = 0;
    if (!segs_.empty()) {
        release_segmented();
    } else if (vmm_) {
        vmm_.reset();   // unmaps and frees every chunk it still holds
        base_ = nullptr;
    } else if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
    residency_.clear();
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    sealed_ = false;
    slru_usable_ = 0;
    slru_core_slots_ = 0;
    slru_tail_slots_ = 0;
    slru_frac_ = 0.0;
    slot_recency_.clear();
    layer_next_.clear();
}

void ExpertCache::configure_slru(int64_t usable_slots, double recency_frac) {
    const int64_t usable = std::clamp<int64_t>(usable_slots, 0, live_slots_);
    slru_usable_ = usable;
    slot_recency_.clear();
    slru_core_slots_ = usable;
    slru_tail_slots_ = 0;
    slru_frac_ = 0.0;
    if (sealed_ || usable < 2 || slots_ <= 0 || !std::isfinite(recency_frac) || recency_frac <= 0.0) return;
    const double clamped = std::clamp(recency_frac, 0.0, 0.30);
    const int64_t tail = std::clamp<int64_t>((int64_t) std::llround((double) usable * clamped), 1, usable - 1);
    slru_tail_slots_ = tail;
    slru_core_slots_ = usable - tail;
    slru_frac_ = (double) tail / (double) usable;
    slot_recency_.assign((size_t) slots_, (uint8_t) 0);
    for (int64_t s = slru_core_slots_; s < slru_core_slots_ + slru_tail_slots_; ++s)
        slot_recency_[(size_t) s] = 1;
}

void ExpertCache::clamp_slru_usable(int64_t max_usable) {
    const int64_t next_usable = std::clamp<int64_t>(max_usable, 0, live_slots_);
    if (next_usable >= slru_usable_) return;
    slru_usable_ = next_usable;
    if (slot_recency_.empty()) {
        slru_core_slots_ = slru_usable_;
        slru_tail_slots_ = 0;
        slru_frac_ = 0.0;
        return;
    }
    for (int64_t s = slru_usable_; s < (int64_t) slot_recency_.size(); ++s)
        slot_recency_[(size_t) s] = 0;
    int64_t tail = 0;
    for (int64_t s = 0; s < slru_usable_ && s < (int64_t) slot_recency_.size(); ++s)
        tail += slot_recency_[(size_t) s] != 0 ? 1 : 0;
    slru_tail_slots_ = tail;
    slru_core_slots_ = slru_usable_ - tail;
    slru_frac_ = slru_usable_ > 0 ? (double) tail / (double) slru_usable_ : 0.0;
    if (slru_tail_slots_ == 0) slot_recency_.clear();
}

bool ExpertCache::swap_slot_segments(int32_t slot_a, int32_t slot_b) {
    if (slot_recency_.empty() || slot_a < 0 || slot_b < 0 ||
        slot_a >= live_slots_ || slot_b >= live_slots_ ||
        slot_a >= slru_usable_ || slot_b >= slru_usable_ ||
        (size_t) slot_a >= slot_recency_.size() || (size_t) slot_b >= slot_recency_.size())
        return false;
    if (slot_recency_[(size_t) slot_a] == slot_recency_[(size_t) slot_b]) return false;
    std::swap(slot_recency_[(size_t) slot_a], slot_recency_[(size_t) slot_b]);
    return true;
}

/// R4.2g.  Layer `l` owns `[l*q, (l+1)*q)` with `q = slots_ / n_layers_`; the LAST layer takes whatever is
/// left over, so the ranges always cover `0..slots_` exactly and no slot is orphaned by the division.
void ExpertCache::layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const {
    lo = 0;
    hi = 0;
    if (n_layers_ <= 0 || slots_ <= 0 || layer < 0 || layer >= n_layers_) return;
    const int64_t q = slots_ / n_layers_;
    lo = layer * q;
    hi = (layer == n_layers_ - 1) ? slots_ : (layer + 1) * q;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    return residency_[(size_t) (layer * n_expert_ + expert)];
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (sealed_) return kNotResident;   // SLENDER_EXPERT_NIBBLE: nothing is admitted (and so filled) after the startup fill
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) (layer * n_expert_ + expert);
    if (residency_[at] != kNotResident) return residency_[at];
    // R4.2g: THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
    // than one counter shared by all 48 - which is what confined the measured hit rate to 2.97%.
    if (per_layer_) {
        if (layer_next_.empty()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        if ((int64_t) layer_next_[(size_t) layer] >= hi) return kNotResident;   // this layer's quota is full
        residency_[at] = layer_next_[(size_t) layer]++;
        ++admitted_;
        return residency_[at];
    }
    if (next_free_ >= slots_) return kNotResident;   // full: no eviction, deliberately - see the header
    residency_[at] = (int32_t) next_free_;
    return (int32_t) next_free_++;
}

uint8_t* ExpertCache::device_slot(int32_t slot) {
    if (slot < 0 || slot >= slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

const uint8_t* ExpertCache::device_slot(int32_t slot) const {
    if (slot < 0 || slot >= slots_) return nullptr;
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

std::vector<std::pair<uint64_t, int64_t>> ExpertCache::slot_tier_counts() const {
    std::vector<std::pair<uint64_t, int64_t>> out;
    if (base_ == nullptr || live_slots_ <= 0) return out;
    if (off_.empty()) {
        out.emplace_back((uint64_t) blob_, live_slots_);
        return out;
    }
    for (int64_t s = 0; s < live_slots_; ++s) {
        const uint64_t room = off_[(size_t) s + 1] - off_[(size_t) s];
        bool found = false;
        for (auto& kv : out) {
            if (kv.first == room) { ++kv.second; found = true; break; }
        }
        if (!found) out.emplace_back(room, 1);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    return out;
}

bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
    if (sealed_) sealed_write("fill_slot", slot);
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot: slot " + std::to_string(slot) + " is outside 0.." +
              std::to_string(slots_ - 1);
        return false;
    }
    const uint64_t room = slot_room(slot);
    if (bytes > 0 && (uint64_t) bytes > room) {
        err = "ExpertCache::fill_slot: blob (" + std::to_string(bytes) + " B) exceeds slot " +
              std::to_string(slot) + " room (" + std::to_string(room) + " B)";
        return false;
    }
    const size_t n = (size_t) (bytes > 0 ? (uint64_t) bytes : room);
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot: the host blob is null";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice,
                                          (cudaStream_t) stream);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot: ") + cudaGetErrorString(e);
        return false;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (slender::kernels::exl3_la_enabled() && host_blob_needs_exl3_la(host_blob, n)) {
        cache_arena_table().any_exl3_la.store(true, std::memory_order_release);
        if (!slender::kernels::exl3_la_repack_blob_inplace_gpu(dst, n, stream)) {
            err = "ExpertCache::fill_slot: EXL3-LA GPU repack failed";
            return false;
        }
    }
#endif
    ++fills_;
    return true;
}

void ExpertCache::note_external_fills(int64_t n) {
    const bool first_startup_fill = (fills_ == 0 && n > 0);
    fills_ += n;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (!first_startup_fill || base_ == nullptr || live_slots_ <= 0 || !slender::kernels::exl3_la_enabled()) return;
    // Fast 64-byte probe on slot 0 to skip non-EXL3 caches (0.00 ms overhead on Q4_K / IQ4_XS).
    slender::kernels::Exl3ExpertHeader h0{};
    if (cudaMemcpy(&h0, device_slot(0), sizeof(h0), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (h0.magic[0] != 'E' || h0.magic[1] != 'X' || h0.magic[2] != 'L' || h0.magic[3] != '3' ||
        h0.version != slender::kernels::kExl3HeaderVersion ||
        (h0.flags & slender::kernels::kExl3FlagLaneAligned) != 0u) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = slender::kernels::exl3_la_repack_cache_slots_gpu(
        base_, slot_offsets(), blob_, live_slots_, nullptr);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ok) {
        cache_arena_table().any_exl3_la.store(true, std::memory_order_release);
        const double gib = static_cast<double>(bytes()) / 1073741824.0;
        const double gbps = (ms > 0.0) ? (static_cast<double>(bytes()) / 1e9) / (ms * 1e-3) : 0.0;
        std::fprintf(stderr, "slenderengine: EXL3-LA repacked %lld slots (%.2f GiB) IN PLACE in %.1f ms (%.1f GB/s)\n",
                     (long long) live_slots_, gib, ms, gbps);
    }
#endif
}

namespace {

// SLENDER_REFILL_DMA_BATCH (default 2 on CUDA 13.4+, 1 on CUDA 13.0-13.3, 0 on HIP / CUDA < 13; falls back to
// SLENDER_DMA_BATCH when set): batches ExpertCache::fill_slot_queued() uploads into up to 128-blob
// cudaMemcpyBatchAsync submissions via slender::core::copy_blobs() on a dedicated cudaStreamNonBlocking stream.
int refill_dma_batch_mode() {
    static const int mode = [] {
        const char* v = std::getenv("SLENDER_REFILL_DMA_BATCH");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_DMA_BATCH");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13040
        return 2;
#elif !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        return 1;
#else
        return 0;
#endif
    }();
    return mode;
}

struct QueuedRefillBatch {
    static constexpr size_t kCap = 128;
    void* dst[kCap]{};
    const void* src[kCap]{};
    size_t bytes[kCap]{};
    size_t n = 0;
    cudaStream_t stream = nullptr;   // dedicated cudaStreamNonBlocking refill stream (CUDA 13 forbids NULL stream in BatchAsync)
    cudaEvent_t pre_ev = nullptr;    // orders refill stream after prior legacy stream-0 work
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool ev_live[2] = {false, false};
    bool ordered = false;
    bool dirty = false;
    int cur = 0;
    int dev = -1;
};

struct QueuedRefillRegistry {
    std::mutex mu;
    std::unordered_map<const ExpertCache*, QueuedRefillBatch> map;
};

QueuedRefillRegistry& queued_refill_registry() {
    static QueuedRefillRegistry reg;
    return reg;
}

void destroy_refill_resources(int dev, int dev_cur, cudaStream_t stream, cudaEvent_t pre_ev, cudaEvent_t ev0,
                              cudaEvent_t ev1, bool need_sync) {
    const bool switch_dev = (dev >= 0 && dev != dev_cur);
    if (switch_dev) (void) cudaSetDevice(dev);
    if (need_sync && stream != nullptr) (void) cudaStreamSynchronize(stream);
    if (ev0 != nullptr) (void) cudaEventDestroy(ev0);
    if (ev1 != nullptr) (void) cudaEventDestroy(ev1);
    if (pre_ev != nullptr) (void) cudaEventDestroy(pre_ev);
    if (stream != nullptr) (void) cudaStreamDestroy(stream);
    if (switch_dev) (void) cudaSetDevice(dev_cur);
    (void) cudaGetLastError();
}

// Acquire/create the dedicated non-blocking refill stream for `cache` on `dev_cur` and return whether legacy-stream
// ordering must be recorded before the next submission.
void acquire_refill_stream(const ExpertCache* cache, int dev_cur, cudaStream_t& out_stream, cudaEvent_t& out_pre_ev,
                           bool& out_need_order) {
    cudaStream_t old_stream = nullptr;
    cudaEvent_t old_pre = nullptr, old_ev0 = nullptr, old_ev1 = nullptr;
    int old_dev = -1;
    bool old_dirty = false;
    {
        QueuedRefillRegistry& reg = queued_refill_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        QueuedRefillBatch& qb = reg.map[cache];
        if (qb.dev >= 0 && qb.dev != dev_cur) {
            old_stream = qb.stream; old_pre = qb.pre_ev; old_ev0 = qb.ev[0]; old_ev1 = qb.ev[1];
            old_dev = qb.dev; old_dirty = qb.dirty;
            qb.stream = nullptr; qb.pre_ev = nullptr; qb.ev[0] = qb.ev[1] = nullptr;
            qb.ev_live[0] = qb.ev_live[1] = false; qb.ordered = false; qb.dirty = false;
            qb.dev = dev_cur;
        } else if (qb.dev < 0) {
            qb.dev = dev_cur;
        }
        if (qb.stream == nullptr) {
            if (cudaStreamCreateWithFlags(&qb.stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                qb.stream = nullptr;
            }
        }
        if (qb.stream != nullptr && qb.pre_ev == nullptr) {
            if (cudaEventCreateWithFlags(&qb.pre_ev, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                qb.pre_ev = nullptr;
            }
        }
        out_stream = qb.stream;
        out_pre_ev = qb.pre_ev;
        out_need_order = (qb.stream != nullptr && qb.pre_ev != nullptr && !qb.ordered);
        if (out_need_order) qb.ordered = true;
        qb.dirty = true;
    }
    if (old_stream != nullptr || old_pre != nullptr || old_ev0 != nullptr || old_ev1 != nullptr)
        destroy_refill_resources(old_dev, dev_cur, old_stream, old_pre, old_ev0, old_ev1, old_dirty);
}

// Flush pending queued fills for `cache` on its dedicated non-blocking refill stream via copy_blobs().
// When `wait_prev` is true (mid-refill 128-blob flush), double-buffers completion events so the batch
// from 2 flushes ago (256 slots) is guaranteed complete before returning — preserving FileExpertSource's
// kStageSeq = 256 rolling stage-buffer lifetime even when note_async_read() runs per call.
bool flush_queued_refill(const ExpertCache* cache, bool wait_prev, std::string& err, bool destroy_events,
                         bool sync_stream) {
    QueuedRefillBatch local;
    bool need_order = false;
    bool was_dirty = false;
    int dev_cur = 0;
    (void) cudaGetDevice(&dev_cur);
    const int batch_mode = refill_dma_batch_mode();
    {
        QueuedRefillRegistry& reg = queued_refill_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.map.find(cache);
        if (it == reg.map.end()) return true;
        QueuedRefillBatch& qb = it->second;
        if (qb.n > 0) {
            local.n = qb.n;
            for (size_t i = 0; i < qb.n; ++i) {
                local.dst[i] = qb.dst[i];
                local.src[i] = qb.src[i];
                local.bytes[i] = qb.bytes[i];
            }
            qb.n = 0;
            if (qb.dev < 0) qb.dev = dev_cur;
            if (qb.stream == nullptr && qb.dev == dev_cur) {
                if (cudaStreamCreateWithFlags(&qb.stream, cudaStreamNonBlocking) != cudaSuccess) {
                    (void) cudaGetLastError();
                    qb.stream = nullptr;
                }
            }
            if (qb.stream != nullptr && qb.pre_ev == nullptr && qb.dev == dev_cur) {
                if (cudaEventCreateWithFlags(&qb.pre_ev, cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    qb.pre_ev = nullptr;
                }
            }
            if (qb.stream != nullptr && qb.pre_ev != nullptr && !qb.ordered) {
                need_order = true;
                qb.ordered = true;
            }
            qb.dirty = true;
        }
        local.stream = qb.stream;
        local.pre_ev = qb.pre_ev;
        local.dev = qb.dev;
        was_dirty = qb.dirty;
        if (destroy_events) {
            local.ev[0] = qb.ev[0];
            local.ev[1] = qb.ev[1];
            reg.map.erase(it);
        } else if (sync_stream) {
            qb.ordered = false;
            qb.dirty = false;
            qb.ev_live[0] = false;
            qb.ev_live[1] = false;
        }
    }
    const bool switch_dev = (local.dev >= 0 && local.dev != dev_cur);
    if (local.n > 0) {
        if (switch_dev) (void) cudaSetDevice(local.dev);
        if (need_order && local.stream != nullptr && local.pre_ev != nullptr) {
            if (cudaEventRecord(local.pre_ev, (cudaStream_t) 0) == cudaSuccess)
                (void) cudaStreamWaitEvent(local.stream, local.pre_ev, 0);
            else (void) cudaGetLastError();
        }
        const cudaError_t e = copy_blobs(local.dst, local.src, local.bytes, local.n, local.stream, batch_mode);
        if (switch_dev) (void) cudaSetDevice(dev_cur);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(e);
            if (destroy_events)
                destroy_refill_resources(local.dev, dev_cur, local.stream, local.pre_ev, local.ev[0], local.ev[1], false);
            return false;
        }
        (void) cudaGetLastError();
    }
    if (destroy_events) {
        destroy_refill_resources(local.dev, dev_cur, local.stream, local.pre_ev, local.ev[0], local.ev[1],
                                 was_dirty || local.n > 0);
        return true;
    }
    if (sync_stream) {
        if (was_dirty || local.n > 0) {
            if (switch_dev) (void) cudaSetDevice(local.dev);
            const cudaError_t se = cudaStreamSynchronize(local.stream);
            if (switch_dev) (void) cudaSetDevice(dev_cur);
            if (se != cudaSuccess) {
                err = std::string("ExpertCache::sync_queued: ") + cudaGetErrorString(se);
                return false;
            }
        }
        return true;
    }
    if (local.n > 0 && wait_prev) {
        cudaEvent_t rec_ev = nullptr;
        cudaEvent_t wait_ev = nullptr;
        cudaStream_t rec_stream = local.stream;
        {
            QueuedRefillRegistry& reg = queued_refill_registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            auto it = reg.map.find(cache);
            if (it != reg.map.end()) {
                QueuedRefillBatch& qb = it->second;
                if (qb.ev[qb.cur] == nullptr) {
                    if (switch_dev) (void) cudaSetDevice(local.dev);
                    if (cudaEventCreateWithFlags(&qb.ev[qb.cur], cudaEventDisableTiming) != cudaSuccess) {
                        (void) cudaGetLastError();
                        qb.ev[qb.cur] = nullptr;
                    }
                    if (switch_dev) (void) cudaSetDevice(dev_cur);
                }
                rec_ev = qb.ev[qb.cur];
                if (rec_ev != nullptr) {
                    qb.ev_live[qb.cur] = true;
                    qb.cur ^= 1;
                    if (qb.ev_live[qb.cur] && qb.ev[qb.cur] != nullptr) {
                        wait_ev = qb.ev[qb.cur];
                        qb.ev_live[qb.cur] = false;
                    }
                }
            }
        }
        if (rec_ev != nullptr) {
            if (switch_dev) (void) cudaSetDevice(local.dev);
            if (cudaEventRecord(rec_ev, rec_stream) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaStreamSynchronize(rec_stream);
            } else if (wait_ev != nullptr) {
                const cudaError_t we = cudaEventSynchronize(wait_ev);
                if (switch_dev) (void) cudaSetDevice(dev_cur);
                if (we != cudaSuccess) {
                    err = std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(we);
                    return false;
                }
                return true;
            }
            if (switch_dev) (void) cudaSetDevice(dev_cur);
        } else {
            if (switch_dev) (void) cudaSetDevice(local.dev);
            (void) cudaStreamSynchronize(rec_stream);
            if (switch_dev) (void) cudaSetDevice(dev_cur);
        }
    } else if (!wait_prev) {
        QueuedRefillRegistry& reg = queued_refill_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.map.find(cache);
        if (it != reg.map.end()) {
            it->second.ev_live[0] = false;
            it->second.ev_live[1] = false;
        }
    }
    return true;
}

}  // namespace

bool ExpertCache::fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    if (sealed_) sealed_write("fill_slot_blocking", slot);
    if (!flush_queued_refill(this, false, err, /*destroy_events=*/false, /*sync_stream=*/true)) return false;
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot_blocking: slot outside the arena";
        return false;
    }
    const uint64_t room = slot_room(slot);
    if (bytes > 0 && (uint64_t) bytes > room) {
        err = "ExpertCache::fill_slot_blocking: blob (" + std::to_string(bytes) + " B) exceeds slot " +
              std::to_string(slot) + " room (" + std::to_string(room) + " B)";
        return false;
    }
    const size_t n = (size_t) (bytes > 0 ? (uint64_t) bytes : room);
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot_blocking: the host blob is null";
        return false;
    }
#if defined(SLENDER_USE_HIP)
    // Pillar A02: skip blocking_staging_ double-memcpy when the source blob is already pinned
    // (registered/page-locked host memory). Check both endpoints to guard partial-pin boundaries.
    bool already_pinned = false;
    if (n > 0) {
        hipPointerAttribute_t a0{}, a1{};
        if (hipPointerGetAttributes(&a0, host_blob) == hipSuccess && a0.type == hipMemoryTypeHost) {
            if (n == 1 ||
                (hipPointerGetAttributes(&a1, host_blob + n - 1) == hipSuccess && a1.type == hipMemoryTypeHost)) {
                already_pinned = true;
            } else {
                (void) hipGetLastError();
            }
        } else {
            (void) hipGetLastError();
        }
    }
    cudaError_t e = cudaSuccess;
    if (already_pinned) {
        e = cudaMemcpy(dst, host_blob, n, cudaMemcpyHostToDevice);
    } else {
        // Bound HIP's pageable-source staging to one expert instead of repeatedly
        // registering regions of the mmap. The blocking copy completes before reuse.
        if (!blocking_staging_ || n > blocking_staging_bytes_) {
            err = "ExpertCache::fill_slot_blocking: HIP staging buffer is too small";
            return false;
        }
        std::memcpy(blocking_staging_, host_blob, n);
        e = cudaMemcpy(dst, blocking_staging_, n, cudaMemcpyHostToDevice);
    }
#else
    const cudaError_t e = cudaMemcpy(dst, host_blob, n, cudaMemcpyHostToDevice);
#endif
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot_blocking: ") + cudaGetErrorString(e);
        return false;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (slender::kernels::exl3_la_enabled() && host_blob_needs_exl3_la(host_blob, n)) {
        cache_arena_table().any_exl3_la.store(true, std::memory_order_release);
        if (!slender::kernels::exl3_la_repack_blob_inplace_gpu(dst, n, nullptr) ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            err = "ExpertCache::fill_slot_blocking: EXL3-LA GPU repack failed";
            return false;
        }
    }
#endif
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    if (sealed_) sealed_write("fill_slot_queued", slot);
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || host_blob == nullptr) {
        err = dst == nullptr ? "ExpertCache::fill_slot_queued: slot outside the arena"
                             : "ExpertCache::fill_slot_queued: the host blob is null";
        return false;
    }
    const uint64_t room = slot_room(slot);
    if (bytes > 0 && (uint64_t) bytes > room) {
        err = "ExpertCache::fill_slot_queued: blob (" + std::to_string(bytes) + " B) exceeds slot " +
              std::to_string(slot) + " room (" + std::to_string(room) + " B)";
        return false;
    }
    const size_t n = (size_t) (bytes > 0 ? (uint64_t) bytes : room);
    int dev_cur = 0;
    (void) cudaGetDevice(&dev_cur);
    if (refill_dma_batch_mode() != 0) {
        bool need_flush_before = false;
        bool need_sync_before = false;
        {
            QueuedRefillRegistry& reg = queued_refill_registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            QueuedRefillBatch& qb = reg.map[this];
            if (qb.dev >= 0 && qb.dev != dev_cur) {
                need_flush_before = true;
                need_sync_before = true;
            } else {
                for (size_t i = 0; i < qb.n; ++i) {
                    if (qb.dst[i] == dst) { need_flush_before = true; break; }
                }
            }
        }
        if (need_flush_before && !flush_queued_refill(this, false, err, /*destroy_events=*/false, need_sync_before))
            return false;
        if (need_sync_before) {
            cudaStream_t dummy_s = nullptr;
            cudaEvent_t dummy_e = nullptr;
            bool dummy_o = false;
            acquire_refill_stream(this, dev_cur, dummy_s, dummy_e, dummy_o);
        }
        bool need_flush_after = false;
        {
            QueuedRefillRegistry& reg = queued_refill_registry();
            std::lock_guard<std::mutex> lk(reg.mu);
            QueuedRefillBatch& qb = reg.map[this];
            if (qb.dev < 0) qb.dev = dev_cur;
            qb.dst[qb.n] = dst;
            qb.src[qb.n] = host_blob;
            qb.bytes[qb.n] = n;
            ++qb.n;
            need_flush_after = (qb.n >= QueuedRefillBatch::kCap);
        }
        ++fills_;
        if (need_flush_after && !flush_queued_refill(this, true, err)) return false;
        return true;
    }
    cudaStream_t stream = nullptr;
    cudaEvent_t pre_ev = nullptr;
    bool need_order = false;
    acquire_refill_stream(this, dev_cur, stream, pre_ev, need_order);
    if (need_order && stream != nullptr && pre_ev != nullptr) {
        if (cudaEventRecord(pre_ev, (cudaStream_t) 0) == cudaSuccess)
            (void) cudaStreamWaitEvent(stream, pre_ev, 0);
        else (void) cudaGetLastError();
    }
    const cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(e);
        return false;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (slender::kernels::exl3_la_enabled() && host_blob_needs_exl3_la(host_blob, n)) {
        cache_arena_table().any_exl3_la.store(true, std::memory_order_release);
        if (!slender::kernels::exl3_la_repack_blob_inplace_gpu(dst, n, stream)) {
            err = "ExpertCache::fill_slot_queued: EXL3-LA GPU repack failed";
            return false;
        }
    }
#endif
    ++fills_;
    return true;
}

bool ExpertCache::fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err) {
    if (sealed_) sealed_write("fill_slot_queued_parts", slot);
    if (!flush_queued_refill(this, false, err)) return false;
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || parts == nullptr || n <= 0) {
        err = "ExpertCache::fill_slot_queued_parts: slot outside the arena or no pieces";
        return false;
    }
    const uint64_t room = slot_room(slot);
    uint64_t total = 0;
    for (int i = 0; i < n; ++i) {
        if (parts[i].at > room || parts[i].n > room - parts[i].at) {
            err = "ExpertCache::fill_slot_queued_parts: a piece exceeds the slot room";
            return false;
        }
        total += parts[i].n;
    }
    if (total > room) {
        err = "ExpertCache::fill_slot_queued_parts: the pieces are larger than a slot";
        return false;
    }
    int dev_cur = 0;
    (void) cudaGetDevice(&dev_cur);
    cudaStream_t stream = nullptr;
    cudaEvent_t pre_ev = nullptr;
    bool need_order = false;
    acquire_refill_stream(this, dev_cur, stream, pre_ev, need_order);
    if (need_order && stream != nullptr && pre_ev != nullptr) {
        if (cudaEventRecord(pre_ev, (cudaStream_t) 0) == cudaSuccess)
            (void) cudaStreamWaitEvent(stream, pre_ev, 0);
        else (void) cudaGetLastError();
    }
    for (int i = 0; i < n; ++i) {
        const cudaError_t e = cudaMemcpyAsync(dst + parts[i].at, parts[i].p, (size_t) parts[i].n, cudaMemcpyHostToDevice,
                                              stream);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache::fill_slot_queued_parts: ") + cudaGetErrorString(e);
            return false;
        }
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (slender::kernels::exl3_la_enabled() && parts[0].at == 0 &&
        parts[0].n >= sizeof(slender::kernels::Exl3ExpertHeader)) {
        slender::kernels::Exl3ExpertHeader hdr{};
        std::memcpy(&hdr, parts[0].p, sizeof(hdr));
        if (hdr.magic[0] == 'E' && hdr.magic[1] == 'X' && hdr.magic[2] == 'L' && hdr.magic[3] == '3' &&
            hdr.version == slender::kernels::kExl3HeaderVersion &&
            (hdr.flags & slender::kernels::kExl3FlagLaneAligned) == 0u &&
            static_cast<uint64_t>(hdr.total_bytes) <= total) {
            cache_arena_table().any_exl3_la.store(true, std::memory_order_release);
            if (!slender::kernels::exl3_la_repack_blob_inplace_gpu(dst, static_cast<size_t>(total), stream)) {
                err = "ExpertCache::fill_slot_queued_parts: EXL3-LA GPU repack failed";
                return false;
            }
        }
    }
#endif
    ++fills_;
    return true;
}

bool ExpertCache::sync_queued(std::string& err) {
    return flush_queued_refill(this, false, err, /*destroy_events=*/false, /*sync_stream=*/true);
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
    if (!flush_queued_refill(this, false, err, /*destroy_events=*/false, /*sync_stream=*/true)) return false;
    const uint8_t* src = device_slot(slot);
    if (src == nullptr) {
        err = "ExpertCache::verify_slot: slot outside the arena";
        return false;
    }
    const uint64_t room = slot_room(slot);
    if (bytes > 0 && (uint64_t) bytes > room) {
        err = "ExpertCache::verify_slot: requested bytes (" + std::to_string(bytes) + ") exceed slot " +
              std::to_string(slot) + " room (" + std::to_string(room) + " B)";
        return false;
    }
    const int64_t nb = (int64_t) (bytes > 0 ? (uint64_t) bytes : room);
    // `cudaMemcpy` and not `cudaMemcpyAsync`: this is a startup check, and a check that can be read before it
    // has happened is not a check.  It also synchronises the fills queued before it, which is what makes the
    // comparison meaningful.
    std::vector<uint8_t> got((size_t) nb);
    const cudaError_t e = cudaMemcpy(got.data(), src, (size_t) nb, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("ExpertCache::verify_slot: ") + cudaGetErrorString(e);
        return false;
    }
    const uint8_t* expected_ptr = host_blob;
    std::vector<uint8_t> expected_la;
    {
        slender::kernels::Exl3ExpertHeader got_hdr{}, host_hdr{};
        if (slender::kernels::exl3_la_is_valid_blob_header(got.data(), (size_t) nb, &got_hdr) &&
            slender::kernels::exl3_la_is_valid_blob_header(host_blob, (size_t) nb, &host_hdr) &&
            (got_hdr.flags & slender::kernels::kExl3FlagLaneAligned) != 0u &&
            (host_hdr.flags & slender::kernels::kExl3FlagLaneAligned) == 0u) {
            expected_la.resize((size_t) nb);
            if (!slender::kernels::exl3_la_repack_blob_cpu(host_blob, expected_la.data(), (size_t) nb)) {
                err = "ExpertCache::verify_slot: CPU EXL3-LA reference repack failed";
                return false;
            }
            expected_ptr = expected_la.data();
        }
    }
    if (std::memcmp(got.data(), expected_ptr, (size_t) nb) != 0) {
        size_t first = 0;
        while (first < (size_t) nb && got[first] == expected_ptr[first]) ++first;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %lld)",
                      (int) slot, (unsigned long long) first, (long long) nb);
        err = buf;
        return false;
    }
    return true;
}

void pick_mixed_adaptive_swaps(std::vector<MixedAdaptCand>& cands, std::vector<MixedAdaptVict>& victs,
                               float eff_min_gain, bool complement_ram, std::vector<MixedAdaptSwap>& out_swaps) {
    if (cands.empty() || victs.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const MixedAdaptCand& a, const MixedAdaptCand& b) {
        if (a.u != b.u) return a.u > b.u;
        if (a.rank != b.rank) return a.rank < b.rank;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    // Bucket resident victims by fixed physical slot_room, sorted ascending by slot_room (smallest tier first).
    struct RoomBucket {
        uint64_t room = 0;
        uint64_t min_nonram_blob = UINT64_MAX;
        bool any_ram_copy = false;
        std::vector<size_t> idxs;
        size_t head = 0;       // first unused entry
        size_t ram_head = 0;   // first unused entry with has_ram_copy == true
    };
    std::vector<RoomBucket> buckets;
    for (size_t i = 0; i < victs.size(); ++i) {
        const uint64_t rm = victs[i].slot_room;
        if (rm == 0) continue;
        size_t bi = buckets.size();
        for (size_t k = 0; k < buckets.size(); ++k) {
            if (buckets[k].room == rm) { bi = k; break; }
        }
        if (bi == buckets.size()) buckets.push_back({rm, UINT64_MAX, false, {}, 0, 0});
        buckets[bi].idxs.push_back(i);
        if (victs[i].has_ram_copy) buckets[bi].any_ram_copy = true;
        else if (victs[i].blob_bytes < buckets[bi].min_nonram_blob) buckets[bi].min_nonram_blob = victs[i].blob_bytes;
    }
    std::sort(buckets.begin(), buckets.end(), [](const RoomBucket& a, const RoomBucket& b) {
        return a.room < b.room;
    });
    for (RoomBucket& b : buckets) {
        std::sort(b.idxs.begin(), b.idxs.end(), [&](size_t ia, size_t ib) {
            const MixedAdaptVict& a = victs[ia];
            const MixedAdaptVict& bb = victs[ib];
            if (a.u != bb.u) return a.u < bb.u;
            if (a.rank != bb.rank) return a.rank > bb.rank;
            if (a.layer != bb.layer) return a.layer > bb.layer;
            return a.expert > bb.expert;
        });
    }
    std::vector<uint8_t> vict_used(victs.size(), 0);
    std::vector<uint8_t> cand_used(cands.size(), 0);

    auto try_bucket = [&](size_t ci, RoomBucket& b) -> bool {
        const MixedAdaptCand& c = cands[ci];
        if (b.room < c.req_room) return false;
        const bool ram_only = complement_ram && b.min_nonram_blob > c.blob_bytes;
        if (ram_only) {
            if (!b.any_ram_copy) return false;
            while (b.ram_head < b.idxs.size() &&
                   (vict_used[b.idxs[b.ram_head]] || !victs[b.idxs[b.ram_head]].has_ram_copy)) {
                ++b.ram_head;
            }
            if (b.ram_head >= b.idxs.size()) return false;
            const size_t vi = b.idxs[b.ram_head];
            const MixedAdaptVict& v = victs[vi];
            if (c.u < v.u + eff_min_gain) return false;
            vict_used[vi] = 1;
            cand_used[ci] = 1;
            out_swaps.push_back({c.u - v.u, c.layer, c.expert, v.expert, v.layer});
            ++b.ram_head;
            return true;
        }
        while (b.head < b.idxs.size() && vict_used[b.idxs[b.head]]) ++b.head;
        for (size_t pos = b.head; pos < b.idxs.size(); ++pos) {
            const size_t vi = b.idxs[pos];
            if (vict_used[vi]) continue;
            const MixedAdaptVict& v = victs[vi];
            if (c.u < v.u + eff_min_gain) return false;   // sorted by ascending v.u: no colder victim left in bucket
            if (complement_ram && !v.has_ram_copy && v.blob_bytes != c.blob_bytes) continue;
            vict_used[vi] = 1;
            cand_used[ci] = 1;
            out_swaps.push_back({c.u - v.u, c.layer, c.expert, v.expert, v.layer});
            return true;
        }
        return false;
    };

    // Pass 1: exact-size tier match first (Q5_K -> Q5_K, IQ4_XS -> IQ4_XS, IQ3_S -> IQ3_S).
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        for (RoomBucket& b : buckets) {
            if (b.room == cands[ci].req_room) {
                (void) try_bucket(ci, b);
                break;
            }
        }
    }
    // Pass 2: hierarchical upward fallback into leftover cold larger-capacity slots (smallest fitting tier first).
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (cand_used[ci]) continue;
        for (RoomBucket& b : buckets) {
            if (b.room <= cands[ci].req_room) continue;
            if (try_bucket(ci, b)) break;
        }
    }
}

void match_fetch_victims_hierarchical(const float* cand_u, const uint64_t* cand_req, int n_cand,
                                      const int32_t* vict_e, const float* vict_u, const uint64_t* vict_room, int n_vict,
                                      float fetch_margin, int32_t* out_vict_e) {
    if (n_cand <= 0 || out_vict_e == nullptr) return;
    for (int i = 0; i < n_cand; ++i) out_vict_e[i] = -1;
    if (n_vict <= 0 || cand_u == nullptr || cand_req == nullptr ||
        vict_e == nullptr || vict_u == nullptr || vict_room == nullptr)
        return;

    uint8_t vused_stack[512];
    std::vector<uint8_t> vused_heap;
    uint8_t* vused = vused_stack;
    if (n_vict <= 512) {
        std::memset(vused_stack, 0, (size_t) n_vict);
    } else {
        vused_heap.assign((size_t) n_vict, 0);
        vused = vused_heap.data();
    }

    // Pass 1: exact-size tier match (`vict_room[j] == cand_req[i]`), coldest eligible victim.
    for (int i = 0; i < n_cand; ++i) {
        const float cu = cand_u[i];
        const uint64_t req = cand_req[i];
        int best_j = -1;
        for (int j = 0; j < n_vict; ++j) {
            if (vused[(size_t) j] || vict_room[j] != req) continue;
            if (cu < vict_u[j] + fetch_margin) continue;
            if (best_j < 0 || vict_u[j] < vict_u[best_j]) best_j = j;
        }
        if (best_j >= 0) {
            vused[(size_t) best_j] = 1;
            out_vict_e[i] = vict_e[best_j];
        }
    }

    // Pass 2: hierarchical upward fallback (`vict_room[j] > cand_req[i]`), smallest fitting room first, then coldest.
    for (int i = 0; i < n_cand; ++i) {
        if (out_vict_e[i] >= 0) continue;
        const float cu = cand_u[i];
        const uint64_t req = cand_req[i];
        int best_j = -1;
        for (int j = 0; j < n_vict; ++j) {
            if (vused[(size_t) j] || vict_room[j] <= req) continue;
            if (cu < vict_u[j] + fetch_margin) continue;
            if (best_j < 0 || vict_room[j] < vict_room[best_j] ||
                (vict_room[j] == vict_room[best_j] && vict_u[j] < vict_u[best_j])) {
                best_j = j;
            }
        }
        if (best_j >= 0) {
            vused[(size_t) best_j] = 1;
            out_vict_e[i] = vict_e[best_j];
        }
    }
}

}  // namespace slender::core
