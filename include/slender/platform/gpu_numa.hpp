#pragma once
// include/slender/platform/gpu_numa.hpp - Zero-dependency GPU PCI-to-NUMA discovery and NUMA-local pinned host
// allocation helpers (Linux sysfs + SYS_mbind / first-touch affinity fallback; portable cudaHostAlloc on Windows).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>

#if defined(__linux__)
#  include <sched.h>
#  include <sys/mman.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#endif

#if !defined(SLENDER_GPU_NUMA_CPU_ONLY) && !defined(SLENDER_GPU_METAL)
#  if defined(__CUDACC__) || defined(__HIPCC__) || defined(CUDA_VERSION) || defined(SLENDER_ENABLE_CUDA) || defined(SLENDER_USE_HIP)
#    include <cuda_runtime.h>
#    define SLENDER_GPU_NUMA_HAVE_RUNTIME 1
#  elif defined(__has_include)
#    if __has_include(<cuda_runtime.h>)
#      include <cuda_runtime.h>
#      define SLENDER_GPU_NUMA_HAVE_RUNTIME 1
#    else
#      define SLENDER_GPU_NUMA_HAVE_RUNTIME 0
#    endif
#  else
#    define SLENDER_GPU_NUMA_HAVE_RUNTIME 0
#  endif
#else
#  define SLENDER_GPU_NUMA_HAVE_RUNTIME 0
#endif

namespace slender::platform {

/// Normalize a CUDA PCI bus ID (e.g. "00000000:3B:00.0" or "0000:3b:00.0") to Linux sysfs lowercase
/// "dddd:bb:dd.f" form (e.g. "0000:3b:00.0"). Returns empty string on malformed input.
inline std::string sysfs_pci_bdf(const char* cuda_bdf) {
    if (cuda_bdf == nullptr || cuda_bdf[0] == '\0') return {};
    std::string s(cuda_bdf);
    // Strip leading/trailing whitespace.
    size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first]))) ++first;
    size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1]))) --last;
    s = s.substr(first, last - first);
    if (s.empty()) return {};
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

    const size_t c1 = s.find(':');
    if (c1 == std::string::npos) return {};
    const size_t c2 = s.find(':', c1 + 1);
    if (c2 == std::string::npos) return {};
    const size_t dot = s.find('.', c2 + 1);
    if (dot == std::string::npos) return {};
    if (s.find(':', c2 + 1) != std::string::npos || s.find('.', dot + 1) != std::string::npos) return {};

    std::string dom = s.substr(0, c1);
    std::string bus = s.substr(c1 + 1, c2 - c1 - 1);
    std::string dev = s.substr(c2 + 1, dot - c2 - 1);
    std::string fn  = s.substr(dot + 1);
    if (dom.empty() || bus.size() != 2 || dev.size() != 2 || fn.empty() || fn.size() > 2) return {};

    auto is_hex_str = [](const std::string& v) {
        for (char ch : v) {
            if (!std::isxdigit(static_cast<unsigned char>(ch))) return false;
        }
        return !v.empty();
    };
    if (!is_hex_str(dom) || !is_hex_str(bus) || !is_hex_str(dev) || !is_hex_str(fn)) return {};

    while (dom.size() > 4 && dom[0] == '0') dom.erase(dom.begin());
    while (dom.size() < 4) dom.insert(dom.begin(), '0');
    return dom + ":" + bus + ":" + dev + "." + fn;
}

/// Read `<pci_dir>/<sysfs_bdf>/numa_node`. Accepts raw CUDA or sysfs BDF. Returns -1 when unreadable or < 0.
inline int pci_numa_node_at(const std::string& bdf, const std::string& pci_dir = "/sys/bus/pci/devices") {
    const std::string norm = sysfs_pci_bdf(bdf.c_str());
    if (norm.empty() || pci_dir.empty()) return -1;
    std::ifstream f(pci_dir + "/" + norm + "/numa_node");
    if (!f.is_open()) return -1;
    int node = -1;
    f >> node;
    if (!f || node < 0) return -1;
    return node;
}

/// Parse the first CPU id from `<node_dir>/node<node>/cpulist` (e.g. "18-35,54-71" -> 18). Returns -1 on error.
inline int first_cpu_of_numa_node_at(int node, const std::string& node_dir = "/sys/devices/system/node") {
    if (node < 0 || node_dir.empty()) return -1;
    std::ifstream f(node_dir + "/node" + std::to_string(node) + "/cpulist");
    if (!f.is_open()) return -1;
    std::string line;
    std::getline(f, line);
    size_t i = 0;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i]))) return -1;
    int cpu = 0;
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
        cpu = cpu * 10 + (line[i] - '0');
        ++i;
    }
    return cpu;
}

/// Count online NUMA nodes from `<node_dir>/online` (e.g. "0-1" -> 2, "0,2-3" -> 3), falling back to probing
/// `<node_dir>/node<k>/cpulist` when `online` is absent. Returns 0 when unavailable.
inline int numa_cpu_node_count_at(const std::string& node_dir = "/sys/devices/system/node") {
    if (node_dir.empty()) return 0;
    std::ifstream f(node_dir + "/online");
    if (f.is_open()) {
        std::string line;
        std::getline(f, line);
        int count = 0;
        size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && (std::isspace(static_cast<unsigned char>(line[i])) || line[i] == ',')) ++i;
            if (i >= line.size()) break;
            if (!std::isdigit(static_cast<unsigned char>(line[i]))) break;
            int a = 0;
            while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
                a = a * 10 + (line[i] - '0');
                ++i;
            }
            if (i < line.size() && line[i] == '-') {
                ++i;
                if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i]))) break;
                int b = 0;
                while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
                    b = b * 10 + (line[i] - '0');
                    ++i;
                }
                if (b >= a) count += (b - a + 1);
            } else {
                count += 1;
            }
        }
        if (count > 0) return count;
    }
    int found = 0;
    for (int k = 0; k < 64; ++k) {
        std::ifstream nf(node_dir + "/node" + std::to_string(k) + "/cpulist");
        if (nf.is_open()) ++found;
    }
    return found;
}

#if SLENDER_GPU_NUMA_HAVE_RUNTIME

/// Cached NUMA node of a CUDA/HIP device ordinal (0..63), or -1 if unknown / single-NUMA / non-Linux.
inline int gpu_numa_node(int cuda_dev) {
    if (cuda_dev < 0 || cuda_dev >= 64) return -1;
#if defined(__linux__)
    static std::atomic<int> cache[64];
    static std::atomic<bool> inited{false};
    static std::mutex init_mu;
    if (!inited.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(init_mu);
        if (!inited.load(std::memory_order_relaxed)) {
            for (int i = 0; i < 64; ++i) cache[i].store(-2, std::memory_order_relaxed);
            inited.store(true, std::memory_order_release);
        }
    }
    const int cur = cache[cuda_dev].load(std::memory_order_acquire);
    if (cur != -2) return cur;
    int node = -1;
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, static_cast<int>(sizeof(bdf)), cuda_dev) == cudaSuccess) {
        node = pci_numa_node_at(bdf);
    } else {
        (void) cudaGetLastError();
    }
    cache[cuda_dev].store(node, std::memory_order_release);
    return node;
#else
    (void) cuda_dev;
    return -1;
#endif
}

namespace detail {
inline std::mutex& numa_pin_mu() {
    static std::mutex mu;
    return mu;
}
inline std::unordered_map<void*, size_t>& numa_pin_map() {
    static std::unordered_map<void*, size_t> m;
    return m;
}
inline unsigned host_reg_to_alloc_flags(unsigned reg_flags) {
    unsigned af = cudaHostAllocDefault;
    if (reg_flags & cudaHostRegisterPortable) af |= cudaHostAllocPortable;
    if (reg_flags & cudaHostRegisterMapped)   af |= cudaHostAllocMapped;
    return af;
}
}  // namespace detail

/// Allocate page-locked host memory preferentially bound to `numa_node` (when >= 0 on Linux), falling back
/// cleanly to standard `cudaHostAlloc`. `reg_flags` uses `cudaHostRegister*` bits (e.g. `cudaHostRegisterDefault`,
/// `cudaHostRegisterPortable`, `cudaHostRegisterMapped`). Free with `numa_free_pinned()`.
inline cudaError_t numa_alloc_pinned(void** out, size_t bytes, int numa_node,
                                     unsigned reg_flags = cudaHostRegisterPortable) {
    if (out == nullptr) return cudaErrorInvalidValue;
    *out = nullptr;
    if (bytes == 0) return cudaSuccess;
    const unsigned alloc_flags = detail::host_reg_to_alloc_flags(reg_flags);
#if defined(__linux__) && !defined(SLENDER_GPU_METAL)
    if (numa_node >= 0 && numa_node < 128) {
        long ps = sysconf(_SC_PAGESIZE);
        const size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : static_cast<size_t>(4096);
        const size_t alloc_bytes = ((bytes + page_sz - 1) / page_sz) * page_sz;
        void* p = mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            bool bound = false;
#  if defined(SYS_mbind)
            constexpr int kMpolBind = 2;
            constexpr unsigned kMpolMfMove = 1u << 1;
            unsigned long nodemask[2] = {0ul, 0ul};
            const unsigned word_bits = static_cast<unsigned>(sizeof(unsigned long) * 8);
            const unsigned wi = static_cast<unsigned>(numa_node) / word_bits;
            const unsigned bi = static_cast<unsigned>(numa_node) % word_bits;
            if (wi < 2) {
                nodemask[wi] = 1ul << bi;
                const unsigned long maxnode = static_cast<unsigned long>(numa_node) + 2ul;
                if (syscall(SYS_mbind, p, alloc_bytes, kMpolBind, nodemask, maxnode, kMpolMfMove) == 0) {
                    bound = true;
                }
            }
#  endif
            if (bound) {
                volatile char* vp = static_cast<volatile char*>(p);
                for (size_t off = 0; off < alloc_bytes; off += page_sz) vp[off] = 0;
            } else {
                // Fallback when SYS_mbind is disallowed (e.g. restricted container): pin thread to target node's
                // first CPU for first-touch allocation, then restore previous affinity.
                const int target_cpu = first_cpu_of_numa_node_at(numa_node);
                cpu_set_t prev_set;
                CPU_ZERO(&prev_set);
                bool pinned_cpu = false;
                if (target_cpu >= 0 && target_cpu < CPU_SETSIZE &&
                    sched_getaffinity(0, sizeof(prev_set), &prev_set) == 0) {
                    cpu_set_t one;
                    CPU_ZERO(&one);
                    CPU_SET(target_cpu, &one);
                    if (sched_setaffinity(0, sizeof(one), &one) == 0) pinned_cpu = true;
                }
                volatile char* vp = static_cast<volatile char*>(p);
                for (size_t off = 0; off < alloc_bytes; off += page_sz) vp[off] = 0;
                if (pinned_cpu) (void) sched_setaffinity(0, sizeof(prev_set), &prev_set);
            }
            const cudaError_t re = cudaHostRegister(p, alloc_bytes, reg_flags);
            if (re == cudaSuccess) {
                {
                    std::lock_guard<std::mutex> lk(detail::numa_pin_mu());
                    detail::numa_pin_map()[p] = alloc_bytes;
                }
                *out = p;
                return cudaSuccess;
            }
            (void) cudaGetLastError();
            munmap(p, alloc_bytes);
        }
    }
#else
    (void) numa_node;
#endif
    return cudaHostAlloc(out, bytes, alloc_flags);
}

/// Release memory allocated by `numa_alloc_pinned()` (or fallback `cudaHostAlloc()`).
inline void numa_free_pinned(void* p, size_t bytes = 0) {
    (void) bytes;
    if (p == nullptr) return;
#if defined(__linux__) && !defined(SLENDER_GPU_METAL)
    size_t alloc_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(detail::numa_pin_mu());
        auto it = detail::numa_pin_map().find(p);
        if (it != detail::numa_pin_map().end()) {
            alloc_bytes = it->second;
            detail::numa_pin_map().erase(it);
        }
    }
    if (alloc_bytes > 0) {
        (void) cudaHostUnregister(p);
        munmap(p, alloc_bytes);
        return;
    }
#endif
    (void) cudaFreeHost(p);
}

#endif  // SLENDER_GPU_NUMA_HAVE_RUNTIME

}  // namespace slender::platform
