// Per-device hardware capability probe and lock-free read cache for multi-arch / mismatched multi-GPU split runs.
// Pure POD/methods in plain C++ builds (CPU unit tests); live CUDA/HIP probe in GPU builds.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#if defined(__CUDACC__) || defined(__HIPCC__) || (defined(FNX_HIP) && FNX_HIP)
#include <cuda_runtime.h>
#define FNX_CARD_CAP_GPU 1
#else
#define FNX_CARD_CAP_GPU 0
#endif

#include "fnx_ns.hpp"
namespace FNX_NS {

struct CardCap {
    int dev = 0;
    int cc_major = 0;
    int cc_minor = 0;
    int cc = 0;
    int sms = 0;
    int numa_node = -1;
    size_t smem_optin = 0;
    size_t total_vram = 0;
    size_t free_vram = 0;
    double bw_gbps = 0.0;

    bool has_cp_async() const { return cc >= 80; }
    bool has_imma_s8() const { return cc >= 80; }
    bool has_bf16_tc() const { return cc >= 80; }
    bool has_hmma_16816() const { return cc >= 80; }
    bool has_hmma_1688() const { return cc >= 75; }
    bool has_hmma_884() const { return cc >= 70; }
};

namespace detail {

constexpr int kCardCapMaxDevs = 64;

struct CardCapCache {
    CardCap caps[kCardCapMaxDevs];
    std::atomic<bool> ready[kCardCapMaxDevs];
    std::mutex mu;

    CardCapCache() {
        for (int i = 0; i < kCardCapMaxDevs; ++i) {
            caps[i] = CardCap{};
            caps[i].dev = i;
            ready[i].store(false, std::memory_order_relaxed);
        }
    }
};

inline CardCapCache& card_cap_cache() {
    static CardCapCache cache;
    return cache;
}

#if FNX_CARD_CAP_GPU && defined(__linux__) && !(defined(FNX_HIP) && FNX_HIP)
inline int probe_numa_node_linux(int dev) {
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, (int) sizeof(bus), dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    std::string bdf(bus);
    for (char& ch : bdf) {
        if (ch >= 'A' && ch <= 'Z') ch = (char) (ch - 'A' + 'a');
    }
    // Trim leading zeros on 8-digit domain if any, keeping 4-digit sysfs form "0000:bb:dd.f"
    if (bdf.size() >= 9 && bdf[8] == ':' && bdf.compare(0, 4, "0000") == 0) {
        bdf.erase(0, 4);
    }
    const std::string path = "/sys/bus/pci/devices/" + bdf + "/numa_node";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return -1;
    int node = -1;
    if (std::fscanf(f, "%d", &node) != 1) node = -1;
    std::fclose(f);
    return node;
}
#endif

}  // namespace detail

inline void set_card_cap_cache(int dev, const CardCap& cap) {
    if (dev < 0 || dev >= detail::kCardCapMaxDevs) return;
    auto& c = detail::card_cap_cache();
    std::lock_guard<std::mutex> lk(c.mu);
    c.caps[dev] = cap;
    c.ready[dev].store(true, std::memory_order_release);
}

inline CardCap probe_card_cap(int dev) {
    CardCap cap{};
    cap.dev = dev;
#if FNX_CARD_CAP_GPU
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        cap.cc_major = prop.major;
        cap.cc_minor = prop.minor;
        cap.cc = prop.major * 10 + prop.minor;
        cap.sms = prop.multiProcessorCount;
        cap.total_vram = prop.totalGlobalMem;
        cap.smem_optin = prop.sharedMemPerBlock;
    } else {
        (void) cudaGetLastError();
    }
#if !(defined(FNX_HIP) && FNX_HIP)
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && optin > 0) {
        cap.smem_optin = (size_t) optin;
    } else {
        (void) cudaGetLastError();
    }
#endif
    int mclk_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&mclk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
        mclk_khz > 0 && bus_bits > 0) {
        cap.bw_gbps = 2.0 * (double) mclk_khz * 1e3 * ((double) bus_bits / 8.0) / 1e9;
    } else {
        (void) cudaGetLastError();
    }
    int prev_dev = -1;
    const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!had_prev) (void) cudaGetLastError();
    if (!had_prev || prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) (void) cudaGetLastError();
    }
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
        cap.free_vram = fb;
        if (cap.total_vram == 0) cap.total_vram = tb;
    } else {
        (void) cudaGetLastError();
    }
    if (had_prev && prev_dev != dev) {
        if (cudaSetDevice(prev_dev) != cudaSuccess) (void) cudaGetLastError();
    }
#if defined(__linux__) && !(defined(FNX_HIP) && FNX_HIP)
    cap.numa_node = detail::probe_numa_node_linux(dev);
#endif
#endif
    set_card_cap_cache(dev, cap);
    return cap;
}

inline const CardCap& card_cap(int dev) {
    static const CardCap kEmpty{};
    if (dev < 0 || dev >= detail::kCardCapMaxDevs) return kEmpty;
    auto& c = detail::card_cap_cache();
    if (c.ready[dev].load(std::memory_order_acquire)) {
        return c.caps[dev];
    }
    (void) probe_card_cap(dev);
    return c.caps[dev];
}

}  // namespace fnx
