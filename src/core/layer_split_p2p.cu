#include "slender/core/layer_split_p2p.hpp"
#include "slender/core/p2p.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace slender::core::layer_split_p2p {

namespace {

constexpr int kMaxDev = 16;

struct DirectP2PRegistry {
    std::mutex mu;
    bool ok[kMaxDev][kMaxDev]{};
    double lat_us[kMaxDev][kMaxDev]{};
};

DirectP2PRegistry& reg() {
    static DirectP2PRegistry r;
    return r;
}

bool env_is_one(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

bool env_is_zero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) == 0;
}

struct ScopedDev {
    int prev = 0;
    bool restore = false;
    explicit ScopedDev(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) restore = true;
            else (void) cudaGetLastError();
        }
    }
    ~ScopedDev() {
        if (restore) {
            if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
        }
    }
};

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* p) {
    uint32_t v;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    v = *reinterpret_cast<const volatile uint32_t*>(p);
    __threadfence_system();
#endif
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* p, uint32_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
    __threadfence_system();
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
    __threadfence_system();
#endif
}

__device__ __forceinline__ void spin_pause_short() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(32);
#endif
}

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// Vectorized 128-bit direct P2P publish into 3 separate destination VRAM buffers (dst_R, dst_bo, dst_inj)
// + optional system-scoped device-VRAM flag release.
// Zero spills, zero local memory.
__global__ __launch_bounds__(256) void layer_split_p2p_publish_direct_v4_kernel(
    float4* __restrict__ dst_R, const float4* __restrict__ src_R, int64_t vR,
    float4* __restrict__ dst_bo, const float4* __restrict__ src_bo, int64_t vbo,
    float4* __restrict__ dst_inj, const float4* __restrict__ src_inj, int64_t vinj,
    uint32_t* counter, uint32_t* dst_flag, const volatile uint32_t* drop) {
    const int64_t total = vR + vbo + vinj;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        if (i < vR) {
            dst_R[i] = src_R[i];
        } else if (i < vR + vbo) {
            const int64_t j = i - vR;
            dst_bo[j] = src_bo[j];
        } else {
            const int64_t j = i - vR - vbo;
            dst_inj[j] = src_inj[j];
        }
    }
    __threadfence_system();
    if (dst_flag == nullptr) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
        } else {
            const uint32_t prev = atomicAdd(counter, 1u);
            if (prev == gridDim.x - 1u) {
                *reinterpret_cast<volatile uint32_t*>(counter) = 0u;
                __threadfence();
                if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
            }
        }
    }
}

// Scalar fallback for unaligned or non-multiple-of-4 element counts.
__global__ __launch_bounds__(256) void layer_split_p2p_publish_direct_f32_kernel(
    float* __restrict__ dst_R, const float* __restrict__ src_R, int64_t nR,
    float* __restrict__ dst_bo, const float* __restrict__ src_bo, int64_t nbo,
    float* __restrict__ dst_inj, const float* __restrict__ src_inj, int64_t ninj,
    uint32_t* counter, uint32_t* dst_flag, const volatile uint32_t* drop) {
    const int64_t total = nR + nbo + ninj;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        if (i < nR) {
            dst_R[i] = src_R[i];
        } else if (i < nR + nbo) {
            const int64_t j = i - nR;
            dst_bo[j] = src_bo[j];
        } else {
            const int64_t j = i - nR - nbo;
            dst_inj[j] = src_inj[j];
        }
    }
    __threadfence_system();
    if (dst_flag == nullptr) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
        } else {
            const uint32_t prev = atomicAdd(counter, 1u);
            if (prev == gridDim.x - 1u) {
                *reinterpret_cast<volatile uint32_t*>(counter) = 0u;
                __threadfence();
                if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
            }
        }
    }
}

// Vectorized 128-bit direct P2P publish into one contiguous packed VRAM buffer.
__global__ __launch_bounds__(256) void layer_split_p2p_publish_packed_v4_kernel(
    float4* __restrict__ dst,
    const float4* __restrict__ src_R, int64_t vR,
    const float4* __restrict__ src_bo, int64_t vbo,
    const float4* __restrict__ src_inj, int64_t vinj,
    uint32_t* counter, uint32_t* dst_flag, const volatile uint32_t* drop) {
    const int64_t total = vR + vbo + vinj;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        float4 v;
        if (i < vR) v = src_R[i];
        else if (i < vR + vbo) v = src_bo[i - vR];
        else v = src_inj[i - vR - vbo];
        dst[i] = v;
    }
    __threadfence_system();
    if (dst_flag == nullptr) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
        } else {
            const uint32_t prev = atomicAdd(counter, 1u);
            if (prev == gridDim.x - 1u) {
                *reinterpret_cast<volatile uint32_t*>(counter) = 0u;
                __threadfence();
                if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
            }
        }
    }
}

__global__ __launch_bounds__(256) void layer_split_p2p_publish_packed_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src_R, int64_t nR,
    const float* __restrict__ src_bo, int64_t nbo,
    const float* __restrict__ src_inj, int64_t ninj,
    uint32_t* counter, uint32_t* dst_flag, const volatile uint32_t* drop) {
    const int64_t total = nR + nbo + ninj;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        float v;
        if (i < nR) v = src_R[i];
        else if (i < nR + nbo) v = src_bo[i - nR];
        else v = src_inj[i - nR - nbo];
        dst[i] = v;
    }
    __threadfence_system();
    if (dst_flag == nullptr) return;
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
        } else {
            const uint32_t prev = atomicAdd(counter, 1u);
            if (prev == gridDim.x - 1u) {
                *reinterpret_cast<volatile uint32_t*>(counter) = 0u;
                __threadfence();
                if (drop == nullptr || *drop == 0u) st_rel_sys_u32(dst_flag, 1u);
            }
        }
    }
}

// Local-VRAM single-launch vectorized 128-bit unpack from packed buffer into (R, bo, inj).
__global__ __launch_bounds__(256) void layer_split_p2p_unpack_v4_kernel(
    float4* __restrict__ dst_R, float4* __restrict__ dst_bo, float4* __restrict__ dst_inj,
    const float4* __restrict__ src, int64_t vR, int64_t vbo, int64_t vinj) {
    const int64_t total = vR + vbo + vinj;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const float4 v = src[i];
        if (i < vR) dst_R[i] = v;
        else if (i < vR + vbo) dst_bo[i - vR] = v;
        else dst_inj[i - vR - vbo] = v;
    }
}

__global__ __launch_bounds__(256) void layer_split_p2p_unpack_f32_kernel(
    float* __restrict__ dst_R, float* __restrict__ dst_bo, float* __restrict__ dst_inj,
    const float* __restrict__ src, int64_t nR, int64_t nbo, int64_t ninj) {
    const int64_t total = nR + nbo + ninj;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const float v = src[i];
        if (i < nR) dst_R[i] = v;
        else if (i < nR + nbo) dst_bo[i - nR] = v;
        else dst_inj[i - nR - nbo] = v;
    }
}

// Local-VRAM acquire wait kernel with zero PCIe polling on normal path, self-reset on arrival,
// and periodic watchdog/timeout check every 4096 spins.
__global__ __launch_bounds__(1) void layer_split_p2p_wait_kernel(
    uint32_t* dev_flag, uint32_t value, const volatile uint32_t* abort_host_flag,
    uint32_t* err_mapped, unsigned long long timeout_ns) {
    const unsigned long long t0 = timeout_ns ? now_ns() : 0ull;
    uint32_t spins = 0u;
    while (ld_acq_sys_u32(dev_flag) < value) {
        spin_pause_short();
        if ((++spins & 4095u) == 0u) {
            if (abort_host_flag != nullptr && *abort_host_flag != 0u) return;
            if (timeout_ns && (now_ns() - t0) > timeout_ns) {
                if (err_mapped != nullptr) {
                    *reinterpret_cast<volatile uint32_t*>(err_mapped) = 1u;
                    __threadfence_system();
                }
                return;
            }
        }
    }
    st_relaxed_sys_u32(dev_flag, 0u);
}

// Ping-pong probe kernel for verifying system-scoped release/acquire flag visibility and RTT.
__global__ __launch_bounds__(1) void layer_split_p2p_ping_kernel(
    uint32_t* local_flag, uint32_t* remote_flag, int iters, int role, unsigned long long* out_ns) {
    unsigned long long t0 = 0ull;
    constexpr int kWarm = 4;
    const int total = kWarm + iters;
    for (int k = 1; k <= total; ++k) {
        const uint32_t v = (uint32_t) k;
        if (role == 0) {
            if (k == kWarm + 1) t0 = now_ns();
            st_rel_sys_u32(remote_flag, v);
            while (ld_acq_sys_u32(local_flag) < v) spin_pause_short();
        } else {
            while (ld_acq_sys_u32(local_flag) < v) spin_pause_short();
            st_rel_sys_u32(remote_flag, v);
        }
    }
    if (role == 0 && out_ns != nullptr) {
        *out_ns = now_ns() - t0;
    }
}

bool probe_directed_pair(int src_dev, int dst_dev, double& oneway_us) {
    oneway_us = 0.0;
    constexpr int64_t kNR = 8192;    // 32 KiB (T=1, HC=4, N=2048)
    constexpr int64_t kNbo = 2048;   // 8 KiB
    constexpr int64_t kNinj = 4;     // 16 B
    constexpr int64_t kTot = kNR + kNbo + kNinj;

    std::vector<float> h_src((size_t) kTot), h_got((size_t) kTot);
    for (int64_t i = 0; i < kTot; ++i) {
        h_src[(size_t) i] = 0.25f + (float) ((i * 2654435761u) & 65535u) * 0.0001f;
    }

    float* d_src = nullptr;
    float* d_dst = nullptr;
    uint32_t* d_flag_src = nullptr;
    uint32_t* d_flag_dst = nullptr;
    unsigned long long* d_ns = nullptr;
    cudaStream_t s_src = nullptr;
    cudaStream_t s_dst = nullptr;
    bool ok = true;

    {
        ScopedDev on(src_dev);
        ok = cudaMalloc((void**) &d_src, (size_t) kTot * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &d_flag_src, 64) == cudaSuccess &&
             cudaMalloc((void**) &d_ns, sizeof(unsigned long long)) == cudaSuccess &&
             cudaStreamCreateWithFlags(&s_src, cudaStreamNonBlocking) == cudaSuccess &&
             cudaMemcpy(d_src, h_src.data(), (size_t) kTot * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(d_flag_src, 0, 64) == cudaSuccess &&
             cudaMemset(d_ns, 0, sizeof(unsigned long long)) == cudaSuccess;
    }
    if (ok) {
        ScopedDev on(dst_dev);
        ok = cudaMalloc((void**) &d_dst, (size_t) kTot * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &d_flag_dst, 64) == cudaSuccess &&
             cudaStreamCreateWithFlags(&s_dst, cudaStreamNonBlocking) == cudaSuccess &&
             cudaMemset(d_dst, 0, (size_t) kTot * sizeof(float)) == cudaSuccess &&
             cudaMemset(d_flag_dst, 0, 64) == cudaSuccess;
    }

    // 1. Verify 2 consecutive direct publish_direct + wait_flag rounds (tests self-reset & L2 coherence!)
    for (int round = 0; ok && round < 2; ++round) {
        if (round == 1) {
            for (int64_t i = 0; i < kTot; ++i) h_src[(size_t) i] += 1.0f;
            ScopedDev on(src_dev);
            ok = cudaMemcpy(d_src, h_src.data(), (size_t) kTot * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok) break;
        {
            ScopedDev on(dst_dev);
            wait_flag(d_flag_dst, 1u, nullptr, nullptr, 5000000000ull, s_dst);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(src_dev);
            publish_direct(d_dst, d_src, kNR,
                           d_dst + kNR, d_src + kNR, kNbo,
                           d_dst + kNR + kNbo, d_src + kNR + kNbo, kNinj,
                           nullptr, d_flag_dst, nullptr, s_src);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(dst_dev);
            ok = cudaStreamSynchronize(s_dst) == cudaSuccess &&
                 cudaMemcpy(h_got.data(), d_dst, (size_t) kTot * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(src_dev);
            ok = cudaStreamSynchronize(s_src) == cudaSuccess;
        }
        if (ok && std::memcmp(h_got.data(), h_src.data(), (size_t) kTot * sizeof(float)) != 0) {
            ok = false;
        }
    }

    // 2. Measure 64-trip ping-pong latency (1-way = RTT / 2)
    if (ok) {
        constexpr int kTrips = 64;
        {
            ScopedDev on(src_dev);
            ok = cudaMemset(d_flag_src, 0, 64) == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(dst_dev);
            ok = cudaMemset(d_flag_dst, 0, 64) == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(dst_dev);
            layer_split_p2p_ping_kernel<<<1, 1, 0, s_dst>>>(d_flag_dst, d_flag_src, kTrips, 1, nullptr);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(src_dev);
            layer_split_p2p_ping_kernel<<<1, 1, 0, s_src>>>(d_flag_src, d_flag_dst, kTrips, 0, d_ns);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) {
            ScopedDev on(src_dev);
            unsigned long long ns = 0;
            ok = cudaStreamSynchronize(s_src) == cudaSuccess &&
                 cudaMemcpy(&ns, d_ns, sizeof(ns), cudaMemcpyDeviceToHost) == cudaSuccess;
            if (ok && ns > 0) oneway_us = ((double) ns / (double) (2 * kTrips)) * 1e-3;
        }
        if (ok) {
            ScopedDev on(dst_dev);
            ok = cudaStreamSynchronize(s_dst) == cudaSuccess;
        }
    }

    {
        ScopedDev on(src_dev);
        if (s_src) cudaStreamDestroy(s_src);
        if (d_src) cudaFree(d_src);
        if (d_flag_src) cudaFree(d_flag_src);
        if (d_ns) cudaFree(d_ns);
        (void) cudaGetLastError();
    }
    {
        ScopedDev on(dst_dev);
        if (s_dst) cudaStreamDestroy(s_dst);
        if (d_dst) cudaFree(d_dst);
        if (d_flag_dst) cudaFree(d_flag_dst);
        (void) cudaGetLastError();
    }
    return ok;
}

}  // namespace

bool enabled_by_env() {
    if (env_is_one("SLENDER_NO_P2P") || env_is_one("SLENDER_PEER_NO_P2P") || env_is_one("SLENDER_NO_P2P_HANDOFF"))
        return false;
    if (env_is_zero("SLENDER_LAYER_SPLIT_P2P")) return false;
    return true;
}

bool enable_and_probe(const std::vector<int>& devs, std::string& summary) {
    summary.clear();
    if (!enabled_by_env()) {
        summary = "disabled by environment";
        return false;
    }
    if (devs.size() < 2) {
        summary = "single device";
        return false;
    }
    // Ensure CUDA peer access + p2p_verified() matrix are populated first.
    (void) slender::core::enable_p2p_matrix(devs, /*probe_bw=*/false);

    bool all_ok = true;
    size_t ok_links = 0;
    const size_t n_links = devs.size() - 1;
    std::string detail;
    for (size_t i = 0; i < n_links; ++i) {
        const int a = devs[i];
        const int b = devs[i + 1];
        if (a == b || a < 0 || b < 0 || a >= kMaxDev || b >= kMaxDev) {
            all_ok = false;
            continue;
        }
        if (!slender::core::p2p_verified(a, b)) {
            all_ok = false;
            continue;
        }
        double lat_ab = 0.0;
        const bool ok_ab = probe_directed_pair(a, b, lat_ab);
        {
            std::lock_guard<std::mutex> lk(reg().mu);
            reg().ok[a][b] = ok_ab;
            reg().lat_us[a][b] = lat_ab;
        }
        if (ok_ab) {
            ++ok_links;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s%d->%d %.2f us",
                          detail.empty() ? "" : ", ", a, b, lat_ab);
            detail += buf;
        } else {
            all_ok = false;
        }
    }
    if (ok_links == n_links && n_links > 0) {
        summary = "direct-store + device-VRAM flag verified (" + std::to_string(ok_links) + "/" +
                  std::to_string(n_links) + " stage links: " + detail + ")";
    } else if (ok_links > 0) {
        summary = "partial direct-store P2P (" + std::to_string(ok_links) + "/" +
                  std::to_string(n_links) + " stage links: " + detail + ")";
    } else {
        summary = "direct-store P2P unavailable (host-pinned fallback active)";
    }
    return all_ok && ok_links == n_links;
}

bool direct_p2p_verified(int src_dev, int dst_dev) {
    if (!enabled_by_env()) return false;
    if (src_dev == dst_dev) return true;
    if (src_dev < 0 || dst_dev < 0 || src_dev >= kMaxDev || dst_dev >= kMaxDev) return false;
    std::lock_guard<std::mutex> lk(reg().mu);
    return reg().ok[src_dev][dst_dev];
}

double direct_p2p_latency_us(int src_dev, int dst_dev) {
    if (src_dev < 0 || dst_dev < 0 || src_dev >= kMaxDev || dst_dev >= kMaxDev) return 0.0;
    std::lock_guard<std::mutex> lk(reg().mu);
    return reg().lat_us[src_dev][dst_dev];
}

uint32_t* alloc_device_flag(int dev) {
    ScopedDev on(dev);
    uint32_t* p = nullptr;
    if (cudaMalloc((void**) &p, 64) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, 64) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    return p;
}

void free_device_flag(int dev, uint32_t* flag) {
    if (flag == nullptr) return;
    ScopedDev on(dev);
    if (cudaFree(flag) != cudaSuccess) (void) cudaGetLastError();
}

void reset_device_flag_async(uint32_t* dev_flag, void* stream) {
    if (dev_flag == nullptr) return;
    if (cudaMemsetAsync(dev_flag, 0, sizeof(uint32_t), (cudaStream_t) stream) != cudaSuccess)
        (void) cudaGetLastError();
}

void publish_direct(float* dst_R, const float* src_R, int64_t nR,
                    float* dst_bo, const float* src_bo, int64_t nbo,
                    float* dst_inj, const float* src_inj, int64_t ninj,
                    uint32_t* counter, uint32_t* dst_flag, const uint32_t* drop,
                    void* stream) {
    const int64_t total = nR + nbo + ninj;
    if (total <= 0) return;
    const bool vec4 = ((nR & 3) == 0) && ((nbo & 3) == 0) && ((ninj & 3) == 0) &&
                      is_aligned16(dst_R) && is_aligned16(src_R) &&
                      is_aligned16(dst_bo) && is_aligned16(src_bo) &&
                      is_aligned16(dst_inj) && is_aligned16(src_inj);
    if (vec4) {
        const int64_t vR = nR >> 2;
        const int64_t vbo = nbo >> 2;
        const int64_t vinj = ninj >> 2;
        const int64_t vtot = vR + vbo + vinj;
        // Spread P2P BAR stores across multiple SMs (1 float4/thread/block at T=1 -> 10 blocks)
        // so PCIe posted-write bursts never stall on a single SM's LSU store queue.
        int blocks = 1;
        if (dst_flag == nullptr || counter != nullptr) {
            const int64_t nb = (vtot + 255) / 256;
            blocks = (int) (nb < 16 ? nb : 16);
        }
        layer_split_p2p_publish_direct_v4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(dst_R), reinterpret_cast<const float4*>(src_R), vR,
            reinterpret_cast<float4*>(dst_bo), reinterpret_cast<const float4*>(src_bo), vbo,
            reinterpret_cast<float4*>(dst_inj), reinterpret_cast<const float4*>(src_inj), vinj,
            counter, dst_flag, drop);
    } else {
        int blocks = 1;
        if (total > 65536 && (dst_flag == nullptr || counter != nullptr)) {
            const int64_t nb = (total + 4095) / 4096;
            blocks = (int) (nb < 16 ? nb : 16);
        }
        layer_split_p2p_publish_direct_f32_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            dst_R, src_R, nR, dst_bo, src_bo, nbo, dst_inj, src_inj, ninj, counter, dst_flag, drop);
    }
}

void publish_packed(float* dst_packed,
                    const float* src_R, int64_t nR,
                    const float* src_bo, int64_t nbo,
                    const float* src_inj, int64_t ninj,
                    uint32_t* counter, uint32_t* dst_flag, const uint32_t* drop,
                    void* stream) {
    const int64_t total = nR + nbo + ninj;
    if (total <= 0) return;
    const bool vec4 = ((nR & 3) == 0) && ((nbo & 3) == 0) && ((ninj & 3) == 0) &&
                      is_aligned16(dst_packed) &&
                      is_aligned16(src_R) && is_aligned16(src_bo) && is_aligned16(src_inj);
    if (vec4) {
        const int64_t vR = nR >> 2;
        const int64_t vbo = nbo >> 2;
        const int64_t vinj = ninj >> 2;
        const int64_t vtot = vR + vbo + vinj;
        int blocks = 1;
        if (dst_flag == nullptr || counter != nullptr) {
            const int64_t nb = (vtot + 255) / 256;
            blocks = (int) (nb < 16 ? nb : 16);
        }
        layer_split_p2p_publish_packed_v4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(dst_packed),
            reinterpret_cast<const float4*>(src_R), vR,
            reinterpret_cast<const float4*>(src_bo), vbo,
            reinterpret_cast<const float4*>(src_inj), vinj,
            counter, dst_flag, drop);
    } else {
        int blocks = 1;
        if (total > 65536 && (dst_flag == nullptr || counter != nullptr)) {
            const int64_t nb = (total + 4095) / 4096;
            blocks = (int) (nb < 16 ? nb : 16);
        }
        layer_split_p2p_publish_packed_f32_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            dst_packed, src_R, nR, src_bo, nbo, src_inj, ninj, counter, dst_flag, drop);
    }
}

void unpack_packed(float* dst_R, float* dst_bo, float* dst_inj,
                   const float* src_packed, int64_t nR, int64_t nbo, int64_t ninj,
                   void* stream) {
    const int64_t total = nR + nbo + ninj;
    if (total <= 0) return;
    const bool vec4 = ((nR & 3) == 0) && ((nbo & 3) == 0) && ((ninj & 3) == 0) &&
                      is_aligned16(src_packed) &&
                      is_aligned16(dst_R) && is_aligned16(dst_bo) && is_aligned16(dst_inj);
    if (vec4) {
        const int64_t vR = nR >> 2;
        const int64_t vbo = nbo >> 2;
        const int64_t vinj = ninj >> 2;
        const int64_t vtot = vR + vbo + vinj;
        const int64_t nb = (vtot + 255) / 256;
        const int blocks = (int) (nb < 32 ? nb : 32);
        layer_split_p2p_unpack_v4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(dst_R), reinterpret_cast<float4*>(dst_bo),
            reinterpret_cast<float4*>(dst_inj), reinterpret_cast<const float4*>(src_packed),
            vR, vbo, vinj);
    } else {
        const int64_t nb = (total + 255) / 256;
        const int blocks = (int) (nb < 32 ? nb : 32);
        layer_split_p2p_unpack_f32_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            dst_R, dst_bo, dst_inj, src_packed, nR, nbo, ninj);
    }
}

void wait_flag(uint32_t* dev_flag, uint32_t value, const uint32_t* abort_host_flag,
               uint32_t* err_mapped, unsigned long long timeout_ns, void* stream) {
    layer_split_p2p_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(
        dev_flag, value, abort_host_flag, err_mapped, timeout_ns);
}

}  // namespace slender::core::layer_split_p2p
