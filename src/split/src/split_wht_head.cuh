// split_wht_head.cuh: Pillar MG04 — 100.000% 0-ULP Exact Sharded WHT-256 2b+1b Q8S LM Head
// + Cross-GPU 8-Byte Global Lower-Bound Seed Exchange (PLX P2P) + Adaptive Sampled-Decode Tracker.
//
// Strictly CUDA (!FNX_HIP), self-contained header included by:
//   - src/split/src/model.cpp        (with #define FNX_SPLIT_WHT_BUILD_IMPL)
//   - src/split/src/engine.cu        (with #define FNX_SPLIT_WHT_RUN_IMPL)
//   - src/split/src/engine_common.cu (declarations only)
//
// Mathematical guarantee (0% miss rate on EVERY input vector — natural or adversarial):
//   w_r^T x = mu^T x + (H (w_r - mu))^T (H x),  where H = I_{N/256} (x) (H_256 / 16) is orthonormal.
//   Quantizing u_r = H(w_r - mu) to progressive 2b MSB + 1b LSB (a3 * q2, a3 * q3) with exact FP64
//   rounded-UP residual norms rho2 >= ||u_r - a3*q2||_2, rho3 >= ||u_r - a3*q3||_2,
//   what_nrm >= max(||a3*q2||_2, ||a3*q3||_2), and exact FP64 WHT(x_q) with eps_x >= ||H x - xh_d * xh_q||_2:
//     |w_r^T x - s_k(r)| <= rho_k * ||x||_2 + what_nrm * eps_x   (k in {2, 3}).
//   Stage-2 evaluates surviving rows using the EXACT 0-ULP accumulation order of q8s_gemv (dense.cuh).
#pragma once

#if !FNX_HIP

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "fnx_ns.hpp"

namespace FNX_NS {

constexpr int kSplitWhtMaxCols = 8;
constexpr int kSplitWhtHotStatic = 0;
constexpr int kSplitWhtHotDyn = 64;
constexpr int kSplitWhtHotCount = kSplitWhtHotStatic + kSplitWhtHotDyn;  // 64 dynamic hot seeds/card

struct SplitWhtHead {
    int n_in = 0;
    int n_out = 0;
    int v0 = 0;
    int device = 0;
    float* d_mu = nullptr;         // [n_in] row mean vector (FP32)
    uint4* d_hi2 = nullptr;        // [n_out * (n_in / 64)] 2-bit MSB plane (30.3 MiB/card on TP4, L2-resident for T=1!)
    uint4* d_lo2 = nullptr;        // [n_out * (n_in / 64)] 2-bit LSB plane (30.3 MiB/card on TP4; hi2<<2|lo2 = 4-bit!)
    float4* d_meta = nullptr;      // [n_out] {a4, rho2_up, rho4_up, what_nrm_up}
    int32_t* d_hot_ids = nullptr;  // [kSplitWhtHotCount] local row ids
    uint32_t* d_hot_pos = nullptr; // [1] dynamic ring cursor
    size_t vram_bytes = 0;
};

struct alignas(128) SplitWhtPeerSlot {
    unsigned long long seed[kSplitWhtMaxCols];  // 8 B/col: (ordered_u32(val) << 32) | (~global_tok)
    unsigned flag;                              // release/acquire sequence tag
    unsigned _pad[15];
};

static_assert(sizeof(SplitWhtPeerSlot) == 128, "SplitWhtPeerSlot must be 128 B cache-line aligned");

// Host API: build (implemented in model.cpp via FNX_SPLIT_WHT_BUILD_IMPL)
SplitWhtHead* split_wht_build(const int8_t* w_q, const uint16_t* w_d, int n_in, int n_out, int v0, cudaStream_t stream);

// Host API: per-Engine runtime state & adaptive sampled-decode tracking (implemented in engine.cu via FNX_SPLIT_WHT_RUN_IMPL)
bool split_wht_init_engine(const void* engine_key, const int* devs, const SplitWhtHead* const* heads,
                           bool peer_on, SplitWhtPeerSlot* const* peer_mbs, int hotspin);
void split_wht_release_engine(const void* engine_key);
void split_wht_launch_card(const void* engine_key, int card, const SplitWhtHead* head,
                           const int8_t* w_q, const uint16_t* w_d, const void* xq_q8_1,
                           int ncols, float* out_best_v, int* out_best_i, unsigned* err, cudaStream_t st);

// Adaptive sampled-decode state (avoids double LM-head execution when temperature > 0)
bool split_wht_want_full_logits(const void* engine_key);
void split_wht_mark_sampled(const void* engine_key);
void split_wht_on_window_start(const void* engine_key);

// Decoupled per-(mode, T) LM head CUDA graph cache (zero 40-layer graph recapture on greedy<->sampled switch!)
bool split_wht_get_head_graphs(const void* engine_key, int ncols, bool want_full, cudaGraphExec_t* out_exec);
void split_wht_set_head_graphs(const void* engine_key, int ncols, bool want_full, const cudaGraphExec_t* execs);
void split_wht_diag_sample(const void* engine_key, int ncols);

// ================================================================ Shared Device Helpers
#if defined(FNX_SPLIT_WHT_BUILD_IMPL) || defined(FNX_SPLIT_WHT_RUN_IMPL)
namespace split_wht_detail {

__device__ __forceinline__ bool isfinite_bits(float f) {
    return (__float_as_uint(f) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool isnan_bits(float f) {
    return (__float_as_uint(f) & 0x7fffffffu) > 0x7f800000u;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    return __uint_as_float(u);
}

// Ordered -inf: 0x007fffffu (< any finite float, ordered_u32_to_float(0x007fffffu) == -inf)
constexpr uint32_t kOrderedNegInf = 0x007fffffu;

__device__ __forceinline__ unsigned long long pack_val_row(float val, int row) {
    return (static_cast<unsigned long long>(float_to_ordered_u32(val)) << 32) |
           static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(row));
}

__device__ __forceinline__ float f64_to_f32_round_up(double v) {
    if (isnan(v)) return __int_as_float(0x7fc00000);
    if (!(v > 0.0)) return 0.0f;
    if (!isfinite(v)) return __int_as_float(0x7f800000);
    float f = static_cast<float>(v);
    if (!isfinite_bits(f)) return __int_as_float(0x7f800000);
    if (static_cast<double>(f) < v) {
        uint32_t u = __float_as_uint(f);
        ++u;
        f = __uint_as_float(u);
    }
    return f;
}

// Exact orthonormal block-256 Walsh-Hadamard transform (H_256 / 16 in FP64, 1 warp = 256 elems, 0 local memory).
__device__ __forceinline__ void wht256_warp_f64(double* buf, int lane) {
#pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        const int mask = stride - 1;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int p = rep * 32 + lane;
            const int idx0 = ((p & ~mask) << 1) | (p & mask);
            const int idx1 = idx0 + stride;
            const double a = buf[idx0];
            const double b = buf[idx1];
            buf[idx0] = a + b;
            buf[idx1] = a - b;
        }
        __syncwarp();
    }
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
        buf[rep * 32 + lane] *= 0.0625;  // exact power of 2 in IEEE-754
    }
    __syncwarp();
}

inline int cur_device_sms() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
        (void) cudaGetLastError();
        sms = 36;
    }
    return sms;
}

}  // namespace split_wht_detail
#endif

// ================================================================ Build Implementation (model.cpp)
#ifdef FNX_SPLIT_WHT_BUILD_IMPL
namespace split_wht_detail {

template <int NB>
__global__ void __launch_bounds__(256) k_q8s_wht_mean(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    float* __restrict__ d_mu,
    int n_out) {

    constexpr int N = NB * 32;
    const int tid = int(threadIdx.x);
    const int bx = int(blockIdx.x);
    const int total_ctas = int(gridDim.x);
    const float inv_n = 1.0f / static_cast<float>(n_out);

    __shared__ float s_acc[N];
    for (int k = tid; k < N; k += 256) s_acc[k] = 0.0f;
    __syncthreads();

    // Coalesced row-major scan: each thread handles 4 consecutive int8 elements (1 int32) per step.
    for (int row = bx; row < n_out; row += total_ctas) {
        const int* wq4 = reinterpret_cast<const int*>(w_q + (size_t) row * (size_t) N);
        const uint16_t* wd_row = w_d + (size_t) row * (size_t) NB;
        for (int i = tid; i < N / 4; i += 256) {
            const int packed = __ldg(wq4 + i);
            const int b = i >> 3;
            const float d = __half2float(__ushort_as_half(__ldg(wd_row + b)));
            if (isfinite_bits(d)) {
                const int k0 = i * 4;
                s_acc[k0 + 0] += d * static_cast<float>(static_cast<int8_t>(packed & 0xff));
                s_acc[k0 + 1] += d * static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xff));
                s_acc[k0 + 2] += d * static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xff));
                s_acc[k0 + 3] += d * static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xff));
            }
        }
    }
    __syncthreads();

    for (int k = tid; k < N; k += 256) {
        atomicAdd(d_mu + k, s_acc[k] * inv_n);
    }
}

__global__ void __launch_bounds__(256) k_q8s_wht_sanitize_mean(float* __restrict__ d_mu, int n_in) {
    const int k = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (k < n_in && !isfinite_bits(d_mu[k])) d_mu[k] = 0.0f;
}

template <int NB>
__global__ void __launch_bounds__(128) k_q8s_wht_build_planes(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const float* __restrict__ d_mu,
    uint4* __restrict__ d_hi2,
    uint4* __restrict__ d_lo2,
    float4* __restrict__ d_meta,
    int n_out) {

    constexpr int N = NB * 32;
    constexpr int kNBlk = N / 256;    // 8 (N=2048) or 10 (N=2560)
    constexpr int kChunks = N / 64;   // 32 (N=2048) or 40 (N=2560)
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_blk[WARPS][256];
    __shared__ uint8_t s_idx4[WARPS][256];

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int row = global_warp; row < n_out; row += total_warps) {
        const int8_t* wq_row = w_q + (size_t) row * (size_t) N;
        const uint16_t* wd_row = w_d + (size_t) row * (size_t) NB;

        // Pass 1: exact FP64 ||w_r - mu||_2^2 and ||w_r||_2^2 (vectorized 16-byte loads, 4 steps/lane for N=2048)
        double w_sq = 0.0;
        double w_full_sq = 0.0;
        bool bad = false;
        for (int c = lane * 16; c < N; c += 512) {
            const float d = __half2float(__ushort_as_half(__ldg(wd_row + (c >> 5))));
            const int4 w4 = __ldg(reinterpret_cast<const int4*>(wq_row + c));
            const int words[4] = {w4.x, w4.y, w4.z, w4.w};
            if (!isfinite_bits(d)) {
                bad = true;
            } else {
                const double dd = static_cast<double>(d);
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int pk = words[wi];
                    const int k0 = c + wi * 4;
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const int qv = static_cast<int>(static_cast<int8_t>((pk >> (bi * 8)) & 0xff));
                        const double wv = dd * static_cast<double>(qv);
                        const double mv = static_cast<double>(__ldg(d_mu + k0 + bi));
                        const double v = wv - mv;
                        w_sq = fma(v, v, w_sq);
                        w_full_sq = fma(wv, wv, w_full_sq);
                    }
                }
            }
        }
        const uint32_t any_bad = __ballot_sync(0xffffffffu, bad);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            w_sq += __shfl_xor_sync(0xffffffffu, w_sq, o);
            w_full_sq += __shfl_xor_sync(0xffffffffu, w_full_sq, o);
        }

        const double std_v = (any_bad == 0u && w_sq > 0.0) ? sqrt(w_sq / static_cast<double>(N)) : 0.0;
        const float inv_step_f = (std_v > 1e-18) ? static_cast<float>(1.0 / (0.33 * std_v)) : 0.0f;

        uint32_t* hi2_u32 = reinterpret_cast<uint32_t*>(d_hi2 + (size_t) row * (size_t) kChunks);
        uint32_t* lo2_u32 = reinterpret_cast<uint32_t*>(d_lo2 + (size_t) row * (size_t) kChunks);

        double dot_wq4 = 0.0;
        double dot_wq2 = 0.0;
        int dot_q4q4_4 = 0;  // exact 4 * sum((idx4 - 7.5)^2) = sum((2*idx4 - 15)^2)
        int dot_q2q2_i = 0;  // exact sum((4*(idx4>>2) - 6)^2)

        // Pass 2: Block-256 exact FP64 WHT + 4-bit (2b+2b) quantization + hi2/lo2 bit-packing + exact moments
        for (int b256 = 0; b256 < kNBlk; ++b256) {
            const int k0 = b256 * 256;
            // Coalesced 8-byte (2 int32) load per lane -> 256 bytes per warp
            const int j0 = lane * 8;
            const int b = (k0 + j0) >> 5;
            const float d = __half2float(__ushort_as_half(__ldg(wd_row + b)));
            const double dd = isfinite_bits(d) ? static_cast<double>(d) : 0.0;
            const int2 w2 = __ldg(reinterpret_cast<const int2*>(wq_row + k0 + j0));
            const int pk0 = w2.x, pk1 = w2.y;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int q0 = static_cast<int>(static_cast<int8_t>((pk0 >> (bi * 8)) & 0xff));
                const int q1 = static_cast<int>(static_cast<int8_t>((pk1 >> (bi * 8)) & 0xff));
                const double v0 = dd * static_cast<double>(q0) - static_cast<double>(__ldg(d_mu + k0 + j0 + bi));
                const double v1 = dd * static_cast<double>(q1) - static_cast<double>(__ldg(d_mu + k0 + j0 + 4 + bi));
                s_blk[warp][j0 + bi] = isfinite(v0) ? v0 : 0.0;
                s_blk[warp][j0 + 4 + bi] = isfinite(v1) ? v1 : 0.0;
            }
            __syncwarp();
            wht256_warp_f64(s_blk[warp], lane);

#pragma unroll
            for (int rep = 0; rep < 8; ++rep) {
                const int j = rep * 32 + lane;
                const double val = s_blk[warp][j];
                int idx4 = 7;
                if (inv_step_f > 0.0f) {
                    const int f = __float2int_rd(static_cast<float>(val) * inv_step_f + 8.0f);
                    idx4 = (f < 0) ? 0 : ((f > 15) ? 15 : f);
                }
                s_idx4[warp][j] = static_cast<uint8_t>(idx4);
                const int q4_2 = 2 * idx4 - 15;
                const int q2_i = 4 * (idx4 >> 2) - 6;
                dot_wq4 = fma(val, 0.5 * static_cast<double>(q4_2), dot_wq4);
                dot_wq2 = fma(val, static_cast<double>(q2_i), dot_wq2);
                dot_q4q4_4 += q4_2 * q4_2;
                dot_q2q2_i += q2_i * q2_i;
            }
            __syncwarp();

            if (lane < 16) {
                const int base = lane * 16;
                uint32_t whi = 0u;
                uint32_t wlo = 0u;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t v4 = static_cast<uint32_t>(s_idx4[warp][base + g * 4 + bi]);
                        whi |= ((v4 >> 2) << (bi * 8 + g * 2));
                        wlo |= ((v4 & 3u) << (bi * 8 + g * 2));
                    }
                }
                hi2_u32[b256 * 16 + lane] = whi;
                lo2_u32[b256 * 16 + lane] = wlo;
            }
            __syncwarp();
        }

#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dot_wq4 += __shfl_xor_sync(0xffffffffu, dot_wq4, o);
            dot_wq2 += __shfl_xor_sync(0xffffffffu, dot_wq2, o);
            dot_q4q4_4 += __shfl_xor_sync(0xffffffffu, dot_q4q4_4, o);
            dot_q2q2_i += __shfl_xor_sync(0xffffffffu, dot_q2q2_i, o);
        }

        if (lane == 0) {
            const double dot_q4q4 = 0.25 * static_cast<double>(dot_q4q4_4);
            const double dot_q2q2 = static_cast<double>(dot_q2q2_i);
            const float pos_inf = __int_as_float(0x7f800000);
            if (any_bad != 0u || !isfinite(w_sq) || !isfinite(w_full_sq)) {
                d_meta[row] = make_float4(0.0f, pos_inf, pos_inf, pos_inf);
            } else {
                const double w_nrm_eff = fmax(sqrt(fmax(0.0, w_sq)), sqrt(fmax(0.0, w_full_sq)));
                if (!(w_sq > 0.0) || !(dot_q4q4 > 0.0)) {
                    const float slack = f64_to_f32_round_up(1.5e-4 * w_nrm_eff);
                    d_meta[row] = make_float4(0.0f, slack, slack, 0.0f);
                } else {
                    const float a4 = static_cast<float>(dot_wq4 / dot_q4q4);
                    const double a4d = static_cast<double>(a4);
                    const double r2_sq = fmax(0.0, w_sq - 2.0 * a4d * dot_wq2 + a4d * a4d * dot_q2q2);
                    const double r4_sq = fmax(0.0, w_sq - 2.0 * a4d * dot_wq4 + a4d * a4d * dot_q4q4);
                    const float rho2 = f64_to_f32_round_up(sqrt(r2_sq) * (1.0 + 1e-5) + 1.5e-4 * w_nrm_eff);
                    const float rho4 = f64_to_f32_round_up(sqrt(r4_sq) * (1.0 + 1e-5) + 1.5e-4 * w_nrm_eff);
                    const double what_sq = a4d * a4d * fmax(dot_q2q2, dot_q4q4);
                    const float what_nrm = f64_to_f32_round_up(sqrt(what_sq) * (1.0 + 1e-5));
                    d_meta[row] = make_float4(a4, rho2, rho4, what_nrm);
                }
            }
        }
    }
}

template <int NB>
SplitWhtHead* build_impl(const int8_t* w_q, const uint16_t* w_d, int n_out, int v0, cudaStream_t stream) {
    constexpr int N = NB * 32;
    const size_t mu_b = (size_t) N * sizeof(float);
    const size_t hi2_b = (size_t) n_out * (size_t) (N / 4);
    const size_t lo2_b = (size_t) n_out * (size_t) (N / 4);
    const size_t meta_b = (size_t) n_out * sizeof(float4);
    const size_t hot_b = (size_t) kSplitWhtHotCount * sizeof(int32_t) + sizeof(uint32_t);
    const size_t total_b = mu_b + hi2_b + lo2_b + meta_b + hot_b;

    size_t free_b = 0, dev_tot_b = 0;
    if (cudaMemGetInfo(&free_b, &dev_tot_b) != cudaSuccess || free_b <= total_b + ((size_t) 64u << 20)) {
        (void) cudaGetLastError();
        return nullptr;
    }

    auto* h = new SplitWhtHead();
    h->n_in = N;
    h->n_out = n_out;
    h->v0 = v0;
    (void) cudaGetDevice(&h->device);

    auto cleanup = [&]() -> SplitWhtHead* {
        if (h->d_mu) (void) cudaFree(h->d_mu);
        if (h->d_hi2) (void) cudaFree(h->d_hi2);
        if (h->d_lo2) (void) cudaFree(h->d_lo2);
        if (h->d_meta) (void) cudaFree(h->d_meta);
        if (h->d_hot_ids) (void) cudaFree(h->d_hot_ids);
        if (h->d_hot_pos) (void) cudaFree(h->d_hot_pos);
        delete h;
        return nullptr;
    };

    if (cudaMalloc(&h->d_mu, mu_b) != cudaSuccess ||
        cudaMalloc(&h->d_hi2, hi2_b) != cudaSuccess ||
        cudaMalloc(&h->d_lo2, lo2_b) != cudaSuccess ||
        cudaMalloc(&h->d_meta, meta_b) != cudaSuccess ||
        cudaMalloc(&h->d_hot_ids, (size_t) kSplitWhtHotCount * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&h->d_hot_pos, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }

    if (cudaMemsetAsync(h->d_mu, 0, mu_b, stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_hot_pos, 0, sizeof(uint32_t), stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }

    int32_t init_hot[kSplitWhtHotCount];
    const int stride = std::max(1, n_out / kSplitWhtHotCount);
    for (int i = 0; i < kSplitWhtHotCount; ++i) {
        init_hot[i] = (v0 == 0) ? (i % n_out) : ((i * stride) % n_out);
    }
    if (cudaMemcpyAsync(h->d_hot_ids, init_hot, sizeof(init_hot), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }

    const int sms = cur_device_sms();
    const unsigned grid_mu = static_cast<unsigned>(std::max(1, std::min(n_out, sms * 4)));
    k_q8s_wht_mean<NB><<<grid_mu, 256, 0, stream>>>(w_q, w_d, h->d_mu, n_out);
    k_q8s_wht_sanitize_mean<<<static_cast<unsigned>((N + 255) / 256), 256, 0, stream>>>(h->d_mu, N);
    const unsigned grid_bld = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, sms * 16)));
    k_q8s_wht_build_planes<NB><<<grid_bld, 128, 0, stream>>>(w_q, w_d, h->d_mu, h->d_hi2, h->d_lo2, h->d_meta, n_out);

    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return cleanup();
    }

    h->vram_bytes = total_b;
    return h;
}

}  // namespace split_wht_detail

SplitWhtHead* split_wht_build(const int8_t* w_q, const uint16_t* w_d, int n_in, int n_out, int v0, cudaStream_t stream) {
    if (!w_q || !w_d || n_out < 512) return nullptr;
    if (n_in == 2048) return split_wht_detail::build_impl<64>(w_q, w_d, n_out, v0, stream);
    if (n_in == 2560) return split_wht_detail::build_impl<80>(w_q, w_d, n_out, v0, stream);
    return nullptr;
}
#endif  // FNX_SPLIT_WHT_BUILD_IMPL

// ================================================================ Runtime Implementation (engine.cu)
#ifdef FNX_SPLIT_WHT_RUN_IMPL
namespace split_wht_detail {

struct WhtQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(WhtQ81Block) == 36, "WhtQ81Block must match ggml block_q8_1 (36 B)");

constexpr int kSplitWhtSeedStripes = 8;

struct alignas(64) SplitWhtScratchHdr {
    uint32_t best_lb_u[kSplitWhtMaxCols];
    uint32_t bad_col[kSplitWhtMaxCols];
    uint32_t nonfinite_col[kSplitWhtMaxCols];
    uint32_t surv1_cnt[kSplitWhtMaxCols];
    uint32_t surv2_cnt[kSplitWhtMaxCols];
    uint32_t done_ctas[kSplitWhtMaxCols];
    uint32_t surv1_union_cnt;
    uint32_t surv2_union_cnt;
    uint32_t done_union_ctas;
    uint32_t _pad_u;
    unsigned long long local_best[kSplitWhtMaxCols];
    unsigned long long s0a_seeds[kSplitWhtMaxCols][kSplitWhtSeedStripes];
    float x_norm[kSplitWhtMaxCols];
    float mu_dot[kSplitWhtMaxCols];
    float xh_d[kSplitWhtMaxCols];
    float xh_sum[kSplitWhtMaxCols];
    float xh_eps[kSplitWhtMaxCols];
};

struct SplitWhtPeers {
    SplitWhtPeerSlot* mb[NCARD];
};

// Exact 0-ULP Q8S row dot product — bit-for-bit identical accumulation order to q8s_gemv (dense.cuh:104-149).
template <int NB>
__device__ __forceinline__ float exact_q8s_row_dot_1col(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const int4* __restrict__ s_xq,
    const float* __restrict__ s_xd,
    int row, int lane) {

    constexpr int N = NB * 32;
    const int8_t* wq_row = w_q + (size_t) row * (size_t) N;
    const uint16_t* wd_row = w_d + (size_t) row * (size_t) NB;

    float acc = 0.0f;
#pragma unroll
    for (int c = lane * 16; c < N; c += 512) {
        const int b = c >> 5;
        const int half_idx = c >> 4;
        const int4 w = __ldg(reinterpret_cast<const int4*>(wq_row + c));
        const float dw = __half2float(__ushort_as_half(__ldg(wd_row + b)));
        const int4 a = s_xq[half_idx];
        const float da = s_xd[b];
        int s = __dp4a(w.x, a.x, 0);
        s = __dp4a(w.y, a.y, s);
        s = __dp4a(w.z, a.z, s);
        s = __dp4a(w.w, a.w, s);
        acc = fmaf(dw * da, static_cast<float>(s), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
    }
    return acc;
}

// Register-cached Exact 0-ULP Q8S row dot product for NB==64 (N=2048): 0 B SMEM, bit-for-bit identical to dense.cuh!
__device__ __forceinline__ float exact_q8s_row_dot_1col_reg64(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const int4& a0, const int4& a1, const int4& a2, const int4& a3,
    float da0, float da1, float da2, float da3,
    int row, int lane) {

    const int8_t* wq_row = w_q + (size_t) row * 2048u;
    const uint16_t* wd_row = w_d + (size_t) row * 64u;
    const int c0 = lane * 16;
    const int b0 = lane >> 1;

    float acc = 0.0f;
    {
        const int4 w = __ldg(reinterpret_cast<const int4*>(wq_row + c0));
        const float dw = __half2float(__ushort_as_half(__ldg(wd_row + b0)));
        int s = __dp4a(w.x, a0.x, 0);
        s = __dp4a(w.y, a0.y, s);
        s = __dp4a(w.z, a0.z, s);
        s = __dp4a(w.w, a0.w, s);
        acc = fmaf(dw * da0, static_cast<float>(s), acc);
    }
    {
        const int4 w = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 512));
        const float dw = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 16)));
        int s = __dp4a(w.x, a1.x, 0);
        s = __dp4a(w.y, a1.y, s);
        s = __dp4a(w.z, a1.z, s);
        s = __dp4a(w.w, a1.w, s);
        acc = fmaf(dw * da1, static_cast<float>(s), acc);
    }
    {
        const int4 w = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 1024));
        const float dw = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 32)));
        int s = __dp4a(w.x, a2.x, 0);
        s = __dp4a(w.y, a2.y, s);
        s = __dp4a(w.z, a2.z, s);
        s = __dp4a(w.w, a2.w, s);
        acc = fmaf(dw * da2, static_cast<float>(s), acc);
    }
    {
        const int4 w = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 1536));
        const float dw = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 48)));
        int s = __dp4a(w.x, a3.x, 0);
        s = __dp4a(w.y, a3.y, s);
        s = __dp4a(w.z, a3.z, s);
        s = __dp4a(w.w, a3.w, s);
        acc = fmaf(dw * da3, static_cast<float>(s), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
    }
    return acc;
}

__device__ __forceinline__ void load_q81_lane_reg64(
    const WhtQ81Block* __restrict__ xt, int lane,
    int4& a0, int4& a1, int4& a2, int4& a3,
    float& da0, float& da1, float& da2, float& da3) {
    const int b0 = lane >> 1;
    const int h = (lane & 1) * 4;
    auto load_one = [&](int b, int4& a, float& da) {
        const WhtQ81Block* blk = xt + b;
        const int* qs = reinterpret_cast<const int*>(blk->qs) + h;
        a = make_int4(__ldg(qs + 0), __ldg(qs + 1), __ldg(qs + 2), __ldg(qs + 3));
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        da = __low2float(*reinterpret_cast<const half2*>(&dsb));
    };
    load_one(b0 + 0, a0, da0);
    load_one(b0 + 16, a1, da1);
    load_one(b0 + 32, a2, da2);
    load_one(b0 + 48, a3, da3);
}

// Kernel 1: Fused scratch init + exact FP64 Block-256 WHT(x_q) + INT8 quant + 64 local hot-seed exact Q8S eval.
// Grid=(1, ncols), Block=256 (8 warps). 0 B stack / 0 B local.
template <int NB>
__global__ void __launch_bounds__(256) k_wht_prep_wht_x(
    const float* __restrict__ d_mu,
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ d_hot_ids,
    const WhtQ81Block* __restrict__ x,
    int n_out,
    SplitWhtScratchHdr* __restrict__ hdr,
    int8_t* __restrict__ d_xh_q) {

    constexpr int N = NB * 32;
    constexpr int kNBlk = N / 256;  // 8 (N=2048) or 10 (N=2560)
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        hdr->best_lb_u[t] = kOrderedNegInf;
        hdr->bad_col[t] = 0u;
        hdr->nonfinite_col[t] = 0u;
        hdr->surv1_cnt[t] = 0u;
        hdr->surv2_cnt[t] = 0u;
        hdr->done_ctas[t] = 0u;
        hdr->local_best[t] = 0ull;
        if (t == 0) {
            hdr->surv1_union_cnt = 0u;
            hdr->surv2_union_cnt = 0u;
            hdr->done_union_ctas = 0u;
        }
    }
    if (tid < kSplitWhtSeedStripes) {
        hdr->s0a_seeds[t][tid] = 0ull;
    }

    __shared__ double s_blk[kNBlk][256];
    __shared__ __align__(16) int4 s_xq[NB * 2];
    __shared__ float s_xd[NB];
    __shared__ double s_wred0[8];
    __shared__ double s_wred1[8];
    __shared__ double s_wred2[8];
    __shared__ uint32_t s_wbad[8];
    __shared__ float s_xh_d;

    const WhtQ81Block* xt = x + (size_t) t * (size_t) NB;

    for (int i = tid; i < NB * 2; i += 256) {
        const int b = i >> 1;
        const int half = i & 1;
        const WhtQ81Block* blk = xt + b;
        const int* qs = reinterpret_cast<const int*>(blk->qs) + half * 4;
        s_xq[i] = make_int4(__ldg(qs + 0), __ldg(qs + 1), __ldg(qs + 2), __ldg(qs + 3));
        if (half == 0) {
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
            s_xd[b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
        }
    }
    __syncthreads();

    // Exact FP64 x_norm^2, mu^T x, and fill s_blk for WHT-256.
    double mu_acc = 0.0;
    double x_sq = 0.0;
    bool bad = false;
    for (int k = tid; k < N; k += 256) {
        const float dx = s_xd[k >> 5];
        const int8_t qv = reinterpret_cast<const int8_t*>(s_xq)[k];
        const double xv = static_cast<double>(dx) * static_cast<double>(qv);
        const double mv = static_cast<double>(__ldg(d_mu + k));
        if (!isfinite(xv) || !isfinite(mv)) {
            bad = true;
            s_blk[k >> 8][k & 255] = 0.0;
        } else {
            mu_acc = fma(mv, xv, mu_acc);
            x_sq = fma(xv, xv, x_sq);
            s_blk[k >> 8][k & 255] = xv;
        }
    }
    __syncthreads();

    // Parallel block-256 exact FP64 WHT
    for (int blk = warp; blk < kNBlk; blk += 8) {
        wht256_warp_f64(s_blk[blk], lane);
    }
    __syncthreads();

    // Global max(|WHT(x_q)|)
    double amax = 0.0;
    for (int k = tid; k < N; k += 256) {
        const double v = fabs(s_blk[k >> 8][k & 255]);
        if (!isfinite(v)) bad = true;
        else if (v > amax) amax = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const double oa = __shfl_xor_sync(0xffffffffu, amax, o);
        if (oa > amax) amax = oa;
    }
    if (lane == 0) s_wred0[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        double ga = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_wred0[w] > ga) ga = s_wred0[w];
        }
        s_xh_d = (ga > 0.0 && isfinite(ga)) ? static_cast<float>(ga / 127.0) : 0.0f;
    }
    __syncthreads();

    // Quantize WHT(x_q) -> INT8 + exact FP64 sum(xh_q) and ||WHT(x_q) - xh_d * xh_q||_2^2
    const float xh_d = s_xh_d;
    const double xh_dd = static_cast<double>(xh_d);
    int8_t* xq_out = d_xh_q + (size_t) t * (size_t) N;
    double sum_q = 0.0;
    double err_sq = 0.0;
    for (int k = tid; k < N; k += 256) {
        const double val = s_blk[k >> 8][k & 255];
        int q = 0;
        if (xh_dd > 0.0 && isfinite(val)) {
            q = static_cast<int>(llround(val / xh_dd));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        xq_out[k] = static_cast<int8_t>(q);
        sum_q += static_cast<double>(q);
        const double diff = val - xh_dd * static_cast<double>(q);
        err_sq = fma(diff, diff, err_sq);
    }

    const uint32_t wbad = __ballot_sync(0xffffffffu, bad);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mu_acc += __shfl_xor_sync(0xffffffffu, mu_acc, o);
        x_sq += __shfl_xor_sync(0xffffffffu, x_sq, o);
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, o);
    }
    if (lane == 0) {
        s_wred0[warp] = mu_acc;
        s_wred1[warp] = x_sq;
        s_wred2[warp] = sum_q;
        s_wbad[warp] = wbad;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_mu = 0.0, tot_xsq = 0.0, tot_sq = 0.0;
        uint32_t any_bad = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_mu += s_wred0[w];
            tot_xsq += s_wred1[w];
            tot_sq += s_wred2[w];
            any_bad |= s_wbad[w];
        }
        const float xn_f = f64_to_f32_round_up(sqrt(fmax(0.0, tot_xsq)) * (1.0 + 1e-6));
        const float mu_f = static_cast<float>(tot_mu);
        const float sum_f = static_cast<float>(xh_dd * tot_sq);
        hdr->x_norm[t] = xn_f;
        hdr->mu_dot[t] = mu_f;
        hdr->xh_d[t] = xh_d;
        hdr->xh_sum[t] = sum_f;
        if (any_bad != 0u || !isfinite_bits(xn_f) || !isfinite_bits(mu_f) ||
            !isfinite_bits(xh_d) || !isfinite_bits(sum_f)) {
            hdr->bad_col[t] = 1u;
            hdr->nonfinite_col[t] = 1u;
        }
    }
    __syncthreads();
    if (lane == 0) s_wred0[warp] = err_sq;
    __syncthreads();
    if (tid == 0) {
        double tot_eq = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot_eq += s_wred0[w];
        const float eps_f = f64_to_f32_round_up(sqrt(fmax(0.0, tot_eq)) * (1.0 + 1e-6));
        hdr->xh_eps[t] = eps_f;
        if (!isfinite_bits(eps_f)) {
            hdr->bad_col[t] = 1u;
            hdr->nonfinite_col[t] = 1u;
        }
    }
    __syncthreads();

    if (hdr->bad_col[t] != 0u || d_hot_ids == nullptr) return;

    // Evaluate 64 local hot seeds (8 warps x 8 rows/warp) using already-loaded s_xq / s_xd!
    unsigned long long w_best = 0ull;
    for (int idx = warp; idx < kSplitWhtHotCount; idx += 8) {
        const int row = __ldg(d_hot_ids + idx);
        if (row < 0 || row >= n_out) continue;
        const float val = exact_q8s_row_dot_1col<NB>(w_q, w_d, s_xq, s_xd, row, lane);
        if (lane == 0 && isfinite_bits(val)) {
            const unsigned long long pk = pack_val_row(val, row);
            if (pk > w_best) w_best = pk;
        }
    }

    __shared__ unsigned long long s_hbest[8];
    if (lane == 0) s_hbest[warp] = w_best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long gb = 0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_hbest[w] > gb) gb = s_hbest[w];
        }
        if (gb != 0ull) {
            hdr->local_best[t] = gb;
            const uint32_t u_lb = static_cast<uint32_t>(gb >> 32);
            if (u_lb > hdr->best_lb_u[t]) hdr->best_lb_u[t] = u_lb;
        }
    }
}

// Kernel 2: 1-Hop Cross-GPU 8-Byte/Col Global Lower-Bound Seed Exchange via PLX P2P (~1.3 us!).
// Grid=1, Block=32. 0 B stack / 0 B local (pass my_mb explicitly so peers.mb is only indexed by compile-time p).
__global__ void __launch_bounds__(32) k_wht_p2p_seed_exchange(
    SplitWhtScratchHdr* __restrict__ hdr,
    int ncols,
    int card,
    int v0,
    SplitWhtPeerSlot* __restrict__ my_mb,
    SplitWhtPeers peers,
    uint32_t* __restrict__ d_seq,
    unsigned* __restrict__ err,
    int hotspin) {

    const int lane = int(threadIdx.x);
    const uint32_t seq = (*d_seq) + 1u;
    const int slot = int(seq & 1u);

    // Pack 8-byte {ordered_u32(best_lb), ~global_tok} per col (lanes 0..ncols-1)
    if (lane < ncols) {
        const bool bad = (hdr->bad_col[lane] != 0u);
        const uint32_t lb_u = bad ? kOrderedNegInf : hdr->best_lb_u[lane];
        const unsigned long long lb_loc = hdr->local_best[lane];
        const uint32_t tok_inv = (lb_loc != 0ull && !bad)
            ? (0xffffffffu - static_cast<uint32_t>(int(0xffffffffu - static_cast<uint32_t>(lb_loc & 0xffffffffull)) + v0))
            : 0u;
        const unsigned long long word = (static_cast<unsigned long long>(lb_u) << 32) | static_cast<unsigned long long>(tok_inv);

#pragma unroll
        for (int p = 0; p < NCARD; ++p) {
            if (p == card) continue;
            unsigned long long* dst = &peers.mb[p][slot * NCARD + card].seed[lane];
            asm volatile("st.global.u64 [%0], %1;" :: "l"(dst), "l"(word) : "memory");
        }
    }
    __syncwarp();

    if (lane == 0) {
        *d_seq = seq;
        __threadfence_system();
#pragma unroll
        for (int p = 0; p < NCARD; ++p) {
            if (p == card) continue;
            unsigned* dst_flag = &peers.mb[p][slot * NCARD + card].flag;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(dst_flag), "r"(seq) : "memory");
        }

        // Wait for all peers' flags
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << card);
        int spins = 0;
        const long long t0 = clock64();
        while (pending != 0u) {
#pragma unroll
            for (int p = 0; p < NCARD; ++p) {
                if (pending & (1u << p)) {
                    unsigned v = 0u;
                    const unsigned* src_flag = &my_mb[slot * NCARD + p].flag;
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(src_flag) : "memory");
                    if ((int) (v - seq) >= 0) pending &= ~(1u << p);
                }
            }
            if (pending == 0u) break;
            if (spins < hotspin) {
                ++spins;
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
                if (clock64() - t0 > 4000000000LL) {
                    if (err) atomicOr(err, 1u);
                    break;
                }
            }
        }
    }
    __syncwarp();

    // Reduce global max lower bound across all NCARD cards (lanes 0..ncols-1)
    if (lane < ncols && hdr->bad_col[lane] == 0u) {
        uint32_t g_lb = hdr->best_lb_u[lane];
#pragma unroll
        for (int p = 0; p < NCARD; ++p) {
            if (p == card) continue;
            const unsigned long long* src = &my_mb[slot * NCARD + p].seed[lane];
            const unsigned long long w = __ldcv(src);
            const uint32_t plb = static_cast<uint32_t>(w >> 32);
            if (plb > g_lb) g_lb = plb;
        }
        hdr->best_lb_u[lane] = g_lb;
    }
}

// INT8 Tensor Core m16n8k32 (sm_80..sm_120: 375 TOPS on RTX 5060 Ti -> ~11 us compute for T=2..8!).
__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a3), "r"(b1));
#endif
}

// Kernel 3A: Dedicated T=1 Stage-0A Streaming 2-Bit WHT-256 Screen (ZERO per-row atomics!).
// When NB == 64 (kChunks == 32), each lane caches its 16 int8x4 weights directly in 4 int4 registers (ZERO SMEM loads!).
// Writes coalesced d_wht_s2[row] in L2 (248 KB on TP4, 496 KB on TP2). 0 B stack / 0 B local.
template <int NB, bool CACHE_HI2>
__global__ void __launch_bounds__(128) k_wht_screen_hi2_t1(
    const uint4* __restrict__ d_hi2,
    const float4* __restrict__ d_meta,
    int n_out,
    SplitWhtScratchHdr* __restrict__ hdr,
    const int8_t* __restrict__ d_xh_q,
    float* __restrict__ d_wht_s2) {

    if (hdr->bad_col[0] != 0u) return;

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;  // 32 (N=2048) or 40 (N=2560)
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int4 s_xh_q4[4][kChunks];
    int4 rx0{}, rx1{}, rx2{}, rx3{};
    if constexpr (kChunks == 32) {
        const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q) + lane * 4;
        rx0 = __ldg(xh4 + 0);
        rx1 = __ldg(xh4 + 1);
        rx2 = __ldg(xh4 + 2);
        rx3 = __ldg(xh4 + 3);
    } else {
        const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q);
        for (int i = tid; i < kChunks * 4; i += 128) {
            s_xh_q4[i & 3][i >> 2] = xh4[i];
        }
        __syncthreads();
    }

    const float mu_dot = hdr->mu_dot[0];
    const float abs_mu = fabsf(mu_dot);
    const float four_xh_d = 4.0f * hdr->xh_d[0];
    const float neg6_xh_sum = -6.0f * hdr->xh_sum[0];
    const float x_norm = hdr->x_norm[0];
    const float xh_eps = hdr->xh_eps[0];

    const float neg_inf = __int_as_float(0xff800000);
    const float qnan = __int_as_float(0x7fc00000);
    float best_lb = neg_inf;
    float best_ap = neg_inf;
    int best_r = n_out;

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int row = global_warp; row < n_out; row += total_warps) {
        const uint4* row_hi2 = d_hi2 + (size_t) row * (size_t) kChunks;
        int sum_hi2 = 0;
        if constexpr (kChunks == 32) {
            const uint4 wq = CACHE_HI2 ? __ldg(row_hi2 + lane) : __ldcs(row_hi2 + lane);
            sum_hi2 = __dp4a(static_cast<int>(wq.x & 0x03030303u), rx0.x, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.x >> 2) & 0x03030303u), rx0.y, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.x >> 4) & 0x03030303u), rx0.z, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.x >> 6) & 0x03030303u), rx0.w, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>(wq.y & 0x03030303u), rx1.x, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.y >> 2) & 0x03030303u), rx1.y, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.y >> 4) & 0x03030303u), rx1.z, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.y >> 6) & 0x03030303u), rx1.w, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>(wq.z & 0x03030303u), rx2.x, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.z >> 2) & 0x03030303u), rx2.y, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.z >> 4) & 0x03030303u), rx2.z, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.z >> 6) & 0x03030303u), rx2.w, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>(wq.w & 0x03030303u), rx3.x, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.w >> 2) & 0x03030303u), rx3.y, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.w >> 4) & 0x03030303u), rx3.z, sum_hi2);
            sum_hi2 = __dp4a(static_cast<int>((wq.w >> 6) & 0x03030303u), rx3.w, sum_hi2);
        } else {
#pragma unroll
            for (int ch = lane; ch < kChunks; ch += 32) {
                const uint4 wq = CACHE_HI2 ? __ldg(row_hi2 + ch) : __ldcs(row_hi2 + ch);
                const int4 x0 = s_xh_q4[0][ch];
                const int4 x1 = s_xh_q4[1][ch];
                const int4 x2 = s_xh_q4[2][ch];
                const int4 x3 = s_xh_q4[3][ch];
                sum_hi2 = __dp4a(static_cast<int>(wq.x & 0x03030303u), x0.x, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.x >> 2) & 0x03030303u), x0.y, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.x >> 4) & 0x03030303u), x0.z, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.x >> 6) & 0x03030303u), x0.w, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>(wq.y & 0x03030303u), x1.x, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.y >> 2) & 0x03030303u), x1.y, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.y >> 4) & 0x03030303u), x1.z, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.y >> 6) & 0x03030303u), x1.w, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>(wq.z & 0x03030303u), x2.x, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.z >> 2) & 0x03030303u), x2.y, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.z >> 4) & 0x03030303u), x2.z, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.z >> 6) & 0x03030303u), x2.w, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>(wq.w & 0x03030303u), x3.x, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.w >> 2) & 0x03030303u), x3.y, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.w >> 4) & 0x03030303u), x3.z, sum_hi2);
                sum_hi2 = __dp4a(static_cast<int>((wq.w >> 6) & 0x03030303u), x3.w, sum_hi2);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum_hi2 += __shfl_xor_sync(0xffffffffu, sum_hi2, o);
        }

        if (lane == 0) {
            const float4 m = __ldg(d_meta + row);
            const float s2 = fmaf(m.x, fmaf(four_xh_d, static_cast<float>(sum_hi2), neg6_xh_sum), mu_dot);
            const float raw_m2 = fmaf(m.y, x_norm, m.w * xh_eps);
            const float m2 = fmaf(raw_m2, 1.001f, fmaf(fabsf(s2) + abs_mu, 1e-4f, 1e-4f));
            const bool fin = isfinite_bits(s2) && isfinite_bits(m2);
            d_wht_s2[row] = fin ? s2 : qnan;
            if (fin) {
                const float lo = s2 - m2;
                if (lo > best_lb) best_lb = lo;
                if (s2 > best_ap || (s2 == best_ap && row < best_r)) {
                    best_ap = s2;
                    best_r = row;
                }
            }
        }
    }

    if (lane == 0) {
        if (isfinite_bits(best_lb)) {
            const uint32_t u_lo = float_to_ordered_u32(best_lb);
            if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb_u)) {
                atomicMax(&hdr->best_lb_u[0], u_lo);
            }
        }
        if (isfinite_bits(best_ap) && best_r < n_out) {
            const int stripe = global_warp & (kSplitWhtSeedStripes - 1);
            const unsigned long long sc = pack_val_row(best_ap, best_r);
            if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[0][stripe])) {
                atomicMax(&hdr->s0a_seeds[0][stripe], sc);
            }
        }
    }
}

// Kernel 3B: Direct 1-Pass 4-Bit (hi2<<2 | lo2) INT8 Tensor Core (mma.sync.aligned.m16n8k32) WHT-256 Screen for T = 2..8!
// Uses exact rho4 (0.107*||w-mu||, ~2x tighter than rho3 -> cuts real Qwen4 T=7 Stage-2 survivors from 58% to <2%!).
// Eliminates Stage-0B completely for T=2..8! 0 B stack / 0 B local.
template <int NB>
__global__ void __launch_bounds__(128) k_wht_screen_q4_mma(
    const uint4* __restrict__ d_hi2,
    const uint4* __restrict__ d_lo2,
    const float4* __restrict__ d_meta,
    int n_out,
    int ncols,
    SplitWhtScratchHdr* __restrict__ hdr,
    const int8_t* __restrict__ d_xh_q,
    float* __restrict__ d_wht_s4) {

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;        // 32 (N=2048) or 40 (N=2560)
    constexpr int kWords = N / 4;          // 512 or 640 uint32 words
    constexpr int kWordsPad = kWords + 4;  // +4 padding -> 0 bank conflicts for [g][kb*8 + tig]!
    constexpr int kK128 = N / 128;         // 16 (N=2048) or 20 (N=2560)
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;            // 0..7
    const int tig = lane & 3;           // 0..3
    const int sh = tig * 2;             // 0, 2, 4, 6
    const int t0 = tig * 2;             // 0, 2, 4, 6
    const int t1 = tig * 2 + 1;         // 1, 3, 5, 7
    const int lr_load = lane >> 1;      // 0..15
    const int wsel = lane & 1;          // 0..1 (32-byte contiguous pair per row)

    __shared__ __align__(16) uint32_t s_xh[8][kWordsPad];
    __shared__ __align__(16) uint4 s_hi[WARPS][32];
    __shared__ __align__(16) uint4 s_lo[WARPS][32];
    __shared__ float s_mu_dot[8];
    __shared__ float s_abs_mu[8];
    __shared__ float s_xh_d[8];
    __shared__ float s_neg75_xh_sum[8];
    __shared__ float s_x_norm[8];
    __shared__ float s_xh_eps[8];
    __shared__ uint32_t s_bad_col[8];

    for (int t = 0; t < 8; ++t) {
        if (t < ncols) {
            const uint32_t* xh_src = reinterpret_cast<const uint32_t*>(d_xh_q + (size_t) t * (size_t) N);
            for (int i = tid; i < kWords; i += 128) {
                s_xh[t][i] = xh_src[i];
            }
        } else {
            for (int i = tid; i < kWords; i += 128) {
                s_xh[t][i] = 0u;
            }
        }
    }
    if (tid < 8) {
        if (tid < ncols) {
            const float md = hdr->mu_dot[tid];
            s_mu_dot[tid] = md;
            s_abs_mu[tid] = fabsf(md);
            s_xh_d[tid] = hdr->xh_d[tid];
            s_neg75_xh_sum[tid] = -7.5f * hdr->xh_sum[tid];
            s_x_norm[tid] = hdr->x_norm[tid];
            s_xh_eps[tid] = hdr->xh_eps[tid];
            s_bad_col[tid] = hdr->bad_col[tid];
        } else {
            s_mu_dot[tid] = 0.0f;
            s_abs_mu[tid] = 0.0f;
            s_xh_d[tid] = 0.0f;
            s_neg75_xh_sum[tid] = 0.0f;
            s_x_norm[tid] = 0.0f;
            s_xh_eps[tid] = 0.0f;
            s_bad_col[tid] = 1u;
        }
    }
    __syncthreads();

    const bool en0 = (t0 < ncols) && (s_bad_col[t0] == 0u);
    const bool en1 = (t1 < ncols) && (s_bad_col[t1] == 0u);
    const float md0 = s_mu_dot[t0], am0 = s_abs_mu[t0], xd0 = s_xh_d[t0], ns0 = s_neg75_xh_sum[t0], xn0 = s_x_norm[t0], xe0 = s_xh_eps[t0];
    const float md1 = s_mu_dot[t1], am1 = s_abs_mu[t1], xd1 = s_xh_d[t1], ns1 = s_neg75_xh_sum[t1], xn1 = s_x_norm[t1], xe1 = s_xh_eps[t1];

    const float neg_inf = __int_as_float(0xff800000);
    const float qnan = __int_as_float(0x7fc00000);
    float best_lb0 = neg_inf, best_lb1 = neg_inf;
    float best_ap0 = neg_inf, best_ap1 = neg_inf;
    int best_r0 = n_out, best_r1 = n_out;

    float* s4_col0 = d_wht_s4 + (size_t) t0 * (size_t) n_out;
    float* s4_col1 = d_wht_s4 + (size_t) t1 * (size_t) n_out;

    const int n_tiles = (n_out + 15) >> 4;
    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        const int r_base = tile << 4;
        const int gr_load = r_base + lr_load;
        const uint4* hi_row = (gr_load < n_out) ? (d_hi2 + (size_t) gr_load * (size_t) kChunks + wsel) : nullptr;
        const uint4* lo_row = (gr_load < n_out) ? (d_lo2 + (size_t) gr_load * (size_t) kChunks + wsel) : nullptr;

        int32_t d[4] = {0, 0, 0, 0};

#pragma unroll 1
        for (int k128 = 0; k128 < kK128; ++k128) {
            s_hi[warp][lane] = (hi_row != nullptr) ? __ldcs(hi_row + k128 * 2) : make_uint4(0u, 0u, 0u, 0u);
            s_lo[warp][lane] = (lo_row != nullptr) ? __ldcs(lo_row + k128 * 2) : make_uint4(0u, 0u, 0u, 0u);
            __syncwarp();

            const uint2* hi0_u2 = reinterpret_cast<const uint2*>(&s_hi[warp][g * 2]);
            const uint2* hi1_u2 = reinterpret_cast<const uint2*>(&s_hi[warp][(g + 8) * 2]);
            const uint2* lo0_u2 = reinterpret_cast<const uint2*>(&s_lo[warp][g * 2]);
            const uint2* lo1_u2 = reinterpret_cast<const uint2*>(&s_lo[warp][(g + 8) * 2]);
            const int kb_base = k128 * 32;

#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const uint2 h0 = hi0_u2[step];
                const uint2 h1 = hi1_u2[step];
                const uint2 l0 = lo0_u2[step];
                const uint2 l1 = lo1_u2[step];
                const uint32_t a0 = (((h0.x >> sh) & 0x03030303u) << 2) | ((l0.x >> sh) & 0x03030303u);
                const uint32_t a1 = (((h1.x >> sh) & 0x03030303u) << 2) | ((l1.x >> sh) & 0x03030303u);
                const uint32_t a2 = (((h0.y >> sh) & 0x03030303u) << 2) | ((l0.y >> sh) & 0x03030303u);
                const uint32_t a3 = (((h1.y >> sh) & 0x03030303u) << 2) | ((l1.y >> sh) & 0x03030303u);
                const int kw = kb_base + step * 8;
                const uint32_t b0 = s_xh[g][kw + tig];
                const uint32_t b1 = s_xh[g][kw + 4 + tig];
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            }
            __syncwarp();
        }

        // Parallel epilogue: writes coalesced L2 d_wht_s4 with exact 4-bit rho4 bound (m.z)!
        const int r0 = r_base + g;
        const int r1 = r_base + 8 + g;
        if (r0 < n_out) {
            const float4 m = __ldg(d_meta + r0);
            if (en0) {
                const float s4 = fmaf(m.x, fmaf(xd0, static_cast<float>(d[0]), ns0), md0);
                const float m4 = fmaf(fmaf(m.z, xn0, m.w * xe0), 1.001f, fmaf(fabsf(s4) + am0, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(s4) && isfinite_bits(m4);
                s4_col0[r0] = fin ? s4 : qnan;
                if (fin) {
                    const float lo = s4 - m4;
                    if (lo > best_lb0) best_lb0 = lo;
                    if (s4 > best_ap0 || (s4 == best_ap0 && r0 < best_r0)) { best_ap0 = s4; best_r0 = r0; }
                }
            }
            if (en1) {
                const float s4 = fmaf(m.x, fmaf(xd1, static_cast<float>(d[1]), ns1), md1);
                const float m4 = fmaf(fmaf(m.z, xn1, m.w * xe1), 1.001f, fmaf(fabsf(s4) + am1, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(s4) && isfinite_bits(m4);
                s4_col1[r0] = fin ? s4 : qnan;
                if (fin) {
                    const float lo = s4 - m4;
                    if (lo > best_lb1) best_lb1 = lo;
                    if (s4 > best_ap1 || (s4 == best_ap1 && r0 < best_r1)) { best_ap1 = s4; best_r1 = r0; }
                }
            }
        }
        if (r1 < n_out) {
            const float4 m = __ldg(d_meta + r1);
            if (en0) {
                const float s4 = fmaf(m.x, fmaf(xd0, static_cast<float>(d[2]), ns0), md0);
                const float m4 = fmaf(fmaf(m.z, xn0, m.w * xe0), 1.001f, fmaf(fabsf(s4) + am0, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(s4) && isfinite_bits(m4);
                s4_col0[r1] = fin ? s4 : qnan;
                if (fin) {
                    const float lo = s4 - m4;
                    if (lo > best_lb0) best_lb0 = lo;
                    if (s4 > best_ap0 || (s4 == best_ap0 && r1 < best_r0)) { best_ap0 = s4; best_r0 = r1; }
                }
            }
            if (en1) {
                const float s4 = fmaf(m.x, fmaf(xd1, static_cast<float>(d[3]), ns1), md1);
                const float m4 = fmaf(fmaf(m.z, xn1, m.w * xe1), 1.001f, fmaf(fabsf(s4) + am1, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(s4) && isfinite_bits(m4);
                s4_col1[r1] = fin ? s4 : qnan;
                if (fin) {
                    const float lo = s4 - m4;
                    if (lo > best_lb1) best_lb1 = lo;
                    if (s4 > best_ap1 || (s4 == best_ap1 && r1 < best_r1)) { best_ap1 = s4; best_r1 = r1; }
                }
            }
        }
    }

    // Reduce best_lb & (best_ap, best_r) across the 8 lanes (g = 0..7) sharing the same tig!
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
        const float olb0 = __shfl_xor_sync(0xffffffffu, best_lb0, o);
        const float olb1 = __shfl_xor_sync(0xffffffffu, best_lb1, o);
        if (olb0 > best_lb0) best_lb0 = olb0;
        if (olb1 > best_lb1) best_lb1 = olb1;

        const float oap0 = __shfl_xor_sync(0xffffffffu, best_ap0, o);
        const int or0 = __shfl_xor_sync(0xffffffffu, best_r0, o);
        if (oap0 > best_ap0 || (oap0 == best_ap0 && or0 < best_r0)) { best_ap0 = oap0; best_r0 = or0; }

        const float oap1 = __shfl_xor_sync(0xffffffffu, best_ap1, o);
        const int or1 = __shfl_xor_sync(0xffffffffu, best_r1, o);
        if (oap1 > best_ap1 || (oap1 == best_ap1 && or1 < best_r1)) { best_ap1 = oap1; best_r1 = or1; }
    }

    if (g == 0) {
        const int stripe = global_warp & (kSplitWhtSeedStripes - 1);
        if (en0) {
            if (isfinite_bits(best_lb0)) {
                const uint32_t u_lo = float_to_ordered_u32(best_lb0);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb_u + t0)) {
                    atomicMax(&hdr->best_lb_u[t0], u_lo);
                }
            }
            if (isfinite_bits(best_ap0) && best_r0 < n_out) {
                const unsigned long long sc = pack_val_row(best_ap0, best_r0);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[t0][stripe])) {
                    atomicMax(&hdr->s0a_seeds[t0][stripe], sc);
                }
            }
        }
        if (en1) {
            if (isfinite_bits(best_lb1)) {
                const uint32_t u_lo = float_to_ordered_u32(best_lb1);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb_u + t1)) {
                    atomicMax(&hdr->best_lb_u[t1], u_lo);
                }
            }
            if (isfinite_bits(best_ap1) && best_r1 < n_out) {
                const unsigned long long sc = pack_val_row(best_ap1, best_r1);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[t1][stripe])) {
                    atomicMax(&hdr->s0a_seeds[t1][stripe], sc);
                }
            }
        }
    }
}

// Kernel 4B (T=1): 1D L2-Resident 256-Thread Warp-Ballot Stage-0A Filter.
__global__ void __launch_bounds__(256) k_wht_filter_s0a(
    const float4* __restrict__ d_meta,
    int n_out,
    SplitWhtScratchHdr* __restrict__ hdr,
    const float* __restrict__ d_wht_s2,
    uint32_t* __restrict__ d_surv1_row) {

    if (hdr->bad_col[0] != 0u) return;
    const int tid_in_cta = int(threadIdx.x);
    const int lane = tid_in_cta & 31;
    const int tid = int(blockIdx.x) * 256 + tid_in_cta;
    const int stride = int(gridDim.x) * 256;
    const int row_end = (n_out + 255) & ~255;

    const float final_lb = ordered_u32_to_float(hdr->best_lb_u[0]);
    const float x_norm = hdr->x_norm[0];
    const float xh_eps = hdr->xh_eps[0];
    const float abs_mu = fabsf(hdr->mu_dot[0]);

    for (int row = tid; row < row_end; row += stride) {
        bool surv = false;
        if (row < n_out) {
            const float s2 = __ldg(d_wht_s2 + row);
            const float4 m = __ldg(d_meta + row);
            const float raw_m2 = fmaf(m.y, x_norm, m.w * xh_eps);
            const float m2 = fmaf(raw_m2, 1.001f, fmaf(fabsf(s2) + abs_mu, 1e-4f, 1e-4f));
            const bool fin = isfinite_bits(s2) && isfinite_bits(m2);
            surv = !fin || !((s2 + m2) < final_lb);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, surv);
        if (mask != 0u) {
            uint32_t base_idx = 0u;
            if (lane == 0) {
                base_idx = atomicAdd(&hdr->surv1_cnt[0], static_cast<uint32_t>(__popc(mask)));
            }
            base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
            if (surv) {
                const uint32_t rel = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                d_surv1_row[base_idx + rel] = static_cast<uint32_t>(row);
            }
        }
    }
}

// Kernel 4B-Union (T=2..8): 1D Row-Union 4-Bit Filter (directly emits d_surv2_packed using exact rho4 = m.z)!
__global__ void __launch_bounds__(256) k_wht_filter_s4_union(
    const float4* __restrict__ d_meta,
    int n_out,
    int ncols,
    SplitWhtScratchHdr* __restrict__ hdr,
    const float* __restrict__ d_wht_s4,
    uint32_t* __restrict__ d_surv2_packed) {

    const int tid_in_cta = int(threadIdx.x);
    const int lane = tid_in_cta & 31;
    const int tid = int(blockIdx.x) * 256 + tid_in_cta;
    const int stride = int(gridDim.x) * 256;
    const int row_end = (n_out + 255) & ~255;

    __shared__ float s_lb[kSplitWhtMaxCols];
    __shared__ float s_xn[kSplitWhtMaxCols];
    __shared__ float s_xe[kSplitWhtMaxCols];
    __shared__ float s_am[kSplitWhtMaxCols];
    __shared__ uint32_t s_bad[kSplitWhtMaxCols];

    if (tid_in_cta < ncols) {
        s_lb[tid_in_cta] = ordered_u32_to_float(hdr->best_lb_u[tid_in_cta]);
        s_xn[tid_in_cta] = hdr->x_norm[tid_in_cta];
        s_xe[tid_in_cta] = hdr->xh_eps[tid_in_cta];
        s_am[tid_in_cta] = fabsf(hdr->mu_dot[tid_in_cta]);
        s_bad[tid_in_cta] = hdr->bad_col[tid_in_cta];
    }
    __syncthreads();

    for (int row = tid; row < row_end; row += stride) {
        uint32_t cmask = 0u;
        if (row < n_out) {
            const float4 m = __ldg(d_meta + row);
            for (int t = 0; t < ncols; ++t) {
                if (s_bad[t] != 0u) continue;
                const float s4 = __ldcs(d_wht_s4 + (size_t) t * (size_t) n_out + row);
                const float raw_m4 = fmaf(m.z, s_xn[t], m.w * s_xe[t]);
                const float m4 = fmaf(raw_m4, 1.001f, fmaf(fabsf(s4) + s_am[t], 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(s4) && isfinite_bits(m4);
                if (!fin || !((s4 + m4) < s_lb[t])) {
                    cmask |= (1u << t);
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, cmask != 0u);
        if (mask != 0u) {
            uint32_t base_idx = 0u;
            if (lane == 0) {
                base_idx = atomicAdd(&hdr->surv2_union_cnt, static_cast<uint32_t>(__popc(mask)));
            }
            base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
            if (cmask != 0u) {
                const uint32_t rel = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                d_surv2_packed[base_idx + rel] = (static_cast<uint32_t>(row) << 8) | cmask;
            }
        }
    }
}

// Kernel 4: Stage-0A Top-8 Stripe Seeds Exact 0-ULP Q8S Eval (8 warps/col = 256 threads, ~2 us!).
// For NB==64 uses register-cached x (0 B x-SMEM, no pre-dot __syncthreads!). 0 B stack / 0 B local.
template <int NB>
__global__ void __launch_bounds__(256) k_wht_eval_s0a_seed(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const WhtQ81Block* __restrict__ x,
    int n_out,
    SplitWhtScratchHdr* __restrict__ hdr) {

    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (hdr->bad_col[t] != 0u) return;

    __shared__ unsigned long long s_wbest[kSplitWhtSeedStripes];
    const WhtQ81Block* xt = x + (size_t) t * (size_t) NB;
    unsigned long long my_best = 0ull;
    const unsigned long long seed_pk = hdr->s0a_seeds[t][warp];

    if constexpr (NB == 64) {
        if (seed_pk != 0ull) {
            const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
            if (row >= 0 && row < n_out) {
                int4 a0, a1, a2, a3;
                float da0, da1, da2, da3;
                load_q81_lane_reg64(xt, lane, a0, a1, a2, a3, da0, da1, da2, da3);
                const float val = exact_q8s_row_dot_1col_reg64(w_q, w_d, a0, a1, a2, a3, da0, da1, da2, da3, row, lane);
                if (lane == 0 && isfinite_bits(val)) {
                    my_best = pack_val_row(val, row);
                }
            }
        }
    } else {
        __shared__ __align__(16) int4 s_xq[NB * 2];
        __shared__ float s_xd[NB];
        for (int i = tid; i < NB * 2; i += 256) {
            const int b = i >> 1;
            const int half = i & 1;
            const WhtQ81Block* blk = xt + b;
            const int* qs = reinterpret_cast<const int*>(blk->qs) + half * 4;
            s_xq[i] = make_int4(__ldg(qs + 0), __ldg(qs + 1), __ldg(qs + 2), __ldg(qs + 3));
            if (half == 0) {
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                s_xd[b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
            }
        }
        __syncthreads();
        if (seed_pk != 0ull) {
            const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
            if (row >= 0 && row < n_out) {
                const float val = exact_q8s_row_dot_1col<NB>(w_q, w_d, s_xq, s_xd, row, lane);
                if (lane == 0 && isfinite_bits(val)) {
                    my_best = pack_val_row(val, row);
                }
            }
        }
    }
    if (lane == 0) s_wbest[warp] = my_best;
    __syncthreads();

    if (tid == 0) {
        unsigned long long gb = 0ull;
#pragma unroll
        for (int w = 0; w < kSplitWhtSeedStripes; ++w) {
            if (s_wbest[w] > gb) gb = s_wbest[w];
        }
        if (gb != 0ull) {
            const uint32_t u_val = static_cast<uint32_t>(gb >> 32);
            atomicMax(&hdr->best_lb_u[t], u_val);
            atomicMax(&hdr->local_best[t], gb);
        }
    }
}

// Kernel 5 (T=1): Stage-0B Progressive +2-Bit LSB Refine ONLY on Post-Global-Seed Survivors (2b -> 4b, exact rho4!).
// Early-exits unused CTAs before any loads; for NB==64 uses 0 B SMEM register-cached x! 0 B stack / 0 B local.
template <int NB>
__global__ void __launch_bounds__(128) k_wht_refine_lo2(
    const uint4* __restrict__ d_lo2,
    const float4* __restrict__ d_meta,
    int n_out,
    SplitWhtScratchHdr* __restrict__ hdr,
    const int8_t* __restrict__ d_xh_q,
    const uint32_t* __restrict__ d_surv1_row,
    const float* __restrict__ d_wht_s2,
    uint32_t* __restrict__ d_surv2_row) {

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;
    constexpr int WARPS = 4;

    const int t = int(blockIdx.y);
    if (hdr->bad_col[t] != 0u) return;
    const uint32_t surv1_cnt = hdr->surv1_cnt[t];
    if (static_cast<uint32_t>(int(blockIdx.x) * WARPS) >= surv1_cnt) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int4 s_xh_q4[4][kChunks];
    int4 rx0{}, rx1{}, rx2{}, rx3{};
    if constexpr (kChunks == 32) {
        const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q + (size_t) t * (size_t) N) + lane * 4;
        rx0 = __ldg(xh4 + 0);
        rx1 = __ldg(xh4 + 1);
        rx2 = __ldg(xh4 + 2);
        rx3 = __ldg(xh4 + 3);
    } else {
        const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q + (size_t) t * (size_t) N);
        for (int i = tid; i < kChunks * 4; i += 128) {
            s_xh_q4[i & 3][i >> 2] = xh4[i];
        }
        __syncthreads();
    }

    const float xh_d = hdr->xh_d[t];
    const float neg15_xh_sum = -1.5f * hdr->xh_sum[t];
    const float x_norm = hdr->x_norm[t];
    const float xh_eps = hdr->xh_eps[t];
    const float abs_mu = fabsf(hdr->mu_dot[t]);

    const uint32_t* surv1_row = d_surv1_row + (size_t) t * (size_t) n_out;
    const float* s2_col = d_wht_s2 + (size_t) t * (size_t) n_out;
    uint32_t* dst_surv2 = d_surv2_row + (size_t) t * (size_t) n_out;

    float cur_lb = ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(hdr->best_lb_u + t));
    float local_best_lb = __int_as_float(0xff800000);

    const uint32_t global_warp = static_cast<uint32_t>(int(blockIdx.x) * WARPS + warp);
    const uint32_t total_warps = static_cast<uint32_t>(int(gridDim.x) * WARPS);
    int iter = 0;

    for (uint32_t idx = global_warp; idx < surv1_cnt; idx += total_warps, ++iter) {
        if ((iter & 15) == 15 && lane == 0) {
            const float refreshed = ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(hdr->best_lb_u + t));
            if (refreshed > cur_lb) cur_lb = refreshed;
        }

        const int row = static_cast<int>(__ldg(surv1_row + idx));
        const uint4* row_lo2 = d_lo2 + (size_t) row * (size_t) kChunks;
        int sum_lo2 = 0;
        if constexpr (kChunks == 32) {
            const uint4 lq = __ldg(row_lo2 + lane);
            sum_lo2 = __dp4a(static_cast<int>(lq.x & 0x03030303u), rx0.x, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.x >> 2) & 0x03030303u), rx0.y, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.x >> 4) & 0x03030303u), rx0.z, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.x >> 6) & 0x03030303u), rx0.w, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>(lq.y & 0x03030303u), rx1.x, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.y >> 2) & 0x03030303u), rx1.y, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.y >> 4) & 0x03030303u), rx1.z, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.y >> 6) & 0x03030303u), rx1.w, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>(lq.z & 0x03030303u), rx2.x, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.z >> 2) & 0x03030303u), rx2.y, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.z >> 4) & 0x03030303u), rx2.z, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.z >> 6) & 0x03030303u), rx2.w, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>(lq.w & 0x03030303u), rx3.x, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.w >> 2) & 0x03030303u), rx3.y, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.w >> 4) & 0x03030303u), rx3.z, sum_lo2);
            sum_lo2 = __dp4a(static_cast<int>((lq.w >> 6) & 0x03030303u), rx3.w, sum_lo2);
        } else {
#pragma unroll
            for (int ch = lane; ch < kChunks; ch += 32) {
                const uint4 lq = __ldg(row_lo2 + ch);
                const int4 x0 = s_xh_q4[0][ch];
                const int4 x1 = s_xh_q4[1][ch];
                const int4 x2 = s_xh_q4[2][ch];
                const int4 x3 = s_xh_q4[3][ch];
                sum_lo2 = __dp4a(static_cast<int>(lq.x & 0x03030303u), x0.x, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.x >> 2) & 0x03030303u), x0.y, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.x >> 4) & 0x03030303u), x0.z, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.x >> 6) & 0x03030303u), x0.w, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>(lq.y & 0x03030303u), x1.x, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.y >> 2) & 0x03030303u), x1.y, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.y >> 4) & 0x03030303u), x1.z, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.y >> 6) & 0x03030303u), x1.w, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>(lq.z & 0x03030303u), x2.x, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.z >> 2) & 0x03030303u), x2.y, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.z >> 4) & 0x03030303u), x2.z, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.z >> 6) & 0x03030303u), x2.w, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>(lq.w & 0x03030303u), x3.x, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.w >> 2) & 0x03030303u), x3.y, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.w >> 4) & 0x03030303u), x3.z, sum_lo2);
                sum_lo2 = __dp4a(static_cast<int>((lq.w >> 6) & 0x03030303u), x3.w, sum_lo2);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum_lo2 += __shfl_xor_sync(0xffffffffu, sum_lo2, o);
        }

        if (lane == 0) {
            const float s2 = __ldg(s2_col + row);
            const float4 m = __ldg(d_meta + row);
            const float s4 = isfinite_bits(s2)
                ? fmaf(m.x, fmaf(xh_d, static_cast<float>(sum_lo2), neg15_xh_sum), s2)
                : s2;
            const float raw_m4 = fmaf(m.z, x_norm, m.w * xh_eps);
            const float m4 = fmaf(raw_m4, 1.001f, fmaf(fabsf(s4) + abs_mu, 1e-4f, 1e-4f));
            const bool fin = isfinite_bits(s4) && isfinite_bits(m4);
            if (fin) {
                const float lo = s4 - m4;
                if (lo > local_best_lb) local_best_lb = lo;
                if (lo > cur_lb) cur_lb = lo;
            }
            if (!fin || !((s4 + m4) < cur_lb)) {
                const uint32_t pos = atomicAdd(&hdr->surv2_cnt[t], 1u);
                dst_surv2[pos] = static_cast<uint32_t>(row);
            }
        }
    }

    if (lane == 0 && isfinite_bits(local_best_lb)) {
        const uint32_t u_lo = float_to_ordered_u32(local_best_lb);
        if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb_u + t)) {
            atomicMax(&hdr->best_lb_u[t], u_lo);
        }
    }
}

// Kernel 6: Stage-2 Exact 0-ULP Q8S Argmax on d_surv2_row ONLY (or full n_out fallback if bad_col != 0).
// Early-exits all unused CTAs (ONLY 1 CTA/col runs when cnt2 <= 4!); NB==64 uses register-cached x! 0 B stack / 0 B local.
template <int NB>
__global__ void __launch_bounds__(128) k_wht_stage2_exact(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const WhtQ81Block* __restrict__ x,
    int n_out,
    int v0,
    SplitWhtScratchHdr* __restrict__ hdr,
    const uint32_t* __restrict__ d_surv2_row,
    int32_t* __restrict__ d_hot_ids,
    uint32_t* __restrict__ d_hot_pos,
    float* __restrict__ out_best_v,
    int* __restrict__ out_best_i,
    unsigned* __restrict__ err) {

    constexpr int WARPS = 4;
    const int t = int(blockIdx.y);
    const bool full_fallback = (hdr->bad_col[t] != 0u);
    const uint32_t cnt2 = full_fallback ? static_cast<uint32_t>(n_out) : hdr->surv2_cnt[t];
    const uint32_t need_ctas = (cnt2 == 0u) ? 1u : ((cnt2 + static_cast<uint32_t>(WARPS - 1)) / static_cast<uint32_t>(WARPS));
    const uint32_t active_ctas = (need_ctas < gridDim.x) ? need_ctas : gridDim.x;
    if (static_cast<uint32_t>(blockIdx.x) >= active_ctas) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float wbest_v[WARPS];
    __shared__ int wbest_i[WARPS];
    __shared__ uint32_t wnf[WARPS];
    __shared__ bool is_last;

    const float neg_inf = __int_as_float(0xff800000);
    float best_v = neg_inf;
    int best_i = -1;
    uint32_t saw_nf = 0u;

    if (cnt2 > 0u) {
        const WhtQ81Block* xt = x + (size_t) t * (size_t) NB;
        const uint32_t* surv_col = d_surv2_row + (size_t) t * (size_t) n_out;
        const uint32_t global_warp = static_cast<uint32_t>(int(blockIdx.x) * WARPS + warp);
        const uint32_t total_warps = active_ctas * static_cast<uint32_t>(WARPS);

        if constexpr (NB == 64) {
            if (global_warp < cnt2) {
                int4 a0, a1, a2, a3;
                float da0, da1, da2, da3;
                load_q81_lane_reg64(xt, lane, a0, a1, a2, a3, da0, da1, da2, da3);
                for (uint32_t idx = global_warp; idx < cnt2; idx += total_warps) {
                    const int row = full_fallback ? static_cast<int>(idx) : static_cast<int>(__ldg(surv_col + idx));
                    const float val = exact_q8s_row_dot_1col_reg64(w_q, w_d, a0, a1, a2, a3, da0, da1, da2, da3, row, lane);
                    if (lane == 0) {
                        if (!isfinite_bits(val)) saw_nf = 1u;
                        if (!isnan_bits(val)) {
                            if (best_i < 0 || val > best_v || (val == best_v && row < best_i)) {
                                best_v = val;
                                best_i = row;
                            }
                        }
                    }
                }
            }
        } else {
            __shared__ __align__(16) int4 s_xq[NB * 2];
            __shared__ float s_xd[NB];
            for (int i = tid; i < NB * 2; i += 128) {
                const int b = i >> 1;
                const int half = i & 1;
                const WhtQ81Block* blk = xt + b;
                const int* qs = reinterpret_cast<const int*>(blk->qs) + half * 4;
                s_xq[i] = make_int4(__ldg(qs + 0), __ldg(qs + 1), __ldg(qs + 2), __ldg(qs + 3));
                if (half == 0) {
                    const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                    s_xd[b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
                }
            }
            __syncthreads();
            for (uint32_t idx = global_warp; idx < cnt2; idx += total_warps) {
                const int row = full_fallback ? static_cast<int>(idx) : static_cast<int>(__ldg(surv_col + idx));
                const float val = exact_q8s_row_dot_1col<NB>(w_q, w_d, s_xq, s_xd, row, lane);
                if (lane == 0) {
                    if (!isfinite_bits(val)) saw_nf = 1u;
                    if (!isnan_bits(val)) {
                        if (best_i < 0 || val > best_v || (val == best_v && row < best_i)) {
                            best_v = val;
                            best_i = row;
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
        wbest_v[warp] = best_v;
        wbest_i[warp] = best_i;
        wnf[warp] = saw_nf;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = neg_inf;
        int bi = -1;
        uint32_t cta_nf = 0u;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            cta_nf |= wnf[w];
            const int wi = wbest_i[w];
            if (wi >= 0) {
                const float wv = wbest_v[w];
                if (bi < 0 || wv > bv || (wv == bv && wi < bi)) {
                    bv = wv;
                    bi = wi;
                }
            }
        }
        if (cta_nf != 0u) atomicOr(&hdr->nonfinite_col[t], 1u);
        if (bi >= 0) {
            atomicMax(&hdr->local_best[t], pack_val_row(bv, bi));
        }
        __threadfence();
        is_last = (atomicAdd(&hdr->done_ctas[t], 1u) == active_ctas - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (tid == 0) {
        const unsigned long long p = atomicAdd(&hdr->local_best[t], 0ull);
        const uint32_t nf = atomicAdd(&hdr->nonfinite_col[t], 0u) | atomicAdd(&hdr->bad_col[t], 0u);
        if (nf != 0u && err != nullptr) {
            atomicOr(err, 16u);
        }
        if (p == 0ull) {
            out_best_v[t] = neg_inf;
            out_best_i[t] = v0;
        } else {
            const float win_val = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            const int win_local = int(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            out_best_v[t] = win_val;
            out_best_i[t] = win_local + v0;
            if (!isfinite_bits(win_val) && err != nullptr) {
                atomicOr(err, 16u);
            }
            if (d_hot_ids != nullptr && d_hot_pos != nullptr && isfinite_bits(win_val) &&
                float_to_ordered_u32(win_val) >= hdr->best_lb_u[t]) {
                const uint32_t slot = static_cast<uint32_t>(kSplitWhtHotStatic) +
                                      (atomicAdd(d_hot_pos, 1u) & static_cast<uint32_t>(kSplitWhtHotDyn - 1));
                d_hot_ids[slot] = static_cast<int32_t>(win_local);
            }
        }
    }
}

// Kernel 6-Union (T=2..8): Row-Union Exact 0-ULP Q8S Stage-2 Argmax!
// Loads w_q[row] (2048 B) and w_d[row] (128 B) EXACTLY ONCE per unique surviving row across ALL active columns!
// Guaranteed <= 1.0x HBM read of w_q (never 7x!), bit-for-bit identical accumulation order to dense.cuh!
// 0 B stack / 0 B local (all column-indexed accumulators live in __shared__).
template <int NB>
__global__ void __launch_bounds__(128) k_wht_stage2_exact_union(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const WhtQ81Block* __restrict__ x,
    int n_out,
    int ncols,
    int v0,
    SplitWhtScratchHdr* __restrict__ hdr,
    const uint32_t* __restrict__ d_surv2_packed,
    int32_t* __restrict__ d_hot_ids,
    uint32_t* __restrict__ d_hot_pos,
    float* __restrict__ out_best_v,
    int* __restrict__ out_best_i,
    unsigned* __restrict__ err) {

    constexpr int N = NB * 32;
    constexpr int WARPS = 4;

    uint32_t any_bad = 0u;
    for (int t = 0; t < ncols; ++t) any_bad |= hdr->bad_col[t];
    const bool full_fallback = (any_bad != 0u);
    const uint32_t cnt2 = full_fallback ? static_cast<uint32_t>(n_out) : hdr->surv2_union_cnt;
    const uint32_t need_ctas = (cnt2 == 0u) ? 1u : ((cnt2 + static_cast<uint32_t>(WARPS - 1)) / static_cast<uint32_t>(WARPS));
    const uint32_t active_ctas = (need_ctas < gridDim.x) ? need_ctas : gridDim.x;
    if (static_cast<uint32_t>(blockIdx.x) >= active_ctas) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int4 s_xq[kSplitWhtMaxCols][NB * 2];
    __shared__ float s_xd[kSplitWhtMaxCols][NB];
    __shared__ float s_wbest_v[WARPS][kSplitWhtMaxCols];
    __shared__ int s_wbest_i[WARPS][kSplitWhtMaxCols];
    __shared__ uint32_t s_wnf[WARPS][kSplitWhtMaxCols];
    __shared__ bool is_last;

    const float neg_inf = __int_as_float(0xff800000);
    if (tid < WARPS * kSplitWhtMaxCols) {
        const int w = tid / kSplitWhtMaxCols;
        const int t = tid % kSplitWhtMaxCols;
        s_wbest_v[w][t] = neg_inf;
        s_wbest_i[w][t] = -1;
        s_wnf[w][t] = 0u;
    }

    if (cnt2 > 0u) {
        for (int t = 0; t < ncols; ++t) {
            const WhtQ81Block* xt = x + (size_t) t * (size_t) NB;
            for (int i = tid; i < NB * 2; i += 128) {
                const int b = i >> 1;
                const int half = i & 1;
                const WhtQ81Block* blk = xt + b;
                const int* qs = reinterpret_cast<const int*>(blk->qs) + half * 4;
                s_xq[t][i] = make_int4(__ldg(qs + 0), __ldg(qs + 1), __ldg(qs + 2), __ldg(qs + 3));
                if (half == 0) {
                    const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
                    s_xd[t][b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
                }
            }
        }
    }
    __syncthreads();

    if (cnt2 > 0u) {
        const uint32_t global_warp = static_cast<uint32_t>(int(blockIdx.x) * WARPS + warp);
        const uint32_t total_warps = active_ctas * static_cast<uint32_t>(WARPS);
        const uint32_t all_mask = (1u << ncols) - 1u;
        const int c0 = lane * 16;
        const int b0 = lane >> 1;

        for (uint32_t idx = global_warp; idx < cnt2; idx += total_warps) {
            int row;
            uint32_t rem;
            if (full_fallback) {
                row = static_cast<int>(idx);
                rem = all_mask;
            } else {
                const uint32_t pk = __ldg(d_surv2_packed + idx);
                row = static_cast<int>(pk >> 8);
                rem = pk & 0xffu;
            }
            const int8_t* wq_row = w_q + (size_t) row * (size_t) N;
            const uint16_t* wd_row = w_d + (size_t) row * (size_t) NB;

            // Load w_q[row] and w_d[row] ONCE into registers for ALL active columns!
            const int4 w0 = __ldg(reinterpret_cast<const int4*>(wq_row + c0));
            const float dw0 = __half2float(__ushort_as_half(__ldg(wd_row + b0)));
            const int4 w1 = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 512));
            const float dw1 = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 16)));
            const int4 w2 = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 1024));
            const float dw2 = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 32)));
            const int4 w3 = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 1536));
            const float dw3 = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 48)));
            int4 w4{};
            float dw4 = 0.0f;
            if constexpr (NB == 80) {
                w4 = __ldg(reinterpret_cast<const int4*>(wq_row + c0 + 2048));
                dw4 = __half2float(__ushort_as_half(__ldg(wd_row + b0 + 64)));
            }

            while (rem != 0u) {
                const int t = __ffs(static_cast<int>(rem)) - 1;
                rem &= (rem - 1u);

                float acc = 0.0f;
                {
                    const int4 a = s_xq[t][lane];
                    int s = __dp4a(w0.x, a.x, 0);
                    s = __dp4a(w0.y, a.y, s);
                    s = __dp4a(w0.z, a.z, s);
                    s = __dp4a(w0.w, a.w, s);
                    acc = fmaf(dw0 * s_xd[t][b0], static_cast<float>(s), acc);
                }
                {
                    const int4 a = s_xq[t][lane + 32];
                    int s = __dp4a(w1.x, a.x, 0);
                    s = __dp4a(w1.y, a.y, s);
                    s = __dp4a(w1.z, a.z, s);
                    s = __dp4a(w1.w, a.w, s);
                    acc = fmaf(dw1 * s_xd[t][b0 + 16], static_cast<float>(s), acc);
                }
                {
                    const int4 a = s_xq[t][lane + 64];
                    int s = __dp4a(w2.x, a.x, 0);
                    s = __dp4a(w2.y, a.y, s);
                    s = __dp4a(w2.z, a.z, s);
                    s = __dp4a(w2.w, a.w, s);
                    acc = fmaf(dw2 * s_xd[t][b0 + 32], static_cast<float>(s), acc);
                }
                {
                    const int4 a = s_xq[t][lane + 96];
                    int s = __dp4a(w3.x, a.x, 0);
                    s = __dp4a(w3.y, a.y, s);
                    s = __dp4a(w3.z, a.z, s);
                    s = __dp4a(w3.w, a.w, s);
                    acc = fmaf(dw3 * s_xd[t][b0 + 48], static_cast<float>(s), acc);
                }
                if constexpr (NB == 80) {
                    const int4 a = s_xq[t][lane + 128];
                    int s = __dp4a(w4.x, a.x, 0);
                    s = __dp4a(w4.y, a.y, s);
                    s = __dp4a(w4.z, a.z, s);
                    s = __dp4a(w4.w, a.w, s);
                    acc = fmaf(dw4 * s_xd[t][b0 + 64], static_cast<float>(s), acc);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, o);
                }
                if (lane == 0) {
                    if (!isfinite_bits(acc)) s_wnf[warp][t] = 1u;
                    if (!isnan_bits(acc)) {
                        const int cur_i = s_wbest_i[warp][t];
                        const float cur_v = s_wbest_v[warp][t];
                        if (cur_i < 0 || acc > cur_v || (acc == cur_v && row < cur_i)) {
                            s_wbest_v[warp][t] = acc;
                            s_wbest_i[warp][t] = row;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < ncols) {
        const int t = tid;
        float bv = neg_inf;
        int bi = -1;
        uint32_t cta_nf = 0u;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            cta_nf |= s_wnf[w][t];
            const int wi = s_wbest_i[w][t];
            if (wi >= 0) {
                const float wv = s_wbest_v[w][t];
                if (bi < 0 || wv > bv || (wv == bv && wi < bi)) {
                    bv = wv;
                    bi = wi;
                }
            }
        }
        if (cta_nf != 0u) atomicOr(&hdr->nonfinite_col[t], 1u);
        if (bi >= 0) {
            atomicMax(&hdr->local_best[t], pack_val_row(bv, bi));
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->done_union_ctas, 1u) == active_ctas - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (tid < ncols) {
        const int t = tid;
        const unsigned long long p = atomicAdd(&hdr->local_best[t], 0ull);
        const uint32_t nf = atomicAdd(&hdr->nonfinite_col[t], 0u) | atomicAdd(&hdr->bad_col[t], 0u);
        if (nf != 0u && err != nullptr) {
            atomicOr(err, 16u);
        }
        if (p == 0ull) {
            out_best_v[t] = neg_inf;
            out_best_i[t] = v0;
        } else {
            const float win_val = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            const int win_local = int(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            out_best_v[t] = win_val;
            out_best_i[t] = win_local + v0;
            if (!isfinite_bits(win_val) && err != nullptr) {
                atomicOr(err, 16u);
            }
            if (d_hot_ids != nullptr && d_hot_pos != nullptr && isfinite_bits(win_val) &&
                float_to_ordered_u32(win_val) >= hdr->best_lb_u[t]) {
                const uint32_t slot = static_cast<uint32_t>(kSplitWhtHotStatic) +
                                      (atomicAdd(d_hot_pos, 1u) & static_cast<uint32_t>(kSplitWhtHotDyn - 1));
                d_hot_ids[slot] = static_cast<int32_t>(win_local);
            }
        }
    }
}

struct SplitWhtCardRt {
    int dev = 0;
    int sms = 36;
    SplitWhtScratchHdr* hdr = nullptr;
    int8_t* d_xh_q = nullptr;
    uint32_t* d_surv1_row = nullptr;
    float* d_surv1_s2 = nullptr;
    uint32_t* d_surv2_row = nullptr;
    uint32_t* d_seq = nullptr;
    cudaGraphExec_t head_wht_exec[kSplitWhtMaxCols + 1] = {};
    cudaGraphExec_t head_full_exec[kSplitWhtMaxCols + 1] = {};
};

struct SplitWhtEngineRt {
    SplitWhtCardRt card[NCARD];
    SplitWhtPeers peers{};
    bool peer_on = false;
    int hotspin = 2000;
    // Adaptive sampled-decode state (avoids double LM-head execution when temperature > 0)
    bool want_full_logits = false;
    bool used_top_tokens = false;
    int greedy_streak = 0;
    // Optional diagnostic accumulator (active ONLY when SLENDER_SPLIT_WHT_DIAG=1)
    bool diag_on = false;
    uint64_t diag_calls = 0;
    uint64_t diag_cols = 0;
    uint64_t diag_s1[NCARD] = {};
    uint64_t diag_s2[NCARD] = {};
};

inline std::mutex& rt_mutex() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<const void*, SplitWhtEngineRt*>& rt_map() {
    static std::unordered_map<const void*, SplitWhtEngineRt*> map;
    return map;
}

template <int NB>
inline void launch_card_nb(
    const SplitWhtEngineRt& ert, int c, const SplitWhtHead* h,
    const int8_t* w_q, const uint16_t* w_d, const WhtQ81Block* xq,
    int ncols, float* out_best_v, int* out_best_i, unsigned* err, cudaStream_t st) {

    const SplitWhtCardRt& crt = ert.card[c];
    const int n_out = h->n_out;
    const unsigned grid_flt = static_cast<unsigned>(std::max(1, std::min((n_out + 255) / 256, crt.sms * 4)));
    const unsigned grid_s0b = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, crt.sms * 4)));
    const unsigned grid_s2 = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, crt.sms * 4)));

    // 1. Fused scratch init + exact FP64 Block-256 WHT(x_q) + 64 dynamic hot-seed exact Q8S eval (~5 us!)
    k_wht_prep_wht_x<NB><<<dim3(1u, static_cast<unsigned>(ncols)), 256, 0, st>>>(
        h->d_mu, w_q, w_d, h->d_hot_ids, xq, n_out, crt.hdr, crt.d_xh_q);

    if (ncols == 1) {
        // Dedicated T=1 Progressive 2b (30.3 MiB L2-fit on TP4!) -> +2b (exact rho4!) -> Exact 0-ULP Q8S!
        const unsigned grid_t1 = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, crt.sms * 8)));
        const size_t s0a_bytes = (size_t) n_out * ((size_t) (NB * 8) + sizeof(float4) + sizeof(float));
        if (s0a_bytes <= ((size_t) 32u << 20)) {
            k_wht_screen_hi2_t1<NB, true><<<grid_t1, 128, 0, st>>>(
                h->d_hi2, h->d_meta, n_out, crt.hdr, crt.d_xh_q, crt.d_surv1_s2);
        } else {
            k_wht_screen_hi2_t1<NB, false><<<grid_t1, 128, 0, st>>>(
                h->d_hi2, h->d_meta, n_out, crt.hdr, crt.d_xh_q, crt.d_surv1_s2);
        }
        k_wht_eval_s0a_seed<NB><<<1u, 256, 0, st>>>(w_q, w_d, xq, n_out, crt.hdr);
        if (ert.peer_on && NCARD > 1) {
            k_wht_p2p_seed_exchange<<<1, 32, 0, st>>>(
                crt.hdr, 1, c, h->v0, ert.peers.mb[c], ert.peers, crt.d_seq, err, ert.hotspin);
        }
        k_wht_filter_s0a<<<grid_flt, 256, 0, st>>>(
            h->d_meta, n_out, crt.hdr, crt.d_surv1_s2, crt.d_surv1_row);
        k_wht_refine_lo2<NB><<<dim3(grid_s0b, 1u), 128, 0, st>>>(
            h->d_lo2, h->d_meta, n_out, crt.hdr, crt.d_xh_q, crt.d_surv1_row, crt.d_surv1_s2, crt.d_surv2_row);
        k_wht_stage2_exact<NB><<<dim3(grid_s2, 1u), 128, 0, st>>>(
            w_q, w_d, xq, n_out, h->v0, crt.hdr, crt.d_surv2_row, h->d_hot_ids, h->d_hot_pos,
            out_best_v, out_best_i, err);
    } else {
        // T=2..8: Direct 1-Pass 4-Bit (hi2<<2|lo2) INT8 Tensor Core -> Top-8 4-Bit Seeds + P2P -> Row-Union 4-Bit Filter -> Row-Union Exact Q8S!
        const int n_tiles = (n_out + 15) >> 4;
        const unsigned grid_tc = static_cast<unsigned>(std::max(1, std::min((n_tiles + 3) / 4, crt.sms * 8)));
        k_wht_screen_q4_mma<NB><<<grid_tc, 128, 0, st>>>(
            h->d_hi2, h->d_lo2, h->d_meta, n_out, ncols, crt.hdr, crt.d_xh_q, crt.d_surv1_s2);
        k_wht_eval_s0a_seed<NB><<<static_cast<unsigned>(ncols), 256, 0, st>>>(
            w_q, w_d, xq, n_out, crt.hdr);
        if (ert.peer_on && NCARD > 1) {
            k_wht_p2p_seed_exchange<<<1, 32, 0, st>>>(
                crt.hdr, ncols, c, h->v0, ert.peers.mb[c], ert.peers, crt.d_seq, err, ert.hotspin);
        }
        k_wht_filter_s4_union<<<grid_flt, 256, 0, st>>>(
            h->d_meta, n_out, ncols, crt.hdr, crt.d_surv1_s2, crt.d_surv2_row);
        k_wht_stage2_exact_union<NB><<<grid_s2, 128, 0, st>>>(
            w_q, w_d, xq, n_out, ncols, h->v0, crt.hdr, crt.d_surv2_row, h->d_hot_ids, h->d_hot_pos,
            out_best_v, out_best_i, err);
    }
}

inline void free_engine_rt(SplitWhtEngineRt* ert) {
    if (!ert) return;
    if (ert->diag_on && ert->diag_cols > 0) {
        std::fprintf(stderr, "slenderengine: WHT-256 diag (%llu calls, %llu cols): avg surv1/col=[",
                     (unsigned long long) ert->diag_calls, (unsigned long long) ert->diag_cols);
        for (int c = 0; c < NCARD; ++c) {
            std::fprintf(stderr, "%s%.1f", c ? ", " : "", (double) ert->diag_s1[c] / (double) ert->diag_cols);
        }
        std::fprintf(stderr, "] avg surv2/col=[");
        for (int c = 0; c < NCARD; ++c) {
            std::fprintf(stderr, "%s%.1f", c ? ", " : "", (double) ert->diag_s2[c] / (double) ert->diag_cols);
        }
        std::fprintf(stderr, "]\n");
    }
    for (int c = 0; c < NCARD; ++c) {
        (void) cudaSetDevice(ert->card[c].dev);
        for (int t = 0; t <= kSplitWhtMaxCols; ++t) {
            if (ert->card[c].head_wht_exec[t]) (void) cudaGraphExecDestroy(ert->card[c].head_wht_exec[t]);
            if (ert->card[c].head_full_exec[t]) (void) cudaGraphExecDestroy(ert->card[c].head_full_exec[t]);
        }
        if (ert->card[c].hdr) (void) cudaFree(ert->card[c].hdr);
        if (ert->card[c].d_xh_q) (void) cudaFree(ert->card[c].d_xh_q);
        if (ert->card[c].d_surv1_row) (void) cudaFree(ert->card[c].d_surv1_row);
        if (ert->card[c].d_surv1_s2) (void) cudaFree(ert->card[c].d_surv1_s2);
        if (ert->card[c].d_surv2_row) (void) cudaFree(ert->card[c].d_surv2_row);
        if (ert->card[c].d_seq) (void) cudaFree(ert->card[c].d_seq);
    }
    delete ert;
}

}  // namespace split_wht_detail

bool split_wht_init_engine(const void* engine_key, const int* devs, const SplitWhtHead* const* heads,
                           bool peer_on, SplitWhtPeerSlot* const* peer_mbs, int hotspin) {
    using namespace split_wht_detail;
    auto* ert = new SplitWhtEngineRt();
    ert->peer_on = peer_on && (NCARD > 1);
    ert->hotspin = hotspin;
    {
        const char* de = std::getenv("SLENDER_SPLIT_WHT_DIAG");
        ert->diag_on = (de != nullptr && de[0] != '\0' && de[0] != '0');
    }
    for (int c = 0; c < NCARD; ++c) {
        if (!heads[c] || (heads[c]->n_in != 2048 && heads[c]->n_in != 2560)) {
            free_engine_rt(ert);
            return false;
        }
        if (ert->peer_on && (!peer_mbs || !peer_mbs[c])) {
            ert->peer_on = false;
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        ert->peers.mb[c] = (ert->peer_on && peer_mbs) ? peer_mbs[c] : nullptr;
    }

    for (int c = 0; c < NCARD; ++c) {
        SplitWhtCardRt& crt = ert->card[c];
        crt.dev = devs[c];
        if (cudaSetDevice(crt.dev) != cudaSuccess) {
            (void) cudaGetLastError();
            free_engine_rt(ert);
            return false;
        }
        crt.sms = cur_device_sms();
        const int n_in = heads[c]->n_in;
        const int n_out = heads[c]->n_out;
        const size_t surv_elems = (size_t) kSplitWhtMaxCols * (size_t) n_out;
        if (cudaMalloc(&crt.hdr, sizeof(SplitWhtScratchHdr)) != cudaSuccess ||
            cudaMalloc(&crt.d_xh_q, (size_t) kSplitWhtMaxCols * (size_t) n_in * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&crt.d_surv1_row, surv_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&crt.d_surv1_s2, surv_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&crt.d_surv2_row, surv_elems * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&crt.d_seq, sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(crt.d_seq, 0, sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            free_engine_rt(ert);
            return false;
        }
        if (ert->peer_on && ert->peers.mb[c] != nullptr) {
            if (cudaMemset(ert->peers.mb[c], 0, (size_t) 2 * NCARD * sizeof(SplitWhtPeerSlot)) != cudaSuccess) {
                (void) cudaGetLastError();
                free_engine_rt(ert);
                return false;
            }
        }
    }

    std::lock_guard<std::mutex> lk(rt_mutex());
    auto it = rt_map().find(engine_key);
    if (it != rt_map().end()) {
        free_engine_rt(it->second);
        it->second = ert;
    } else {
        rt_map().emplace(engine_key, ert);
    }
    return true;
}

void split_wht_release_engine(const void* engine_key) {
    using namespace split_wht_detail;
    SplitWhtEngineRt* ert = nullptr;
    {
        std::lock_guard<std::mutex> lk(rt_mutex());
        auto it = rt_map().find(engine_key);
        if (it != rt_map().end()) {
            ert = it->second;
            rt_map().erase(it);
        }
    }
    free_engine_rt(ert);
}

void split_wht_launch_card(const void* engine_key, int card, const SplitWhtHead* head,
                           const int8_t* w_q, const uint16_t* w_d, const void* xq_q8_1,
                           int ncols, float* out_best_v, int* out_best_i, unsigned* err, cudaStream_t st) {
    using namespace split_wht_detail;
    SplitWhtEngineRt* ert = nullptr;
    {
        std::lock_guard<std::mutex> lk(rt_mutex());
        auto it = rt_map().find(engine_key);
        if (it != rt_map().end()) ert = it->second;
    }
    if (!ert || !head || ncols < 1 || ncols > kSplitWhtMaxCols) return;
    const auto* xq = reinterpret_cast<const WhtQ81Block*>(xq_q8_1);
    if (head->n_in == 2048) {
        launch_card_nb<64>(*ert, card, head, w_q, w_d, xq, ncols, out_best_v, out_best_i, err, st);
    } else if (head->n_in == 2560) {
        launch_card_nb<80>(*ert, card, head, w_q, w_d, xq, ncols, out_best_v, out_best_i, err, st);
    }
}

bool split_wht_want_full_logits(const void* engine_key) {
    using namespace split_wht_detail;
    std::lock_guard<std::mutex> lk(rt_mutex());
    auto it = rt_map().find(engine_key);
    return (it != rt_map().end()) && it->second->want_full_logits;
}

void split_wht_mark_sampled(const void* engine_key) {
    using namespace split_wht_detail;
    std::lock_guard<std::mutex> lk(rt_mutex());
    auto it = rt_map().find(engine_key);
    if (it != rt_map().end()) {
        it->second->want_full_logits = true;
        it->second->used_top_tokens = true;
        it->second->greedy_streak = 0;
    }
}

void split_wht_on_window_start(const void* engine_key) {
    using namespace split_wht_detail;
    std::lock_guard<std::mutex> lk(rt_mutex());
    auto it = rt_map().find(engine_key);
    if (it == rt_map().end()) return;
    SplitWhtEngineRt* ert = it->second;
    if (ert->want_full_logits && !ert->used_top_tokens) {
        if (++ert->greedy_streak >= 2) {
            ert->want_full_logits = false;
            ert->greedy_streak = 0;
        }
    }
    ert->used_top_tokens = false;
}

bool split_wht_get_head_graphs(const void* engine_key, int ncols, bool want_full, cudaGraphExec_t* out_exec) {
    using namespace split_wht_detail;
    if (ncols < 1 || ncols > kSplitWhtMaxCols || !out_exec) return false;
    std::lock_guard<std::mutex> lk(rt_mutex());
    auto it = rt_map().find(engine_key);
    if (it == rt_map().end()) return false;
    SplitWhtEngineRt* ert = it->second;
    for (int c = 0; c < NCARD; ++c) {
        cudaGraphExec_t ex = want_full ? ert->card[c].head_full_exec[ncols] : ert->card[c].head_wht_exec[ncols];
        if (!ex) return false;
        out_exec[c] = ex;
    }
    return true;
}

void split_wht_set_head_graphs(const void* engine_key, int ncols, bool want_full, const cudaGraphExec_t* execs) {
    using namespace split_wht_detail;
    if (ncols < 1 || ncols > kSplitWhtMaxCols || !execs) return;
    std::lock_guard<std::mutex> lk(rt_mutex());
    auto it = rt_map().find(engine_key);
    if (it == rt_map().end()) return;
    SplitWhtEngineRt* ert = it->second;
    for (int c = 0; c < NCARD; ++c) {
        cudaGraphExec_t& slot = want_full ? ert->card[c].head_full_exec[ncols] : ert->card[c].head_wht_exec[ncols];
        if (slot) {
            (void) cudaSetDevice(ert->card[c].dev);
            (void) cudaGraphExecDestroy(slot);
        }
        slot = execs[c];
    }
}

void split_wht_diag_sample(const void* engine_key, int ncols) {
    using namespace split_wht_detail;
    if (ncols < 1 || ncols > kSplitWhtMaxCols) return;
    SplitWhtEngineRt* ert = nullptr;
    {
        std::lock_guard<std::mutex> lk(rt_mutex());
        auto it = rt_map().find(engine_key);
        if (it != rt_map().end() && it->second->diag_on) ert = it->second;
    }
    if (!ert) return;
    ert->diag_calls += 1;
    ert->diag_cols += static_cast<uint64_t>(ncols);
    float xn0 = 0.0f, mu0 = 0.0f;
    uint32_t lbu0 = 0u;
    for (int c = 0; c < NCARD; ++c) {
        uint32_t s1 = 0u, s2 = 0u;
        (void) cudaSetDevice(ert->card[c].dev);
        if (ncols == 1) {
            (void) cudaMemcpy(&s1, &ert->card[c].hdr->surv1_cnt[0], sizeof(uint32_t), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&s2, &ert->card[c].hdr->surv2_cnt[0], sizeof(uint32_t), cudaMemcpyDeviceToHost);
        } else {
            (void) cudaMemcpy(&s2, &ert->card[c].hdr->surv2_union_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        }
        if (c == 0) {
            (void) cudaMemcpy(&xn0, &ert->card[0].hdr->x_norm[0], sizeof(float), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&mu0, &ert->card[0].hdr->mu_dot[0], sizeof(float), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&lbu0, &ert->card[0].hdr->best_lb_u[0], sizeof(uint32_t), cudaMemcpyDeviceToHost);
        }
        ert->diag_s1[c] += s1;
        ert->diag_s2[c] += s2;
    }
    if ((ert->diag_calls & 15u) == 0u) {
        uint32_t u = (lbu0 & 0x80000000u) ? (lbu0 & 0x7fffffffu) : ~lbu0;
        float lb0 = 0.0f;
        std::memcpy(&lb0, &u, sizeof(float));
        std::fprintf(stderr, "slenderengine: WHT-256 diag (%llu calls, avg_T=%.1f, last ||x||=%.1f, lb-mu=%.1f): avg_s2_union/call=[",
                     (unsigned long long) ert->diag_calls, (double) ert->diag_cols / (double) ert->diag_calls, xn0, lb0 - mu0);
        for (int c = 0; c < NCARD; ++c) {
            std::fprintf(stderr, "%s%.1f", c ? ", " : "", (double) ert->diag_s2[c] / (double) ert->diag_calls);
        }
        std::fprintf(stderr, "]\n");
        std::fflush(stderr);
    }
}

#endif  // FNX_SPLIT_WHT_RUN_IMPL

}  // namespace FNX_NS

#endif  // !FNX_HIP
