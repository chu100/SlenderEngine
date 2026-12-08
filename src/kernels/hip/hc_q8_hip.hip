// src/kernels/hip/hc_q8_hip.hip - Native AMD RDNA wave32 Q8_0 Hyper-Connections read.
//
// Zero-extra-VRAM, coalesced wave32 Q8_0 hyper-connections read:
//   1. hip_hc_q8_norm_quant_kernel (8 blocks): computes stream sum-of-squares ssg + dynamically quantizes
//      xn = R' * w_norm ONCE per 32-element block into existing xn_scratch (eliminates 17x redundant work).
//   2. hip_hc_q8_down_kernel (17 x 8 blocks): reads pre-quantized xq/xd from L2, software-pipelined 2-row
//      coalesced Q8_0 register bursts + native sdot4/sudot4 + 1-cycle DPP reductions.
//   3. hip_hc_q8_mid_kernel (T blocks): stream rsqrt + SiLU(lo) + inject_out + pre-quantizes lo ONCE
//      into scratch (eliminates 64x redundant lo quantization in up).
//   4. hip_hc_q8_up_kernel (N/32 blocks): software-pipelined whole-row coalesced Q8_0 bursts + sdot4/sudot4
//      + exact FP32 residual update R_out + zero-atomic in-register fused block_q8_1 output tail.

#include "strata/kernels/hip_hc_q8.hpp"
#include "strata/kernels/gfx_arch.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kHC = 4;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8 wave32s
constexpr int kMaxT = kFusedGrMaxT;    // 8

struct HipGrMulti {
    FusedGrArgs a[kMaxT];
    int T = 0;
};

struct alignas(4) HipGrQ81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ int hip_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
       defined(__gfx1035__) || defined(__gfx1036__)) && \
    __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + static_cast<int>(a0) * b0 + static_cast<int>(a1) * b1 +
           static_cast<int>(a2) * b2 + static_cast<int>(a3) * b3;
#endif
}

template <int O>
__device__ __forceinline__ int dpp_xor_i32(int bits) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("" : "+v"(bits));
    int out = bits;
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    asm volatile("" : "+v"(out));
    return out;
#else
    return __shfl_xor(bits, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
    return __int_as_float(dpp_xor_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += dpp_xor_f32<1>(v);
    v += dpp_xor_f32<2>(v);
    v += dpp_xor_f32<4>(v);
    v += dpp_xor_f32<8>(v);
    v += dpp_xor_f32<16>(v);
    asm volatile("" : "+v"(v));
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    v = fmaxf(v, dpp_xor_f32<16>(v));
    asm volatile("" : "+v"(v));
    return v;
}

__device__ __forceinline__ float sigmoidf_hip(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ int8_t clamp_i8(int v) {
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

struct Q8Raw4 {
    uint32_t w0;
    uint32_t w1;
};

__device__ __forceinline__ Q8Raw4 fetch_q8_4blocks(const uint8_t* __restrict__ src, int n_blks, int lane) {
    const int n_u32 = (n_blks * 34 + 3) >> 2;
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    Q8Raw4 r;
    r.w0 = (lane < n_u32) ? __ldg(s32 + lane) : 0u;
    r.w1 = (lane + 32 < n_u32) ? __ldg(s32 + lane + 32) : 0u;
    return r;
}

__device__ __forceinline__ void unpack_q8_4blocks_reg(Q8Raw4 r, int n_blks, int lane, int32_t& wq, float& wd) {
    const int bl = lane >> 3;
    const int sub = lane & 7;
    const int dw_idx = (bl * 17) >> 1;
    const int w0_idx = ((bl * 17 + 1) >> 1) + sub;

    const uint32_t dw = static_cast<uint32_t>(__shfl(static_cast<int>(r.w0), dw_idx, 32));
    const uint32_t a = static_cast<uint32_t>(__shfl(static_cast<int>(r.w0), w0_idx & 31, 32));
    const uint32_t ah = static_cast<uint32_t>(__shfl(static_cast<int>(r.w1), w0_idx & 31, 32));
    const uint32_t b = static_cast<uint32_t>(__shfl(static_cast<int>(r.w0), (w0_idx + 1) & 31, 32));

    if (bl < n_blks) {
        const uint16_t d_bits = static_cast<uint16_t>((dw >> ((bl & 1) << 4)) & 0xFFFFu);
        wd = __half2float(__ushort_as_half(d_bits));
        if ((bl & 1) == 0) {
            wq = static_cast<int32_t>((a >> 16) | (b << 16));
        } else {
            wq = static_cast<int32_t>((w0_idx < 32) ? a : ah);
        }
    } else {
        wd = 0.0f;
        wq = 0;
    }
}

// =================================================================================================
// Kernel 1: hip_hc_q8_norm_quant_kernel (8 blocks = 4 streams x 2 halves)
// Runs ONCE to compute stream sum-of-squares ssg and pre-quantize xn into scratch (xq + xd).
// =================================================================================================
template <int N, int T>
__global__ void __launch_bounds__(kThreads)
hip_hc_q8_norm_quant_kernel(HipGrMulti m, int32_t* __restrict__ g_xq, float* __restrict__ g_xd,
                            float* __restrict__ ssg) {
    constexpr int kKC = N / 2;
    constexpr int kNB = kKC / 32;  // 32 (N=2048) or 40 (N=2560)
    constexpr int kTotalNB = (N * kHC) / 32;

    __shared__ float ss_red[kWarps][T];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = static_cast<int>(blockIdx.x);
    const int c = kc >> 1;
    const int half = kc & 1;
    const int d_base = half * kKC;
    const int b_base = kc * kNB;

    float ss_acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) ss_acc[k] = 0.0f;

    float gw[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        gw[k] = m.a[k].apply ? (2.0f * sigmoidf_hip(m.a[k].inj_prev[c] * (1.0f / static_cast<float>(kHC)))) : 0.0f;
    }

    for (int b = warp; b < kNB; b += kWarps) {
        const int off_in_stream = d_base + b * 32 + lane;
        const int idx = c * N + off_in_stream;
        const float wn = __ldg(m.a[0].w_norm + idx);
        const int gb = b_base + b;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float rv = __ldg(m.a[k].R + idx);
            if (m.a[k].apply) {
                rv = fmaf(__ldg(m.a[k].bo_prev + off_in_stream), gw[k], rv);
            }
            ss_acc[k] = fmaf(rv, rv, ss_acc[k]);
            const float xv = rv * wn;
            const float amax = wave32_max(fabsf(xv));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const int8_t qv = clamp_i8(static_cast<int>(rintf(xv * inv_d)));
            const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(qv));
            const uint32_t b1 = static_cast<uint32_t>(dpp_xor_i32<1>(static_cast<int>(b0)));
            const uint32_t p16 = b0 | (b1 << 8);
            const uint32_t p16_hi = static_cast<uint32_t>(dpp_xor_i32<2>(static_cast<int>(p16)));
            if ((lane & 3) == 0) {
                g_xq[(static_cast<size_t>(k) * kTotalNB + gb) * 8u + (lane >> 2)] =
                    static_cast<int32_t>(p16 | (p16_hi << 16));
            }
            if (lane == 0) {
                g_xd[static_cast<size_t>(k) * kTotalNB + gb] = d;
            }
        }
    }

#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float ws = wave32_sum(ss_acc[k]);
        if (lane == 0) ss_red[warp][k] = ws;
    }
    __syncthreads();

    if (warp == 0 && lane < T) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += ss_red[w][lane];
        ssg[lane * 8 + kc] = tot;
    }
}

// =================================================================================================
// Kernel 2: hip_hc_q8_down_kernel (17 x 8 blocks)
// Loads pre-quantized xq/xd from L2 into LDS (0 norm/quant work!) + pipelined 2-row Q8_0 bursts.
// =================================================================================================
template <int N, int LR, int T>
__global__ void __launch_bounds__(kThreads, 2)
hip_hc_q8_down_kernel(HipGrMulti m, const int32_t* __restrict__ g_xq, const float* __restrict__ g_xd,
                      float* __restrict__ part) {
    constexpr int D = N * kHC;
    constexpr int PR = LR + kHC;
    constexpr int kKC = N / 2;
    constexpr int kNB = kKC / 32;
    constexpr int kTotalNB = D / 32;
    constexpr int kRPW = 2;
    constexpr int kRG = LR / (kWarps * kRPW);
    constexpr size_t kRowBytes = static_cast<size_t>(kTotalNB) * 34u;
    constexpr size_t kChunkBytes = static_cast<size_t>(kNB) * 34u;

    __shared__ int32_t xq[T][kNB][8];
    __shared__ float xd[T][kNB];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = static_cast<int>(blockIdx.x);
    const int kc = static_cast<int>(blockIdx.y);
    const int c = kc >> 1;
    const int half = kc & 1;
    const int d_base = half * kKC;
    const int col0 = c * N + d_base;
    const int b_base = kc * kNB;
    const bool is_inj = (rg == kRG);

    // Fast coalesced copy of pre-quantized xq/xd from L2 into LDS (zero math!).
    const int n_xq_words = T * kNB * 8;
    for (int i = tid; i < n_xq_words; i += kThreads) {
        const int k = i / (kNB * 8);
        const int rem = i - k * (kNB * 8);
        const int b = rem >> 3;
        const int s = rem & 7;
        xq[k][b][s] = __ldg(g_xq + (static_cast<size_t>(k) * kTotalNB + b_base + b) * 8u + s);
    }
    const int n_xd = T * kNB;
    for (int i = tid; i < n_xd; i += kThreads) {
        const int k = i / kNB;
        const int b = i - k * kNB;
        xd[k][b] = __ldg(g_xd + static_cast<size_t>(k) * kTotalNB + b_base + b);
    }
    __syncthreads();

    if (is_inj) {
        if (warp >= kHC) return;
        const bool has_q8_inj = (m.a[0].q8_inject != nullptr);
        const bool has_bf16_inj = (!has_q8_inj && m.a[0].w_inject != nullptr);
        if (!has_q8_inj && !has_bf16_inj) return;

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

        if (has_q8_inj) {
            const uint8_t* row_ptr = m.a[0].q8_inject + static_cast<size_t>(warp) * kRowBytes +
                                     static_cast<size_t>(kc) * kChunkBytes;
            const int bl = lane >> 3;
            const int sub = lane & 7;
            Q8Raw4 cur = fetch_q8_4blocks(row_ptr, 4, lane);
            for (int b0 = 0; b0 < kNB; b0 += 4) {
                Q8Raw4 nxt{};
                if (b0 + 4 < kNB) nxt = fetch_q8_4blocks(row_ptr + static_cast<size_t>(b0 + 4) * 34u, 4, lane);
                int32_t wq = 0;
                float wd = 0.0f;
                unpack_q8_4blocks_reg(cur, 4, lane, wq, wd);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    acc[k] = fmaf(wd * xd[k][b0 + bl], static_cast<float>(hip_dp4a(wq, xq[k][b0 + bl][sub], 0)), acc[k]);
                }
                cur = nxt;
            }
        } else {
            float gw[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                gw[k] = m.a[k].apply ? (2.0f * sigmoidf_hip(m.a[k].inj_prev[c] * (1.0f / static_cast<float>(kHC)))) : 0.0f;
            }
            const uint16_t* wrow = m.a[0].w_inject + static_cast<size_t>(warp) * D + col0;
            for (int i = lane; i < kKC; i += 32) {
                const float wv = __uint_as_float(static_cast<uint32_t>(__ldg(wrow + i)) << 16);
                const float wn = __ldg(m.a[0].w_norm + col0 + i);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float rv = __ldg(m.a[k].R + col0 + i);
                    if (m.a[k].apply) {
                        rv = fmaf(__ldg(m.a[k].bo_prev + d_base + i), gw[k], rv);
                    }
                    acc[k] = fmaf(wv, rv * wn, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = wave32_sum(acc[k]);
            if (lane == 0) part[(k * 8 + kc) * PR + LR + warp] = s;
        }
        return;
    }

    const int row0 = (rg * kWarps + warp) * kRPW;
    const int bl = lane >> 3;
    const int sub = lane & 7;

    float acc[kRPW][T];
#pragma unroll
    for (int r = 0; r < kRPW; ++r) {
#pragma unroll
        for (int k = 0; k < T; ++k) acc[r][k] = 0.0f;
    }

    const uint8_t* ptr0 = m.a[0].q8_down + static_cast<size_t>(row0 + 0) * kRowBytes +
                          static_cast<size_t>(kc) * kChunkBytes;
    const uint8_t* ptr1 = m.a[0].q8_down + static_cast<size_t>(row0 + 1) * kRowBytes +
                          static_cast<size_t>(kc) * kChunkBytes;

    Q8Raw4 cur0 = fetch_q8_4blocks(ptr0, 4, lane);
    Q8Raw4 cur1 = fetch_q8_4blocks(ptr1, 4, lane);

#pragma unroll 1
    for (int b0 = 0; b0 < kNB; b0 += 4) {
        Q8Raw4 nxt0{}, nxt1{};
        if (b0 + 4 < kNB) {
            nxt0 = fetch_q8_4blocks(ptr0 + static_cast<size_t>(b0 + 4) * 34u, 4, lane);
            nxt1 = fetch_q8_4blocks(ptr1 + static_cast<size_t>(b0 + 4) * 34u, 4, lane);
        }
        int32_t wq0 = 0, wq1 = 0;
        float wd0 = 0.0f, wd1 = 0.0f;
        unpack_q8_4blocks_reg(cur0, 4, lane, wq0, wd0);
        unpack_q8_4blocks_reg(cur1, 4, lane, wq1, wd1);

#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int32_t xw = xq[k][b0 + bl][sub];
            const float xsc = xd[k][b0 + bl];
            acc[0][k] = fmaf(wd0 * xsc, static_cast<float>(hip_dp4a(wq0, xw, 0)), acc[0][k]);
            acc[1][k] = fmaf(wd1 * xsc, static_cast<float>(hip_dp4a(wq1, xw, 0)), acc[1][k]);
        }
        cur0 = nxt0;
        cur1 = nxt1;
    }

#pragma unroll
    for (int r = 0; r < kRPW; ++r) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = wave32_sum(acc[r][k]);
            if (lane == 0) {
                part[(k * 8 + kc) * PR + row0 + r] = s;
            }
        }
    }
}

// =================================================================================================
// Kernel 3: hip_hc_q8_mid_kernel (T blocks)
// Reduces 8 K-chunks -> rs, lo, inject_out AND pre-quantizes lo ONCE into g_loq/g_lod!
// =================================================================================================
template <int N, int LR, int T>
__global__ void __launch_bounds__(kThreads)
hip_hc_q8_mid_kernel(HipGrMulti m, const float* __restrict__ part, const float* __restrict__ ssg,
                     int32_t* __restrict__ g_loq, float* __restrict__ g_lod) {
    constexpr int PR = LR + kHC;
    constexpr int kNB = LR / 32;  // 8 (LR=256) or 10 (LR=320)
    __shared__ float s_rs[kHC];
    __shared__ float s_lo[LR];

    const int k = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const FusedGrArgs& a = m.a[k];

    if (tid < kHC) {
        const float ss = ssg[k * 8 + 2 * tid] + ssg[k * 8 + 2 * tid + 1];
        const float rs = rsqrtf(ss * (1.0f / static_cast<float>(N)) + a.eps);
        s_rs[tid] = rs;
        a.rs[tid] = rs;
    }
    __syncthreads();

    const bool want_inj = (a.inject_out != nullptr && (a.q8_inject != nullptr || a.w_inject != nullptr));
    const int total = want_inj ? PR : LR;
    for (int row = tid; row < total; row += kThreads) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            const float csum = part[(k * 8 + 2 * c) * PR + row] + part[(k * 8 + 2 * c + 1) * PR + row];
            sum = fmaf(csum, s_rs[c], sum);
        }
        if (row < LR) {
            const float x = sum * (1.0f / static_cast<float>(kHC));
            const float lv = x * sigmoidf_hip(x);
            s_lo[row] = lv;
            a.lo[row] = lv;
        } else {
            a.inject_out[row - LR] = sum;
        }
    }
    __syncthreads();

    // Quantize lo[0..LR-1] ONCE per token into g_loq/g_lod (8 or 10 blocks -> 1 wave per block!).
    for (int b = warp; b < kNB; b += kWarps) {
        const float lv = s_lo[b * 32 + lane];
        const float amax = wave32_max(fabsf(lv));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int8_t qv = clamp_i8(static_cast<int>(rintf(lv * inv_d)));
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(qv));
        const uint32_t b1 = static_cast<uint32_t>(dpp_xor_i32<1>(static_cast<int>(b0)));
        const uint32_t p16 = b0 | (b1 << 8);
        const uint32_t p16_hi = static_cast<uint32_t>(dpp_xor_i32<2>(static_cast<int>(p16)));
        if ((lane & 3) == 0) {
            g_loq[(static_cast<size_t>(k) * kNB + b) * 8u + (lane >> 2)] =
                static_cast<int32_t>(p16 | (p16_hi << 16));
        }
        if (lane == 0) {
            g_lod[static_cast<size_t>(k) * kNB + b] = d;
        }
    }
}

// =================================================================================================
// Kernel 4: hip_hc_q8_up_kernel (N / 32 blocks)
// Reads pre-quantized lo_q/lo_d from L1/L2 (zero quantization!), software-pipelined whole-row
// Q8_0 bursts + sdot4/sudot4 + exact FP32 residual update + zero-atomic in-register q8_1 tail.
// =================================================================================================
template <int N, int LR, int T>
__global__ void __launch_bounds__(kThreads, 2)
hip_hc_q8_up_kernel(HipGrMulti m, const int32_t* __restrict__ g_loq, const float* __restrict__ g_lod) {
    constexpr int kCols = 32;
    constexpr int kNB = LR / 32;
    constexpr int kSteps = (kNB + 3) / 4;
    constexpr size_t kRowBytes = static_cast<size_t>(kNB) * 34u;

    __shared__ int32_t lo_q[T][kNB][8];
    __shared__ float lo_d[T][kNB];
    __shared__ float g_out[T][kHC][kCols];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = static_cast<int>(blockIdx.x) * kCols;

    // Fast coalesced copy of pre-quantized lo_q/lo_d from L1/L2 into LDS.
    const int n_loq = T * kNB * 8;
    for (int i = tid; i < n_loq; i += kThreads) {
        const int k = i / (kNB * 8);
        const int rem = i - k * (kNB * 8);
        const int b = rem >> 3;
        const int s = rem & 7;
        lo_q[k][b][s] = __ldg(g_loq + i);
    }
    const int n_lod = T * kNB;
    for (int i = tid; i < n_lod; i += kThreads) {
        const int k = i / kNB;
        const int b = i - k * kNB;
        lo_d[k][b] = __ldg(g_lod + i);
    }
    __syncthreads();

    const int bl = lane >> 3;
    const int sub = lane & 7;
    const uint8_t* q8_up = m.a[0].q8_up;

    auto fetch_row = [&](int r, Q8Raw4 (&dst)[kSteps]) {
        const int c = r >> 5;
        const int dd = r & 31;
        const int row_idx = c * N + d0 + dd;
        const uint8_t* row_ptr = q8_up + static_cast<size_t>(row_idx) * kRowBytes;
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int b0 = s * 4;
            const int nb = (b0 + 4 <= kNB) ? 4 : (kNB - b0);
            dst[s] = fetch_q8_4blocks(row_ptr + static_cast<size_t>(b0) * 34u, nb, lane);
        }
    };

    Q8Raw4 cur_row[kSteps];
    fetch_row(warp, cur_row);

#pragma unroll 1
    for (int r = warp; r < kHC * kCols; r += kWarps) {
        Q8Raw4 nxt_row[kSteps];
        if (r + kWarps < kHC * kCols) {
            fetch_row(r + kWarps, nxt_row);
        }

        const int c = r >> 5;
        const int dd = r & 31;
        const int row_idx = c * N + d0 + dd;

        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = __ldg(a.R + row_idx);
            wn = __ldg(a.w_norm + row_idx);
            rsc = __ldg(a.rs + c);
            apply = a.apply;
            if (apply) {
                bo = __ldg(a.bo_prev + d0 + dd);
                ip = __ldg(a.inj_prev + c);
            }
        }

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int b0 = s * 4;
            const int nb = (b0 + 4 <= kNB) ? 4 : (kNB - b0);
            int32_t wq = 0;
            float wd = 0.0f;
            unpack_q8_4blocks_reg(cur_row[s], nb, lane, wq, wd);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int b_idx = (bl < nb) ? (b0 + bl) : b0;
                const float scale = (bl < nb) ? (wd * lo_d[k][b_idx]) : 0.0f;
                acc[k] = fmaf(scale, static_cast<float>(hip_dp4a(wq, lo_q[k][b_idx][sub], 0)), acc[k]);
            }
        }

        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float tot = wave32_sum(acc[k]);
            if (lane == k) mine = tot;
        }

        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_hip(ip * (1.0f / static_cast<float>(kHC))), rv);
                m.a[lane].R_out[row_idx] = rv;
            }
            g_out[lane][c][dd] = (rv * wn * rsc) * sigmoidf_hip(mine);
        }

        if (r + kWarps < kHC * kCols) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) cur_row[s] = nxt_row[s];
        }
    }
    __syncthreads();

    if (warp < T) {
        const float val = (g_out[warp][0][lane] + g_out[warp][1][lane] +
                           g_out[warp][2][lane] + g_out[warp][3][lane]) * 0.25f;
        m.a[warp].mixed[d0 + lane] = val;

        if (m.a[warp].q8_mixed != nullptr) {
            const float amax = wave32_max(fabsf(val));
            const float sum = wave32_sum(val);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(val, d, amax);
            HipGrQ81* y = reinterpret_cast<HipGrQ81*>(m.a[warp].q8_mixed) + (d0 >> 5);
            y->qs[lane] = q;
            if (lane == 0) {
                y->ds = q8_1_ds(d, sum);
            }
        }
    }
}

template <int N, int LR, int T>
void launch_hc_q8_t(const HipGrMulti& m, float* scratch, hipStream_t st,
                    unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int D = N * kHC;
    constexpr int PR = LR + kHC;
    constexpr int kRG = LR / (kWarps * 2);
    constexpr int kTotalNB = D / 32;
    constexpr int kLoNB = LR / 32;

    // Carve xn_scratch (T * D floats = T * 32 KiB for N=2048, T * 40 KiB for N=2560) with zero extra VRAM:
    //   [0 .. T*8*PR)          : part (T * 2,080 floats)
    //   [+0 .. +T*8)           : ssg  (T * 8 floats)
    //   [+0 .. +T*kTotalNB*8)  : g_xq (T * 2,048 int32)
    //   [+0 .. +T*kTotalNB)    : g_xd (T * 256 floats)
    //   [g_loq/g_lod reuse g_xq/g_xd in mid -> up since down is already done!]
    float* part = scratch;
    float* ssg = part + static_cast<size_t>(T) * 8u * PR;
    int32_t* g_xq = reinterpret_cast<int32_t*>(ssg + static_cast<size_t>(T) * 8u);
    float* g_xd = reinterpret_cast<float*>(g_xq + static_cast<size_t>(T) * kTotalNB * 8u);
    int32_t* g_loq = g_xq;
    float* g_lod = reinterpret_cast<float*>(g_loq + static_cast<size_t>(T) * kLoNB * 8u);

    hip_hc_q8_norm_quant_kernel<N, T><<<8, kThreads, 0, st>>>(m, g_xq, g_xd, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, st);
    hip_hc_q8_down_kernel<N, LR, T><<<dim3(kRG + 1, 8), kThreads, 0, st>>>(m, g_xq, g_xd, part);
    hip_hc_q8_mid_kernel<N, LR, T><<<T, kThreads, 0, st>>>(m, part, ssg, g_loq, g_lod);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, st);
    hip_hc_q8_up_kernel<N, LR, T><<<N / 32, kThreads, 0, st>>>(m, g_loq, g_lod);
}

template <int N, int LR>
void launch_hc_q8_geom(const HipGrMulti& m, float* scratch, hipStream_t st,
                       unsigned long long* stamp_buf, int stamp_i0) {
    switch (m.T) {
        case 1: launch_hc_q8_t<N, LR, 1>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 2: launch_hc_q8_t<N, LR, 2>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 3: launch_hc_q8_t<N, LR, 3>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 4: launch_hc_q8_t<N, LR, 4>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 5: launch_hc_q8_t<N, LR, 5>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 6: launch_hc_q8_t<N, LR, 6>(m, scratch, st, stamp_buf, stamp_i0); break;
        case 7: launch_hc_q8_t<N, LR, 7>(m, scratch, st, stamp_buf, stamp_i0); break;
        default: launch_hc_q8_t<N, LR, 8>(m, scratch, st, stamp_buf, stamp_i0); break;
    }
}

static bool device_hc_q8_supported(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v > 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const bool ok = (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) ||
                    gfx_arch_is_gfx11_wmma(prop.gcnArchName) ||
                    gfx_arch_is_gfx12(prop.gcnArchName);
    cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

}  // namespace

bool hip_hc_q8_enabled() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* e = std::getenv("SLENDER_HIP_NATIVE_HC");
    if (e != nullptr && e[0] == '0') return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return device_hc_q8_supported(dev);
#endif
}

bool hip_hc_q8_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                          unsigned long long* stamp_buf, int stamp_i0, bool& wrote_q8_out) {
    wrote_q8_out = false;
#if defined(STRATA_HIP_GFX906)
    (void) a; (void) n_tok; (void) scratch; (void) stream; (void) stamp_buf; (void) stamp_i0;
    return false;
#else
    if (!hip_hc_q8_enabled()) return false;
    if (a == nullptr || scratch == nullptr || n_tok < 1 || n_tok > kMaxT) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr) return false;

    int n_embd = a[0].n_embd;
    int hc_lr = a[0].hc_lr;
    if (n_embd <= 0 || hc_lr <= 0) {
        if (n_embd > 0) hc_lr = (n_embd == 2048 ? 256 : 320);
        else if (hc_lr > 0) n_embd = (hc_lr == 256 ? 2048 : 2560);
        else { n_embd = 2560; hc_lr = 320; }
    }
    if (!((n_embd == 2048 && hc_lr == 256) || (n_embd == 2560 && hc_lr == 320))) return false;
    if ((reinterpret_cast<uintptr_t>(a[0].q8_down) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(a[0].q8_up) & 3u) != 0) {
        return false;
    }
    if (a[0].q8_inject != nullptr && (reinterpret_cast<uintptr_t>(a[0].q8_inject) & 3u) != 0) {
        return false;
    }

    HipGrMulti m{};
    m.T = n_tok;
    bool all_q8 = true;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        all_q8 = all_q8 && (a[t].q8_mixed != nullptr);
    }
    if (!all_q8) {
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    }

    hipStream_t st = static_cast<hipStream_t>(stream);
    if (n_embd == 2048 && hc_lr == 256) {
        launch_hc_q8_geom<2048, 256>(m, scratch, st, stamp_buf, stamp_i0);
    } else {
        launch_hc_q8_geom<2560, 320>(m, scratch, st, stamp_buf, stamp_i0);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_hc_q8_read_multi: %s\n", hipGetErrorString(e));
        return false;
    }
    wrote_q8_out = all_q8;
    return true;
#endif
}

}  // namespace strata::kernels
