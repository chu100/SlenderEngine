// src/kernels/hip/qsa_attn_hip.hip - Native AMD RDNA wave32 int8-KV QSA prompt FlashAttention.
//
// Targets:
//   - RDNA 2 (gfx103x): Wave32 FlashAttention with 2-level INT8 Q split (14-bit precision, <1e-4 rel err)
//     using v_dot4_i32_i8 (__builtin_amdgcn_sdot4) for Q*K^T, 1-cycle DPP online softmax, v_dot2_f32_f16
//     (__builtin_amdgcn_fdot2) for P*V, and optional fused sigmoid output gate directly to FP16 o16.
//   - RDNA 3/3.5/4 (gfx11xx/gfx120x): Compile-guarded native v_wmma_i32_16x16x16_iu8_w32(_gfx12) for Q*K^T
//     + native FP16 WMMA for P*V + fused sigmoid output gate.

#include "strata/kernels/hip_qsa_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_nvfp4.hpp"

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

constexpr int kHD = 256;
constexpr int kThreads = 128;   // 4 wave32s: one wave per 64-dim int8 KV scale group
constexpr int kCH = 32;         // 32 selected cells per chunk
constexpr int kKStride = 17;    // 16 int32 words (64 B) + 1 padding word -> 0 LDS bank conflicts

#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define STRATA_HIP_QSA_W11 1
#else
#define STRATA_HIP_QSA_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define STRATA_HIP_QSA_W12 1
#else
#define STRATA_HIP_QSA_W12 0
#endif

#define STRATA_HIP_QSA_WMMA (STRATA_HIP_QSA_W11 || STRATA_HIP_QSA_W12)

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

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

__device__ __forceinline__ float hip_fdot2(f16x2_t a, f16x2_t b, float c) {
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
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

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    v = fmaxf(v, dpp_xor_f32<16>(v));
    return v;
}

__device__ __forceinline__ float subgroup8_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    return v;
}

__device__ __forceinline__ float subgroup8_sum(float v) {
    v += dpp_xor_f32<1>(v);
    v += dpp_xor_f32<2>(v);
    v += dpp_xor_f32<4>(v);
    return v;
}

__device__ __forceinline__ int8_t clamp_i8(int v) {
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

__device__ __forceinline__ uint16_t pack_i8x2(int8_t a, int8_t b) {
    return static_cast<uint16_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8);
}

// =================================================================================================
// NVFP4 (E2M1 + UE4M3 micro-scales) exact RDNA2/3/4 FP16 helpers via v_perm_b32
// =================================================================================================
__device__ __forceinline__ float ue4m3_to_f32_hip(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : static_cast<uint32_t>(x);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    const float norm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    const float sub = static_cast<float>(m) * 0.001953125f;
    return (e == 0u) ? sub : norm;
}

__device__ __forceinline__ _Float16 ue4m3_to_f16_hip(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : static_cast<uint32_t>(x);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    const uint32_t norm_h = ((e + 8u) << 10) | (m << 7);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t sub_h = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, m << 8);
    const uint16_t bits = static_cast<uint16_t>(e == 0u ? sub_h : norm_h);
    _Float16 out;
    __builtin_memcpy(&out, &bits, 2);
    return out;
#else
    return static_cast<_Float16>(ue4m3_to_f32_hip(x));
#endif
}

__device__ __forceinline__ f16x2_t e2m1x2_to_f16x2_hip(uint32_t u8) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t sel = ((u8 & 0x07u) << 8) | ((u8 & 0x70u) << 20);
    uint32_t h = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    h |= ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
    f16x2_t out;
    __builtin_memcpy(&out, &h, 4);
    return out;
#else
    return f16x2_t{static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8(u8 & 0x0Fu))),
                   static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8((u8 >> 4) & 0x0Fu)))};
#endif
}

// =================================================================================================
// RDNA 2 (and portable wave32) kernel: 2-level INT8 Q*K^T (sdot4) + DPP online softmax + fdot2 P*V
// =================================================================================================
template <int G>
struct alignas(16) QsaRdna2Smem {
    int32_t q_hi[4][G][16];        // 4 waves x G heads x 64 int8 codes (4,096 B for G=8, 6,144 B for G=12)
    int32_t q_lo[4][G][16];        // residual int8 codes (14-bit total Q precision)
    float qs_hi[4][G];             // pre-scaled by scale_log2
    float qs_lo[4][G];
    int32_t kv[4][kCH][kKStride];  // shared K then V staging buffer: 4 x 32 x 17 x 4 = 8,704 B (0 bank conflicts)
    float part[4][G][kCH + 1];     // Q*K^T partials per wave (4 x 12 x 33 x 4 = 6,336 B)
    float p[G][kCH + 1];           // softmax weights P[h][c]
    f16x2_t p16[4][G][kCH / 2];    // scaled FP16 P pairs for fdot2
    float vsc[4][kCH];
    long long row[kCH];
    int valid[kCH];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads, 2)
qsa_prompt_attn_rdna2_kernel(const float* __restrict__ q, QsaAttnPools p,
                             const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                             int n_kv_heads, int page_size, float scale_log2,
                             float* __restrict__ attn, int cap,
                             const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaRdna2Smem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    // Step 1: 2-level INT8 quantization of Q per (head, 64-dim group) using 1-cycle DPP reductions.
    // Each lane handles 2 elements (d0 = 2*lane, d1 = 2*lane + 1) of this wave's 64-dim group.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float2 q2 = *reinterpret_cast<const float2*>(q + static_cast<size_t>(h) * kHD + dim0 + 2 * lane);
        const float amax_hi = wave32_max(fmaxf(fabsf(q2.x), fabsf(q2.y)));
        const float s_hi = amax_hi * (1.0f / 127.0f);
        const float inv_hi = amax_hi > 0.0f ? (127.0f / amax_hi) : 0.0f;

        const int8_t qh0 = clamp_i8(static_cast<int>(rintf(q2.x * inv_hi)));
        const int8_t qh1 = clamp_i8(static_cast<int>(rintf(q2.y * inv_hi)));
        const float r0 = fmaf(-static_cast<float>(qh0), s_hi, q2.x);
        const float r1 = fmaf(-static_cast<float>(qh1), s_hi, q2.y);

        const float amax_lo = wave32_max(fmaxf(fabsf(r0), fabsf(r1)));
        const float s_lo = amax_lo * (1.0f / 127.0f);
        const float inv_lo = amax_lo > 0.0f ? (127.0f / amax_lo) : 0.0f;

        const int8_t ql0 = clamp_i8(static_cast<int>(rintf(r0 * inv_lo)));
        const int8_t ql1 = clamp_i8(static_cast<int>(rintf(r1 * inv_lo)));

        const int hi16 = static_cast<int>(pack_i8x2(qh0, qh1));
        const int lo16 = static_cast<int>(pack_i8x2(ql0, ql1));
        const int hi16_peer = dpp_xor_i32<1>(hi16);
        const int lo16_peer = dpp_xor_i32<1>(lo16);
        if ((lane & 1) == 0) {
            S.q_hi[warp][h][lane >> 1] = (hi16 & 0xFFFF) | (hi16_peer << 16);
            S.q_lo[warp][h][lane >> 1] = (lo16 & 0xFFFF) | (lo16_peer << 16);
        }
        if (lane == 0) {
            S.qs_hi[warp][h] = s_hi * scale_log2;
            S.qs_lo[warp][h] = s_lo * scale_log2;
        }
    }

    float acc[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        // Barrier ensures previous chunk's P*V is finished with S.row / S.valid / S.kv / S.part.
        __syncthreads();
        if (warp == 0) {
            long long r = -1;
            if (c0 + lane < n) {
                const int cell = __ldg(ids + c0 + lane);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) {
                    r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            S.row[lane] = r;
            S.valid[lane] = (r >= 0) ? 1 : 0;
        }
        __syncthreads();

        // Coalesced K load into S.kv[warp][0..31][0..15]:
        // Two cells loaded per step: lanes 0..15 load 16 int32s (64B) of cell c, lanes 16..31 load cell c+1.
        const int sub_c = lane >> 4;
        const int sub_w = lane & 15;
#pragma unroll 4
        for (int c = 0; c < kCH; c += 2) {
            const long long r = S.row[c + sub_c];
            int32_t val = 0;
            if (r >= 0) {
                val = __ldg(reinterpret_cast<const int32_t*>(p.k_q + r * kHD + dim0) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        const long long my_row = S.row[lane];
        const float ksc = (my_row >= 0)
                              ? __half2float(__ushort_as_half(
                                    __ldg(p.k_scale + my_row * (kHD / KV_Q8_GROUP) + warp)))
                              : 0.0f;

        // Compute Q*K^T for this wave's 64-dim group: lane `lane` owns cell `lane`.
        // Load all 16 K int32 words for cell `lane` into registers once (0 bank conflicts via kKStride=17).
        int32_t kv_reg[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            kv_reg[k] = S.kv[warp][lane][k];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            int dot_hi = 0;
            int dot_lo = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                dot_hi = hip_dp4a(S.q_hi[warp][h][k], kv_reg[k], dot_hi);
                dot_lo = hip_dp4a(S.q_lo[warp][h][k], kv_reg[k], dot_lo);
            }
            const float sum_h = fmaf(S.qs_hi[warp][h], static_cast<float>(dot_hi),
                                     S.qs_lo[warp][h] * static_cast<float>(dot_lo));
            S.part[warp][h][lane] = sum_h * ksc;
        }

        // Load V into the same S.kv[warp] buffer right after K is consumed (wave32 is lockstep; no barrier needed!).
#pragma unroll 4
        for (int c = 0; c < kCH; c += 2) {
            const long long r = S.row[c + sub_c];
            int32_t val = 0;
            if (r >= 0) {
                val = __ldg(reinterpret_cast<const int32_t*>(p.v_q + r * kHD + dim0) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        const float vsc_lane = (my_row >= 0)
                                   ? __half2float(__ushort_as_half(
                                         __ldg(p.v_scale + my_row * (kHD / KV_Q8_GROUP) + warp)))
                                   : 0.0f;
        S.vsc[warp][lane] = vsc_lane;

        __syncthreads();

        // Online softmax across the 4 scale groups using 1-cycle DPP reductions:
        // Row r = t >> 3 (0..G-1), 8 lanes per row (sub = t & 7), 4 cells per lane.
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // Step 3: P*V over this wave's 64 dims via native v_dot2_f32_f16 (fdot2).
        const float vmax = wave32_max(vsc_lane);
        const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
        const float vdown = vmax * (1.0f / 16384.0f);
        const float v_factor = vsc_lane * vup;

        // Pack scaled P[h][2k, 2k+1] into f16x2_t pairs in LDS (1-cycle DPP combine across even/odd lanes).
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float pv = S.p[h][lane] * v_factor;
            const float pv_peer = dpp_xor_f32<1>(pv);
            if ((lane & 1) == 0) {
                S.p16[warp][h][lane >> 1] = f16x2_t{static_cast<_Float16>(pv), static_cast<_Float16>(pv_peer)};
            }
        }

        // Each lane owns 2 output dimensions: d0 = 2*lane, d1 = 2*lane + 1 in this wave's 64-dim group.
        float tmp[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            tmp[h][0] = 0.0f;
            tmp[h][1] = 0.0f;
        }

        const uint16_t* v_base = reinterpret_cast<const uint16_t*>(&S.kv[warp][0][0]);
        constexpr int kVRowU16 = kKStride * 2;
#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint16_t u0 = v_base[(2 * k) * kVRowU16 + lane];
            const uint16_t u1 = v_base[(2 * k + 1) * kVRowU16 + lane];
            const f16x2_t v0 = {static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u0 & 0xFFu))),
                                static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u1 & 0xFFu)))};
            const f16x2_t v1 = {static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u0 >> 8))),
                                static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u1 >> 8)))};
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const f16x2_t ph = S.p16[warp][h][k];
                tmp[h][0] = hip_fdot2(ph, v0, tmp[h][0]);
                tmp[h][1] = hip_fdot2(ph, v1, tmp[h][1]);
            }
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float a = S.alpha[h];
            acc[h][0] = fmaf(acc[h][0], a, tmp[h][0] * vdown);
            acc[h][1] = fmaf(acc[h][1], a, tmp[h][1] * vdown);
        }
    }

    // Epilogue: normalize and optionally fuse sigmoid output gate directly to FP16 o16.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = S.lsum[h];
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        const int d = dim0 + 2 * lane;
        if constexpr (GATE) {
            const int gh = kvh * G + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
        } else {
            *reinterpret_cast<float2*>(attn + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

// =================================================================================================
// RDNA 2 / 3 / 4 wave32 NVFP4-KV (`--kv nvfp4`) FlashAttention kernel:
//   - Power-of-2 scaled FP16 Q + exact E2M1/UE4M3 unpack via v_perm_b32 + native fdot2 for Q*K^T
//   - 1-cycle DPP online softmax across the 4 waves
//   - Exact 0-ULP FP16 V dequant (E2M1 * UE4M3) + native fdot2 for P*V
//   - Optional fused sigmoid output gate directly to FP16 o16
// =================================================================================================
constexpr int kNvfp4Stride = 9;  // 8 uint32 words (32 B = 64 nibbles) + 1 padding word -> 0 bank conflicts on read

template <int G>
struct alignas(16) QsaNvfp4Rdna2Smem {
    f16x2_t qh[4][G][32];                // 4 waves x G heads x 64 FP16 dims (6,144 B for G=12)
    float qscale[4][G];                  // exact power-of-2 undo * scale_log2
    uint32_t kv[4][kCH][kNvfp4Stride];   // shared K then V nibble buffer (4,608 B)
    uint32_t vsc_u32[4][kCH];            // 4 UE4M3 V micro-scales packed per (wave, cell)
    float part[4][G][kCH + 1];           // Q*K^T partials per wave
    float p[G][kCH + 1];                 // softmax weights P[h][c]
    f16x2_t p16[4][G][kCH / 2];          // FP16 P pairs for fdot2
    long long row[kCH];
    int valid[kCH];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads, 2)
qsa_prompt_attn_nvfp4_rdna2_kernel(const float* __restrict__ q, QsaAttnPools p,
                                   const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                   int n_kv_heads, int page_size, float scale_log2,
                                   float* __restrict__ attn, int cap,
                                   const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaNvfp4Rdna2Smem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    // Step 1: Power-of-2 scaled FP16 Q staging per (wave, head) using 1-cycle DPP wave32_max.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float2 q2 = *reinterpret_cast<const float2*>(q + static_cast<size_t>(h) * kHD + dim0 + 2 * lane);
        const float amax = wave32_max(fmaxf(fabsf(q2.x), fabsf(q2.y)));
        int qe = 0;
        if (amax > 0.0f) frexpf(amax, &qe);
        const float qup = (amax > 0.0f) ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = (amax > 0.0f) ? ldexpf(scale_log2, qe - 14) : 0.0f;
        S.qh[warp][h][lane] = f16x2_t{static_cast<_Float16>(q2.x * qup), static_cast<_Float16>(q2.y * qup)};
        if (lane == 0) S.qscale[warp][h] = qdown;
    }

    float acc[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }

    const int sub_c = lane >> 3;           // 0..3 (4 cells loaded per step)
    const int sub_w = lane & 7;            // 0..7 (8 uint32 words = 32 B = 64 nibbles per cell)
    const int mg_shift = (lane >> 3) << 3; // 0, 8, 16, or 24 (16-dim micro-scale group for lane)
    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(&S.kv[warp][0][0]);
    constexpr int kVRowBytes = kNvfp4Stride * 4;

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        __syncthreads();
        if (warp == 0) {
            long long r = -1;
            if (c0 + lane < n) {
                const int cell = __ldg(ids + c0 + lane);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) {
                    r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            S.row[lane] = r;
            S.valid[lane] = (r >= 0) ? 1 : 0;
        }
        __syncthreads();

        // Coalesced K nibble load: 4 cells x 32 B per step into S.kv[warp][0..31][0..7].
#pragma unroll 4
        for (int c = 0; c < kCH; c += 4) {
            const long long r = S.row[c + sub_c];
            uint32_t val = 0u;
            if (r >= 0) {
                const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.k_nvfp4 + r * static_cast<long long>(sizeof(Nvfp4KvRow)));
                val = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + warp * 32) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        const long long my_row = S.row[lane];
        uint32_t ksc_u32 = 0u;
        if (my_row >= 0) {
            const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                p.k_nvfp4 + my_row * static_cast<long long>(sizeof(Nvfp4KvRow)));
            ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[warp * 4]));
        }
        float ksc[4];
        ksc[0] = ue4m3_to_f32_hip(static_cast<uint8_t>(ksc_u32 & 0xFFu));
        ksc[1] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 8) & 0xFFu));
        ksc[2] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 16) & 0xFFu));
        ksc[3] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 24) & 0xFFu));

        // Step 2: Q*K^T via native fdot2 across the 4 NVFP4 16-elem micro-groups (0 LDS bank conflicts).
        float score_h[G];
#pragma unroll
        for (int h = 0; h < G; ++h) score_h[h] = 0.0f;

#pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
            const uint32_t w0 = S.kv[warp][lane][2 * mg + 0];
            const uint32_t w1 = S.kv[warp][lane][2 * mg + 1];
            const f16x2_t kh0 = e2m1x2_to_f16x2_hip(w0 & 0xFFu);
            const f16x2_t kh1 = e2m1x2_to_f16x2_hip((w0 >> 8) & 0xFFu);
            const f16x2_t kh2 = e2m1x2_to_f16x2_hip((w0 >> 16) & 0xFFu);
            const f16x2_t kh3 = e2m1x2_to_f16x2_hip((w0 >> 24) & 0xFFu);
            const f16x2_t kh4 = e2m1x2_to_f16x2_hip(w1 & 0xFFu);
            const f16x2_t kh5 = e2m1x2_to_f16x2_hip((w1 >> 8) & 0xFFu);
            const f16x2_t kh6 = e2m1x2_to_f16x2_hip((w1 >> 16) & 0xFFu);
            const f16x2_t kh7 = e2m1x2_to_f16x2_hip((w1 >> 24) & 0xFFu);
            const float sc = ksc[mg];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const f16x2_t* qptr = &S.qh[warp][h][mg * 8];
                float dot = hip_fdot2(qptr[0], kh0, 0.0f);
                dot = hip_fdot2(qptr[1], kh1, dot);
                dot = hip_fdot2(qptr[2], kh2, dot);
                dot = hip_fdot2(qptr[3], kh3, dot);
                dot = hip_fdot2(qptr[4], kh4, dot);
                dot = hip_fdot2(qptr[5], kh5, dot);
                dot = hip_fdot2(qptr[6], kh6, dot);
                dot = hip_fdot2(qptr[7], kh7, dot);
                score_h[h] = fmaf(dot, sc, score_h[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            S.part[warp][h][lane] = score_h[h] * S.qscale[warp][h];
        }

        // Load V nibbles & scales into the same wave-private S.kv[warp] buffer (wave32 lockstep, no barrier).
#pragma unroll 4
        for (int c = 0; c < kCH; c += 4) {
            const long long r = S.row[c + sub_c];
            uint32_t val = 0u;
            if (r >= 0) {
                const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.v_nvfp4 + r * static_cast<long long>(sizeof(Nvfp4KvRow)));
                val = __ldg(reinterpret_cast<const uint32_t*>(vr->qs + warp * 32) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        uint32_t vsc_u32 = 0u;
        if (my_row >= 0) {
            const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                p.v_nvfp4 + my_row * static_cast<long long>(sizeof(Nvfp4KvRow)));
            vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[warp * 4]));
        }
        S.vsc_u32[warp][lane] = vsc_u32;

        __syncthreads();

        // Online softmax across the 4 waves using 1-cycle DPP subgroup8 reductions.
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // Step 3: P*V over this wave's 64 dims via 0-ULP exact FP16 V unpack + native fdot2.
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float pv = S.p[h][lane];
            const float pv_peer = dpp_xor_f32<1>(pv);
            if ((lane & 1) == 0) {
                S.p16[warp][h][lane >> 1] = f16x2_t{static_cast<_Float16>(pv), static_cast<_Float16>(pv_peer)};
            }
        }

        float tmp[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            tmp[h][0] = 0.0f;
            tmp[h][1] = 0.0f;
        }

#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint8_t b0 = v_bytes[(2 * k) * kVRowBytes + lane];
            const uint8_t b1 = v_bytes[(2 * k + 1) * kVRowBytes + lane];
            const _Float16 sc0 = ue4m3_to_f16_hip(static_cast<uint8_t>((S.vsc_u32[warp][2 * k] >> mg_shift) & 0xFFu));
            const _Float16 sc1 = ue4m3_to_f16_hip(static_cast<uint8_t>((S.vsc_u32[warp][2 * k + 1] >> mg_shift) & 0xFFu));
            const f16x2_t sc01 = f16x2_t{sc0, sc1};
            const uint32_t pair_d0 = (static_cast<uint32_t>(b0) & 0x0Fu) | ((static_cast<uint32_t>(b1) & 0x0Fu) << 4);
            const uint32_t pair_d1 = (static_cast<uint32_t>(b0) >> 4) | (static_cast<uint32_t>(b1) & 0xF0u);
            const f16x2_t v0 = e2m1x2_to_f16x2_hip(pair_d0) * sc01;
            const f16x2_t v1 = e2m1x2_to_f16x2_hip(pair_d1) * sc01;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const f16x2_t ph = S.p16[warp][h][k];
                tmp[h][0] = hip_fdot2(ph, v0, tmp[h][0]);
                tmp[h][1] = hip_fdot2(ph, v1, tmp[h][1]);
            }
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float a = S.alpha[h];
            acc[h][0] = fmaf(acc[h][0], a, tmp[h][0]);
            acc[h][1] = fmaf(acc[h][1], a, tmp[h][1]);
        }
    }

    // Epilogue: normalize and optionally fuse sigmoid output gate directly to FP16 o16.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = S.lsum[h];
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        const int d = dim0 + 2 * lane;
        if constexpr (GATE) {
            const int gh = kvh * G + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
        } else {
            *reinterpret_cast<float2*>(attn + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

// =================================================================================================
// RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) kernel: native WMMA iu8 for Q*K^T + FP16 WMMA for P*V
// =================================================================================================
#if STRATA_HIP_QSA_WMMA
#if STRATA_HIP_QSA_W11
constexpr int kWmmaKL = 16;
#define QSA_W_KOFF(half) 0
#define QSA_W_ROW(i, half) (2 * (i) + (half))
#else
constexpr int kWmmaKL = 8;
#define QSA_W_KOFF(half) ((half) * 8)
#define QSA_W_ROW(i, half) ((half) * 8 + (i))
#endif

typedef int wi4_t __attribute__((ext_vector_type(kWmmaKL / 4)));
typedef int wi8_t __attribute__((ext_vector_type(8)));
typedef _Float16 wh_t __attribute__((ext_vector_type(kWmmaKL)));
typedef float wf8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wi8_t wmma_iu8(wi4_t a, wi4_t b, wi8_t c) {
#if STRATA_HIP_QSA_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ wf8_t wmma_f16(wh_t a, wh_t b, wf8_t c) {
#if STRATA_HIP_QSA_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#endif
}

template <int G>
struct alignas(16) QsaWmmaSmem {
    float part[4][G][kCH + 1];
    float p[G][kCH + 1];
    float vs[4][kCH];
    int valid[kCH];
    int8_t v[4][kCH][72];
    float qs_hi[4][16];
    float qs_lo[4][16];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads)
qsa_prompt_attn_wmma_iu8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                int n_kv_heads, int page_size, float scale_log2,
                                float* __restrict__ attn, int cap,
                                const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaWmmaSmem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    // Build 2-level INT8 Q fragments for this wave's 64 dims (four 16-dim K steps).
    // Row = col (0..G-1 active, G..15 zero).
    float qbuf[4][kWmmaKL];
    float amax_hi = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(
                q + static_cast<size_t>(col) * kHD + dim0 + kk * 16 + QSA_W_KOFF(half));
#pragma unroll
            for (int j = 0; j < kWmmaKL / 4; ++j) {
                const float4 v = src[j];
                qbuf[kk][4 * j + 0] = v.x;
                qbuf[kk][4 * j + 1] = v.y;
                qbuf[kk][4 * j + 2] = v.z;
                qbuf[kk][4 * j + 3] = v.w;
                amax_hi = fmaxf(amax_hi, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) qbuf[kk][i] = 0.0f;
        }
    }
    // Reduce across the 2 halves for gfx12 (on gfx11 both halves already hold all 16 k values).
    amax_hi = fmaxf(amax_hi, dpp_xor_f32<16>(amax_hi));
    const float s_hi = amax_hi * (1.0f / 127.0f);
    const float inv_hi = amax_hi > 0.0f ? (127.0f / amax_hi) : 0.0f;

    wi4_t qhi_frag[4];
    float rbuf[4][kWmmaKL];
    float amax_lo = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int j = 0; j < kWmmaKL / 4; ++j) {
            uint32_t packed = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float v = qbuf[kk][4 * j + b];
                const int8_t qh = clamp_i8(static_cast<int>(rintf(v * inv_hi)));
                const float r = fmaf(-static_cast<float>(qh), s_hi, v);
                rbuf[kk][4 * j + b] = r;
                amax_lo = fmaxf(amax_lo, fabsf(r));
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(qh)) << (8 * b);
            }
            qhi_frag[kk][j] = static_cast<int>(packed);
        }
    }
    amax_lo = fmaxf(amax_lo, dpp_xor_f32<16>(amax_lo));
    const float s_lo = amax_lo * (1.0f / 127.0f);
    const float inv_lo = amax_lo > 0.0f ? (127.0f / amax_lo) : 0.0f;

    wi4_t qlo_frag[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int j = 0; j < kWmmaKL / 4; ++j) {
            uint32_t packed = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int8_t ql = clamp_i8(static_cast<int>(rintf(rbuf[kk][4 * j + b] * inv_lo)));
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(ql)) << (8 * b);
            }
            qlo_frag[kk][j] = static_cast<int>(packed);
        }
    }
    if (half == 0) {
        S.qs_hi[warp][col] = s_hi * scale_log2;
        S.qs_lo[warp][col] = s_lo * scale_log2;
    }

    wf8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        // Stage V slice for this wave
        uint4 vreg[4];
        vreg[0] = vreg[1] = vreg[2] = vreg[3] = make_uint4(0, 0, 0, 0);
        float vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * kHD + dim0);
            vreg[0] = __ldg(src);
            vreg[1] = __ldg(src + 1);
            vreg[2] = __ldg(src + 2);
            vreg[3] = __ldg(src + 3);
            vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (kHD / KV_Q8_GROUP) + warp)));
        }
        uint2* vdst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
        vdst[0] = make_uint2(vreg[0].x, vreg[0].y);
        vdst[1] = make_uint2(vreg[0].z, vreg[0].w);
        vdst[2] = make_uint2(vreg[1].x, vreg[1].y);
        vdst[3] = make_uint2(vreg[1].z, vreg[1].w);
        vdst[4] = make_uint2(vreg[2].x, vreg[2].y);
        vdst[5] = make_uint2(vreg[2].z, vreg[2].w);
        vdst[6] = make_uint2(vreg[3].x, vreg[3].y);
        vdst[7] = make_uint2(vreg[3].z, vreg[3].w);
        S.vs[warp][lane] = vsc;
        if (warp == 0) S.valid[lane] = (row >= 0) ? 1 : 0;

        // Native WMMA iu8 for Q*K^T across two 16-cell tiles
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            const float ksc = (rr >= 0)
                                  ? __half2float(__ushort_as_half(
                                        __ldg(p.k_scale + rr * (kHD / KV_Q8_GROUP) + warp)))
                                  : 0.0f;
            wi8_t s_hi_acc = wi8_t{0, 0, 0, 0, 0, 0, 0, 0};
            wi8_t s_lo_acc = wi8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wi4_t bfrag;
#pragma unroll
                for (int j = 0; j < kWmmaKL / 4; ++j) bfrag[j] = 0;
                if (rr >= 0) {
                    const uint32_t* ksrc = reinterpret_cast<const uint32_t*>(
                        p.k_q + rr * kHD + dim0 + kk * 16 + QSA_W_KOFF(half));
#if STRATA_HIP_QSA_W11
                    const uint4 kv = __ldg(reinterpret_cast<const uint4*>(ksrc));
                    bfrag[0] = static_cast<int>(kv.x);
                    bfrag[1] = static_cast<int>(kv.y);
                    bfrag[2] = static_cast<int>(kv.z);
                    bfrag[3] = static_cast<int>(kv.w);
#else
                    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(ksrc));
                    bfrag[0] = static_cast<int>(kv.x);
                    bfrag[1] = static_cast<int>(kv.y);
#endif
                }
                s_hi_acc = wmma_iu8(qhi_frag[kk], bfrag, s_hi_acc);
                s_lo_acc = wmma_iu8(qlo_frag[kk], bfrag, s_lo_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = QSA_W_ROW(i, half);
                if (r < G) {
                    const float val = fmaf(S.qs_hi[warp][r], static_cast<float>(s_hi_acc[i]),
                                           S.qs_lo[warp][r] * static_cast<float>(s_lo_acc[i]));
                    S.part[warp][r][nt * 16 + col] = val * ksc;
                }
            }
        }
        __syncthreads();

        // Online softmax with DPP reductions
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // P*V via native FP16 WMMA
        const float vmax = wave32_max(S.vs[warp][lane]);
        const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
        const float vdown = vmax * (1.0f / 16384.0f);
        wf8_t tmp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) tmp[j] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 16 + QSA_W_KOFF(half);
            wh_t ah;
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) {
                const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][cb + i] * vup);
                ah[i] = static_cast<_Float16>(pv);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                wh_t b;
#pragma unroll
                for (int i = 0; i < kWmmaKL; ++i) {
                    b[i] = static_cast<_Float16>(static_cast<int>(S.v[warp][cb + i][d]));
                }
                tmp[j] = wmma_f16(ah, b, tmp[j]);
            }
        }
        float a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_W_ROW(i, half);
            a[i] = (r < G) ? S.alpha[r] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
            }
        }
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = QSA_W_ROW(i, half);
        const float l = (r < G) ? S.lsum[r] : 0.0f;
        inv[i] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_W_ROW(i, half);
            if (r < G) {
                const float val = acc[j][i] * inv[i];
                const int d = dim0 + j * 16 + col;
                if constexpr (GATE) {
                    const int gh = kvh * G + r;
                    const float gval = qf[static_cast<size_t>(qi) * n_head * 2 * kHD +
                                          static_cast<size_t>(gh) * 2 * kHD + kHD + d];
                    o16[static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d] =
                        __half_as_ushort(__float2half_rn(val * (1.0f / (1.0f + expf(-gval)))));
                } else {
                    attn[static_cast<size_t>(r) * kHD + d] = val;
                }
            }
        }
    }
}
#endif

// Device capability cache: 0 unknown, 1 RDNA2 (sdot4+fdot2), 2 RDNA3/3.5/4 (WMMA iu8), -1 unsupported
static int device_qsa_mode(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return -1;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    int mode = -1;
    if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
        mode = 1;
    } else if (gfx_arch_is_gfx11_wmma(prop.gcnArchName) || gfx_arch_is_gfx12(prop.gcnArchName)) {
#if STRATA_HIP_QSA_WMMA
        mode = 2;
#else
        mode = 1;
#endif
    }
    cache[dev].store(mode, std::memory_order_relaxed);
    return mode;
}

template <int G, bool GATE>
void dispatch_qsa_g(int mode, dim3 grid, hipStream_t st,
                    const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int n_kv_heads, int page_size, float scale_log2, float* attn, int cap,
                    const float* qf, uint16_t* o16, int64_t ld16) {
#if STRATA_HIP_QSA_WMMA
    if (mode == 2) {
        qsa_prompt_attn_wmma_iu8_kernel<G, GATE><<<grid, kThreads, 0, st>>>(
            q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
        return;
    }
#else
    (void) mode;
#endif
    qsa_prompt_attn_rdna2_kernel<G, GATE><<<grid, kThreads, 0, st>>>(
        q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

}  // namespace

bool hip_qsa_prompt_attn_enabled() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* e = std::getenv("SLENDER_HIP_NATIVE_QSA");
    if (e != nullptr && e[0] == '0') return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return device_qsa_mode(dev) > 0;
#endif
}

bool hip_qsa_prompt_attn_launch(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int64_t n_q, void* stream, const float* qf, uint16_t* o16, int64_t ld16) {
#if defined(STRATA_HIP_GFX906)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) attn; (void) n_q; (void) stream; (void) qf; (void) o16; (void) ld16;
    return false;
#else
    if (!hip_qsa_prompt_attn_enabled()) return false;
    if (n_q <= 0) return true;
    if (s.head_dim != kHD || s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return false;
    const int g = static_cast<int>(s.n_head / s.n_head_kv);
    if (g != 8 && g != 12) return false;
    if (cap <= 0 || !q || !ids || !steps || !pools.page_table ||
        !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr ||
        pools.k_nvfp4 != nullptr || pools.v_nvfp4 != nullptr) {
        return false;
    }
    const bool gated = (qf != nullptr && o16 != nullptr);
    if (gated) {
        if (ld16 < s.n_head * kHD) return false;
    } else if (!attn) {
        return false;
    }

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const int mode = device_qsa_mode(dev);
    if (mode <= 0) return false;

    const float scale_log2 = 1.4426950408889634f / std::sqrt(static_cast<float>(kHD));
    hipStream_t st = static_cast<hipStream_t>(stream);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, static_cast<int64_t>(65535));
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head_kv));
        const float* qq = q + q0 * s.n_head * kHD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gated) {
            const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
            uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
            if (g == 8) {
                dispatch_qsa_g<8, true>(mode, grid, st, qq, pools, idq, stq,
                                        static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                        scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            } else {
                dispatch_qsa_g<12, true>(mode, grid, st, qq, pools, idq, stq,
                                         static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                         scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            }
        } else {
            float* aq = attn + q0 * s.n_head * kHD;
            if (g == 8) {
                dispatch_qsa_g<8, false>(mode, grid, st, qq, pools, idq, stq,
                                         static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                         scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            } else {
                dispatch_qsa_g<12, false>(mode, grid, st, qq, pools, idq, stq,
                                          static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                          scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            }
        }
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_qsa_prompt_attn_launch: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_qsa_prompt_attn_nvfp4_launch(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                      const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                      int64_t n_q, void* stream, const float* qf, uint16_t* o16, int64_t ld16) {
#if defined(STRATA_HIP_GFX906)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) attn; (void) n_q; (void) stream; (void) qf; (void) o16; (void) ld16;
    return false;
#else
    if (!hip_qsa_prompt_attn_enabled()) return false;
    const char* nv_off = std::getenv("STRATA_PROMPT_ATTN_NVFP4");
    if (nv_off != nullptr && nv_off[0] == '0') return false;
    if (n_q <= 0) return true;
    if (s.head_dim != kHD || s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return false;
    const int g = static_cast<int>(s.n_head / s.n_head_kv);
    if (g != 8 && g != 12) return false;
    if (cap <= 0 || !q || !ids || !steps || !pools.page_table ||
        !pools.k_nvfp4 || !pools.v_nvfp4) {
        return false;
    }
    const bool gated = (qf != nullptr && o16 != nullptr);
    if (gated) {
        if (ld16 < s.n_head * kHD) return false;
    } else if (!attn) {
        return false;
    }

    const float scale_log2 = 1.4426950408889634f / std::sqrt(static_cast<float>(kHD));
    hipStream_t st = static_cast<hipStream_t>(stream);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, static_cast<int64_t>(65535));
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head_kv));
        const float* qq = q + q0 * s.n_head * kHD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gated) {
            const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
            uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
            if (g == 8) {
                qsa_prompt_attn_nvfp4_rdna2_kernel<8, true><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            } else {
                qsa_prompt_attn_nvfp4_rdna2_kernel<12, true><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            }
        } else {
            float* aq = attn + q0 * s.n_head * kHD;
            if (g == 8) {
                qsa_prompt_attn_nvfp4_rdna2_kernel<8, false><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            } else {
                qsa_prompt_attn_nvfp4_rdna2_kernel<12, false><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            }
        }
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_qsa_prompt_attn_nvfp4_launch: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

}  // namespace strata::kernels
