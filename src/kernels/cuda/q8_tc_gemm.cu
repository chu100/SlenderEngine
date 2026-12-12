// Portable sm_80+ Direct INT8 Tensor-Core GEMM for GGML Q8_0 (8), Q4_K (12), Q5_K (13), and Q6_K (14) weights
// (`mma.sync.aligned.m16n8k32.s8` / `m16n8k16.s8`).
//
// Two tile shapes, both 0 bytes stack / 0 spills on Ampere sm_86, Ada sm_89, and Blackwell sm_120:
//   - 64x64   (4 warps = 1M x 4N, MT=4 NR=2): single-stage B superblock staging (26/29/31/32 KiB static SMEM ->
//             3 CTAs/SM = 12 warps/SM on 100 KB SMs; STRATA_Q8TC_SINGLE_STAGE=0 restores 2-stage 36/38/42/46 KiB).
//   - 128x128 (8 warps = 2M x 4N, MT=4 NR=4): double-buffered dynamic SMEM (72/76/84/92 KiB, 1 CTA/SM, full cp.async
//             overlap of B). Selected when `T >= 128 && total_N >= 2048`.
// Also supports workspace-free FP32 atomicAdd Split-K (SK=2/4, default ON when N <= 256 and CTA count underfills or
// suffers heavy wave quantization; STRATA_Q8TC_SPLITK=0 disables) and 1..3-segment fused multi-weight launches.

#include "strata/kernels/q8_tc_gemm.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)

#if !defined(STRATA_HIP_GFX906)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#endif

namespace strata::kernels::q8tc {
namespace {
inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

#if !defined(STRATA_HIP_GFX906)
constexpr int kHipThreads = 256;
constexpr int kHipBM = 64;
constexpr int kHipBN = 128;
constexpr int kHipBK = 64;
constexpr int kHipStrideA = 68;   // 64 + 4: 16B aligned, 0 LDS bank conflicts on int4 reads
constexpr int kHipStrideW = 132;  // 128 + 4: 16B aligned, 0 LDS bank conflicts on int4 reads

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
__device__ __forceinline__ int hip_dpp_xor_i32(int bits) {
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
__device__ __forceinline__ float hip_dpp_xor_f32(float v) {
    return __int_as_float(hip_dpp_xor_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ uint32_t hip_ld16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t hip_ld32a(const uint8_t* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)
               ? *reinterpret_cast<const uint32_t*>(p)
               : (hip_ld16(p) | (hip_ld16(p + 2) << 16));
}

__device__ __forceinline__ float hip_half_at(uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
}

template <bool NEED_SUM>
__global__ void __launch_bounds__(256)
hip_quantize_q8_act_f16_kernel(const uint16_t* __restrict__ x_f16, int8_t* __restrict__ codes,
                               float* __restrict__ scales, float* __restrict__ sums, int T, int K) {
    const int nb = K >> 5;
    const int t = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (t >= T) return;

    const bool active = (blk < nb);
    float2 f01 = make_float2(0.0f, 0.0f);
    float2 f23 = make_float2(0.0f, 0.0f);
    const int col = (blk << 5) + (sub << 2);
    if (active) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_f16 + static_cast<size_t>(t) * K + col);
        f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    }
    float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    amax = fmaxf(amax, hip_dpp_xor_f32<4>(amax));
    amax = fmaxf(amax, hip_dpp_xor_f32<2>(amax));
    amax = fmaxf(amax, hip_dpp_xor_f32<1>(amax));

    float sum = 0.0f;
    if constexpr (NEED_SUM) {
        sum = (f01.x + f01.y) + (f23.x + f23.y);
        sum += hip_dpp_xor_f32<4>(sum);
        sum += hip_dpp_xor_f32<2>(sum);
        sum += hip_dpp_xor_f32<1>(sum);
    }

    if (active) {
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f01.x * inv_d))));
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f01.y * inv_d))));
        const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f23.x * inv_d))));
        const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f23.y * inv_d))));
        *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(t) * K + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) {
            scales[static_cast<size_t>(t) * nb + blk] = d;
            if constexpr (NEED_SUM) sums[static_cast<size_t>(t) * nb + blk] = sum;
        }
    }
}

struct HipGemmArgs {
    const uint8_t* w_blocks[3];
    float* Y[3];
    int N[3];
    int ldy[3];
    int nt_end[3];
    const int8_t* act_q;
    const float* act_d;
    const float* act_s;  // nullptr for Q8_0 / Q6_K
    int T, K, num_segs;
};

struct HipStageSmem {
    int sA[16][kHipStrideA];   // 4,352 B
    int sW[16][kHipStrideW];   // 8,448 B
    float sAd[2][kHipBM];      //   512 B
    float sAs[2][kHipBM];      //   512 B (FP32 sum_x for Q4_K / Q5_K)
    float sWd[4][kHipBN];      // 2,048 B
};                             // 15,872 B/stage -> 31,744 B double-buffered (2 blocks/CU on 64 KiB LDS)

static_assert(sizeof(HipStageSmem) * 2 <= 32000u, "HipStageSmem x2 fits 2 workgroups/CU");

template <int TYPE>
__device__ __forceinline__ void hip_decode_sb32(const uint8_t* __restrict__ row_ptr, int sb,
                                                uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (TYPE == 8) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 34u;
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = hip_ld32a(bp + 2 + 4 * k);
        s0 = hip_half_at(hip_ld16(bp));
        s1 = 0.0f;
    } else if constexpr (TYPE == 12 || TYPE == 13) {
        constexpr size_t kBlkBytes = (TYPE == 12) ? 144u : 176u;
        constexpr int kQsOff = (TYPE == 12) ? 16 : 48;
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * kBlkBytes;
        const uint8_t* qs_ptr = bp + kQsOff + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (hip_ld32a(qs_ptr + 4 * k) >> sh) & 0x0F0F0F0Fu;
            if constexpr (TYPE == 13) {
                v |= ((hip_ld32a(bp + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            }
            q[k] = v;
        }
        const uint8_t* sc_ptr = bp + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = sc_ptr[ib] & 63u;
            mn = sc_ptr[ib + 4] & 63u;
        } else {
            sc = (sc_ptr[ib + 4] & 0x0Fu) | ((sc_ptr[ib - 4] >> 6) << 4);
            mn = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
        }
        const uint32_t dm = hip_ld32a(bp);
        s0 = hip_half_at(dm) * static_cast<float>(sc);
        s1 = -(hip_half_at(dm >> 16) * static_cast<float>(mn));
    } else if constexpr (TYPE == 14) {
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int r = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 210u;
        const uint8_t* ql_ptr = bp + 64 * n + 32 * (r & 1);
        const uint8_t* qh_ptr = bp + 128 + 32 * n;
        const int sl = 4 * (r >> 1);
        const int sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = ((hip_ld32a(ql_ptr + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                               (((hip_ld32a(qh_ptr + 4 * k) >> sh) & 0x03030303u) << 4);
            q[k] = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = hip_half_at(hip_ld16(bp + 208));
        const uint32_t sc16 = hip_ld16(bp + 192 + 8 * n + 2 * r);
        s0 = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        s1 = d * static_cast<float>(static_cast<int8_t>((sc16 >> 8) & 0xFFu));
    }
}

template <int TYPE>
__global__ void __launch_bounds__(kHipThreads, 2)
hip_q8tc_gemm_kernel(const HipGemmArgs p) {
    constexpr bool kHasMin = (TYPE == 12 || TYPE == 13);
    constexpr bool kPer16 = (TYPE == 14);
    constexpr size_t kRowUnitBytes = (TYPE == 8) ? 34u : (TYPE == 12) ? 144u : (TYPE == 13) ? 176u : 210u;

    __shared__ __align__(16) HipStageSmem smem[2];

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kHipBM - 1) / kHipBM;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_blocks[0] : ((seg == 1) ? p.w_blocks[1] : p.w_blocks[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kHipBN;
    const int t0 = tt * kHipBM;
    const int nb = p.K >> 5;
    const int nkb = p.K >> 6;
    const size_t row_bytes = (TYPE == 8) ? (static_cast<size_t>(nb) * kRowUnitBytes)
                                         : (static_cast<size_t>(p.K >> 8) * kRowUnitBytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..3 (16 rows/warp)
    const int wn = warp & 1;    // 0..1 (64 cols/warp)
    const int lm = lane >> 3;   // 0..3 (4 consecutive rows/lane)
    const int ln = lane & 7;    // 0..7 (8 cols/lane = two contiguous int4s)

    const int m_base = wm * 16 + lm * 4;
    const int w_base0 = wn * 64 + ln * 4;
    const int w_base1 = w_base0 + 32;

    auto load_stage = [&](int buf, int kb) {
        HipStageSmem& dst = smem[buf];
        const int m = tid >> 2;
        const int sub = tid & 3;
        const int tr = t0 + m;
        if (tr < p.T) {
            const uint4 av = *reinterpret_cast<const uint4*>(
                p.act_q + static_cast<size_t>(tr) * p.K + kb * kHipBK + sub * 16);
            dst.sA[sub * 4 + 0][m] = static_cast<int>(av.x);
            dst.sA[sub * 4 + 1][m] = static_cast<int>(av.y);
            dst.sA[sub * 4 + 2][m] = static_cast<int>(av.z);
            dst.sA[sub * 4 + 3][m] = static_cast<int>(av.w);
            if (sub == 0) {
                const float2 ad2 = *reinterpret_cast<const float2*>(
                    p.act_d + static_cast<size_t>(tr) * nb + kb * 2);
                dst.sAd[0][m] = ad2.x;
                dst.sAd[1][m] = ad2.y;
                if constexpr (kHasMin) {
                    const float2 as2 = *reinterpret_cast<const float2*>(
                        p.act_s + static_cast<size_t>(tr) * nb + kb * 2);
                    dst.sAs[0][m] = as2.x;
                    dst.sAs[1][m] = as2.y;
                }
            }
        } else {
            dst.sA[sub * 4 + 0][m] = 0;
            dst.sA[sub * 4 + 1][m] = 0;
            dst.sA[sub * 4 + 2][m] = 0;
            dst.sA[sub * 4 + 3][m] = 0;
            if (sub == 0) {
                dst.sAd[0][m] = 0.0f;
                dst.sAd[1][m] = 0.0f;
                if constexpr (kHasMin) {
                    dst.sAs[0][m] = 0.0f;
                    dst.sAs[1][m] = 0.0f;
                }
            }
        }
        const int w_local = tid >> 1;
        const int half = tid & 1;
        const int gr = (n0 + w_local < seg_N) ? (n0 + w_local) : (seg_N - 1);
        uint32_t q[8];
        float s0 = 0.0f, s1 = 0.0f;
        hip_decode_sb32<TYPE>(w_ptr + static_cast<size_t>(gr) * row_bytes, kb * 2 + half, q, s0, s1);
#pragma unroll
        for (int kw = 0; kw < 8; ++kw) {
            dst.sW[half * 8 + kw][w_local] = static_cast<int>(q[kw]);
        }
        dst.sWd[half * 2 + 0][w_local] = s0;
        if constexpr (kHasMin || kPer16) {
            dst.sWd[half * 2 + 1][w_local] = s1;
        }
    };

    float acc[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[im][j] = 0.0f;

    load_stage(0, 0);
    __syncthreads();

    for (int kb = 0; kb < nkb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < nkb) load_stage(nxt, kb + 1);
        const HipStageSmem& st = smem[cur];

        if constexpr (kPer16) {
#pragma nounroll
            for (int q = 0; q < 4; ++q) {
                int dot[4][8];
#pragma unroll
                for (int im = 0; im < 4; ++im)
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot[im][j] = 0;
                const int k_base = q * 4;
#pragma unroll 2
                for (int kw = 0; kw < 4; ++kw) {
                    const int4 av = *reinterpret_cast<const int4*>(&st.sA[k_base + kw][m_base]);
                    const int4 wv0 = *reinterpret_cast<const int4*>(&st.sW[k_base + kw][w_base0]);
                    const int4 wv1 = *reinterpret_cast<const int4*>(&st.sW[k_base + kw][w_base1]);
                    const int ws[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dot[0][j] = hip_dp4a(ws[j], av.x, dot[0][j]);
                        dot[1][j] = hip_dp4a(ws[j], av.y, dot[1][j]);
                        dot[2][j] = hip_dp4a(ws[j], av.z, dot[2][j]);
                        dot[3][j] = hip_dp4a(ws[j], av.w, dot[3][j]);
                    }
                }
                const int h = q >> 1;
                const float4 da = *reinterpret_cast<const float4*>(&st.sAd[h][m_base]);
                const float4 dw0 = *reinterpret_cast<const float4*>(&st.sWd[q][w_base0]);
                const float4 dw1 = *reinterpret_cast<const float4*>(&st.sWd[q][w_base1]);
                const float dws[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[0][j] = fmaf(da.x * dws[j], static_cast<float>(dot[0][j]), acc[0][j]);
                    acc[1][j] = fmaf(da.y * dws[j], static_cast<float>(dot[1][j]), acc[1][j]);
                    acc[2][j] = fmaf(da.z * dws[j], static_cast<float>(dot[2][j]), acc[2][j]);
                    acc[3][j] = fmaf(da.w * dws[j], static_cast<float>(dot[3][j]), acc[3][j]);
                }
            }
        } else {
#pragma nounroll
            for (int h = 0; h < 2; ++h) {
                int dot[4][8];
#pragma unroll
                for (int im = 0; im < 4; ++im)
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot[im][j] = 0;
                const int k_base = h * 8;
#pragma unroll 2
                for (int kw = 0; kw < 8; ++kw) {
                    const int4 av = *reinterpret_cast<const int4*>(&st.sA[k_base + kw][m_base]);
                    const int4 wv0 = *reinterpret_cast<const int4*>(&st.sW[k_base + kw][w_base0]);
                    const int4 wv1 = *reinterpret_cast<const int4*>(&st.sW[k_base + kw][w_base1]);
                    const int ws[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dot[0][j] = hip_dp4a(ws[j], av.x, dot[0][j]);
                        dot[1][j] = hip_dp4a(ws[j], av.y, dot[1][j]);
                        dot[2][j] = hip_dp4a(ws[j], av.z, dot[2][j]);
                        dot[3][j] = hip_dp4a(ws[j], av.w, dot[3][j]);
                    }
                }
                const float4 da = *reinterpret_cast<const float4*>(&st.sAd[h][m_base]);
                const float4 dw0 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 0][w_base0]);
                const float4 dw1 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 0][w_base1]);
                const float dws[8] = {dw0.x, dw0.y, dw0.z, dw0.w, dw1.x, dw1.y, dw1.z, dw1.w};
                if constexpr (kHasMin) {
                    const float4 sa = *reinterpret_cast<const float4*>(&st.sAs[h][m_base]);
                    const float4 mw0 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 1][w_base0]);
                    const float4 mw1 = *reinterpret_cast<const float4*>(&st.sWd[h * 2 + 1][w_base1]);
                    const float mws[8] = {mw0.x, mw0.y, mw0.z, mw0.w, mw1.x, mw1.y, mw1.z, mw1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[0][j] = fmaf(da.x * dws[j], static_cast<float>(dot[0][j]), fmaf(sa.x, mws[j], acc[0][j]));
                        acc[1][j] = fmaf(da.y * dws[j], static_cast<float>(dot[1][j]), fmaf(sa.y, mws[j], acc[1][j]));
                        acc[2][j] = fmaf(da.z * dws[j], static_cast<float>(dot[2][j]), fmaf(sa.z, mws[j], acc[2][j]));
                        acc[3][j] = fmaf(da.w * dws[j], static_cast<float>(dot[3][j]), fmaf(sa.w, mws[j], acc[3][j]));
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[0][j] = fmaf(da.x * dws[j], static_cast<float>(dot[0][j]), acc[0][j]);
                        acc[1][j] = fmaf(da.y * dws[j], static_cast<float>(dot[1][j]), acc[1][j]);
                        acc[2][j] = fmaf(da.z * dws[j], static_cast<float>(dot[2][j]), acc[2][j]);
                        acc[3][j] = fmaf(da.w * dws[j], static_cast<float>(dot[3][j]), acc[3][j]);
                    }
                }
            }
        }
        if (kb + 1 < nkb) __syncthreads();
    }

    const bool aligned_row = ((seg_ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y_ptr) & 15u) == 0u);
    const int c0 = n0 + w_base0;
    const int c1 = n0 + w_base1;
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int row = t0 + m_base + im;
        if (row >= p.T) continue;
        float* yrow = y_ptr + static_cast<size_t>(row) * seg_ldy;
        if (aligned_row && c0 + 3 < seg_N) {
            *reinterpret_cast<float4*>(yrow + c0) = make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c0 + j < seg_N) yrow[c0 + j] = acc[im][j];
            }
        }
        if (aligned_row && c1 + 3 < seg_N) {
            *reinterpret_cast<float4*>(yrow + c1) = make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c1 + j < seg_N) yrow[c1 + j] = acc[im][4 + j];
            }
        }
    }
}

std::atomic<int> g_hip_avail[64];  // 0 unknown, 1 no, 2 yes

template <int TYPE>
void launch_hip_q8tc_args(HipGemmArgs& p, void* stream) {
    int acc_nt = 0;
    for (int s = 0; s < p.num_segs; ++s) {
        acc_nt += (p.N[s] + kHipBN - 1) / kHipBN;
        p.nt_end[s] = acc_nt;
    }
    const int t_tiles = (p.T + kHipBM - 1) / kHipBM;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_q8tc_gemm_kernel<TYPE>),
                       dim3(static_cast<unsigned>(acc_nt * t_tiles)), dim3(kHipThreads), 0,
                       static_cast<hipStream_t>(stream), p);
}
#endif  // !defined(STRATA_HIP_GFX906)
}  // namespace

size_t act_bytes(int T, int K) {
    if (T <= 0 || K <= 0) return 0;
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales;
}

size_t act_bytes_kq(int T, int K) {
    if (T <= 0 || K <= 0) return 0;
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales + scales;
}

bool available(int dev) {
#if defined(STRATA_HIP_GFX906)
    (void) dev;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HIP_Q8TC");
        if (v == nullptr || v[0] == '\0') return 0;   // opt-in (=1): rocBLAS Tensile FP16 fdot2 beat sdot4 on gfx1030
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur < 0 || cur >= 64) {
        (void) hipGetLastError();
        return false;
    }
    if (dev < 0) dev = cur;
    if (dev < 0 || dev >= 64) return false;
    int st = g_hip_avail[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 32) {
        if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
            ok = true;
        } else if (env == 1 && (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                                std::strncmp(prop.gcnArchName, "gfx12", 5) == 0)) {
            ok = true;
        }
    } else {
        (void) hipGetLastError();
    }
    g_hip_avail[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
#endif
}

void quantize_act_f16(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) x_f16; (void) act_buf; (void) T; (void) K; (void) stream;
#else
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K));
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    const int nb = K >> 5;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((nb + 31) / 32));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_quantize_q8_act_f16_kernel<false>), grid, dim3(256), 0,
                       static_cast<hipStream_t>(stream), x_f16, codes, scales, static_cast<float*>(nullptr), T, K);
#endif
}

void quantize_act_f16_kq(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) x_f16; (void) act_buf; (void) T; (void) K; (void) stream;
#else
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t scales_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K / 32) * sizeof(float));
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    float* sums = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes + scales_bytes);
    const int nb = K >> 5;
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((nb + 31) / 32));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_quantize_q8_act_f16_kernel<true>), grid, dim3(256), 0,
                       static_cast<hipStream_t>(stream), x_f16, codes, scales, sums, T, K);
#endif
}

void gemm_q8_0(const void* W_q8_0, const void* act_buf, float* Y, int T, int N, int K, int ldy, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) W_q8_0; (void) act_buf; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) stream;
#else
    if (T <= 0 || N <= 0 || K < 256 || (K % 256) != 0) return;
    const MultiSeg seg{W_q8_0, Y, N, ldy > 0 ? ldy : N};
    gemm_q8_0_multi(&seg, 1, act_buf, T, K, stream);
#endif
}

void gemm_q8_0_multi(const MultiSeg* segs, int num_segs, const void* act_buf, int T, int K, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) segs; (void) num_segs; (void) act_buf; (void) T; (void) K; (void) stream;
#else
    if (segs == nullptr || num_segs <= 0 || num_segs > 3 || T <= 0 || K < 256 || (K % 256) != 0) return;
    const size_t codes_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K));
    HipGemmArgs p{};
    p.act_q = static_cast<const int8_t*>(act_buf);
    p.act_d = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.act_s = nullptr;
    p.T = T;
    p.K = K;
    int valid = 0;
    for (int s = 0; s < num_segs; ++s) {
        if (segs[s].N <= 0) continue;
        p.w_blocks[valid] = static_cast<const uint8_t*>(segs[s].W);
        p.Y[valid] = segs[s].Y;
        p.N[valid] = segs[s].N;
        p.ldy[valid] = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
        ++valid;
    }
    if (valid == 0) return;
    p.num_segs = valid;
    launch_hip_q8tc_args<8>(p, stream);
#endif
}

void gemm_kq(int ggml_type, const void* W_kq, const void* act_buf, float* Y, int T, int N, int K, int ldy, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) ggml_type; (void) W_kq; (void) act_buf; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) stream;
#else
    if (T <= 0 || N <= 0 || (N % 64) != 0 || K < 256 || (K % 256) != 0) return;
    const MultiSeg seg{W_kq, Y, N, ldy > 0 ? ldy : N};
    gemm_kq_multi(ggml_type, &seg, 1, act_buf, T, K, stream);
#endif
}

void gemm_kq_multi(int ggml_type, const MultiSeg* segs, int num_segs, const void* act_buf, int T, int K, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) ggml_type; (void) segs; (void) num_segs; (void) act_buf; (void) T; (void) K; (void) stream;
#else
    if (segs == nullptr || num_segs <= 0 || num_segs > 3 || T <= 0 || K < 256 || (K % 256) != 0) return;
    if (ggml_type != 12 && ggml_type != 13 && ggml_type != 14) return;
    const size_t codes_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t scales_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K / 32) * sizeof(float));
    HipGemmArgs p{};
    p.act_q = static_cast<const int8_t*>(act_buf);
    p.act_d = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.act_s = (ggml_type == 14)
                  ? nullptr
                  : reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes + scales_bytes);
    p.T = T;
    p.K = K;
    int valid = 0;
    for (int s = 0; s < num_segs; ++s) {
        if (segs[s].N <= 0) continue;
        if ((segs[s].N % 64) != 0) return;
        p.w_blocks[valid] = static_cast<const uint8_t*>(segs[s].W);
        p.Y[valid] = segs[s].Y;
        p.N[valid] = segs[s].N;
        p.ldy[valid] = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
        ++valid;
    }
    if (valid == 0) return;
    p.num_segs = valid;
    if (ggml_type == 12) launch_hip_q8tc_args<12>(p, stream);
    else if (ggml_type == 13) launch_hip_q8tc_args<13>(p, stream);
    else launch_hip_q8tc_args<14>(p, stream);
#endif
}

}  // namespace strata::kernels::q8tc

#else

#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

namespace strata::kernels::q8tc {
namespace {

// 64x64 tile constants
constexpr int kBT = 64;
constexpr int kBN = 64;
constexpr int kBK = 128;          // 4 Q8_0 blocks of 32 elements (double-stage Q8_0 & K-quant A-half)
constexpr int kAST = 2;           // A always double-buffered to overlap cp.async with compute
constexpr int kThreads = 128;     // 4 warps (1M x 4N -> MT=4, NR=2 -> 4x B-unpack reuse, 32 acc regs)

// Double-stage Q8_0 (K=128 per stage)
constexpr int kBRowBytes = (kBK / 32) * 34;  // 136 bytes per 128-element K-tile
constexpr int kBRowChunks = 9;               // 9 * 16B = 144B covers shift=0 (136B) and shift=8 (144B), zero overread
constexpr int kBRowStride = 144;             // 36 uint32 words (36 mod 32 = 4) -> zero bank conflicts

constexpr int kAQStage = kBT * kBK;          // 8,192 B
constexpr int kADStage = kBT * 4 * 4;        // 1,024 B (float)
constexpr int kBStage  = kBN * kBRowStride;  // 9,216 B
constexpr int kQ8Smem64Double = kAST * (kAQStage + kADStage + kBStage);  // 36,864 B (36 KiB -> 2 CTAs/SM)

// Single-stage Q8_0 64x64: 1 B stage (9 KiB) + 2 A stages (18 KiB) = 27,648 B (27 KiB -> 3 CTAs/SM = 81 KiB <= 100 KiB!)
constexpr int kQ8Smem64Single = kAST * (kAQStage + kADStage) + kBStage;  // 27,648 B (27 KiB)

static_assert(kQ8Smem64Single == 27648, "64x64 Q8_0 single-stage static SMEM = 27 KiB (3 CTAs/SM = 81 KiB)");
static_assert(kQ8Smem64Double == 36864, "64x64 Q8_0 double-stage static SMEM = 36 KiB (2 CTAs/SM = 72 KiB)");

// 128x128x128 tile constants (always double-buffered since 128x128 is 1 CTA/SM)
constexpr int kBT128 = 128;
constexpr int kBN128 = 128;
constexpr int kThreads128 = 256;             // 8 warps (2 token halves x 4 row quarters -> MT=4, NR=4)

constexpr int kAQStage128 = kBT128 * kBK;          // 16,384 B
constexpr int kADStage128 = kBT128 * 4 * 4;        // 2,048 B (float)
constexpr int kBStage128  = kBN128 * kBRowStride;  // 18,432 B
constexpr int kQ8Smem128  = kAST * (kAQStage128 + kADStage128 + kBStage128);  // 73,728 B (72 KiB)
// 128x64x128 tile constants (8 warps = 2M x 4N, MT=4 NR=2, <=128 regs, 0 spills, full A+B double-buffered for 256<=N<2048)
constexpr int kQ8Smem128x64 = kAST * (kAQStage128 + kADStage128 + kBStage);   // 55,296 B (54 KiB)
static_assert(kQ8Smem128x64 == 55296, "128x64 Q8_0 double-stage dynamic SMEM = 54 KiB");

inline bool single_stage_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8TC_SINGLE_STAGE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

inline bool splitk_enabled() {
    static const bool on = [] {
        if (const char* d = std::getenv("STRATA_DETERMINISTIC"); d != nullptr && d[0] != '\0' && std::atoi(d) != 0)
            return false;
        const char* v = std::getenv("STRATA_Q8TC_SPLITK");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}
#endif

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0;
    (void) addr;
#endif
}

// Exact IEEE-754 int32 -> float conversion via magic bias 0x4B400000 (= 1.5 * 2^23 = 12582912.0f):
// For any signed integer `d` in [-2^22, +2^22 - 1] = [-4194304, +4194303],
// `0x4B400000 + d` preserves exponent 0x96 (ULP = 1.0) with mantissa `2^22 + d` in [0, 2^23 - 1],
// so `__int_as_float(0x4B400000 + d) - 12582912.0f` is 0-ULP identical to `(float) d` (bias folded for free
// into the INT8 MMA C-operand, replacing slow quarter-rate I2F with a single fast FADD).
// Mathematical range bounds:
//   - Q8_0 / Q4_K / Q5_K m16n8k32: |d| <= 32 * 128 * 128 = 524,288 < 2^22 = 4,194,304 (8x safety margin).
//   - Q6_K m16n8k16:               |d| <= 16 * 128 * 32  =  65,536 < 2^22 = 4,194,304 (64x safety margin).
constexpr int kMagicBias = 0x4B400000;
constexpr float kMagicBiasF = 12582912.0f;
static_assert(32 * 128 * 128 < (1 << 22), "m16n8k32 int8 dot product strictly within exact IEEE-754 magic bias range");
static_assert(16 * 128 * 128 < (1 << 22), "m16n8k16 int8 dot product strictly within exact IEEE-754 magic bias range");

__device__ __forceinline__ float dotf_magic(int d) {
    return __int_as_float(d) - kMagicBiasF;
}

__device__ __forceinline__ void mma_s8_k32_magic(int& d0, int& d1, int& d2, int& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kMagicBias));
#else
    d0 = d1 = d2 = d3 = kMagicBias;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void mma_s8_k16_magic(int& d0, int& d1, int& d2, int& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(kMagicBias));
#else
    d0 = d1 = d2 = d3 = kMagicBias;
    (void) a0; (void) a1; (void) b0;
#endif
}

// Bank-conflict-free XOR swizzle for A_q (`ldmatrix.x4` reads 8 rows x 16B = 32 words per phase).
__device__ __forceinline__ int sw_a(int row, int byte) {
    return row * kBK + (byte ^ ((row & 7) << 4));
}

// Read an aligned or 2-mod-4 uint32_t from shared memory (compile-time selected by sub-block parity).
template <bool Aligned4>
__device__ __forceinline__ uint32_t load_u32_smem(const uint8_t* p) {
    if constexpr (Aligned4) {
        return *reinterpret_cast<const uint32_t*>(p);
    } else {
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(p - 2);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(p + 2);
        return __funnelshift_r(w0, w1, 16);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: Vectorized FP16 -> block-32 Q8 activation quantizer (`uint16_t[T][K]` -> `int8_t[T][K]` + `float[T][K/32]`)
// ---------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
quantize_q8_act_f16_kernel(const uint16_t* __restrict__ x_f16, int8_t* __restrict__ codes,
                           float* __restrict__ scales, int T, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nb = K >> 5;
    const int t = (int) blockIdx.x;
    const int blk = (int) blockIdx.y * 32 + ((int) threadIdx.x >> 3);
    const int sub = (int) threadIdx.x & 7;
    if (t >= T) return;

    const bool active = (blk < nb);
    float2 f01 = make_float2(0.0f, 0.0f);
    float2 f23 = make_float2(0.0f, 0.0f);
    const int col = (blk << 5) + (sub << 2);
    if (active) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_f16 + (size_t) t * K + col);
        f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    }
    float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    if (active) {
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f01.x * inv_d);
        const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f01.y * inv_d);
        const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f23.x * inv_d);
        const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f23.y * inv_d);
        *reinterpret_cast<uint32_t*>(codes + (size_t) t * K + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) scales[(size_t) t * nb + blk] = d;
    }
#else
    (void) x_f16; (void) codes; (void) scales; (void) T; (void) K;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Shared GEMM arguments (1..3 segments) & Q8_0 sub-block MMA helpers
// ---------------------------------------------------------------------------------------------------------------
struct GemmQ8Args {
    const uint8_t* w_q8[3];
    const uint16_t* w_d[3];
    float* Y[3];
    int N[3];
    int ldy[3];
    int nt_end[3];
    const int8_t* act_q;
    const float* act_d;
    int T, K, num_segs;
};

template <int S, int MT, int NR, bool IsSoa = false>
__device__ __forceinline__ void q8_sub_step(uint32_t aq_st_addr, const float* ad_st, const uint8_t* b_st,
                                            int shift, int warp_m, int warp_n, int group, int tig, int lane,
                                            int a_row, int a_col, float (&acc)[MT][NR][4]) {
    const int shfl_c0 = tig << 3;
    const int shfl_c1 = shfl_c0 + 4;
    constexpr bool kAligned = ((S & 1) == 1);
    const uint8_t* b_row0 = IsSoa
        ? (b_st + (warp_n * (NR * 8) + group) * kBRowStride)
        : (b_st + (warp_n * (NR * 8) + group) * kBRowStride + shift + S * 34);

    uint32_t b0[NR], b1[NR];
    float bd0[NR], bd1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const uint8_t* bp = b_row0 + r * (8 * kBRowStride);
        float bd_self;
        if constexpr (IsSoa) {
            bd_self = __half2float(*reinterpret_cast<const __half*>(bp + 128 + S * 2));
            b0[r] = *reinterpret_cast<const uint32_t*>(bp + S * 32 + 4 * tig);
            b1[r] = *reinterpret_cast<const uint32_t*>(bp + S * 32 + 16 + 4 * tig);
        } else if constexpr (kAligned) {
            bd_self = __half2float(*reinterpret_cast<const __half*>(bp));
            b0[r] = load_u32_smem<true>(bp + 2 + 4 * tig);
            b1[r] = load_u32_smem<true>(bp + 18 + 4 * tig);
        } else {
            // bp is 4B-aligned (S=0: +0, S=2: +68): 2 aligned LDS.32 + 1 u16 tail + warp shuffle (50% fewer LDS, 0-ULP exact).
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(bp + (tig << 2));
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(bp + 16 + (tig << 2));
            bd_self = __half2float(__ushort_as_half((uint16_t) u0));
            uint32_t tail = 0u;
            if (tig == 3) tail = *reinterpret_cast<const uint16_t*>(bp + 32);
            const int next_lane = (lane & ~3) + ((tig + 1) & 3);
            const uint32_t n0 = __shfl_sync(0xFFFFFFFFu, (tig == 0) ? u1 : u0, next_lane);
            const uint32_t n1 = __shfl_sync(0xFFFFFFFFu, u1, next_lane);
            b0[r] = __funnelshift_r(u0, n0, 16);
            b1[r] = __funnelshift_r(u1, (tig < 3) ? n1 : tail, 16);
        }
        bd0[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c0);
        bd1[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c1);
    }
    float neg_m0[NR], neg_m1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        neg_m0[r] = bd0[r] * (-12582912.0f);
        neg_m1[r] = bd1[r] * (-12582912.0f);
    }
    const uint32_t aq_addr0 = aq_st_addr + (uint32_t) sw_a(warp_m * (MT * 16) + a_row, S * 32 + a_col);
    const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + S;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t af0, af1, af2, af3;
        ldmatrix_x4(af0, af1, af2, af3, aq_addr0 + (uint32_t) (mt * 16 * kBK));
        const float ad0 = ad_row0[mt * 64];
        const float ad1 = ad_row0[mt * 64 + 32];
#pragma unroll
        for (int r0 = 0; r0 < NR; r0 += 2) {
            constexpr int kStep = (NR >= 2) ? 2 : 1;
            int id[kStep][4];
#pragma unroll
            for (int j = 0; j < kStep; ++j) {
                const int r = r0 + j;
                mma_s8_k32_magic(id[j][0], id[j][1], id[j][2], id[j][3], af0, af1, af2, af3, b0[r], b1[r]);
            }
#pragma unroll
            for (int j = 0; j < kStep; ++j) {
                const int r = r0 + j;
                acc[mt][r][0] = fmaf(ad0, fmaf(bd0[r], __int_as_float(id[j][0]), neg_m0[r]), acc[mt][r][0]);
                acc[mt][r][1] = fmaf(ad0, fmaf(bd1[r], __int_as_float(id[j][1]), neg_m1[r]), acc[mt][r][1]);
                acc[mt][r][2] = fmaf(ad1, fmaf(bd0[r], __int_as_float(id[j][2]), neg_m0[r]), acc[mt][r][2]);
                acc[mt][r][3] = fmaf(ad1, fmaf(bd1[r], __int_as_float(id[j][3]), neg_m1[r]), acc[mt][r][3]);
            }
        }
    }
}

template <int MT, int NR, bool SplitK>
__device__ __forceinline__ void store_epilogue(float* y_ptr, int T, int seg_N, int seg_ldy,
                                               int t0, int n0, int warp_m, int warp_n,
                                               int group, int tig, const float (&acc)[MT][NR][4]) {
    const bool aligned_row = (!SplitK) && ((seg_ldy & 1) == 0) && (((uintptr_t) y_ptr & 7u) == 0u);
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int col = n0 + warp_n * (NR * 8) + r * 8 + 2 * tig;
        if (col >= seg_N) continue;
        const bool has_next_col = (col + 1 < seg_N);
        const bool use_f2 = aligned_row && has_next_col;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int ta = t0 + warp_m * (MT * 16) + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < T) {
                float* dst = y_ptr + (size_t) ta * seg_ldy + col;
                if constexpr (SplitK) {
                    atomicAdd(dst, acc[mt][r][0]);
                    if (has_next_col) atomicAdd(dst + 1, acc[mt][r][1]);
                } else if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                } else {
                    dst[0] = acc[mt][r][0];
                    if (has_next_col) dst[1] = acc[mt][r][1];
                }
            }
            if (tb < T) {
                float* dst = y_ptr + (size_t) tb * seg_ldy + col;
                if constexpr (SplitK) {
                    atomicAdd(dst, acc[mt][r][2]);
                    if (has_next_col) atomicAdd(dst + 1, acc[mt][r][3]);
                } else if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                } else {
                    dst[0] = acc[mt][r][2];
                    if (has_next_col) dst[1] = acc[mt][r][3];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Direct Q8_0 x Q8_act INT8 TC GEMM (`64x64x128`, 4 warps = 1M x 4N)
//   SingleStage=true : 27 KiB static SMEM (1 B stage + 2 A stages), 3 CTAs/SM (12 warps/SM)
//   SingleStage=false: 36 KiB static SMEM (2 B stages + 2 A stages), 2 CTAs/SM (8 warps/SM)
// ---------------------------------------------------------------------------------------------------------------
template <bool SingleStage, bool SplitK, bool IsSoa = false>
__global__ __launch_bounds__(kThreads, SingleStage ? 3 : 2)
void q8_0_gemm_tc_kernel(const GemmQ8Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) uint8_t smem[SingleStage ? kQ8Smem64Single : kQ8Smem64Double];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kAST * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kAST * kBT * 4);

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kBT - 1) / kBT;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_q8[0] : ((seg == 1) ? p.w_q8[1] : p.w_q8[2]);
    const uint16_t* wd_ptr = (seg == 0) ? p.w_d[0] : ((seg == 1) ? p.w_d[1] : p.w_d[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kBN;
    const int t0 = tt * kBT;
    const int nb = p.K >> 5;
    const int nkb = p.K >> 8;
    const uint32_t row_bytes = (uint32_t) nb * 34u;

    int kt_beg = 0;
    int kt_end = nkb * 2;
    if constexpr (SplitK) {
        const int sk = (int) gridDim.y;
        const int sk_id = (int) blockIdx.y;
        const int kb_per = (nkb + sk - 1) / sk;
        const int kb_beg = sk_id * kb_per;
        const int kb_end = (kb_beg + kb_per < nkb) ? (kb_beg + kb_per) : nkb;
        if (kb_beg >= kb_end) return;
        kt_beg = kb_beg * 2;
        kt_end = kb_end * 2;
    }

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = 0;
    const int warp_n = warp;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_a = [&](int ast, int kt) {
        uint8_t* aq_st = aq_base + ast * kAQStage;
        float* ad_st = ad_base + ast * (kBT * 4);
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        if (tid < kBT) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        }
    };

    auto load_b = [&](int bst, int kt) {
        uint8_t* b_st = SingleStage ? b_base : (b_base + bst * kBStage);
        if constexpr (IsSoa) {
            const int k0 = kt * kBK;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = tid + i * kThreads;
                const int r = q >> 3, c16 = q & 7;
                const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
                cp_async16_cg(b_st + r * kBRowStride + c16 * 16, w_ptr + (size_t) gr * p.K + k0 + c16 * 16);
            }
            if (tid < kBN) {
                const int gr = (n0 + tid < seg_N) ? (n0 + tid) : (seg_N - 1);
                *reinterpret_cast<uint2*>(b_st + tid * kBRowStride + 128) =
                    __ldg(reinterpret_cast<const uint2*>(wd_ptr + (size_t) gr * nb + kt * 4));
            }
        } else {
            const int shift = (kt & 1) * 8;
#pragma unroll
            for (int i = tid; i < kBN * kBRowChunks; i += kThreads) {
                const int r = i / kBRowChunks;
                const int c = i - r * kBRowChunks;
                const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
                const uint8_t* src = w_ptr + (size_t) gr * row_bytes + (size_t) kt * kBRowBytes - shift + c * 16;
                cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
            }
        }
    };

    float acc[4][2][4] = {};
    if constexpr (SingleStage) {
        load_a(0, kt_beg);
        cp_commit();
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            const int ast = (kt - kt_beg) & 1;
            const bool has_next = (kt + 1 < kt_end);
            load_b(0, kt);
            cp_commit();
            cp_wait<0>();
            __syncthreads();

            if (has_next) {
                load_a(ast ^ 1, kt + 1);
                cp_commit();
            }

            const uint32_t aq_st_addr = smem_addr(aq_base + ast * kAQStage);
            const float* ad_st = ad_base + ast * (kBT * 4);
            const int shift = (kt & 1) * 8;

            q8_sub_step<0, 4, 2, IsSoa>(aq_st_addr, ad_st, b_base, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
            q8_sub_step<1, 4, 2, IsSoa>(aq_st_addr, ad_st, b_base, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
            q8_sub_step<2, 4, 2, IsSoa>(aq_st_addr, ad_st, b_base, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
            q8_sub_step<3, 4, 2, IsSoa>(aq_st_addr, ad_st, b_base, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);

            if (has_next) __syncthreads();
        }
    } else {
        load_a(0, kt_beg);
        load_b(0, kt_beg);
        cp_commit();
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            const int st = (kt - kt_beg) & 1;
            const bool has_next = (kt + 1 < kt_end);
            if (has_next) {
                load_a(st ^ 1, kt + 1);
                load_b(st ^ 1, kt + 1);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();

            const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage);
            const float* ad_st = ad_base + st * (kBT * 4);
            const uint8_t* b_st = b_base + st * kBStage;
            const int shift = (kt & 1) * 8;

            q8_sub_step<0, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
            q8_sub_step<1, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
            q8_sub_step<2, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
            q8_sub_step<3, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);

            if (has_next) __syncthreads();
        }
    }

    store_epilogue<4, 2, SplitK>(y_ptr, p.T, seg_N, seg_ldy, t0, n0, warp_m, warp_n, group, tig, acc);
#else
    (void) p;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Large-tile Q8_0 128x128x128 (8 warps = 2M x 4N, MT=4 NR=4, 72 KiB dynamic SMEM, 0 stack/spills)
// ---------------------------------------------------------------------------------------------------------------
template <bool IsSoa = false>
__global__ __launch_bounds__(kThreads128, 1)
void q8_0_gemm_128x128_kernel(const GemmQ8Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kAST * kAQStage128);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kAST * kBT128 * 4);

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kBT128 - 1) / kBT128;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_q8[0] : ((seg == 1) ? p.w_q8[1] : p.w_q8[2]);
    const uint16_t* wd_ptr = (seg == 0) ? p.w_d[0] : ((seg == 1) ? p.w_d[1] : p.w_d[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kBN128;
    const int t0 = tt * kBT128;
    const int nb = p.K >> 5;
    const int nkt = p.K / kBK;
    const uint32_t row_bytes = (uint32_t) nb * 34u;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2;  // 0..1 (64 tokens each = 4x16)
    const int warp_n = warp & 3;   // 0..3 (32 rows each = 4x8)
    const int group = lane >> 2;   // 0..7
    const int tig = lane & 3;      // 0..3
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage128;
        float* ad_st = ad_base + st * (kBT128 * 4);
        uint8_t* b_st = b_base + st * kBStage128;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads128;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        if (tid < kBT128) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        }
        if constexpr (IsSoa) {
            const uint16_t* wd_ptr = (seg == 0) ? p.w_d[0] : ((seg == 1) ? p.w_d[1] : p.w_d[2]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = tid + i * kThreads128;
                const int r = q >> 3, c16 = q & 7;
                const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
                cp_async16_cg(b_st + r * kBRowStride + c16 * 16, w_ptr + (size_t) gr * p.K + k0 + c16 * 16);
            }
            if (tid < kBN128) {
                const int gr = (n0 + tid < seg_N) ? (n0 + tid) : (seg_N - 1);
                *reinterpret_cast<uint2*>(b_st + tid * kBRowStride + 128) =
                    __ldg(reinterpret_cast<const uint2*>(wd_ptr + (size_t) gr * nb + kt * 4));
            }
        } else {
            const int shift = (kt & 1) * 8;
#pragma unroll
            for (int i = tid; i < kBN128 * kBRowChunks; i += kThreads128) {
                const int r = i / kBRowChunks;
                const int c = i - r * kBRowChunks;
                const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
                const uint8_t* src = w_ptr + (size_t) gr * row_bytes + (size_t) kt * kBRowBytes - shift + c * 16;
                cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
            }
        }
        cp_commit();
    };

    float acc[4][4][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        const bool has_next = (kt + 1 < nkt);
        cp_wait<0>();
        __syncthreads();
        if (has_next) load_stage(st ^ 1, kt + 1);

        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage128);
        const float* ad_st = ad_base + st * (kBT128 * 4);
        const uint8_t* b_st = b_base + st * kBStage128;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 4, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        q8_sub_step<1, 4, 4, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        q8_sub_step<2, 4, 4, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        q8_sub_step<3, 4, 4, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
    }

    store_epilogue<4, 4, false>(y_ptr, p.T, seg_N, seg_ldy, t0, n0, warp_m, warp_n, group, tig, acc);
#else
    (void) p;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3B: Medium-N Q8_0 128x64x128 (8 warps = 2M x 4N, MT=4 NR=2, <=128 regs, 54 KiB dynamic SMEM, full A+B DB)
// Targets 256 <= total_n < 2048 (hc_down N=256, shared GU N=1024, qsa k/v N=512..1024), eliminating 64x64 SingleStage!
// ---------------------------------------------------------------------------------------------------------------
template <bool IsSoa = false>
__global__ __launch_bounds__(kThreads128, 1)
void q8_0_gemm_128x64_kernel(const GemmQ8Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kAST * kAQStage128);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kAST * kBT128 * 4);

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kBT128 - 1) / kBT128;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_q8[0] : ((seg == 1) ? p.w_q8[1] : p.w_q8[2]);
    const uint16_t* wd_ptr = (seg == 0) ? p.w_d[0] : ((seg == 1) ? p.w_d[1] : p.w_d[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kBN;
    const int t0 = tt * kBT128;
    const int nb = p.K >> 5;
    const int nkt = p.K / kBK;
    const uint32_t row_bytes = (uint32_t) nb * 34u;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2;  // 0..1 (64 tokens each = 4x16)
    const int warp_n = warp & 3;   // 0..3 (16 rows each = 2x8)
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage128;
        float* ad_st = ad_base + st * (kBT128 * 4);
        uint8_t* b_st = b_base + st * kBStage;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads128;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        if (tid < kBT128) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        }
        if constexpr (IsSoa) {
            const uint16_t* wd_ptr = (seg == 0) ? p.w_d[0] : ((seg == 1) ? p.w_d[1] : p.w_d[2]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int q = tid + i * kThreads128;
                const int r = q >> 3, c16 = q & 7;
                const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
                cp_async16_cg(b_st + r * kBRowStride + c16 * 16, w_ptr + (size_t) gr * p.K + k0 + c16 * 16);
            }
            if (tid < kBN) {
                const int gr = (n0 + tid < seg_N) ? (n0 + tid) : (seg_N - 1);
                *reinterpret_cast<uint2*>(b_st + tid * kBRowStride + 128) =
                    __ldg(reinterpret_cast<const uint2*>(wd_ptr + (size_t) gr * nb + kt * 4));
            }
        } else {
            const int shift = (kt & 1) * 8;
#pragma unroll
            for (int i = tid; i < kBN * kBRowChunks; i += kThreads128) {
                const int r = i / kBRowChunks;
                const int c = i - r * kBRowChunks;
                const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
                const uint8_t* src = w_ptr + (size_t) gr * row_bytes + (size_t) kt * kBRowBytes - shift + c * 16;
                cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
            }
        }
        cp_commit();
    };

    float acc[4][2][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        const bool has_next = (kt + 1 < nkt);
        cp_wait<0>();
        __syncthreads();
        if (has_next) load_stage(st ^ 1, kt + 1);

        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage128);
        const float* ad_st = ad_base + st * (kBT128 * 4);
        const uint8_t* b_st = b_base + st * kBStage;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        q8_sub_step<1, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        q8_sub_step<2, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        q8_sub_step<3, 4, 2, IsSoa>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
    }

    store_epilogue<4, 2, false>(y_ptr, p.T, seg_N, seg_ldy, t0, n0, warp_m, warp_n, group, tig, acc);
#else
    (void) p;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// K-Quant (Q4_K=12, Q5_K=13, Q6_K=14) Direct Zero-Scratch INT8 Tensor-Core GEMM (sm_80+: sm_86, sm_89, sm_120)
// ---------------------------------------------------------------------------------------------------------------

// Read a 2-byte-aligned uint32_t from shared memory at `base + off` (preserves .shared address space).
__device__ __forceinline__ uint32_t load_u32_smem_off2(const uint8_t* base, int off) {
    const int off4 = off & ~3;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(base + off4);
    if ((off & 2) == 0) return w0;
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(base + off4 + 4);
    return __funnelshift_r(w0, w1, 16);
}

// Vectorized FP16 -> block-32 Q8 activation quantizer with exact FP32 block sum (`sum_x`) for Q4_K / Q5_K.
__global__ void __launch_bounds__(256)
quantize_q8_act_f16_kq_kernel(const uint16_t* __restrict__ x_f16, int8_t* __restrict__ codes,
                              float* __restrict__ scales, float* __restrict__ sums, int T, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nb = K >> 5;
    const int t = (int) blockIdx.x;
    const int blk = (int) blockIdx.y * 32 + ((int) threadIdx.x >> 3);
    const int sub = (int) threadIdx.x & 7;
    if (t >= T) return;

    const bool active = (blk < nb);
    float2 f01 = make_float2(0.0f, 0.0f);
    float2 f23 = make_float2(0.0f, 0.0f);
    const int col = (blk << 5) + (sub << 2);
    if (active) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_f16 + (size_t) t * K + col);
        f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    }
    float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    float sum = (f01.x + f01.y) + (f23.x + f23.y);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    if (active) {
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f01.x * inv_d);
        const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f01.y * inv_d);
        const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f23.x * inv_d);
        const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f23.y * inv_d);
        *reinterpret_cast<uint32_t*>(codes + (size_t) t * K + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) {
            scales[(size_t) t * nb + blk] = d;
            sums[(size_t) t * nb + blk] = sum;
        }
    }
#else
    (void) x_f16; (void) codes; (void) scales; (void) sums; (void) T; (void) K;
#endif
}

template <int TYPE>
struct KqTraits;

template <>
struct KqTraits<12> {  // GGML_TYPE_Q4_K: d(2) dmin(2) scales(12) qs(128) = 144 B / 256 values
    static constexpr int kBlockBytes = 144;
    static constexpr int kChunks = 9;         // 9 * 16B = 144B exact
    static constexpr int kStride = 144;       // 36 u32 words -> 0 bank conflicts
    static constexpr bool kHasMin = true;
    static constexpr int kIdx = 0;
};

template <>
struct KqTraits<13> {  // GGML_TYPE_Q5_K: d(2) dmin(2) scales(12) qh(32) qs(128) = 176 B / 256 values
    static constexpr int kBlockBytes = 176;
    static constexpr int kChunks = 11;        // 11 * 16B = 176B exact
    static constexpr int kStride = 176;       // 44 u32 words -> 0 bank conflicts across 8 rows
    static constexpr bool kHasMin = true;
    static constexpr int kIdx = 1;
};

template <>
struct KqTraits<14> {  // GGML_TYPE_Q6_K: ql(128) qh(64) scales(16) d(2) = 210 B / 256 values
    static constexpr int kBlockBytes = 210;
    static constexpr int kChunks = 14;        // 14 * 16B = 224B covers shift in {0,2,4,6,8,10,12,14}, zero overread when N%64==0
    static constexpr int kStride = 224;       // 16B aligned
    static constexpr bool kHasMin = false;
    static constexpr int kIdx = 2;
};

template <int TYPE, bool SingleStage>
constexpr int kKqSmem64 = kAST * (kAQStage + kADStage + (KqTraits<TYPE>::kHasMin ? kADStage : 0)) +
                          (SingleStage ? 1 : 2) * (kBN * KqTraits<TYPE>::kStride);

template <int TYPE>
constexpr int kKqSmem128 = kAST * (kAQStage128 + kADStage128 + (KqTraits<TYPE>::kHasMin ? kADStage128 : 0) +
                                   kBN128 * KqTraits<TYPE>::kStride) +
                           (KqTraits<TYPE>::kHasMin ? (8 * 4 * 32 * 4 * 2) : 0);

template <int TYPE>
constexpr int kKqSmem128x64 = kAST * (kAQStage128 + kADStage128 + (KqTraits<TYPE>::kHasMin ? kADStage128 : 0) +
                                      kBN * KqTraits<TYPE>::kStride);

static_assert(kKqSmem64<12, true> == 29696 && kKqSmem64<13, true> == 31744 && kKqSmem64<14, true> == 32768,
              "64x64 K-quant single-stage static SMEM fits 3 CTAs/SM (<= 32 KiB each, <= 96 KiB for 3 CTAs)");
static_assert(kKqSmem64<12, false> == 38912 && kKqSmem64<13, false> == 43008 && kKqSmem64<14, false> == 47104,
              "64x64 K-quant double-stage static SMEM fits 2 CTAs/SM (<= 48 KiB)");
static_assert(kKqSmem128<12> == 86016 && kKqSmem128<13> == 94208 && kKqSmem128<14> == 94208,
              "128x128 K-quant double-stage + pre-decoded scales dynamic SMEM <= 92 KiB");
static_assert(kKqSmem128x64<12> == 59392 && kKqSmem128x64<13> == 63488 && kKqSmem128x64<14> == 65536,
              "128x64 K-quant double-stage dynamic SMEM <= 64 KiB");

struct GemmKqArgs {
    const uint8_t* w_blocks[3];
    float* Y[3];
    int N[3];
    int ldy[3];
    int nt_end[3];
    const int8_t* act_q;
    const float* act_d;
    const float* act_s;  // nullptr for Q6_K
    int T, K, num_segs;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Q6_K (type 14) 16-element half-sub-step using ldmatrix.x2: halves live B/A/MMA register footprint
// (12 B + 2 A + 4 MMA regs instead of 24 + 4 + 8), eliminating the 160 B stack spill on sm_120 128x128
// AND achieving 0-spill <=168 regs (3 CTAs/SM) on 64x64 single-stage with 100% compile-time constants.
template <int HALF, int S_LOCAL, int H16, int MT, int NR>
__device__ __forceinline__ void q6k_sub_step16(uint32_t aq_st_addr, const float* ad_st,
                                               const uint8_t* b_st, int kb, int n0, int seg_N, uint32_t row_bytes,
                                               int warp_m, int warp_n, int group, int tig,
                                               int a_row, float (&acc)[MT][NR][4]) {
    const int shfl_c0 = tig << 3;
    const int shfl_c1 = shfl_c0 + 4;
    constexpr int S = HALF * 4 + S_LOCAL;
    constexpr int kStride = KqTraits<14>::kStride;
    constexpr int n6 = HALF;
    constexpr int sh4 = (S_LOCAL & 2) << 1;
    constexpr int sh2 = 2 * S_LOCAL;

    uint32_t bq[NR];
    float bs0[NR], bs1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int r_local = warp_n * (NR * 8) + r * 8 + group;
        const int gr = (n0 + r_local < seg_N) ? (n0 + r_local) : (seg_N - 1);
        const int shift = (int) (((uint32_t) gr * row_bytes + (uint32_t) kb * 210u) & 15u);
        const int bp_off = r_local * kStride + shift;
        const int ql_off = bp_off + 64 * n6 + 32 * (S_LOCAL & 1) + 16 * H16 + 4 * tig;
        const int qh_off = bp_off + 128 + 32 * n6 + 16 * H16 + 4 * tig;
        const uint32_t wl = load_u32_smem_off2(b_st, ql_off);
        const uint32_t wh = load_u32_smem_off2(b_st, qh_off);
        const uint32_t lo = (wl >> sh4) & 0x0F0F0F0Fu;
        const uint32_t hi = ((wh >> sh2) & 0x03030303u) << 4;
        bq[r] = __vsub4(lo | hi, 0x20202020u);
        const float d_val = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b_st + bp_off + 208)));
        const int8_t sc_i = static_cast<int8_t>(b_st[bp_off + 192 + 2 * S + H16]);
        const float bs_self = d_val * (float) sc_i;
        bs0[r] = __shfl_sync(0xFFFFFFFFu, bs_self, shfl_c0);
        bs1[r] = __shfl_sync(0xFFFFFFFFu, bs_self, shfl_c1);
    }

    const uint32_t aq_addr0 = aq_st_addr + (uint32_t) sw_a(warp_m * (MT * 16) + a_row, S_LOCAL * 32 + H16 * 16);
    const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + S_LOCAL;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t af0, af1;
        ldmatrix_x2(af0, af1, aq_addr0 + (uint32_t) (mt * 16 * kBK));
        const float ad0 = ad_row0[mt * 64];
        const float ad1 = ad_row0[mt * 64 + 32];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int id0, id1, id2, id3;
            mma_s8_k16_magic(id0, id1, id2, id3, af0, af1, bq[r]);
            acc[mt][r][0] = fmaf(dotf_magic(id0), ad0 * bs0[r], acc[mt][r][0]);
            acc[mt][r][1] = fmaf(dotf_magic(id1), ad0 * bs1[r], acc[mt][r][1]);
            acc[mt][r][2] = fmaf(dotf_magic(id2), ad1 * bs0[r], acc[mt][r][2]);
            acc[mt][r][3] = fmaf(dotf_magic(id3), ad1 * bs1[r], acc[mt][r][3]);
        }
    }
    if constexpr (NR == 4 && S_LOCAL == 1 && H16 == 1) __syncwarp();
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
// Runtime-s_local Q6_K sub-step for sm_86/sm_89 (0 stack / 0 spills on both 128x128 and 3-CTA/SM 64x64).
template <int HALF, int MT, int NR>
__device__ __forceinline__ void q6k_sub_step_sm8x(int s_local, uint32_t aq_st_addr, const float* ad_st,
                                                  const uint8_t* b_st, int kb, int n0, int seg_N, uint32_t row_bytes,
                                                  int warp_m, int warp_n, int group, int tig,
                                                  int a_row, int a_col, float (&acc)[MT][NR][4]) {
    const int shfl_c0 = tig << 3;
    const int shfl_c1 = shfl_c0 + 4;
    const int S = HALF * 4 + s_local;
    constexpr int kStride = KqTraits<14>::kStride;
    constexpr int n6 = HALF;
    const int sh4 = (s_local & 2) << 1;
    const int sh2 = 2 * s_local;

    uint32_t b0[NR], b1[NR];
    float bd0[NR], bd1[NR];
    float bm0[NR], bm1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int r_local = warp_n * (NR * 8) + r * 8 + group;
        const int gr = (n0 + r_local < seg_N) ? (n0 + r_local) : (seg_N - 1);
        const int shift = (int) (((uint32_t) gr * row_bytes + (uint32_t) kb * 210u) & 15u);
        const int bp_off = r_local * kStride + shift;
        const int ql_off = bp_off + 64 * n6 + 32 * (s_local & 1) + 4 * tig;
        const int qh_off = bp_off + 128 + 32 * n6 + 4 * tig;
        const uint32_t wl0 = load_u32_smem_off2(b_st, ql_off);
        const uint32_t wl1 = load_u32_smem_off2(b_st, ql_off + 16);
        const uint32_t wh0 = load_u32_smem_off2(b_st, qh_off);
        const uint32_t wh1 = load_u32_smem_off2(b_st, qh_off + 16);
        const uint32_t lo0 = (wl0 >> sh4) & 0x0F0F0F0Fu;
        const uint32_t hi0 = ((wh0 >> sh2) & 0x03030303u) << 4;
        const uint32_t lo1 = (wl1 >> sh4) & 0x0F0F0F0Fu;
        const uint32_t hi1 = ((wh1 >> sh2) & 0x03030303u) << 4;
        b0[r] = __vsub4(lo0 | hi0, 0x20202020u);
        b1[r] = __vsub4(lo1 | hi1, 0x20202020u);
        const float d_val = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b_st + bp_off + 208)));
        const uint16_t sc01 = *reinterpret_cast<const uint16_t*>(b_st + bp_off + 192 + 2 * S);
        const float bs0_self = d_val * (float) (int8_t) (uint8_t) (sc01 & 0xFFu);
        const float bs1_self = d_val * (float) (int8_t) (uint8_t) (sc01 >> 8);
        bd0[r] = __shfl_sync(0xFFFFFFFFu, bs0_self, shfl_c0);
        bd1[r] = __shfl_sync(0xFFFFFFFFu, bs0_self, shfl_c1);
        bm0[r] = __shfl_sync(0xFFFFFFFFu, bs1_self, shfl_c0);
        bm1[r] = __shfl_sync(0xFFFFFFFFu, bs1_self, shfl_c1);
    }
    const uint32_t aq_addr0 = aq_st_addr + (uint32_t) sw_a(warp_m * (MT * 16) + a_row, s_local * 32 + a_col);
    const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + s_local;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t af0, af1, af2, af3;
        ldmatrix_x4(af0, af1, af2, af3, aq_addr0 + (uint32_t) (mt * 16 * kBK));
        const float ad0 = ad_row0[mt * 64];
        const float ad1 = ad_row0[mt * 64 + 32];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int id0, id1, id2, id3;
            int jd0, jd1, jd2, jd3;
            mma_s8_k16_magic(id0, id1, id2, id3, af0, af1, b0[r]);
            mma_s8_k16_magic(jd0, jd1, jd2, jd3, af2, af3, b1[r]);
            acc[mt][r][0] = fmaf(ad0, fmaf(dotf_magic(jd0), bm0[r], dotf_magic(id0) * bd0[r]), acc[mt][r][0]);
            acc[mt][r][1] = fmaf(ad0, fmaf(dotf_magic(jd1), bm1[r], dotf_magic(id1) * bd1[r]), acc[mt][r][1]);
            acc[mt][r][2] = fmaf(ad1, fmaf(dotf_magic(jd2), bm0[r], dotf_magic(id2) * bd0[r]), acc[mt][r][2]);
            acc[mt][r][3] = fmaf(ad1, fmaf(dotf_magic(jd3), bm1[r], dotf_magic(id3) * bd1[r]), acc[mt][r][3]);
        }
    }
}
#endif

// Hoist 16B scale headers (dd + 12B scales via LDS.128) only when registers allow (64x64 double-stage: NR=2,
// __launch_bounds__(128, 2) -> 255-reg budget, ~80 regs spare). For 64x64 SingleStage=true (168-reg ceiling) and
// 128x128 (NR=4, ~245 base regs / 255 ceiling), holding 10-20 persistent scale regs across both kq_half_steps
// spills 8-72 B to local stack; keeping direct SMEM loads inside kq_sub_step guarantees STACK:0 and 0-ULP parity.
template <int NR, bool Enabled>
struct KqScales {
    float d[NR];
    float m[NR];
    uint32_t sc0[NR];
    uint32_t sc1[NR];
    uint32_t sc2[NR];
};

template <int NR>
struct KqScales<NR, false> {};

template <int TYPE, int NR, bool HoistScales>
__device__ __forceinline__ void load_kq_scales(const uint8_t* b_st, int warp_n, int group,
                                               KqScales<NR, HoistScales>& out) {
    if constexpr (HoistScales && TYPE != 14) {
        constexpr int kStride = KqTraits<TYPE>::kStride;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int r_local = warp_n * (NR * 8) + r * 8 + group;
            const uint8_t* bp = b_st + r_local * kStride;
            // bp is 16B-aligned (kStride = 144 for Q4_K, 176 for Q5_K): load dd(4B) + scales(12B) in one LDS.128.
            const uint4 hdr = *reinterpret_cast<const uint4*>(bp);
            out.d[r] = __half2float(__ushort_as_half((uint16_t) hdr.x));
            out.m[r] = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
            out.sc0[r] = hdr.y;
            out.sc1[r] = hdr.z;
            out.sc2[r] = hdr.w;
        }
    } else {
        (void) b_st;
        (void) warp_n;
        (void) group;
        (void) out;
    }
}

// Compile-time HALF (0 or 1) and S_LOCAL (0..3) for full constant-folding of K-quant offsets/shifts.
// For Q4_K/Q5_K, `as * bm` is accumulated immediately per row `r` (eliminating `bm0[NR]/bm1[NR]` and keeping
// `as0/as1` out of the MMA register live range -> 0 spills on sm_120/sm_89/sm_86).
template <int TYPE, int HALF, int S_LOCAL, int MT, int NR, bool HoistScales>
__device__ __forceinline__ void kq_sub_step(uint32_t aq_st_addr, const float* ad_st, const float* as_st,
                                            const uint8_t* b_st, const KqScales<NR, HoistScales>& scales, int kb,
                                            int n0, int seg_N, uint32_t row_bytes, int warp_m, int warp_n, int group,
                                            int tig, int a_row, int a_col, float (&acc)[MT][NR][4]) {
    if constexpr (TYPE == 14) {
        (void) scales;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        q6k_sub_step16<HALF, S_LOCAL, 0, MT, NR>(aq_st_addr, ad_st, b_st, kb, n0, seg_N, row_bytes,
                                                 warp_m, warp_n, group, tig, a_row, acc);
        q6k_sub_step16<HALF, S_LOCAL, 1, MT, NR>(aq_st_addr, ad_st, b_st, kb, n0, seg_N, row_bytes,
                                                 warp_m, warp_n, group, tig, a_row, acc);
#endif
        return;
    }
    const int shfl_c0 = tig << 3;
    const int shfl_c1 = shfl_c0 + 4;
    constexpr int S = HALF * 4 + S_LOCAL;
    constexpr int kStride = KqTraits<TYPE>::kStride;

    const float* as_row0 = as_st + (warp_m * (MT * 16) + group) * 4 + S_LOCAL;

    uint32_t b0[NR], b1[NR];
    float bd0[NR], bd1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int r_local = warp_n * (NR * 8) + r * 8 + group;
        const uint8_t* bp = b_st + r_local * kStride;
        constexpr int j64 = S >> 1;
        constexpr int sh = (S & 1) * 4;
        constexpr int qs_off = (TYPE == 12) ? 16 : 48;
        const uint8_t* q = bp + qs_off + 32 * j64;
        const uint32_t wl0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
        const uint32_t wl1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
        uint32_t bv0 = (wl0 >> sh) & 0x0F0F0F0Fu;
        uint32_t bv1 = (wl1 >> sh) & 0x0F0F0F0Fu;
        if constexpr (TYPE == 13) {
            const uint8_t* qh = bp + 16;
            const uint32_t wh0 = *reinterpret_cast<const uint32_t*>(qh + 4 * tig);
            const uint32_t wh1 = *reinterpret_cast<const uint32_t*>(qh + 16 + 4 * tig);
            bv0 |= ((wh0 >> S) & 0x01010101u) << 4;
            bv1 |= ((wh1 >> S) & 0x01010101u) << 4;
        }
        b0[r] = bv0;
        b1[r] = bv1;
        float bd_self, bm_self;
        if constexpr (HoistScales) {
            int sc_i, mn_i;
            if constexpr (S < 4) {
                sc_i = (int) ((scales.sc0[r] >> (S_LOCAL * 8)) & 63u);
                mn_i = (int) ((scales.sc1[r] >> (S_LOCAL * 8)) & 63u);
            } else {
                sc_i = (int) (((scales.sc2[r] >> (S_LOCAL * 8)) & 0xFu) |
                              (((scales.sc0[r] >> (S_LOCAL * 8 + 6)) & 3u) << 4));
                mn_i = (int) (((scales.sc2[r] >> (S_LOCAL * 8 + 4)) & 0xFu) |
                              (((scales.sc1[r] >> (S_LOCAL * 8 + 6)) & 3u) << 4));
            }
            bd_self = scales.d[r] * (float) sc_i;
            bm_self = -(scales.m[r] * (float) mn_i);
        } else {
            (void) scales;
            const uint32_t dd = *reinterpret_cast<const uint32_t*>(bp);
            const float d_val = __half2float(__ushort_as_half((uint16_t) dd));
            const float m_val = __half2float(__ushort_as_half((uint16_t) (dd >> 16)));
            const uint8_t* sc = bp + 4;
            int sc_i, mn_i;
            if constexpr (S < 4) {
                sc_i = sc[S] & 63;
                mn_i = sc[S + 4] & 63;
            } else {
                sc_i = (sc[S + 4] & 0xF) | ((sc[S - 4] >> 6) << 4);
                mn_i = (sc[S + 4] >> 4) | ((sc[S] >> 6) << 4);
            }
            bd_self = d_val * (float) sc_i;
            bm_self = -(m_val * (float) mn_i);
        }
        bd0[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c0);
        bd1[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c1);
        const float bm0 = __shfl_sync(0xFFFFFFFFu, bm_self, shfl_c0);
        const float bm1 = __shfl_sync(0xFFFFFFFFu, bm_self, shfl_c1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float as0 = as_row0[mt * 64];
            const float as1 = as_row0[mt * 64 + 32];
            acc[mt][r][0] = fmaf(as0, bm0, acc[mt][r][0]);
            acc[mt][r][1] = fmaf(as0, bm1, acc[mt][r][1]);
            acc[mt][r][2] = fmaf(as1, bm0, acc[mt][r][2]);
            acc[mt][r][3] = fmaf(as1, bm1, acc[mt][r][3]);
        }
    }

    float neg_m0[NR], neg_m1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        neg_m0[r] = bd0[r] * (-12582912.0f);
        neg_m1[r] = bd1[r] * (-12582912.0f);
    }
    const uint32_t aq_addr0 = aq_st_addr + (uint32_t) sw_a(warp_m * (MT * 16) + a_row, S_LOCAL * 32 + a_col);
    const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + S_LOCAL;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t af0, af1, af2, af3;
        ldmatrix_x4(af0, af1, af2, af3, aq_addr0 + (uint32_t) (mt * 16 * kBK));
        const float ad0 = ad_row0[mt * 64];
        const float ad1 = ad_row0[mt * 64 + 32];
#pragma unroll
        for (int r0 = 0; r0 < NR; r0 += 2) {
            constexpr int kStep = (NR >= 2) ? 2 : 1;
            int id[kStep][4];
#pragma unroll
            for (int j = 0; j < kStep; ++j) {
                const int r = r0 + j;
                mma_s8_k32_magic(id[j][0], id[j][1], id[j][2], id[j][3], af0, af1, af2, af3, b0[r], b1[r]);
            }
#pragma unroll
            for (int j = 0; j < kStep; ++j) {
                const int r = r0 + j;
                acc[mt][r][0] = fmaf(ad0, fmaf(bd0[r], __int_as_float(id[j][0]), neg_m0[r]), acc[mt][r][0]);
                acc[mt][r][1] = fmaf(ad0, fmaf(bd1[r], __int_as_float(id[j][1]), neg_m1[r]), acc[mt][r][1]);
                acc[mt][r][2] = fmaf(ad1, fmaf(bd0[r], __int_as_float(id[j][2]), neg_m0[r]), acc[mt][r][2]);
                acc[mt][r][3] = fmaf(ad1, fmaf(bd1[r], __int_as_float(id[j][3]), neg_m1[r]), acc[mt][r][3]);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    __syncwarp();
#else
    if constexpr (S_LOCAL == 1) __syncwarp();
#endif
}

// Per-warp SMEM pre-decoded scale path for Q4_K / Q5_K 128x128 (0 shfl_sync, 0 persistent scale regs, 0 spills,
// 4x fewer header loads, 50% fewer qs loads via pair reuse).
template <int TYPE, int HALF, int MT, int NR>
__device__ __forceinline__ void kq_half_steps_predec(uint32_t aq_st_addr, const float* ad_st, const float* as_st,
                                                     const uint8_t* b_st, float* warp_sbd,
                                                     int warp_m, int warp_n, int group, int tig, int lane,
                                                     int a_row, int a_col, float (&acc)[MT][NR][4]) {
    constexpr int kStride = KqTraits<TYPE>::kStride;
    constexpr int kWarpRows = NR * 8;
    constexpr int qs_off = (TYPE == 12) ? 16 : 48;
    float* warp_sbm = warp_sbd + 4 * kWarpRows;

    if (lane < kWarpRows) {
        const uint8_t* bp = b_st + (warp_n * kWarpRows + lane) * kStride;
        const uint4 hdr = *reinterpret_cast<const uint4*>(bp);
        const float dv = __half2float(__ushort_as_half((uint16_t) hdr.x));
        const float mv = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        const uint32_t s0w = hdr.y, s1w = hdr.z, s2w = hdr.w;
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int sh = sl * 8;
            int sc_i, mn_i;
            if constexpr (HALF == 0) {
                sc_i = (int) ((s0w >> sh) & 63u);
                mn_i = (int) ((s1w >> sh) & 63u);
            } else {
                sc_i = (int) (((s2w >> sh) & 0xFu) | (((s0w >> (sh + 6)) & 3u) << 4));
                mn_i = (int) (((s2w >> (sh + 4)) & 0xFu) | (((s1w >> (sh + 6)) & 3u) << 4));
            }
            warp_sbd[sl * kWarpRows + lane] = dv * (float) sc_i;
            warp_sbm[sl * kWarpRows + lane] = -(mv * (float) mn_i);
        }
    }
    __syncwarp();

    uint32_t wh0[NR], wh1[NR];
    if constexpr (TYPE == 13) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint8_t* qh = b_st + (warp_n * kWarpRows + r * 8 + group) * kStride + 16;
            wh0[r] = *reinterpret_cast<const uint32_t*>(qh + 4 * tig);
            wh1[r] = *reinterpret_cast<const uint32_t*>(qh + 16 + 4 * tig);
        }
    }

#pragma unroll 1
    for (int sl = 0; sl < 4; ++sl) {
        const int j64 = HALF * 2 + (sl >> 1);
        const int sh = (sl & 1) * 4;
        const int s = HALF * 4 + sl;
        uint32_t b0[NR], b1[NR];
        float bd0[NR], bd1[NR];
        const float* as_row0 = as_st + (warp_m * (MT * 16) + group) * 4 + sl;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint8_t* q = b_st + (warp_n * kWarpRows + r * 8 + group) * kStride + qs_off + 32 * j64;
            const uint32_t wl0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
            const uint32_t wl1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
            uint32_t bv0 = (wl0 >> sh) & 0x0F0F0F0Fu;
            uint32_t bv1 = (wl1 >> sh) & 0x0F0F0F0Fu;
            if constexpr (TYPE == 13) {
                bv0 |= ((wh0[r] >> s) & 0x01010101u) << 4;
                bv1 |= ((wh1[r] >> s) & 0x01010101u) << 4;
            }
            b0[r] = bv0; b1[r] = bv1;
            const float2 bdv = *reinterpret_cast<const float2*>(warp_sbd + sl * kWarpRows + r * 8 + 2 * tig);
            const float2 bmv = *reinterpret_cast<const float2*>(warp_sbm + sl * kWarpRows + r * 8 + 2 * tig);
            bd0[r] = bdv.x; bd1[r] = bdv.y;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float as0 = as_row0[mt * 64];
                const float as1 = as_row0[mt * 64 + 32];
                acc[mt][r][0] = fmaf(as0, bmv.x, acc[mt][r][0]);
                acc[mt][r][1] = fmaf(as0, bmv.y, acc[mt][r][1]);
                acc[mt][r][2] = fmaf(as1, bmv.x, acc[mt][r][2]);
                acc[mt][r][3] = fmaf(as1, bmv.y, acc[mt][r][3]);
            }
        }
        float neg_m0[NR], neg_m1[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            neg_m0[r] = bd0[r] * (-12582912.0f);
            neg_m1[r] = bd1[r] * (-12582912.0f);
        }
        const uint32_t aq_addr0 = aq_st_addr + (uint32_t) sw_a(warp_m * (MT * 16) + a_row, sl * 32 + a_col);
        const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + sl;
        uint32_t af0, af1, af2, af3;
        ldmatrix_x4(af0, af1, af2, af3, aq_addr0);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float ad0 = ad_row0[mt * 64];
            const float ad1 = ad_row0[mt * 64 + 32];
            uint32_t na0, na1, na2, na3;
            if constexpr (MT > 1) {
                if (mt + 1 < MT) {
                    ldmatrix_x4(na0, na1, na2, na3, aq_addr0 + (uint32_t) ((mt + 1) * 16 * kBK));
                }
            }
#pragma unroll
            for (int r0 = 0; r0 < NR; r0 += 2) {
                constexpr int kStep = (NR >= 2) ? 2 : 1;
                int id[kStep][4];
#pragma unroll
                for (int j = 0; j < kStep; ++j) {
                    const int r = r0 + j;
                    mma_s8_k32_magic(id[j][0], id[j][1], id[j][2], id[j][3], af0, af1, af2, af3, b0[r], b1[r]);
                }
#pragma unroll
                for (int j = 0; j < kStep; ++j) {
                    const int r = r0 + j;
                    acc[mt][r][0] = fmaf(ad0, fmaf(bd0[r], __int_as_float(id[j][0]), neg_m0[r]), acc[mt][r][0]);
                    acc[mt][r][1] = fmaf(ad0, fmaf(bd1[r], __int_as_float(id[j][1]), neg_m1[r]), acc[mt][r][1]);
                    acc[mt][r][2] = fmaf(ad1, fmaf(bd0[r], __int_as_float(id[j][2]), neg_m0[r]), acc[mt][r][2]);
                    acc[mt][r][3] = fmaf(ad1, fmaf(bd1[r], __int_as_float(id[j][3]), neg_m1[r]), acc[mt][r][3]);
                }
            }
            if constexpr (MT > 1) {
                if (mt + 1 < MT) { af0 = na0; af1 = na1; af2 = na2; af3 = na3; }
            }
        }
    }
}

template <int TYPE, int HALF, int MT, int NR, bool HoistScales>
__device__ __forceinline__ void kq_half_steps(uint32_t aq_st_addr, const float* ad_st, const float* as_st,
                                              const uint8_t* b_st, const KqScales<NR, HoistScales>& scales, int kb,
                                              int n0, int seg_N, uint32_t row_bytes, int warp_m, int warp_n, int group,
                                              int tig, int a_row, int a_col, float (&acc)[MT][NR][4]) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
    if constexpr (TYPE == 14) {
        (void) scales;
#pragma unroll 1
        for (int s_local = 0; s_local < 4; ++s_local) {
            q6k_sub_step_sm8x<HALF, MT, NR>(s_local, aq_st_addr, ad_st, b_st, kb, n0, seg_N, row_bytes,
                                            warp_m, warp_n, group, tig, a_row, a_col, acc);
        }
        return;
    }
#endif
    kq_sub_step<TYPE, HALF, 0, MT, NR, HoistScales>(aq_st_addr, ad_st, as_st, b_st, scales, kb, n0, seg_N, row_bytes,
                                                    warp_m, warp_n, group, tig, a_row, a_col, acc);
    kq_sub_step<TYPE, HALF, 1, MT, NR, HoistScales>(aq_st_addr, ad_st, as_st, b_st, scales, kb, n0, seg_N, row_bytes,
                                                    warp_m, warp_n, group, tig, a_row, a_col, acc);
    kq_sub_step<TYPE, HALF, 2, MT, NR, HoistScales>(aq_st_addr, ad_st, as_st, b_st, scales, kb, n0, seg_N, row_bytes,
                                                    warp_m, warp_n, group, tig, a_row, a_col, acc);
    kq_sub_step<TYPE, HALF, 3, MT, NR, HoistScales>(aq_st_addr, ad_st, as_st, b_st, scales, kb, n0, seg_N, row_bytes,
                                                    warp_m, warp_n, group, tig, a_row, a_col, acc);
}

// Kernel 4: Direct K-quant (Q4_K / Q5_K / Q6_K) 64x64 INT8 TC GEMM
//   SingleStage=true : 29/31/32 KiB static SMEM, 3 CTAs/SM
//   SingleStage=false: 38/42/46 KiB static SMEM, 2 CTAs/SM
template <int TYPE, bool SingleStage, bool SplitK>
__global__ __launch_bounds__(kThreads, SingleStage ? 3 : 2)
void kq_gemm_tc_kernel(const GemmKqArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kHasMin = KqTraits<TYPE>::kHasMin;
    constexpr int kBlockBytes = KqTraits<TYPE>::kBlockBytes;
    constexpr int kChunks = KqTraits<TYPE>::kChunks;
    constexpr int kStride = KqTraits<TYPE>::kStride;
    constexpr int kBStageKq = kBN * kStride;

    __shared__ __align__(128) uint8_t smem[kKqSmem64<TYPE, SingleStage>];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kAST * kAQStage);
    float* as_base = kHasMin ? (ad_base + kAST * kBT * 4) : nullptr;
    uint8_t* b_base = reinterpret_cast<uint8_t*>(kHasMin ? (as_base + kAST * kBT * 4) : (ad_base + kAST * kBT * 4));

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kBT - 1) / kBT;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_blocks[0] : ((seg == 1) ? p.w_blocks[1] : p.w_blocks[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kBN;
    const int t0 = tt * kBT;
    const int nb = p.K >> 5;
    const int nkb = p.K >> 8;
    const uint32_t row_bytes = (uint32_t) nkb * (uint32_t) kBlockBytes;

    int kb_beg = 0;
    int kb_end = nkb;
    if constexpr (SplitK) {
        const int sk = (int) gridDim.y;
        const int sk_id = (int) blockIdx.y;
        const int kb_per = (nkb + sk - 1) / sk;
        kb_beg = sk_id * kb_per;
        kb_end = (kb_beg + kb_per < nkb) ? (kb_beg + kb_per) : nkb;
        if (kb_beg >= kb_end) return;
    }

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = 0;
    const int warp_n = warp;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_a = [&](int ast, int kt) {
        uint8_t* aq_st = aq_base + ast * kAQStage;
        float* ad_st = ad_base + ast * (kBT * 4);
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        if (tid < kBT) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        } else if constexpr (kHasMin) {
            const int r = tid - kBT;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            float* as_st = as_base + ast * (kBT * 4);
            cp_async16_cg(as_st + r * 4, p.act_s + (size_t) tr * nb + kt * 4);
        }
    };

    auto load_b = [&](int bst, int kb) {
        uint8_t* b_st = SingleStage ? b_base : (b_base + bst * kBStageKq);
#pragma unroll
        for (int i = tid; i < kBN * kChunks; i += kThreads) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
            if constexpr (TYPE == 14) {
                const size_t off = (size_t) gr * row_bytes + (size_t) kb * 210u;
                const size_t aligned_off = off & ~size_t(15u);
                cp_async16_cg(b_st + r * kStride + c * 16, w_ptr + aligned_off + c * 16);
            } else {
                const uint8_t* src = w_ptr + (size_t) gr * row_bytes + (size_t) kb * kBlockBytes + c * 16;
                cp_async16_cg(b_st + r * kStride + c * 16, src);
            }
        }
    };

    const uint32_t aq0_addr = smem_addr(aq_base);
    const float* ad0_ptr = ad_base;
    const float* as0_ptr = kHasMin ? as_base : nullptr;

    float acc[4][2][4] = {};
    if constexpr (SingleStage) {
        load_a(0, kb_beg * 2);
        cp_commit();
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const int kt0 = kb * 2;
            const bool has_next_kb = (kb + 1 < kb_end);

            load_b(0, kb);
            cp_commit();
            cp_wait<0>();
            __syncthreads();

            load_a(1, kt0 + 1);
            cp_commit();

            KqScales<2, false> no_scales{};
            kq_half_steps<TYPE, 0, 4, 2, false>(aq0_addr, ad0_ptr, as0_ptr, b_base, no_scales, kb, n0, seg_N, row_bytes,
                                                warp_m, warp_n, group, tig, a_row, a_col, acc);
            cp_wait<0>();
            __syncthreads();

            if (has_next_kb) {
                load_a(0, kt0 + 2);
                cp_commit();
            }

            const uint32_t aq1 = aq0_addr + (uint32_t) kAQStage;
            const float* ad1 = ad0_ptr + kBT * 4;
            const float* as1 = kHasMin ? (as0_ptr + kBT * 4) : nullptr;
            kq_half_steps<TYPE, 1, 4, 2, false>(aq1, ad1, as1, b_base, no_scales, kb, n0, seg_N, row_bytes,
                                                warp_m, warp_n, group, tig, a_row, a_col, acc);
            if (has_next_kb) __syncthreads();
        }
    } else {
        load_a(0, kb_beg * 2);
        load_b(0, kb_beg);
        cp_commit();
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const int bst = (kb - kb_beg) & 1;
            const int kt0 = kb * 2;
            const bool has_next_kb = (kb + 1 < kb_end);
            const uint8_t* b_st = b_base + bst * kBStageKq;

            load_a(1, kt0 + 1);
            if (has_next_kb) load_b(bst ^ 1, kb + 1);
            cp_commit();
            cp_wait<1>();
            __syncthreads();

            KqScales<2, true> scales{};
            load_kq_scales<TYPE, 2, true>(b_st, warp_n, group, scales);
            kq_half_steps<TYPE, 0, 4, 2, true>(aq0_addr, ad0_ptr, as0_ptr, b_st, scales, kb, n0, seg_N, row_bytes,
                                               warp_m, warp_n, group, tig, a_row, a_col, acc);
            __syncthreads();

            if (has_next_kb) {
                load_a(0, kt0 + 2);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();

            const uint32_t aq1 = aq0_addr + (uint32_t) kAQStage;
            const float* ad1 = ad0_ptr + kBT * 4;
            const float* as1 = kHasMin ? (as0_ptr + kBT * 4) : nullptr;
            kq_half_steps<TYPE, 1, 4, 2, true>(aq1, ad1, as1, b_st, scales, kb, n0, seg_N, row_bytes,
                                               warp_m, warp_n, group, tig, a_row, a_col, acc);
            if (has_next_kb) __syncthreads();
        }
    }

    store_epilogue<4, 2, SplitK>(y_ptr, p.T, seg_N, seg_ldy, t0, n0, warp_m, warp_n, group, tig, acc);
#else
    (void) p;
#endif
}

// Kernel 5: Large-tile K-quant (Q4_K / Q5_K / Q6_K) 128x128 INT8 TC GEMM (8 warps, 76/84/92 KiB dynamic SMEM, 0 spills)
template <int TYPE>
__global__ __launch_bounds__(kThreads128, 1)
void kq_gemm_128x128_kernel(const GemmKqArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kHasMin = KqTraits<TYPE>::kHasMin;
    constexpr int kBlockBytes = KqTraits<TYPE>::kBlockBytes;
    constexpr int kChunks = KqTraits<TYPE>::kChunks;
    constexpr int kStride = KqTraits<TYPE>::kStride;
    constexpr int kBStageKq128 = kBN128 * kStride;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kAST * kAQStage128);
    float* as_base = kHasMin ? (ad_base + kAST * kBT128 * 4) : nullptr;
    uint8_t* b_base = reinterpret_cast<uint8_t*>(kHasMin ? (as_base + kAST * kBT128 * 4) : (ad_base + kAST * kBT128 * 4));
    float* s_scales = kHasMin ? reinterpret_cast<float*>(b_base + kAST * kBStageKq128) : nullptr;

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kBT128 - 1) / kBT128;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_blocks[0] : ((seg == 1) ? p.w_blocks[1] : p.w_blocks[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kBN128;
    const int t0 = tt * kBT128;
    const int nb = p.K >> 5;
    const int nkb = p.K >> 8;
    const uint32_t row_bytes = (uint32_t) nkb * (uint32_t) kBlockBytes;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_a = [&](int ast, int kt) {
        uint8_t* aq_st = aq_base + ast * kAQStage128;
        float* ad_st = ad_base + ast * (kBT128 * 4);
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads128;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        if (tid < kBT128) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        } else if constexpr (kHasMin) {
            const int r = tid - kBT128;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            float* as_st = as_base + ast * (kBT128 * 4);
            cp_async16_cg(as_st + r * 4, p.act_s + (size_t) tr * nb + kt * 4);
        }
    };

    auto load_b = [&](int bst, int kb) {
        uint8_t* b_st = b_base + bst * kBStageKq128;
#pragma unroll
        for (int i = tid; i < kBN128 * kChunks; i += kThreads128) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
            if constexpr (TYPE == 14) {
                const size_t off = (size_t) gr * row_bytes + (size_t) kb * 210u;
                const size_t aligned_off = off & ~size_t(15u);
                cp_async16_cg(b_st + r * kStride + c * 16, w_ptr + aligned_off + c * 16);
            } else {
                const uint8_t* src = w_ptr + (size_t) gr * row_bytes + (size_t) kb * kBlockBytes + c * 16;
                cp_async16_cg(b_st + r * kStride + c * 16, src);
            }
        }
    };

    const uint32_t aq0_addr = smem_addr(aq_base);
    const float* ad0_ptr = ad_base;
    const float* as0_ptr = kHasMin ? as_base : nullptr;

    float acc[4][4][4] = {};
    load_a(0, 0);
    load_b(0, 0);
    cp_commit();
    for (int kb = 0; kb < nkb; ++kb) {
        const int bst = kb & 1;
        const int kt0 = kb * 2;
        const bool has_next_kb = (kb + 1 < nkb);
        const uint8_t* b_st = b_base + bst * kBStageKq128;

        cp_wait<0>();
        __syncthreads();

        load_a(1, kt0 + 1);
        cp_commit();
        if (has_next_kb) {
            load_b(bst ^ 1, kb + 1);
            cp_commit();
        }

        if constexpr (kHasMin) {
            float* warp_sbd = s_scales + warp * (4 * 32 * 2);
            kq_half_steps_predec<TYPE, 0, 4, 4>(aq0_addr, ad0_ptr, as0_ptr, b_st, warp_sbd,
                                                warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        } else {
            KqScales<4, false> no_scales{};
            kq_half_steps<TYPE, 0, 4, 4, false>(aq0_addr, ad0_ptr, as0_ptr, b_st, no_scales, kb, n0, seg_N, row_bytes,
                                                warp_m, warp_n, group, tig, a_row, a_col, acc);
        }

        if (has_next_kb) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        if (has_next_kb) {
            load_a(0, kt0 + 2);
            cp_commit();
        }

        const uint32_t aq1 = aq0_addr + (uint32_t) kAQStage128;
        const float* ad1 = ad0_ptr + kBT128 * 4;
        const float* as1 = kHasMin ? (as0_ptr + kBT128 * 4) : nullptr;
        if constexpr (kHasMin) {
            float* warp_sbd = s_scales + warp * (4 * 32 * 2);
            kq_half_steps_predec<TYPE, 1, 4, 4>(aq1, ad1, as1, b_st, warp_sbd,
                                                warp_m, warp_n, group, tig, lane, a_row, a_col, acc);
        } else {
            KqScales<4, false> no_scales{};
            kq_half_steps<TYPE, 1, 4, 4, false>(aq1, ad1, as1, b_st, no_scales, kb, n0, seg_N, row_bytes,
                                                warp_m, warp_n, group, tig, a_row, a_col, acc);
        }
    }

    store_epilogue<4, 4, false>(y_ptr, p.T, seg_N, seg_ldy, t0, n0, warp_m, warp_n, group, tig, acc);
#else
    (void) p;
#endif
}

// Kernel 5B: Medium-N K-quant (Q4_K / Q5_K / Q6_K) 128x64 INT8 TC GEMM (8 warps = 2M x 4N, MT=4 NR=2, <=128 regs,
// 58/62/64 KiB dynamic SMEM, full A+B double-buffered, HoistScales=true, 0 spills).
template <int TYPE>
__global__ __launch_bounds__(kThreads128, 1)
void kq_gemm_128x64_kernel(const GemmKqArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kHasMin = KqTraits<TYPE>::kHasMin;
    constexpr int kBlockBytes = KqTraits<TYPE>::kBlockBytes;
    constexpr int kChunks = KqTraits<TYPE>::kChunks;
    constexpr int kStride = KqTraits<TYPE>::kStride;
    constexpr int kBStageKq64 = kBN * kStride;

    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kAST * kAQStage128);
    float* as_base = kHasMin ? (ad_base + kAST * kBT128 * 4) : nullptr;
    uint8_t* b_base = reinterpret_cast<uint8_t*>(kHasMin ? (as_base + kAST * kBT128 * 4) : (ad_base + kAST * kBT128 * 4));

    const int n_tiles = (p.num_segs == 1) ? p.nt_end[0] : ((p.num_segs == 2) ? p.nt_end[1] : p.nt_end[2]);
    const int t_tiles = (p.T + kBT128 - 1) / kBT128;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    int seg = 0;
    int nt_local = nt;
    if (p.num_segs > 1 && nt >= p.nt_end[0]) {
        if (p.num_segs > 2 && nt >= p.nt_end[1]) {
            seg = 2;
            nt_local = nt - p.nt_end[1];
        } else {
            seg = 1;
            nt_local = nt - p.nt_end[0];
        }
    }
    const uint8_t* w_ptr = (seg == 0) ? p.w_blocks[0] : ((seg == 1) ? p.w_blocks[1] : p.w_blocks[2]);
    float* y_ptr = (seg == 0) ? p.Y[0] : ((seg == 1) ? p.Y[1] : p.Y[2]);
    const int seg_N = (seg == 0) ? p.N[0] : ((seg == 1) ? p.N[1] : p.N[2]);
    const int seg_ldy = (seg == 0) ? p.ldy[0] : ((seg == 1) ? p.ldy[1] : p.ldy[2]);

    const int n0 = nt_local * kBN;
    const int t0 = tt * kBT128;
    const int nb = p.K >> 5;
    const int nkb = p.K >> 8;
    const uint32_t row_bytes = (uint32_t) nkb * (uint32_t) kBlockBytes;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2;
    const int warp_n = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_a = [&](int ast, int kt) {
        uint8_t* aq_st = aq_base + ast * kAQStage128;
        float* ad_st = ad_base + ast * (kBT128 * 4);
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads128;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        if (tid < kBT128) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        } else if constexpr (kHasMin) {
            const int r = tid - kBT128;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            float* as_st = as_base + ast * (kBT128 * 4);
            cp_async16_cg(as_st + r * 4, p.act_s + (size_t) tr * nb + kt * 4);
        }
    };

    auto load_b = [&](int bst, int kb) {
        uint8_t* b_st = b_base + bst * kBStageKq64;
#pragma unroll
        for (int i = tid; i < kBN * kChunks; i += kThreads128) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const int gr = (n0 + r < seg_N) ? (n0 + r) : (seg_N - 1);
            if constexpr (TYPE == 14) {
                const size_t off = (size_t) gr * row_bytes + (size_t) kb * 210u;
                const size_t aligned_off = off & ~size_t(15u);
                cp_async16_cg(b_st + r * kStride + c * 16, w_ptr + aligned_off + c * 16);
            } else {
                const uint8_t* src = w_ptr + (size_t) gr * row_bytes + (size_t) kb * kBlockBytes + c * 16;
                cp_async16_cg(b_st + r * kStride + c * 16, src);
            }
        }
    };

    const uint32_t aq0_addr = smem_addr(aq_base);
    const float* ad0_ptr = ad_base;
    const float* as0_ptr = kHasMin ? as_base : nullptr;

    float acc[4][2][4] = {};
    load_a(0, 0);
    load_b(0, 0);
    cp_commit();
    for (int kb = 0; kb < nkb; ++kb) {
        const int bst = kb & 1;
        const int kt0 = kb * 2;
        const bool has_next_kb = (kb + 1 < nkb);
        const uint8_t* b_st = b_base + bst * kBStageKq64;

        cp_wait<0>();
        __syncthreads();

        load_a(1, kt0 + 1);
        cp_commit();
        if (has_next_kb) {
            load_b(bst ^ 1, kb + 1);
            cp_commit();
        }

        KqScales<2, true> scales{};
        load_kq_scales<TYPE, 2, true>(b_st, warp_n, group, scales);
        kq_half_steps<TYPE, 0, 4, 2, true>(aq0_addr, ad0_ptr, as0_ptr, b_st, scales, kb, n0, seg_N, row_bytes,
                                           warp_m, warp_n, group, tig, a_row, a_col, acc);

        if (has_next_kb) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        if (has_next_kb) {
            load_a(0, kt0 + 2);
            cp_commit();
        }

        const uint32_t aq1 = aq0_addr + (uint32_t) kAQStage128;
        const float* ad1 = ad0_ptr + kBT128 * 4;
        const float* as1 = kHasMin ? (as0_ptr + kBT128 * 4) : nullptr;
        kq_half_steps<TYPE, 1, 4, 2, true>(aq1, ad1, as1, b_st, scales, kb, n0, seg_N, row_bytes,
                                           warp_m, warp_n, group, tig, a_row, a_col, acc);
    }

    store_epilogue<4, 2, false>(y_ptr, p.T, seg_N, seg_ldy, t0, n0, warp_m, warp_n, group, tig, acc);
#else
    (void) p;
#endif
}

std::atomic<int> g_avail[64];          // 0 unknown, 1 no, 2 yes
std::atomic<int> g_num_sms[64];        // cached SM count per device
std::atomic<int> g_cfg64_q8[64];       // carveout opt-in for 64x64 Q8_0 kernels
std::atomic<int> g_cfg128_q8[64];      // 72 KiB dynamic SMEM opt-in
std::atomic<int> g_cfg128x64_q8[64];   // 54 KiB dynamic SMEM opt-in
std::atomic<int> g_cfg128_kq[3][64];   // per K-quant format (0=Q4_K, 1=Q5_K, 2=Q6_K)
std::atomic<int> g_cfg128x64_kq[3][64];
std::atomic<int> g_cfg64_kq[3][64];    // carveout opt-in for 64x64 K-quant kernels
std::mutex g_mu;

inline int get_num_sms(int dev) {
    int n = g_num_sms[dev].load(std::memory_order_acquire);
    if (n > 0) return n;
    int val = 0;
    if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && val > 0) {
        g_num_sms[dev].store(val, std::memory_order_release);
        return val;
    }
    (void) cudaGetLastError();
    return 0;
}

inline int choose_split_k(int total_n, int base_ctas, int K, int num_sms, int ctas_per_sm) {
    if (!splitk_enabled() || total_n > 256 || num_sms <= 0) return 1;
    const int nkb = K >> 8;
    if (nkb < 8) return 1;
    const int wave = num_sms * ctas_per_sm;
    auto wave_eff = [&](int sk) {
        const int ctas = base_ctas * sk;
        const int waves = (ctas + wave - 1) / wave;
        return (float) ctas / (float) (waves * wave);
    };
    const float eff1 = wave_eff(1);
    if (base_ctas < 2 * num_sms) {
        // If base_ctas already fills >=80% of a wave (e.g. 64/72 on 36-SM), only split if it still underfills 2*SMs meaningfully
        if (eff1 >= 0.80f && base_ctas >= num_sms) return 1;
        if (nkb >= 16) {
            if (base_ctas * 2 < wave || wave_eff(4) > wave_eff(2) + 0.12f) return 4;
        }
        return 2;
    }
    if (nkb >= 16 && eff1 < 0.78f) {
        const float eff2 = wave_eff(2);
        const float eff4 = wave_eff(4);
        if (eff4 > eff2 + 0.08f && eff4 > eff1 + 0.14f) return 4;
        if (eff2 > eff1 + 0.12f) return 2;
    }
    return 1;
}

inline void zero_output_segs(float* const* ys, const int* ns, const int* ldys, int num_segs, int T, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    for (int s = 0; s < num_segs; ++s) {
        if (ldys[s] == ns[s]) {
            (void) cudaMemsetAsync(ys[s], 0, (size_t) T * (size_t) ns[s] * sizeof(float), cs);
        } else {
            (void) cudaMemset2DAsync(ys[s], (size_t) ldys[s] * sizeof(float), 0,
                                     (size_t) ns[s] * sizeof(float), (size_t) T, cs);
        }
    }
}

void configure_q8_64x64_current(int dev) {
    if (g_cfg64_q8[dev].load(std::memory_order_acquire) != 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_cfg64_q8[dev].load(std::memory_order_relaxed) != 0) return;
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<true, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<true, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<false, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<true, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<false, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_tc_kernel<false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    g_cfg64_q8[dev].store(1, std::memory_order_release);
}

bool configure_q8_128x128_current(int dev) {
    int st = g_cfg128_q8[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    std::lock_guard<std::mutex> lk(g_mu);
    st = g_cfg128_q8[dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
    cudaFuncAttributes attr{};
    (void) cudaFuncSetAttribute(q8_0_gemm_128x128_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_128x128_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    const bool ok = cudaFuncGetAttributes(&attr, q8_0_gemm_128x128_kernel<false>) == cudaSuccess &&
                    attr.ptxVersion >= 80 &&
                    cudaFuncSetAttribute(q8_0_gemm_128x128_kernel<false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kQ8Smem128) == cudaSuccess &&
                    cudaFuncSetAttribute(q8_0_gemm_128x128_kernel<true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kQ8Smem128) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    g_cfg128_q8[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool configure_q8_128x64_current(int dev) {
    int st = g_cfg128x64_q8[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    std::lock_guard<std::mutex> lk(g_mu);
    st = g_cfg128x64_q8[dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
    cudaFuncAttributes attr{};
    (void) cudaFuncSetAttribute(q8_0_gemm_128x64_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(q8_0_gemm_128x64_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    const bool ok = cudaFuncGetAttributes(&attr, q8_0_gemm_128x64_kernel<false>) == cudaSuccess &&
                    attr.ptxVersion >= 80 &&
                    cudaFuncSetAttribute(q8_0_gemm_128x64_kernel<false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kQ8Smem128x64) == cudaSuccess &&
                    cudaFuncSetAttribute(q8_0_gemm_128x64_kernel<true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kQ8Smem128x64) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    g_cfg128x64_q8[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

template <int TYPE>
bool configure_kq_128x128_current(int dev) {
    constexpr int idx = KqTraits<TYPE>::kIdx;
    int st = g_cfg128_kq[idx][dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    std::lock_guard<std::mutex> lk(g_mu);
    st = g_cfg128_kq[idx][dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
    cudaFuncAttributes attr{};
    (void) cudaFuncSetAttribute(kq_gemm_128x128_kernel<TYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    const bool ok = cudaFuncGetAttributes(&attr, kq_gemm_128x128_kernel<TYPE>) == cudaSuccess &&
                    attr.ptxVersion >= 80 &&
                    cudaFuncSetAttribute(kq_gemm_128x128_kernel<TYPE>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kKqSmem128<TYPE>) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    g_cfg128_kq[idx][dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

template <int TYPE>
bool configure_kq_128x64_current(int dev) {
    constexpr int idx = KqTraits<TYPE>::kIdx;
    int st = g_cfg128x64_kq[idx][dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    std::lock_guard<std::mutex> lk(g_mu);
    st = g_cfg128x64_kq[idx][dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
    cudaFuncAttributes attr{};
    (void) cudaFuncSetAttribute(kq_gemm_128x64_kernel<TYPE>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    const bool ok = cudaFuncGetAttributes(&attr, kq_gemm_128x64_kernel<TYPE>) == cudaSuccess &&
                    attr.ptxVersion >= 80 &&
                    cudaFuncSetAttribute(kq_gemm_128x64_kernel<TYPE>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kKqSmem128x64<TYPE>) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    g_cfg128x64_kq[idx][dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

template <int TYPE>
void configure_kq_64x64_current(int dev) {
    constexpr int idx = KqTraits<TYPE>::kIdx;
    if (g_cfg64_kq[idx][dev].load(std::memory_order_acquire) != 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_cfg64_kq[idx][dev].load(std::memory_order_relaxed) != 0) return;
    (void) cudaFuncSetAttribute(kq_gemm_tc_kernel<TYPE, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(kq_gemm_tc_kernel<TYPE, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(kq_gemm_tc_kernel<TYPE, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(kq_gemm_tc_kernel<TYPE, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    g_cfg64_kq[idx][dev].store(1, std::memory_order_release);
}

template <bool IsSoa>
inline void launch_q8_args(GemmQ8Args& p, int total_n, void* stream) {
    int dev = -1;
    const bool have_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
    const int num_sms = have_dev ? get_num_sms(dev) : 0;

    if (p.T >= 128 && total_n >= 2048 && have_dev && configure_q8_128x128_current(dev)) {
        int acc_nt = 0;
        for (int s = 0; s < p.num_segs; ++s) {
            acc_nt += (p.N[s] + kBN128 - 1) / kBN128;
            p.nt_end[s] = acc_nt;
        }
        const int t_tiles = (p.T + kBT128 - 1) / kBT128;
        if (num_sms <= 0 || acc_nt * t_tiles * 4 >= num_sms * 3) {
            q8_0_gemm_128x128_kernel<IsSoa><<<(unsigned) (acc_nt * t_tiles), kThreads128, kQ8Smem128,
                                              (cudaStream_t) stream>>>(p);
            return;
        }
    }

    if (p.T >= 128 && total_n >= 256 && have_dev && configure_q8_128x64_current(dev)) {
        int acc_nt = 0;
        for (int s = 0; s < p.num_segs; ++s) {
            acc_nt += (p.N[s] + kBN - 1) / kBN;
            p.nt_end[s] = acc_nt;
        }
        const int t_tiles = (p.T + kBT128 - 1) / kBT128;
        if (num_sms <= 0 || acc_nt * t_tiles * 4 >= num_sms * 3) {
            q8_0_gemm_128x64_kernel<IsSoa><<<(unsigned) (acc_nt * t_tiles), kThreads128, kQ8Smem128x64,
                                             (cudaStream_t) stream>>>(p);
            return;
        }
    }

    const bool ss_env = single_stage_enabled();
    if (have_dev) configure_q8_64x64_current(dev);
    int acc_nt = 0;
    for (int s = 0; s < p.num_segs; ++s) {
        acc_nt += (p.N[s] + kBN - 1) / kBN;
        p.nt_end[s] = acc_nt;
    }
    const int t_tiles = (p.T + kBT - 1) / kBT;
    const int base_ctas = acc_nt * t_tiles;
    const int sk = have_dev ? choose_split_k(total_n, base_ctas, p.K, num_sms, ss_env ? 3 : 2) : 1;
    // Only use single-stage (3 CTAs/SM) when grid actually exceeds 2 CTAs/SM; otherwise double-stage hides B latency
    const bool ss = ss_env && (num_sms <= 0 || base_ctas * sk > 2 * num_sms);
    if (sk > 1) {
        zero_output_segs(p.Y, p.N, p.ldy, p.num_segs, p.T, stream);
        const dim3 grid((unsigned) base_ctas, (unsigned) sk);
        if (ss) q8_0_gemm_tc_kernel<true, true, IsSoa><<<grid, kThreads, 0, (cudaStream_t) stream>>>(p);
        else q8_0_gemm_tc_kernel<false, true, IsSoa><<<grid, kThreads, 0, (cudaStream_t) stream>>>(p);
    } else {
        if (ss) q8_0_gemm_tc_kernel<true, false, IsSoa><<<(unsigned) base_ctas, kThreads, 0, (cudaStream_t) stream>>>(p);
        else q8_0_gemm_tc_kernel<false, false, IsSoa><<<(unsigned) base_ctas, kThreads, 0, (cudaStream_t) stream>>>(p);
    }
}

template <int TYPE>
void launch_kq_args(GemmKqArgs& p, int total_n, void* stream) {
    int dev = -1;
    const bool have_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64);
    const int num_sms = have_dev ? get_num_sms(dev) : 0;

    if (p.T >= 128 && total_n >= 2048 && have_dev && configure_kq_128x128_current<TYPE>(dev)) {
        int acc_nt = 0;
        for (int s = 0; s < p.num_segs; ++s) {
            acc_nt += (p.N[s] + kBN128 - 1) / kBN128;
            p.nt_end[s] = acc_nt;
        }
        const int t_tiles = (p.T + kBT128 - 1) / kBT128;
        if (num_sms <= 0 || acc_nt * t_tiles * 4 >= num_sms * 3) {
            kq_gemm_128x128_kernel<TYPE><<<(unsigned) (acc_nt * t_tiles), kThreads128, kKqSmem128<TYPE>,
                                           (cudaStream_t) stream>>>(p);
            return;
        }
    }

    if (p.T >= 128 && total_n >= 256 && have_dev && configure_kq_128x64_current<TYPE>(dev)) {
        int acc_nt = 0;
        for (int s = 0; s < p.num_segs; ++s) {
            acc_nt += (p.N[s] + kBN - 1) / kBN;
            p.nt_end[s] = acc_nt;
        }
        const int t_tiles = (p.T + kBT128 - 1) / kBT128;
        if (num_sms <= 0 || acc_nt * t_tiles * 4 >= num_sms * 3) {
            kq_gemm_128x64_kernel<TYPE><<<(unsigned) (acc_nt * t_tiles), kThreads128, kKqSmem128x64<TYPE>,
                                          (cudaStream_t) stream>>>(p);
            return;
        }
    }

    const bool ss_env = single_stage_enabled();
    if (have_dev) configure_kq_64x64_current<TYPE>(dev);
    int acc_nt = 0;
    for (int s = 0; s < p.num_segs; ++s) {
        acc_nt += (p.N[s] + kBN - 1) / kBN;
        p.nt_end[s] = acc_nt;
    }
    const int t_tiles = (p.T + kBT - 1) / kBT;
    const int base_ctas = acc_nt * t_tiles;
    const int sk = have_dev ? choose_split_k(total_n, base_ctas, p.K, num_sms, ss_env ? 3 : 2) : 1;
    const bool ss = ss_env && (num_sms <= 0 || base_ctas * sk > 2 * num_sms);
    if (sk > 1) {
        zero_output_segs(p.Y, p.N, p.ldy, p.num_segs, p.T, stream);
        const dim3 grid((unsigned) base_ctas, (unsigned) sk);
        if (ss) kq_gemm_tc_kernel<TYPE, true, true><<<grid, kThreads, 0, (cudaStream_t) stream>>>(p);
        else kq_gemm_tc_kernel<TYPE, false, true><<<grid, kThreads, 0, (cudaStream_t) stream>>>(p);
    } else {
        if (ss) kq_gemm_tc_kernel<TYPE, true, false><<<(unsigned) base_ctas, kThreads, 0, (cudaStream_t) stream>>>(p);
        else kq_gemm_tc_kernel<TYPE, false, false><<<(unsigned) base_ctas, kThreads, 0, (cudaStream_t) stream>>>(p);
    }
}

inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

}  // namespace

size_t act_bytes(int T, int K) {
    if (T <= 0 || K <= 0) return 0;
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales;
}

size_t act_bytes_kq(int T, int K) {
    if (T <= 0 || K <= 0) return 0;
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales + scales;
}

bool available(int dev) {
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0) dev = cur_dev;
    if (dev < 0 || dev >= 64) return false;

    int st = g_avail[dev].load(std::memory_order_acquire);
    if (st != 0) {
        if (st == 2 && dev == cur_dev) {
            if (g_cfg64_q8[dev].load(std::memory_order_acquire) == 0) configure_q8_64x64_current(dev);
            if (g_cfg128_q8[dev].load(std::memory_order_acquire) == 0) (void) configure_q8_128x128_current(dev);
        }
        return st == 2;
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        st = g_avail[dev].load(std::memory_order_relaxed);
        if (st == 0) {
            int major = 0, minor = 0;
            const bool cc_ok =
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                (strata::cc_major_of(major) * 10 + strata::cc_minor_of(minor)) >= 80;
            cudaFuncAttributes attr{};
            const bool fn_ok = cc_ok &&
                               cudaFuncGetAttributes(&attr, q8_0_gemm_tc_kernel<true, false>) == cudaSuccess &&
                               attr.ptxVersion >= 80;
            if (!fn_ok) (void) cudaGetLastError();
            if (fn_ok) (void) get_num_sms(dev);
            st = fn_ok ? 2 : 1;
            g_avail[dev].store(st, std::memory_order_release);
        }
        ok = (st == 2);
    }
    if (ok && dev == cur_dev) {
        configure_q8_64x64_current(dev);
        (void) configure_q8_128x128_current(dev);
    }
    return ok;
}

void quantize_act_f16(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream) {
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    const int nb = K >> 5;
    const dim3 grid((unsigned) T, (unsigned) ((nb + 31) / 32));
    quantize_q8_act_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x_f16, codes, scales, T, K);
}

void quantize_act_f16_kq(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream) {
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    const size_t scales_bytes = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    float* sums = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes + scales_bytes);
    const int nb = K >> 5;
    const dim3 grid((unsigned) T, (unsigned) ((nb + 31) / 32));
    quantize_q8_act_f16_kq_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x_f16, codes, scales, sums, T, K);
}

void gemm_q8_0(const void* W_q8_0, const void* act_buf, float* Y, int T, int N, int K, int ldy, void* stream) {
    if (T <= 0 || N <= 0 || K < 256 || (K % 256) != 0) return;
    const MultiSeg seg{W_q8_0, Y, N, ldy > 0 ? ldy : N};
    gemm_q8_0_multi(&seg, 1, act_buf, T, K, stream);
}

void gemm_q8_0_multi(const MultiSeg* segs, int num_segs, const void* act_buf, int T, int K, void* stream) {
    if (segs == nullptr || num_segs <= 0 || num_segs > 3 || T <= 0 || K < 256 || (K % 256) != 0) return;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    GemmQ8Args p{};
    p.act_q = static_cast<const int8_t*>(act_buf);
    p.act_d = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.T = T;
    p.K = K;
    int valid = 0;
    int total_n = 0;
    int soa_count = 0;
    for (int s = 0; s < num_segs; ++s) {
        if (segs[s].N <= 0) continue;
        strata::kernels::Q8SoaView sv{};
        const bool is_soa = strata::kernels::native_q8_0_soa_lookup(segs[s].W, sv) &&
                            sv.n_in == K && sv.n_out == segs[s].N;
        if (is_soa) {
            p.w_q8[valid] = reinterpret_cast<const uint8_t*>(sv.qs);
            p.w_d[valid] = sv.d;
            ++soa_count;
        } else {
            p.w_q8[valid] = static_cast<const uint8_t*>(segs[s].W);
            p.w_d[valid] = nullptr;
        }
        p.Y[valid] = segs[s].Y;
        p.N[valid] = segs[s].N;
        p.ldy[valid] = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
        total_n += segs[s].N;
        ++valid;
    }
    if (valid == 0) return;
    if (soa_count > 0 && soa_count < valid) {
        for (int s = 0; s < num_segs; ++s) {
            if (segs[s].N > 0) gemm_q8_0(segs[s].W, act_buf, segs[s].Y, T, segs[s].N, K, segs[s].ldy, stream);
        }
        return;
    }
    p.num_segs = valid;
    if (soa_count == valid) launch_q8_args<true>(p, total_n, stream);
    else launch_q8_args<false>(p, total_n, stream);
}

void gemm_kq(int ggml_type, const void* W_kq, const void* act_buf, float* Y, int T, int N, int K, int ldy,
             void* stream) {
    if (T <= 0 || N <= 0 || (N % 64) != 0 || K < 256 || (K % 256) != 0) return;
    const MultiSeg seg{W_kq, Y, N, ldy > 0 ? ldy : N};
    gemm_kq_multi(ggml_type, &seg, 1, act_buf, T, K, stream);
}

void gemm_kq_multi(int ggml_type, const MultiSeg* segs, int num_segs, const void* act_buf, int T, int K,
                   void* stream) {
    if (segs == nullptr || num_segs <= 0 || num_segs > 3 || T <= 0 || K < 256 || (K % 256) != 0) return;
    if (ggml_type != 12 && ggml_type != 13 && ggml_type != 14) return;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    const size_t scales_bytes = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    GemmKqArgs p{};
    p.act_q = static_cast<const int8_t*>(act_buf);
    p.act_d = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.act_s = (ggml_type == 14)
                  ? nullptr
                  : reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes + scales_bytes);
    p.T = T;
    p.K = K;
    int valid = 0;
    int total_n = 0;
    for (int s = 0; s < num_segs; ++s) {
        if (segs[s].N <= 0) continue;
        if ((segs[s].N % 64) != 0) return;
        p.w_blocks[valid] = static_cast<const uint8_t*>(segs[s].W);
        p.Y[valid] = segs[s].Y;
        p.N[valid] = segs[s].N;
        p.ldy[valid] = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
        total_n += segs[s].N;
        ++valid;
    }
    if (valid == 0) return;
    p.num_segs = valid;

    if (ggml_type == 12) launch_kq_args<12>(p, total_n, stream);
    else if (ggml_type == 13) launch_kq_args<13>(p, total_n, stream);
    else launch_kq_args<14>(p, total_n, stream);
}

}  // namespace strata::kernels::q8tc

#endif  // defined(__HIPCC__)
