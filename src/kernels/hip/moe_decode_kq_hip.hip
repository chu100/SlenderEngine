// src/kernels/hip/moe_decode_kq_hip.hip - Native AMD RDNA wave32 grouped decode MoE kernels
// for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), and IQ4_XS (23).
//
// Design targets RDNA 2 (gfx103x) and RDNA 3/3.5/4 (gfx11xx/gfx120x):
//  - Wave32 execution with 256 threads/block (8 warps) and __launch_bounds__(256, 2) for high CU occupancy.
//  - Single-pass weight decode across T = 1..8 tokens per expert group (activations staged in LDS once per chunk),
//    eliminating 2x VRAM weight reloads on T = 5..8 speculative verify windows.
//  - Native AMD dot4 instructions (__builtin_amdgcn_sdot4 on RDNA2, __builtin_amdgcn_sudot4 on RDNA3/4).
//  - 1-cycle AMD DPP (quad_perm / row_xmask) + permlanex16 transposed wave32 reductions (0 ds_bpermute),
//    bitwise-matching standard xor-butterfly reductions.
//  - Fused gate + up + SwiGLU + q8_1 quantization eliminates intermediate gate/up global memory traffic.

#include "strata/kernels/hip_moe_decode.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kMaxChunk = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8 wave32 warps per block

// Native AMD signed 4x8-bit dot product: v_dot4_i32_i8 on RDNA2, v_dot4_i32_iu8 on RDNA3/4.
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
    return __dp4a(a, b, c);
#endif
}

// 1-cycle native AMD DPP / permlanex16 xor-shuffle for float (wave32, RDNA2/3/4).
template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    const int bits = __float_as_int(v);
    int out = 0;
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);  // quad_perm:[1,0,3,2]
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);  // quad_perm:[2,3,0,1]
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);  // row_xmask:4
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);  // row_xmask:8
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    return __int_as_float(out);
#else
    return __shfl_xor(v, O, 32);
#endif
}

__host__ __device__ constexpr int pow2_ceil(int t) {
    return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
}

template <int O>
__device__ __forceinline__ float dpp_plain_sum(float x) {
    if constexpr (O >= 1) {
        x += dpp_xor_f32<O>(x);
        return dpp_plain_sum<O / 2>(x);
    } else {
        return x;
    }
}

// Transposed wave32 DPP sum of P (power of 2 in {1,2,4,8}) per-lane floats.
// Bitwise identical to P separate xor-butterfly reductions (16->8->4->2->1),
// using only P - 1 + (5 - log2(P)) cross-lane ops (9 ops for 8 tokens vs 40).
// Result for token k in [0, P) lands in lane k * (32 / P) (and all lanes in that stride block).
template <int P, int O = 16>
__device__ __forceinline__ float dpp_tsum(float* v, int lane) {
    if constexpr (P > 1) {
        constexpr int H = P / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + dpp_xor_f32<O>(send);
        }
        return dpp_tsum<H, O / 2>(v, lane);
    } else {
        return dpp_plain_sum<O>(v[0]);
    }
}

// 1-cycle DPP q8_1 block quantizer (matching iq_kernels.cu q8_1_store bit-for-bit).
__device__ __forceinline__ void hip_q8_1_store(float xi, block_q8_1* __restrict__ dst_block, int lane) {
    float amax = fabsf(xi);
    float sum = xi;
    amax = fmaxf(amax, dpp_xor_f32<16>(amax));
    sum += dpp_xor_f32<16>(sum);
    amax = fmaxf(amax, dpp_xor_f32<8>(amax));
    sum += dpp_xor_f32<8>(sum);
    amax = fmaxf(amax, dpp_xor_f32<4>(amax));
    sum += dpp_xor_f32<4>(sum);
    amax = fmaxf(amax, dpp_xor_f32<2>(amax));
    sum += dpp_xor_f32<2>(sum);
    amax = fmaxf(amax, dpp_xor_f32<1>(amax));
    sum += dpp_xor_f32<1>(sum);
    const float d = q8_1_finite(amax / 127.0f);
    dst_block->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) {
        dst_block->ds = q8_1_ds(d, sum);
    }
}

__device__ __forceinline__ int ld_i32_b2(const void* p, int i32) {
    const uint16_t* u16 = static_cast<const uint16_t*>(p);
    return static_cast<int>(static_cast<uint32_t>(u16[2 * i32]) | (static_cast<uint32_t>(u16[2 * i32 + 1]) << 16));
}

// Branchless 6-bit scale/min extraction shared by Q4_K and Q5_K (llama.cpp layout).
__device__ __forceinline__ void hip_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

// Exact 3-op packed byte subtract of 32 from 4 bytes each in [0, 63] (Q6_K):
// (b | 0x80) - 0x20 never borrows or carries across lanes; XOR 0x80 restores signed int8 in [-32, 31].
__device__ __forceinline__ int sub32_q6k(uint32_t x) {
    return static_cast<int>(((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// 6-instruction native AMD v_perm_b32 lookup of 8 nibbles through kvalues_iq4nl:
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
// Returns int2(low-nibble 4x int8, high-nibble 4x int8) using immediate register constants (0 LDS/const traffic).
__device__ __forceinline__ int2 hip_iq4nl_table16(uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t t1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t t2 = 0x26190D01u;  // {   1,   13,  25,  38}
    constexpr uint32_t t3 = 0x71594535u;  // {  53,   69,  89, 113}
    const uint32_t q_even = q4;
    const uint32_t q_odd = q4 >> 4;
    const uint32_t pe = q_even & 0x07070707u;
    const uint32_t po = q_odd & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, pe);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, po);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, pe);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, po);
    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
        static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1))));
}

template <int TY>
struct KqTraits;

// Q4_K (type 12): QK_K = 256, 16 items per block, step = 2 (VDR = 2).
template <>
struct KqTraits<12> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int step = 2;

    struct W {
        int v[4];
        uint16_t aux[2];
        float dm_x;
        float dm_y;
    };

    __device__ __forceinline__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_K* b = static_cast<const block_q4_K*>(vbq) + kbx;
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
        const int v0 = q4[0];
        const int v1 = q4[4];
        W r;
        r.v[0] = v0 & 0x0F0F0F0F;
        r.v[1] = v1 & 0x0F0F0F0F;
        r.v[2] = (v0 >> 4) & 0x0F0F0F0F;
        r.v[3] = (v1 >> 4) & 0x0F0F0F0F;
        hip_k_scale_min(b->scales, bq8_offset, r.aux);
        const float2 dmf = __half22float2(b->dm);
        r.dm_x = dmf.x;
        r.dm_y = dmf.y;
        return r;
    }

    __device__ __forceinline__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            const float d8 = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + q8_sub;
            const int u0 = q8[0];
            const int u1 = q8[4];
            const int dot1 = hip_dp4a(r.v[2 * i + 1], u1, hip_dp4a(r.v[2 * i + 0], u0, 0));
            const int dot2 = hip_dp4a(0x01010101, u1, hip_dp4a(0x01010101, u0, 0));
            sumf_d += d8 * static_cast<float>(dot1 * static_cast<int>(sc[i]));
            sumf_m += d8 * static_cast<float>(dot2 * static_cast<int>(m[i]));
        }
        return r.dm_x * sumf_d - r.dm_y * sumf_m;
    }
};

// Q5_K (type 13): QK_K = 256, 16 items per block, step = 2 (VDR = 2).
template <>
struct KqTraits<13> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int step = 2;

    struct W {
        int v[4];
        uint16_t aux[2];
        float dm_x;
        float dm_y;
    };

    __device__ __forceinline__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_K* b = static_cast<const block_q5_K*>(vbq) + kbx;
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
        const int* qh = reinterpret_cast<const int*>(b->qh + 4 * q8_sub);
        const int vl0 = ql[0];
        const int vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;
        W r;
        r.v[0] = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
        r.v[1] = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
        r.v[2] = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
        r.v[3] = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
        hip_k_scale_min(b->scales, bq8_offset, r.aux);
        const float2 dmf = __half22float2(b->dm);
        r.dm_x = dmf.x;
        r.dm_y = dmf.y;
        return r;
    }

    __device__ __forceinline__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        const uint8_t* m = sc + 2;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            const float d8 = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + q8_sub;
            const int u0 = q8[0];
            const int u1 = q8[4];
            const int dot1 = hip_dp4a(r.v[2 * i + 0], u0, hip_dp4a(r.v[2 * i + 1], u1, 0));
            const int dot2 = hip_dp4a(0x01010101, u0, hip_dp4a(0x01010101, u1, 0));
            sumf_d += d8 * static_cast<float>(dot1 * static_cast<int>(sc[i]));
            sumf_m += d8 * static_cast<float>(dot2 * static_cast<int>(m[i]));
        }
        return r.dm_x * sumf_d - r.dm_y * sumf_m;
    }
};

// Q6_K (type 14): QK_K = 256, 32 items per block, step = 1 (VDR = 1).
template <>
struct KqTraits<14> {
    static constexpr int qk = 256;
    static constexpr int ipb = 32;
    static constexpr int step = 1;

    struct W {
        int vi[2];
        int sc[2];
        float d;
    };

    __device__ __forceinline__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q6_K* b = static_cast<const block_q6_K*>(vbq) + kbx;
        const int hi_half = iqs >> 4;
        const int lo16 = iqs & 15;
        const int scale_offset = 8 * hi_half + (lo16 >> 2);
        const int vh_shift = 2 * (lo16 >> 3);
        const int vl = ld_i32_b2(b->ql, iqs);
        const int vh = ld_i32_b2(b->qh, 8 * hi_half + (iqs & 7)) >> vh_shift;
        const int8_t* scales = b->scales + scale_offset;
        W r;
        const uint32_t v0 = static_cast<uint32_t>(vl & 0x0F0F0F0F) | static_cast<uint32_t>((vh << 4) & 0x30303030);
        const uint32_t v1 = static_cast<uint32_t>((vl >> 4) & 0x0F0F0F0F) | static_cast<uint32_t>(vh & 0x30303030);
        r.vi[0] = sub32_q6k(v0);
        r.vi[1] = sub32_q6k(v1);
        r.sc[0] = static_cast<int>(scales[0]);
        r.sc[1] = static_cast<int>(scales[4]);
        r.d = __half2float(b->d);
        return r;
    }

    __device__ __forceinline__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int hi_half = iqs >> 4;
        const int lo16 = iqs & 15;
        const int bq8_offset = 4 * hi_half + (lo16 >> 3);
        const int q8_sub = iqs & 7;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + 2 * i;
            const int u = reinterpret_cast<const int*>(bq8i->qs)[q8_sub];
            const float d8 = __low2float(bq8i->ds);
            sumf += d8 * static_cast<float>(hip_dp4a(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};

// Q8_0 (type 8): QK8_0 = 32, 4 items per block, step = 2 (VDR = 2).
template <>
struct KqTraits<8> {
    static constexpr int qk = 32;
    static constexpr int ipb = 4;
    static constexpr int step = 2;

    struct W {
        int q[2];
        float d;
    };

    __device__ __forceinline__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q8_0* b = static_cast<const block_q8_0*>(vbq) + kbx;
        W r;
        r.q[0] = ld_i32_b2(b->qs, iqs + 0);
        r.q[1] = ld_i32_b2(b->qs, iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }

    __device__ __forceinline__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(bq8_1->qs);
        const int sumi = hip_dp4a(r.q[1], q8[iqs + 1], hip_dp4a(r.q[0], q8[iqs + 0], 0));
        return r.d * __low2float(bq8_1->ds) * static_cast<float>(sumi);
    }
};

// IQ4_XS (type 23): QK_K = 256, 8 sub-blocks of 32 per super-block, step = 4 (iqs = 4 * sub-block).
template <>
struct KqTraits<23> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 4;

    struct W {
        int2 v[4];
        int ls_m32;
        float dw;
    };

    __device__ __forceinline__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq4_xs* b = static_cast<const block_iq4_xs*>(vbq) + kbx;
        const bool aligned4 = (reinterpret_cast<uintptr_t>(b->qs) & 3u) == 0u;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q4 = aligned4
                                    ? reinterpret_cast<const uint32_t*>(b->qs)[iqs + j]
                                    : static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + j));
            r.v[j] = hip_iq4nl_table16(q4);
        }
        const int ls = ((b->scales_l[iqs >> 3] >> (iqs & 4)) & 0x0F) |
                       (((b->scales_h >> (iqs >> 1)) & 0x03) << 4);
        r.ls_m32 = ls - 32;
        r.dw = __half2float(b->d);
        return r;
    }

    __device__ __forceinline__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8 = bq8_1 + (iqs >> 2);
        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = hip_dp4a(r.v[j].x, q8[j + 0], sumi);
            sumi = hip_dp4a(r.v[j].y, q8[j + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8->ds);
        return d * static_cast<float>(sumi * r.ls_m32);
    }
};

template <int TG, int NTC, int MAX_CHUNK = kMaxChunk>
__device__ __forceinline__ void hip_gu_row_pair_pass(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                                     const block_q8_1* __restrict__ sx, int xb, int n_items,
                                                     int lane, int col, float (&s_h)[MAX_CHUNK][32]) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TG>;
    constexpr int P = pow2_ceil(NTC);
    constexpr int kStride = 32 / P;
    constexpr int kBlocksPerSuper = KQ::qk / 32;

    float sg[P];
#pragma unroll
    for (int j = 0; j < P; ++j) sg[j] = 0.0f;

    for (int k = lane; k < n_items; k += 32) {
        const int kbx = k / KQ::ipb;
        const int iqs = KQ::step * (k % KQ::ipb);
        const typename KQ::W w = KQ::load(wg, kbx, iqs);
        const int x_base = kbx * kBlocksPerSuper;
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            sg[j] += KQ::apply(w, sx + j * xb + x_base, iqs);
        }
    }
    const float g_val = dpp_tsum<P>(sg, lane);

    float su[P];
#pragma unroll
    for (int j = 0; j < P; ++j) su[j] = 0.0f;

    for (int k = lane; k < n_items; k += 32) {
        const int kbx = k / KQ::ipb;
        const int iqs = KQ::step * (k % KQ::ipb);
        const typename KQ::W w = KQ::load(wu, kbx, iqs);
        const int x_base = kbx * kBlocksPerSuper;
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            su[j] += KQ::apply(w, sx + j * xb + x_base, iqs);
        }
    }
    const float u_val = dpp_tsum<P>(su, lane);

    if ((lane & (kStride - 1)) == 0) {
        const int tok = lane / kStride;
        if (tok < NTC) {
            s_h[tok][col] = (g_val / (1.0f + __expf(-g_val))) * u_val;
        }
    }
}

template <int TG, int MAX_CHUNK = kMaxChunk>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_gu_swiglu_kq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                            const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TG>;
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    extern __shared__ uint32_t sx_u32[];
    __shared__ float s_h[MAX_CHUNK][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int xb = static_cast<int>(L.n_embd >> 5);
    const int hb = static_cast<int>(L.n_ff >> 5);
    const int n_items = static_cast<int>((L.n_embd / KQ::qk) * KQ::ipb);
    const int words_per_tok = xb * 9;  // sizeof(block_q8_1) == 36 bytes == 9 uint32_t
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_u32);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += MAX_CHUNK) {
            const int rem = e1 - c0;
            const int cn = rem < MAX_CHUNK ? rem : MAX_CHUNK;

            // Cooperatively stage cn tokens of q8_1 activations into LDS.
            for (int j = 0; j < cn; ++j) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(ent_tok[c0 + j]) * xb);
                uint32_t* dst = sx_u32 + j * words_per_tok;
                for (int i = tid; i < words_per_tok; i += kThreads) {
                    dst[i] = src[i];
                }
            }
            __syncthreads();

            // 4 passes x 8 warps = 32 hidden columns [r0, r0 + 32).
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int col = p * kWarps + warp;
                const int r = r0 + col;
                const uint8_t* wg = blob + static_cast<size_t>(r) * L.gu_row;
                const uint8_t* wu = blob + L.up_off + static_cast<size_t>(r) * L.gu_row;
                if constexpr (MAX_CHUNK == 1) {
                    hip_gu_row_pair_pass<TG, 1, 1>(wg, wu, sx, xb, n_items, lane, col, s_h);
                } else {
                    switch (cn) {
                        case 1: hip_gu_row_pair_pass<TG, 1, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        case 2: hip_gu_row_pair_pass<TG, 2, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        case 3: hip_gu_row_pair_pass<TG, 3, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        case 4: hip_gu_row_pair_pass<TG, 4, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        case 5: hip_gu_row_pair_pass<TG, 5, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        case 6: hip_gu_row_pair_pass<TG, 6, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        case 7: hip_gu_row_pair_pass<TG, 7, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                        default: hip_gu_row_pair_pass<TG, 8, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_h); break;
                    }
                }
            }
            __syncthreads();

            // Each warp j < cn quantizes its 32 SwiGLU outputs directly into one block_q8_1.
            if (warp < cn) {
                hip_q8_1_store(s_h[warp][lane], hq + static_cast<size_t>(c0 + warp) * hb + blockIdx.x, lane);
            }
            __syncthreads();
        }
    }
}

template <int TD, int NTC>
__device__ __forceinline__ void hip_down_row_pass(const uint8_t* __restrict__ wrow, const block_q8_1* __restrict__ sh,
                                                  int hb, int n_items, int lane, int r, int n_embd, int c0,
                                                  const int32_t* __restrict__ ent_dst, float* __restrict__ out) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TD>;
    constexpr int P = pow2_ceil(NTC);
    constexpr int kStride = 32 / P;
    constexpr int kBlocksPerSuper = KQ::qk / 32;

    float s[P];
#pragma unroll
    for (int j = 0; j < P; ++j) s[j] = 0.0f;

    for (int k = lane; k < n_items; k += 32) {
        const int kbx = k / KQ::ipb;
        const int iqs = KQ::step * (k % KQ::ipb);
        const typename KQ::W w = KQ::load(wrow, kbx, iqs);
        const int x_base = kbx * kBlocksPerSuper;
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += KQ::apply(w, sh + j * hb + x_base, iqs);
        }
    }
    const float val = dpp_tsum<P>(s, lane);
    if ((lane & (kStride - 1)) == 0) {
        const int tok = lane / kStride;
        if (tok < NTC) {
            out[static_cast<size_t>(ent_dst[c0 + tok]) * static_cast<size_t>(n_embd) + r] = val;
        }
    }
}

// 16-lane sub-warp down pass for IQ4_XS (TD == 23) when n_items == 16 (n_ff == 512):
// 2 rows per wave32 (100% active lanes), 1-cycle intra-16-lane DPP transposed reduction (O=8,4,2,1), 0-ULP bit-exact.
template <int TD, int NTC>
__device__ __forceinline__ void hip_down_row_sub16_pass(const uint8_t* __restrict__ wrow,
                                                        const block_q8_1* __restrict__ sh, int hb, int t16,
                                                        int r, bool valid_r, int n_embd, int c0,
                                                        const int32_t* __restrict__ ent_dst,
                                                        float* __restrict__ out) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TD>;
    constexpr int P = pow2_ceil(NTC);
    constexpr int kStride = 16 / P;
    constexpr int kBlocksPerSuper = KQ::qk / 32;

    const int kbx = t16 / KQ::ipb;
    const int iqs = KQ::step * (t16 % KQ::ipb);
    const typename KQ::W w = KQ::load(wrow, kbx, iqs);
    const int x_base = kbx * kBlocksPerSuper;

    float s[P];
#pragma unroll
    for (int j = 0; j < P; ++j) s[j] = 0.0f;
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        s[j] += KQ::apply(w, sh + j * hb + x_base, iqs);
    }
    const float val = dpp_tsum<P, 8>(s, t16);
    if (valid_r && (t16 & (kStride - 1)) == 0) {
        const int tok = t16 / kStride;
        if (tok < NTC) {
            out[static_cast<size_t>(ent_dst[c0 + tok]) * static_cast<size_t>(n_embd) + r] = val;
        }
    }
}

template <int TD, int MAX_CHUNK = kMaxChunk>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_down_kq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                       const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TD>;
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    extern __shared__ uint32_t sh_u32[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_embd = static_cast<int>(L.n_embd);
    const int hb = static_cast<int>(L.n_ff >> 5);
    const int n_items = static_cast<int>((L.n_ff / KQ::qk) * KQ::ipb);
    const int words_per_tok = hb * 9;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sh_u32);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += MAX_CHUNK) {
            const int rem = e1 - c0;
            const int cn = rem < MAX_CHUNK ? rem : MAX_CHUNK;

            // Cooperatively stage cn tokens of hq into LDS (576 B for MAX_CHUNK=1, 4.5 KiB for MAX_CHUNK=8 at n_ff=512).
            const uint32_t* src_base = reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(c0) * hb);
            const int total_words = cn * words_per_tok;
            for (int i = tid; i < total_words; i += kThreads) {
                sh_u32[i] = src_base[i];
            }
            __syncthreads();

            if constexpr (TD == 23) {
                if (n_items == 16) {
                    const int sub_row = tid >> 4;  // 0..15 (2 rows per wave32)
                    const int t16 = tid & 15;      // 0..15 within 16-lane sub-warp
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int r = r0 + p * 16 + sub_row;
                        const bool valid_r = (r < n_embd);
                        const uint8_t* wrow = blob + L.down_off + static_cast<size_t>(valid_r ? r : 0) * L.d_row;
                        if constexpr (MAX_CHUNK == 1) {
                            hip_down_row_sub16_pass<TD, 1>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out);
                        } else {
                            switch (cn) {
                                case 1: hip_down_row_sub16_pass<TD, 1>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                case 2: hip_down_row_sub16_pass<TD, 2>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                case 3: hip_down_row_sub16_pass<TD, 3>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                case 4: hip_down_row_sub16_pass<TD, 4>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                case 5: hip_down_row_sub16_pass<TD, 5>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                case 6: hip_down_row_sub16_pass<TD, 6>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                case 7: hip_down_row_sub16_pass<TD, 7>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                                default: hip_down_row_sub16_pass<TD, 8>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, ent_dst, out); break;
                            }
                        }
                    }
                    __syncthreads();
                    continue;
                }
            }

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = r0 + p * kWarps + warp;
                if (r >= n_embd) break;
                const uint8_t* wrow = blob + L.down_off + static_cast<size_t>(r) * L.d_row;
                if constexpr (MAX_CHUNK == 1) {
                    hip_down_row_pass<TD, 1>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out);
                } else {
                    switch (cn) {
                        case 1: hip_down_row_pass<TD, 1>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        case 2: hip_down_row_pass<TD, 2>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        case 3: hip_down_row_pass<TD, 3>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        case 4: hip_down_row_pass<TD, 4>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        case 5: hip_down_row_pass<TD, 5>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        case 6: hip_down_row_pass<TD, 6>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        case 7: hip_down_row_pass<TD, 7>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                        default: hip_down_row_pass<TD, 8>(wrow, sh, hb, n_items, lane, r, n_embd, c0, ent_dst, out); break;
                    }
                }
            }
            __syncthreads();
        }
    }
}

bool kq_type_supported(int ty) noexcept {
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

bool kq_width_ok(int ty, int64_t width) noexcept {
    if (width <= 0 || width > 4096) return false;
    const int qk = (ty == 8) ? 32 : 256;
    if ((width % qk) != 0) return false;
    const int ipb = (ty == 8) ? 4 : (ty == 14) ? 32 : (ty == 23) ? 8 : 16;
    const int64_t n_items = (width / qk) * ipb;
    return n_items >= 32 && (n_items % 32) == 0;
}

bool kq_down_width_ok(int ty, int64_t width) noexcept {
    if (kq_width_ok(ty, width)) return true;
    // IQ4_XS (23) at n_ff == 512 has n_items == 16 -> 16-lane sub-warp down path (2 rows/wave32).
    return ty == 23 && width == 512;
}

}  // namespace

namespace {
int g_hip_native_moe_override = -1;
}

void hip_native_moe_set_enabled(int mode) noexcept {
    g_hip_native_moe_override = mode;
}

bool hip_native_moe_enabled() noexcept {
    if (g_hip_native_moe_override >= 0) return g_hip_native_moe_override != 0;
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HIP_NATIVE_MOE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool hip_moe_gu_swiglu_kq(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                          int64_t grid_groups, const void* x_q8_1, void* hq, void* stream) {
    if (L.act != 0 || L.had_block != 0 || L.tail_off != 0 || L.gu_nib || L.mixed_gu()) return false;
    if (!kq_type_supported(L.gu_type) || !kq_width_ok(L.gu_type, L.n_embd) || (L.n_ff % 32) != 0) return false;

    // At T == 1 (cap_entries <= cap_groups), use MAX_CHUNK=1 (2.375 KiB total LDS vs 19 KiB -> full RDNA2 CU residency,
    // still safely looping if any group has cn > 1).
    const bool t1 = (cap_entries <= cap_groups);
    const int cn_cap = t1 ? 1 : ((cap_entries < kMaxChunk) ? static_cast<int>(cap_entries) : kMaxChunk);
    const size_t sh_bytes = static_cast<size_t>(cn_cap) * static_cast<size_t>(L.n_embd >> 5) * sizeof(block_q8_1);
    const size_t s_h_bytes = sizeof(float) * static_cast<size_t>(t1 ? 1 : kMaxChunk) * 32u;
    // Keep total LDS <= 48 KiB so RDNA2 64 KiB LDS always accommodates the kernel cleanly.
    if (sh_bytes + s_h_bytes > 49152u) return false;

    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid(static_cast<unsigned>(L.n_ff / 32), static_cast<unsigned>(gy));
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* X = static_cast<const block_q8_1*>(x_q8_1);
    auto* HQ = static_cast<block_q8_1*>(hq);

    if (t1) {
        switch (L.gu_type) {
            case 8:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<8, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
                return true;
            case 12:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<12, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
                return true;
            case 13:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<13, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
                return true;
            case 14:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<14, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
                return true;
            case 23:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<23, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
                return true;
            default:
                return false;
        }
    }

    switch (L.gu_type) {
        case 8:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<8, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
            return true;
        case 12:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<12, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
            return true;
        case 13:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<13, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
            return true;
        case 14:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<14, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
            return true;
        case 23:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<23, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
            return true;
        default:
            return false;
    }
}

bool hip_moe_down_kq(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, int64_t cap_groups, int64_t cap_entries,
                     int64_t grid_groups, const void* hq, float* out, void* stream) {
    if (L.tail_off != 0) return false;
    if (!kq_type_supported(L.d_type) || !kq_down_width_ok(L.d_type, L.n_ff) || L.n_embd <= 0) return false;

    const bool t1 = (cap_entries <= cap_groups);
    const int cn_cap = t1 ? 1 : ((cap_entries < kMaxChunk) ? static_cast<int>(cap_entries) : kMaxChunk);
    const size_t sh_bytes = static_cast<size_t>(cn_cap) * static_cast<size_t>(L.n_ff >> 5) * sizeof(block_q8_1);
    if (sh_bytes > 49152u) return false;

    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid(static_cast<unsigned>((L.n_embd + 31) / 32), static_cast<unsigned>(gy));
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* HQ = static_cast<const block_q8_1*>(hq);

    if (t1) {
        switch (L.d_type) {
            case 8:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<8, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
                return true;
            case 12:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<12, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
                return true;
            case 13:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<13, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
                return true;
            case 14:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<14, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
                return true;
            case 23:
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<23, 1>), grid, dim3(kThreads), sh_bytes, s,
                                   grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
                return true;
            default:
                return false;
        }
    }

    switch (L.d_type) {
        case 8:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<8, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
            return true;
        case 12:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<12, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
            return true;
        case 13:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<13, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
            return true;
        case 14:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<14, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
            return true;
        case 23:
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<23, kMaxChunk>), grid, dim3(kThreads), sh_bytes, s,
                               grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out);
            return true;
        default:
            return false;
    }
}

}  // namespace strata::kernels
