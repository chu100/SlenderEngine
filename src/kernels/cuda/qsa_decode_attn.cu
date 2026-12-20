// src/kernels/cuda/qsa_decode_attn.cu - see include/slender/kernels/qsa_decode_attn.hpp.
#include "slender/kernels/qsa_decode_attn.hpp"
#include "slender/core/sm75_series.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/core/geometry.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/kernels/pdl.hpp"
#if !defined(__HIPCC__)
#define SLENDER_Q81_FASTMATH_DIV 1
#include "slender/kernels/q8_1_finite.hpp"
#endif
#if defined(SLENDER_HIP_GFX906)
#include "slender/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::kernels {
namespace {

constexpr int HD = 256;          // head_dim
static_assert(HD == slender::core::kCompiledGeometry.head_dim &&
              HD == slender::core::kQwen435BGeometry.head_dim,
              "qsa_decode_attn is compiled for head_dim == 256");
static_assert(slender::core::kCompiledGeometry.n_head / slender::core::kCompiledGeometry.n_head_kv == 12 &&
              slender::core::kQwen435BGeometry.n_head / slender::core::kQwen435BGeometry.n_head_kv == 8,
              "qsa_decode_attn instantiates G = 12 (Flash-Next) and G = 8 (Qwen4-35B-A3B)");

inline int qsa_group_size(const QsaShapes& s) {
    if (s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return 0;
    const int64_t g = s.n_head / s.n_head_kv;
    return (g == 12 || g == 8) ? (int) g : 0;
}
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(base));
#else
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
#endif
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    const uint16_t sbits = __ldg((value ? p.v_scale : p.k_scale) + row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP);
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes));
#else
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
#endif
    const float sc = __half2float(__ushort_as_half(sbits));
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
__device__ __forceinline__ __half ue4m3_to_f16_fast(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : (uint32_t) x;
#if __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short) u));
    return __ushort_as_half((uint16_t) (h2 & 0xFFFFu));
#else
    const uint32_t e = (u >> 3) & 0xFu;
    const uint32_t m = u & 0x7u;
    const float norm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    const float sub = (float) m * 0.001953125f;
    return __float2half_rn(e == 0u ? sub : norm);
#endif
}

__device__ __forceinline__ __half2 e2m1x2_to_f16x2_fast(uint32_t u8) {
    const uint32_t sel = ((u8 & 0x07u) << 4) | ((u8 & 0x70u) << 8);
    uint32_t h = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    h |= ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
    return *reinterpret_cast<const __half2*>(&h);
}
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
typedef _Float16 hip_f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float hip_fdot2_decode(hip_f16x2_t a, hip_f16x2_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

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

__device__ __forceinline__ hip_f16x2_t e2m1x2_to_f16x2_hip(uint32_t u8) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t sel = ((u8 & 0x07u) << 8) | ((u8 & 0x70u) << 20);
    uint32_t h = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    h |= ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
    hip_f16x2_t out;
    __builtin_memcpy(&out, &h, 4);
    return out;
#else
    return hip_f16x2_t{static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8(u8 & 0x0Fu))),
                       static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8((u8 >> 4) & 0x0Fu)))};
#endif
}

__device__ __forceinline__ _Float16 e2m1_to_f16_hip(uint32_t nib) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t h = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, (nib & 7u) << 8) | ((nib & 8u) << 12);
    const uint16_t bits = static_cast<uint16_t>(h);
    _Float16 out;
    __builtin_memcpy(&out, &bits, 2);
    return out;
#else
    return static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8(nib & 0x0Fu)));
#endif
}
#endif

__device__ __forceinline__ void load8_nvfp4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const Nvfp4KvRow* r = reinterpret_cast<const Nvfp4KvRow*>(
        (value ? p.v_nvfp4 : p.k_nvfp4) + row * (long long) sizeof(Nvfp4KvRow));
    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(r->qs + (d0 >> 1)));
    const uint8_t d_byte = __ldg(&r->d[d0 >> 4]);
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    // Every (E2M1 * UE4M3) product fits in 6 significand bits and [2^-10, 2688], so __hmul2 is 0-ULP exact in FP16.
    const __half2 sc_h2 = __half2half2(ue4m3_to_f16_fast(d_byte));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 v2 = __hmul2(e2m1x2_to_f16x2_fast((w >> (8 * j)) & 0xFFu), sc_h2);
        const float2 f = __half22float2(v2);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    const _Float16 sc = ue4m3_to_f16_hip(d_byte);
    const hip_f16x2_t sc2 = hip_f16x2_t{sc, sc};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const hip_f16x2_t v2 = e2m1x2_to_f16x2_hip((w >> (8 * j)) & 0xFFu) * sc2;
        out[2 * j] = static_cast<float>(v2[0]);
        out[2 * j + 1] = static_cast<float>(v2[1]);
    }
#else
    const float sc = 0.5f * nvfp4_ue4m3_to_f32(d_byte);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        out[k] = (float) nvfp4_e2m1_x2_i8((w >> (4 * k)) & 15u) * sc;
#endif
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 4) load8_nvfp4(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
__device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int G, int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* __restrict__ part_acc, float* __restrict__ part_m,
                                                float* __restrict__ part_l, int n_chunks, int cap,
                                                long long scratch_stride,
                                                const int32_t* __restrict__ phys_slots = nullptr) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    if (phys_slots != nullptr) phys_slots += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            if (phys_slots != nullptr) {
                const int32_t base_row = __ldg(phys_slots + c0 + t);
                if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
            } else {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
                // (score -FLT_MAX, weight 0) instead of being read from before the pool.
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (SLENDER_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[srow[c] * HD + t] * sc;
        } else if constexpr (KV_MODE == 4) {   // native NVFP4 (kv_nvfp4.hpp, unrotated)
            const Nvfp4KvRow* r = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + srow[c] * (long long) sizeof(Nvfp4KvRow));
            const uint8_t byte = __ldg(&r->qs[t >> 1]);
            const uint8_t d_byte = __ldg(&r->d[t >> 4]);
            const uint32_t nib = (t & 1) ? (uint32_t) (byte >> 4) : (uint32_t) (byte & 0x0Fu);
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
            const uint32_t h16 = __byte_perm(0x3E3C3800u, 0x46444240u, (nib & 7u) << 4) | ((nib & 8u) << 12);
            v = __half2float(__hmul(__ushort_as_half((uint16_t) h16), ue4m3_to_f16_fast(d_byte)));
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
            v = static_cast<float>(e2m1_to_f16_hip(nib) * ue4m3_to_f16_hip(d_byte));
#else
            v = (float) nvfp4_e2m1_x2_i8(nib) * (0.5f * nvfp4_ue4m3_to_f32(d_byte));
#endif
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int G, int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0,
                                                             const int32_t* __restrict__ phys_slots = nullptr) {
    attn_chunk_body<G, KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                    part_acc, part_m, part_l, n_chunks, cap,
                                                                    scratch_stride, phys_slots);
}

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int G, int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* __restrict__ q, QsaAttnSlotPools ps,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<G, KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                         part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int G, int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* __restrict__ q, QsaAttnPoolsRows rows,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m,
                                                                  float* __restrict__ part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<G, KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                     part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  SLENDER_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
template <int G>
__global__ void __launch_bounds__(THREADS) attn_chunk_q8_v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale, float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m, float* __restrict__ part_l,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0,
                                                                   const int32_t* __restrict__ phys_slots = nullptr) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    if (phys_slots != nullptr) phys_slots += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // stored with the gfx906 swizzle (the two float4 halves of lanes with bit 2 swapped): fewer conflicts on the one read
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][d ^ ((d >> 3) & 4)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            if (phys_slots != nullptr) {
                const int32_t base_row = __ldg(phys_slots + c0 + t);
                if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
            } else {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        const float v = (float) p.v_q[srow[c] * HD + t] * sc;
        static_assert(G % 4 == 0, "G must be a multiple of 4");
        const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
        for (int q4 = 0; q4 < G / 4; ++q4) {
            const float4 pq = p4[q4];
            acc[4 * q4 + 0] = fmaf(pq.x, v, acc[4 * q4 + 0]);
            acc[4 * q4 + 1] = fmaf(pq.y, v, acc[4 * q4 + 1]);
            acc[4 * q4 + 2] = fmaf(pq.z, v, acc[4 * q4 + 2]);
            acc[4 * q4 + 3] = fmaf(pq.w, v, acc[4 * q4 + 3]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
bool attn_v3_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("SLENDER_ATTN_V3"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && slender::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with SLENDER_SM75_PERF=1
    }
    return on[dev] > 0;
}
#endif

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSLENDER_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for SLENDER_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(SLENDER_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(SLENDER_HIP_GFX906)
#define SLENDER_ATTN_PRE75_BUILT 1
#endif
#if defined(SLENDER_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + d] * sc;
    } else if constexpr (KV_MODE == 4) {   // native NVFP4 (kv_nvfp4.hpp, unrotated)
        const Nvfp4KvRow* r = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + row * (long long) sizeof(Nvfp4KvRow));
        const uint8_t byte = __ldg(&r->qs[d >> 1]);
        const uint8_t d_byte = __ldg(&r->d[d >> 4]);
        const uint32_t nib = (d & 1) ? (uint32_t) (byte >> 4) : (uint32_t) (byte & 0x0Fu);
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
        const uint32_t h16 = __byte_perm(0x3E3C3800u, 0x46444240u, (nib & 7u) << 4) | ((nib & 8u) << 12);
        return __half2float(__hmul(__ushort_as_half((uint16_t) h16), ue4m3_to_f16_fast(d_byte)));
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
        return static_cast<float>(e2m1_to_f16_hip(nib) * ue4m3_to_f16_hip(d_byte));
#else
        return (float) nvfp4_e2m1_x2_i8(nib) * (0.5f * nvfp4_ue4m3_to_f32(d_byte));
#endif
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int G, int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0,
                                                             const int32_t* __restrict__ phys_slots = nullptr) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    if (phys_slots != nullptr) phys_slots += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    hip_f16x2_t (*const spt_h2)[G] = reinterpret_cast<hip_f16x2_t (*)[G]>(&sq[0][0] + CHUNK * G);
    static_assert((CHUNK + CHUNK / 2) * G <= G * HD, "spt + spt_h2 must fit in sq");
#endif
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            if (phys_slots != nullptr) {
                const int32_t base_row = __ldg(phys_slots + c0 + t);
                if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
            } else {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
                // (score -FLT_MAX, weight 0) instead of being read from before the pool.
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
            if constexpr (KV_MODE == 4) {
                hip_f16x2_t kh[NC][4];
                float ksc[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.k_nvfp4 + srow[cc[j]] * (long long) sizeof(Nvfp4KvRow));
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                    ksc[j] = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                    kh[j][0] = e2m1x2_to_f16x2_hip(w & 0xFFu);
                    kh[j][1] = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                    kh[j][2] = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                    kh[j][3] = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
                }
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    const hip_f16x2_t qh0 = {static_cast<_Float16>(qa.x), static_cast<_Float16>(qa.y)};
                    const hip_f16x2_t qh1 = {static_cast<_Float16>(qa.z), static_cast<_Float16>(qa.w)};
                    const hip_f16x2_t qh2 = {static_cast<_Float16>(qb.x), static_cast<_Float16>(qb.y)};
                    const hip_f16x2_t qh3 = {static_cast<_Float16>(qb.z), static_cast<_Float16>(qb.w)};
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        float s = hip_fdot2_decode(qh0, kh[j][0], 0.0f);
                        s = hip_fdot2_decode(qh1, kh[j][1], s);
                        s = hip_fdot2_decode(qh2, kh[j][2], s);
                        s = hip_fdot2_decode(qh3, kh[j][3], s);
                        pp[j][h] = s * ksc[j];
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<DPP_>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else
#endif
            {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
                if constexpr (KV_MODE == 4) {
                    const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.k_nvfp4 + srow[c] * (long long) sizeof(Nvfp4KvRow));
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                    const float ksc = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                    const hip_f16x2_t kh0 = e2m1x2_to_f16x2_hip(w & 0xFFu);
                    const hip_f16x2_t kh1 = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                    const hip_f16x2_t kh2 = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                    const hip_f16x2_t kh3 = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        float s = hip_fdot2_decode(hip_f16x2_t{static_cast<_Float16>(qa.x), static_cast<_Float16>(qa.y)}, kh0, 0.0f);
                        s = hip_fdot2_decode(hip_f16x2_t{static_cast<_Float16>(qa.z), static_cast<_Float16>(qa.w)}, kh1, s);
                        s = hip_fdot2_decode(hip_f16x2_t{static_cast<_Float16>(qb.x), static_cast<_Float16>(qb.y)}, kh2, s);
                        s = hip_fdot2_decode(hip_f16x2_t{static_cast<_Float16>(qb.z), static_cast<_Float16>(qb.w)}, kh3, s);
                        part[h] = s * ksc;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<DPP_>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                } else
#endif
                {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
        if constexpr (KV_MODE == 4) {
            const float ea_peer = shfl_x<DPP_, 1>(ea);
            const float eb_peer = shfl_x<DPP_, 1>(eb);
            if ((lane & 1) == 0) {
                spt_h2[lane >> 1][h] = hip_f16x2_t{static_cast<_Float16>(ea), static_cast<_Float16>(ea_peer)};
                spt_h2[(lane >> 1) + 16][h] = hip_f16x2_t{static_cast<_Float16>(eb), static_cast<_Float16>(eb_peer)};
            }
        }
#endif
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        static_assert(G % 4 == 0, "G must be a multiple of 4");
        const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
#pragma unroll
        for (int q4 = 0; q4 < G / 4; ++q4) {
            const float4 wq = w4[q4];
            acc[4 * q4 + 0] = fmaf(wq.x, v, acc[4 * q4 + 0]);
            acc[4 * q4 + 1] = fmaf(wq.y, v, acc[4 * q4 + 1]);
            acc[4 * q4 + 2] = fmaf(wq.z, v, acc[4 * q4 + 2]);
            acc[4 * q4 + 3] = fmaf(wq.w, v, acc[4 * q4 + 3]);
        }
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if constexpr (KV_MODE == 4) {
        const uint32_t nib_shift = static_cast<uint32_t>(t & 1) << 2;
        const int qs_byte_idx = t >> 1;
        const int d_grp_idx = t >> 4;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const Nvfp4KvRow* vr0 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r0 * (long long) sizeof(Nvfp4KvRow));
            const Nvfp4KvRow* vr1 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r1 * (long long) sizeof(Nvfp4KvRow));
            const Nvfp4KvRow* vr2 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r2 * (long long) sizeof(Nvfp4KvRow));
            const Nvfp4KvRow* vr3 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r3 * (long long) sizeof(Nvfp4KvRow));
            const uint8_t b0 = __ldg(&vr0->qs[qs_byte_idx]);
            const uint8_t b1 = __ldg(&vr1->qs[qs_byte_idx]);
            const uint8_t b2 = __ldg(&vr2->qs[qs_byte_idx]);
            const uint8_t b3 = __ldg(&vr3->qs[qs_byte_idx]);
            const uint8_t d0 = __ldg(&vr0->d[d_grp_idx]);
            const uint8_t d1 = __ldg(&vr1->d[d_grp_idx]);
            const uint8_t d2 = __ldg(&vr2->d[d_grp_idx]);
            const uint8_t d3 = __ldg(&vr3->d[d_grp_idx]);
            const uint32_t pair01 = ((static_cast<uint32_t>(b0) >> nib_shift) & 0x0Fu) |
                                    (((static_cast<uint32_t>(b1) >> nib_shift) & 0x0Fu) << 4);
            const uint32_t pair23 = ((static_cast<uint32_t>(b2) >> nib_shift) & 0x0Fu) |
                                    (((static_cast<uint32_t>(b3) >> nib_shift) & 0x0Fu) << 4);
            const hip_f16x2_t vh01 = e2m1x2_to_f16x2_hip(pair01) *
                                     hip_f16x2_t{ue4m3_to_f16_hip(d0), ue4m3_to_f16_hip(d1)};
            const hip_f16x2_t vh23 = e2m1x2_to_f16x2_hip(pair23) *
                                     hip_f16x2_t{ue4m3_to_f16_hip(d2), ue4m3_to_f16_hip(d3)};
            const hip_f16x2_t* p01 = spt_h2[c >> 1];
            const hip_f16x2_t* p23 = spt_h2[(c >> 1) + 1];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                float a = hip_fdot2_decode(p01[h], vh01, acc[h]);
                acc[h] = hip_fdot2_decode(p23[h], vh23, a);
            }
        }
    } else
#endif
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
// Pillar A07: 4-head butterfly reduce-scatter using 1-cycle RDNA2/3/4 DPP + permlanex16 (zero ds_bpermute,
// 0-ULP identical pairing order xor 16, 8, 4, 2, 1 to warp_sum). Lanes 0, 8, 16, 24 hold heads 0, 1, 2, 3.
__device__ __forceinline__ float reduce4_hip(const float (&part)[4], int lane) {
    const bool hi16 = (lane & 16) != 0;
    float r2_0 = (hi16 ? part[2] : part[0]) + shfl_x<true, 16>(hi16 ? part[0] : part[2]);
    float r2_1 = (hi16 ? part[3] : part[1]) + shfl_x<true, 16>(hi16 ? part[1] : part[3]);
    const bool hi8 = (lane & 8) != 0;
    float r = (hi8 ? r2_1 : r2_0) + shfl_x<true, 8>(hi8 ? r2_0 : r2_1);
    r += shfl_x<true, 4>(r);
    r += shfl_x<true, 2>(r);
    r += shfl_x<true, 1>(r);
    return r;
}

// Pillar A07: Coalesced NC=4 (<= 64 VGPRs, 0 B scratch spills) lossless 2-term fdot2 Q*K + 0-ULP v_perm_b32 FP32 P*V
// NVFP4 decode attention for all wave32 RDNA2/3/4 HIP GPUs (gfx103x / gfx11xx / gfx120x).
// Splits Q -> (q_hi, q_lo) in FP16x2 ONCE into LDS (22-bit mantissa -> ~1e-6 vs FP64, 100% lossless!), processes
// 4 heads at a time with NC=4 cells via reduce4_hip (keeping peak VGPRs <= 64 for both G=8 and G=12), and uses
// 4-cell batched v_perm_b32 E2M1*UE4M3 (0-ULP exact in FP16) + FP32 float4 P*V accumulation.
template <int G>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_nvfp4_hip_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap = 0, long long scratch_stride = 0,
    const int32_t* __restrict__ phys_slots = nullptr) {
    static_assert(G == 8 || G == 12, "G must be 8 or 12");
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    if (phys_slots != nullptr) phys_slots += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    __shared__ __align__(16) hip_f16x2_t sq_hi[G][HD / 2];   // G=8: 4 KB, G=12: 6 KB
    __shared__ __align__(16) hip_f16x2_t sq_lo[G][HD / 2];   // G=8: 4 KB, G=12: 6 KB
    __shared__ float sp[G][CHUNK];                           // G=8: 2 KB, G=12: 3 KB
    __shared__ long long srow[CHUNK];                        // 512 B
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq_hi[0][0]);
    static_assert(CHUNK * G <= G * (HD / 2), "spt must fit in sq_hi");

    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }

    const float2* q2 = reinterpret_cast<const float2*>(q + (size_t) (kvh * G) * HD);
    for (int i = t; i < G * (HD / 2); i += THREADS) {
        const float2 qv = __ldg(q2 + i);
        const _Float16 hx = static_cast<_Float16>(qv.x);
        const _Float16 hy = static_cast<_Float16>(qv.y);
        const _Float16 lx = static_cast<_Float16>(qv.x - static_cast<float>(hx));
        const _Float16 ly = static_cast<_Float16>(qv.y - static_cast<float>(hy));
        const int h = i / (HD / 2), d2 = i % (HD / 2);
        sq_hi[h][d2] = hip_f16x2_t{hx, hy};
        sq_lo[h][d2] = hip_f16x2_t{lx, ly};
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            if (phys_slots != nullptr) {
                const int32_t base_row = __ldg(phys_slots + c0 + t);
                if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
            } else {
                const int cell = __ldg(ids + c0 + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();

    // Phase 1: Coalesced NC=4 lossless 2-term fdot2 Q*K scoring via v_perm_b32 + reduce4_hip.
    constexpr int NC = 4;
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            hip_f16x2_t kh[NC][4];
            float ksc[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.k_nvfp4 + srow[cc[j]] * (long long) sizeof(Nvfp4KvRow));
                const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                ksc[j] = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                kh[j][0] = e2m1x2_to_f16x2_hip(w & 0xFFu);
                kh[j][1] = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                kh[j][2] = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                kh[j][3] = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
            }
#pragma unroll
            for (int h0 = 0; h0 < G; h0 += 4) {
                float pp[NC][4];
#pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    float s_acc[NC];
                    {
                        const uint4 qraw = *reinterpret_cast<const uint4*>(&sq_hi[h0 + hh][lane * 4]);
                        hip_f16x2_t qh[4];
                        __builtin_memcpy(qh, &qraw, sizeof(qh));
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            float s = hip_fdot2_decode(qh[0], kh[j][0], 0.0f);
                            s = hip_fdot2_decode(qh[1], kh[j][1], s);
                            s = hip_fdot2_decode(qh[2], kh[j][2], s);
                            s_acc[j] = hip_fdot2_decode(qh[3], kh[j][3], s);
                        }
                    }
                    {
                        const uint4 qraw = *reinterpret_cast<const uint4*>(&sq_lo[h0 + hh][lane * 4]);
                        hip_f16x2_t ql[4];
                        __builtin_memcpy(ql, &qraw, sizeof(ql));
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            float s = hip_fdot2_decode(ql[0], kh[j][0], s_acc[j]);
                            s = hip_fdot2_decode(ql[1], kh[j][1], s);
                            s = hip_fdot2_decode(ql[2], kh[j][2], s);
                            s = hip_fdot2_decode(ql[3], kh[j][3], s);
                            pp[j][hh] = s * ksc[j];
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float sj = reduce4_hip(pp[j], lane);
                    if ((lane & 7) == 0) sp[h0 + (lane >> 3)][cc[j]] = sj * scale;
                }
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.k_nvfp4 + srow[c] * (long long) sizeof(Nvfp4KvRow));
                const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                const float ksc = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                const hip_f16x2_t kh0 = e2m1x2_to_f16x2_hip(w & 0xFFu);
                const hip_f16x2_t kh1 = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                const hip_f16x2_t kh2 = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                const hip_f16x2_t kh3 = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
#pragma unroll
                for (int h0 = 0; h0 < G; h0 += 4) {
                    float part[4];
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        const uint4 qhi_r = *reinterpret_cast<const uint4*>(&sq_hi[h0 + hh][lane * 4]);
                        const uint4 qlo_r = *reinterpret_cast<const uint4*>(&sq_lo[h0 + hh][lane * 4]);
                        hip_f16x2_t qh[4], ql[4];
                        __builtin_memcpy(qh, &qhi_r, sizeof(qh));
                        __builtin_memcpy(ql, &qlo_r, sizeof(ql));
                        float s = hip_fdot2_decode(qh[0], kh0, 0.0f);
                        s = hip_fdot2_decode(qh[1], kh1, s);
                        s = hip_fdot2_decode(qh[2], kh2, s);
                        s = hip_fdot2_decode(qh[3], kh3, s);
                        s = hip_fdot2_decode(ql[0], kh0, s);
                        s = hip_fdot2_decode(ql[1], kh1, s);
                        s = hip_fdot2_decode(ql[2], kh2, s);
                        s = hip_fdot2_decode(ql[3], kh3, s);
                        part[hh] = s * ksc;
                    }
                    const float s = reduce4_hip(part, lane);
                    if ((lane & 7) == 0) sp[h0 + (lane >> 3)][c] = s * scale;
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Per-head chunk max and exp-sum (DPP warp reductions, full FP32 weights in spt).
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<true>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<true>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();

    // Phase 3: Coalesced 4-cell batched v_perm_b32 (0-ULP FP16 E2M1*UE4M3) + exact FP32 float4 P*V.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const auto fold = [&](int c, float v) {
        const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
#pragma unroll
        for (int q4 = 0; q4 < G / 4; ++q4) {
            const float4 wq = w4[q4];
            acc[4 * q4 + 0] = fmaf(wq.x, v, acc[4 * q4 + 0]);
            acc[4 * q4 + 1] = fmaf(wq.y, v, acc[4 * q4 + 1]);
            acc[4 * q4 + 2] = fmaf(wq.z, v, acc[4 * q4 + 2]);
            acc[4 * q4 + 3] = fmaf(wq.w, v, acc[4 * q4 + 3]);
        }
    };
    const uint32_t nib_shift = static_cast<uint32_t>(t & 1) << 2;
    const int qs_byte_idx = t >> 1;
    const int d_grp_idx = t >> 4;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const Nvfp4KvRow* vr0 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r0 * (long long) sizeof(Nvfp4KvRow));
        const Nvfp4KvRow* vr1 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r1 * (long long) sizeof(Nvfp4KvRow));
        const Nvfp4KvRow* vr2 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r2 * (long long) sizeof(Nvfp4KvRow));
        const Nvfp4KvRow* vr3 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r3 * (long long) sizeof(Nvfp4KvRow));
        const uint8_t b0 = __ldg(&vr0->qs[qs_byte_idx]);
        const uint8_t b1 = __ldg(&vr1->qs[qs_byte_idx]);
        const uint8_t b2 = __ldg(&vr2->qs[qs_byte_idx]);
        const uint8_t b3 = __ldg(&vr3->qs[qs_byte_idx]);
        const uint8_t d0 = __ldg(&vr0->d[d_grp_idx]);
        const uint8_t d1 = __ldg(&vr1->d[d_grp_idx]);
        const uint8_t d2 = __ldg(&vr2->d[d_grp_idx]);
        const uint8_t d3 = __ldg(&vr3->d[d_grp_idx]);
        const uint32_t pair01 = ((static_cast<uint32_t>(b0) >> nib_shift) & 0x0Fu) |
                                (((static_cast<uint32_t>(b1) >> nib_shift) & 0x0Fu) << 4);
        const uint32_t pair23 = ((static_cast<uint32_t>(b2) >> nib_shift) & 0x0Fu) |
                                (((static_cast<uint32_t>(b3) >> nib_shift) & 0x0Fu) << 4);
        const hip_f16x2_t vh01 = e2m1x2_to_f16x2_hip(pair01) *
                                 hip_f16x2_t{ue4m3_to_f16_hip(d0), ue4m3_to_f16_hip(d1)};
        const hip_f16x2_t vh23 = e2m1x2_to_f16x2_hip(pair23) *
                                 hip_f16x2_t{ue4m3_to_f16_hip(d2), ue4m3_to_f16_hip(d3)};
        fold(c + 0, static_cast<float>(vh01[0]));
        fold(c + 1, static_cast<float>(vh01[1]));
        fold(c + 2, static_cast<float>(vh23[0]));
        fold(c + 3, static_cast<float>(vh23[1]));
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1<4>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// Pillar A07: Shared-KV multi-query QSA decode attention chunk kernel for HIP wave32 (T = 2..8).
// Reads every shared K and V cell from HBM ONCE across all NQ queries (6x fewer KV reads on DFlash2!),
// using lossless 2-term fdot2 Q*K + 0-ULP v_perm_b32 FP32 P*V for KV_MODE == 4 and 1-cycle DPP reductions.
template <int G, int KV_MODE, int CH_SZ, int NQ>
__global__ void __launch_bounds__(THREADS, 1) attn_chunk_shared_hip_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride, const int32_t* __restrict__ phys_slots) {
    static_assert(CH_SZ == 32 || CH_SZ == 64, "CH_SZ must be 32 or 64");
    static_assert(G == 8 || G == 12, "G must be 8 or 12");
    static_assert(NQ >= 2 && NQ <= 8, "NQ must be 2..8");
    static_assert(NQ <= 6 || G <= 8, "NQ 7..8 requires G <= 8");
    static_assert(KV_MODE == 0 || KV_MODE == 1 || KV_MODE == 4, "shared-KV kernel supports fp16 (0), int8 (1), and nvfp4 (4)");

    constexpr int kSmemUWords = (G * HD > CH_SZ * NQ * G) ? (G * HD) : (CH_SZ * NQ * G);
    __shared__ __align__(16) uint32_t smem_u_raw[kSmemUWords];
    float (*const sq)[HD] = reinterpret_cast<float (*)[HD]>(smem_u_raw);
    hip_f16x2_t (*const sq_hi)[HD / 2] = reinterpret_cast<hip_f16x2_t (*)[HD / 2]>(smem_u_raw);
    hip_f16x2_t (*const sq_lo)[HD / 2] = reinterpret_cast<hip_f16x2_t (*)[HD / 2]>(smem_u_raw + G * (HD / 2));
    float (*const spt)[NQ][G] = reinterpret_cast<float (*)[NQ][G]>(smem_u_raw);
    __shared__ float sp[NQ][G][CH_SZ];
    __shared__ long long srow[CH_SZ];
    __shared__ uint32_t smask[CH_SZ];
    __shared__ long long srow_ov[NQ];
    __shared__ uint32_t smask_ov[NQ];
    __shared__ float sp_ov[NQ][G][NQ];
    __shared__ __align__(16) float spt_ov[NQ][NQ][G];
    __shared__ int s_pos0;
    __shared__ int s_w[NQ];
    __shared__ int s_sink[NQ];
    __shared__ int s_drop[NQ];
    __shared__ int s_is_short[NQ];
    __shared__ int s_shared_ok;
    __shared__ int s_n_act_max;
    __shared__ int s_n_here;
    __shared__ int s_n_ov;

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int c0 = chunk * CH_SZ;
    const int slot = kvh * n_chunks + chunk;

    if (t == 0) {
        const int pos0 = __ldg(steps + kStepPos);
        const int n_kv0 = __ldg(steps + kStepNKv);
        const int w0 = __ldg(steps + kStepWidth);
        bool ok = (pos0 >= 0) && (n_kv0 == pos0 + 1) && (w0 > 0) && (w0 <= cap);
        int w_max = w0;
        s_pos0 = pos0;
        s_w[0] = w0;
        s_sink[0] = w0;
        s_drop[0] = 0;
        s_is_short[0] = (n_kv0 <= w0) ? 1 : 0;
#pragma unroll
        for (int qi = 1; qi < NQ; ++qi) {
            const int32_t* stq = steps + qi * kStepCount;
            const int pos_q = __ldg(stq + kStepPos);
            const int n_kv_q = __ldg(stq + kStepNKv);
            const int w_q = __ldg(stq + kStepWidth);
            s_w[qi] = w_q;
            if (w_q > w_max) w_max = w_q;
            if (pos_q != pos0 + qi || n_kv_q != pos_q + 1 || w_q <= 0 || w_q > cap) ok = false;
            if (n_kv_q <= w_q) {
                if (n_kv_q != w_q || n_kv0 != w0) ok = false;
                s_is_short[qi] = 1;
                s_sink[qi] = w0;
                s_drop[qi] = 0;
            } else {
                const int n_new = qi;
                if (n_new > w_q) ok = false;
                const int keep = w_q - n_new;
                if (w0 < keep) ok = false;
                const int drop = w0 - keep;
                const int sink = keep < 64 ? keep : 64;
                s_is_short[qi] = 0;
                s_sink[qi] = sink;
                s_drop[qi] = drop;
            }
        }
        if (s_w[NQ - 1] < NQ - 1) ok = false;
        s_shared_ok = ok ? 1 : 0;
        const int n_act_max = (w_max > 0) ? min(n_chunks, (w_max - 1) / CH_SZ + 1) : 0;
        s_n_act_max = n_act_max;
        const int u_total = w0 + (NQ - 1);
        const int rem = u_total - c0;
        s_n_here = rem > 0 ? min(CH_SZ, rem) : 0;
        const int limit = n_act_max * CH_SZ;
        s_n_ov = (chunk == n_act_max - 1 && u_total > limit) ? min(NQ - 1, u_total - limit) : 0;
    }
    __syncthreads();

    if (!s_shared_ok) {
        // Non-contiguous or non-standard steps: fall back per-query on-device to preserve exactness.
#pragma unroll 1
        for (int qi = 0; qi < NQ; ++qi) {
            const int n_ids_q = __ldg(steps + qi * kStepCount + kStepWidth);
            const int n_here_q = min(CH_SZ, n_ids_q - c0);
            if (n_here_q <= 0) {
                if (t < G) {
                    part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = -FLT_MAX;
                    part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = 0.0f;
                }
                __syncthreads();
                continue;
            }
            const float* q_qi = q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
            if constexpr (KV_MODE == 4) {
                const float2* q2 = reinterpret_cast<const float2*>(q_qi);
                for (int i = t; i < G * (HD / 2); i += THREADS) {
                    const float2 qv = __ldg(q2 + i);
                    const _Float16 hx = static_cast<_Float16>(qv.x);
                    const _Float16 hy = static_cast<_Float16>(qv.y);
                    const int h = i / (HD / 2), d2 = i % (HD / 2);
                    sq_hi[h][d2] = hip_f16x2_t{hx, hy};
                    sq_lo[h][d2] = hip_f16x2_t{static_cast<_Float16>(qv.x - static_cast<float>(hx)),
                                               static_cast<_Float16>(qv.y - static_cast<float>(hy))};
                }
            } else {
                const float4* q4 = reinterpret_cast<const float4*>(q_qi);
                for (int i4 = t; i4 < G * (HD / 4); i4 += THREADS) {
                    const int h = i4 / (HD / 4);
                    const int d = (i4 % (HD / 4)) * 4;
                    *reinterpret_cast<float4*>(&sq[h][d]) = __ldg(q4 + i4);
                }
            }
            if (t < CH_SZ) {
                long long r = -1;
                if (t < n_here_q) {
                    if (phys_slots != nullptr) {
                        const int32_t base_row = __ldg(phys_slots + (size_t) qi * (size_t) cap + c0 + t);
                        if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
                    } else {
                        const int cell = __ldg(ids + (size_t) qi * (size_t) cap + c0 + t);
                        const long long page = (long long) __ldg(p.page_table + cell / page_size);
                        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                    }
                }
                srow[t] = r;
            }
            __syncthreads();
            for (int c = warp; c < CH_SZ; c += WARPS) {
                if (c >= n_here_q || srow[c] < 0) {
                    if (lane < G) sp[0][lane][c] = -FLT_MAX;
                    continue;
                }
                if constexpr (KV_MODE == 4) {
                    const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.k_nvfp4 + srow[c] * (long long) sizeof(Nvfp4KvRow));
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                    const float ksc = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                    const hip_f16x2_t kh0 = e2m1x2_to_f16x2_hip(w & 0xFFu);
                    const hip_f16x2_t kh1 = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                    const hip_f16x2_t kh2 = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                    const hip_f16x2_t kh3 = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
#pragma unroll
                    for (int h0 = 0; h0 < G; h0 += 4) {
                        float part[4];
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            const uint4 qhi_r = *reinterpret_cast<const uint4*>(&sq_hi[h0 + hh][lane * 4]);
                            const uint4 qlo_r = *reinterpret_cast<const uint4*>(&sq_lo[h0 + hh][lane * 4]);
                            hip_f16x2_t qh[4], ql[4];
                            __builtin_memcpy(qh, &qhi_r, sizeof(qh));
                            __builtin_memcpy(ql, &qlo_r, sizeof(ql));
                            float s = hip_fdot2_decode(qh[0], kh0, 0.0f);
                            s = hip_fdot2_decode(qh[1], kh1, s);
                            s = hip_fdot2_decode(qh[2], kh2, s);
                            s = hip_fdot2_decode(qh[3], kh3, s);
                            s = hip_fdot2_decode(ql[0], kh0, s);
                            s = hip_fdot2_decode(ql[1], kh1, s);
                            s = hip_fdot2_decode(ql[2], kh2, s);
                            s = hip_fdot2_decode(ql[3], kh3, s);
                            part[hh] = s * ksc;
                        }
                        const float sv = reduce4_hip(part, lane);
                        if ((lane & 7) == 0) sp[0][h0 + (lane >> 3)][c] = sv * scale;
                    }
                } else {
                    float k8[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
                    for (int h0 = 0; h0 < G; h0 += 4) {
                        float part[4];
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + hh][lane * 8]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + hh][lane * 8 + 4]);
                            part[hh] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                       k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
                        const float sv = reduce4_hip(part, lane);
                        if ((lane & 7) == 0) sp[0][h0 + (lane >> 3)][c] = sv * scale;
                    }
                }
            }
            __syncthreads();
            for (int h = warp; h < G; h += WARPS) {
                if constexpr (CH_SZ == 32) {
                    const float a = sp[0][h][lane];
                    const float m = warp_max_x<true>(a);
                    const float ea = (lane < n_here_q && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
                    spt[lane][0][h] = ea;
                    const float l = warp_sum_x<true>(ea);
                    if (lane == 0) {
                        part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                        part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
                    }
                } else {
                    const float a = sp[0][h][lane], b = sp[0][h][lane + 32];
                    const float m = warp_max_x<true>(fmaxf(a, b));
                    const float ea = (lane < n_here_q && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
                    const float eb = (lane + 32 < n_here_q && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
                    spt[lane][0][h] = ea;
                    spt[lane + 32][0][h] = eb;
                    const float l = warp_sum_x<true>(ea + eb);
                    if (lane == 0) {
                        part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                        part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
                    }
                }
            }
            __syncthreads();
            float acc_q[G];
#pragma unroll
            for (int h = 0; h < G; ++h) acc_q[h] = 0.0f;
            for (int c = 0; c < n_here_q; ++c) {
                if (srow[c] < 0) continue;
                const float v = load_v1<KV_MODE>(p, srow[c], t);
                const float4* w4 = reinterpret_cast<const float4*>(spt[c][0]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const float4 wq = w4[q4];
                    acc_q[4 * q4 + 0] = fmaf(wq.x, v, acc_q[4 * q4 + 0]);
                    acc_q[4 * q4 + 1] = fmaf(wq.y, v, acc_q[4 * q4 + 1]);
                    acc_q[4 * q4 + 2] = fmaf(wq.z, v, acc_q[4 * q4 + 2]);
                    acc_q[4 * q4 + 3] = fmaf(wq.w, v, acc_q[4 * q4 + 3]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h)
                part_acc[(size_t) qi * (size_t) scratch_stride + ((size_t) slot * G + h) * HD + t] = acc_q[h];
            __syncthreads();
        }
        return;
    }

    const int n_act_max = s_n_act_max;
    if (chunk >= n_act_max) {
        if (t < G) {
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = -FLT_MAX;
                part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = 0.0f;
            }
        }
        return;
    }

    const int n_here = s_n_here;
    const int n_ov = s_n_ov;
    const int w0 = s_w[0];
    const int pos0 = s_pos0;
    const int tail_base_j = s_w[NQ - 1] - (NQ - 1);

    if (t < CH_SZ) {
        long long r = -1;
        uint32_t mask = 0u;
        if (t < n_here) {
            const int u = c0 + t;
            if (u < w0) {
                if (phys_slots != nullptr) {
                    const int32_t base_row = __ldg(phys_slots + u);
                    if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
                } else {
                    const int cell = __ldg(ids + u);
                    const long long page = (long long) __ldg(p.page_table + cell / page_size);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                if (r >= 0) {
                    mask = 1u;
#pragma unroll
                    for (int qi = 1; qi < NQ; ++qi) {
                        if (s_is_short[qi] || u < s_sink[qi] || u >= s_sink[qi] + s_drop[qi])
                            mask |= (1u << qi);
                    }
                }
            } else {
                const int k = u - w0;
                if (phys_slots != nullptr) {
                    const int32_t base_row = __ldg(phys_slots + (size_t) (NQ - 1) * (size_t) cap + tail_base_j + k);
                    if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
                } else {
                    const int cell = pos0 + 1 + k;
                    const long long page = (long long) __ldg(p.page_table + cell / page_size);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                if (r >= 0) mask = ((1u << NQ) - 1u) & ~((1u << (k + 1)) - 1u);
            }
        }
        srow[t] = r;
        smask[t] = mask;
    }
    if (n_ov > 0 && t < n_ov) {
        const int u_ov = n_act_max * CH_SZ + t;
        const int k = u_ov - w0;
        long long r = -1;
        uint32_t mask = 0u;
        if (phys_slots != nullptr) {
            const int32_t base_row = __ldg(phys_slots + (size_t) (NQ - 1) * (size_t) cap + tail_base_j + k);
            if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
        } else {
            const int cell = pos0 + 1 + k;
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (r >= 0) mask = ((1u << NQ) - 1u) & ~((1u << (k + 1)) - 1u);
        srow_ov[t] = r;
        smask_ov[t] = mask;
    }
    __syncthreads();

    // Phase 1: Q*K scores. Each K cell is read from HBM ONCE into warp registers and dotted against all NQ queries.
    constexpr int NP = CH_SZ / (WARPS * 4);   // 1 pass for CH_SZ=32, 2 passes for CH_SZ=64
    for (int pass = 0; pass < NP; ++pass) {
        const int c_base_p = pass * (WARPS * 4) + warp;
        if constexpr (KV_MODE == 4) {
            hip_f16x2_t kh[4][4];
            float ksc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int cj = c_base_p + WARPS * j;
                if (cj < n_here && srow[cj] >= 0) {
                    const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.k_nvfp4 + srow[cj] * (long long) sizeof(Nvfp4KvRow));
                    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                    ksc[j] = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                    kh[j][0] = e2m1x2_to_f16x2_hip(w & 0xFFu);
                    kh[j][1] = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                    kh[j][2] = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                    kh[j][3] = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
                } else {
                    ksc[j] = 0.0f;
                    kh[j][0] = kh[j][1] = kh[j][2] = kh[j][3] = hip_f16x2_t{static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
                }
            }
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float2* q2 = reinterpret_cast<const float2*>(
                    q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD);
                for (int i = t; i < G * (HD / 2); i += THREADS) {
                    const float2 qv = __ldg(q2 + i);
                    const _Float16 hx = static_cast<_Float16>(qv.x);
                    const _Float16 hy = static_cast<_Float16>(qv.y);
                    const int h = i / (HD / 2), d2 = i % (HD / 2);
                    sq_hi[h][d2] = hip_f16x2_t{hx, hy};
                    sq_lo[h][d2] = hip_f16x2_t{static_cast<_Float16>(qv.x - static_cast<float>(hx)),
                                               static_cast<_Float16>(qv.y - static_cast<float>(hy))};
                }
                __syncthreads();
                const uint32_t qbit = 1u << qi;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c_j = c_base_p + WARPS * j;
                    if (c_j < n_here && ((smask[c_j] & qbit) != 0u)) {
#pragma unroll
                        for (int h0 = 0; h0 < G; h0 += 4) {
                            float pp[4];
#pragma unroll
                            for (int hh = 0; hh < 4; ++hh) {
                                const uint4 qhi_r = *reinterpret_cast<const uint4*>(&sq_hi[h0 + hh][lane * 4]);
                                const uint4 qlo_r = *reinterpret_cast<const uint4*>(&sq_lo[h0 + hh][lane * 4]);
                                hip_f16x2_t qh[4], ql[4];
                                __builtin_memcpy(qh, &qhi_r, sizeof(qh));
                                __builtin_memcpy(ql, &qlo_r, sizeof(ql));
                                float s = hip_fdot2_decode(qh[0], kh[j][0], 0.0f);
                                s = hip_fdot2_decode(qh[1], kh[j][1], s);
                                s = hip_fdot2_decode(qh[2], kh[j][2], s);
                                s = hip_fdot2_decode(qh[3], kh[j][3], s);
                                s = hip_fdot2_decode(ql[0], kh[j][0], s);
                                s = hip_fdot2_decode(ql[1], kh[j][1], s);
                                s = hip_fdot2_decode(ql[2], kh[j][2], s);
                                s = hip_fdot2_decode(ql[3], kh[j][3], s);
                                pp[hh] = s * ksc[j];
                            }
                            const float sv = reduce4_hip(pp, lane);
                            if ((lane & 7) == 0) sp[qi][h0 + (lane >> 3)][c_j] = sv * scale;
                        }
                    } else if (lane < G) {
                        sp[qi][lane][c_j] = -FLT_MAX;
                    }
                }
                if (pass == 0 && n_ov > 0 && warp < n_ov) {
                    if ((smask_ov[warp] & qbit) != 0u && srow_ov[warp] >= 0) {
                        const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                            p.k_nvfp4 + srow_ov[warp] * (long long) sizeof(Nvfp4KvRow));
                        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + (lane << 2)));
                        const float ksc_ov = ue4m3_to_f32_hip(__ldg(&kr->d[lane >> 1]));
                        const hip_f16x2_t kh0 = e2m1x2_to_f16x2_hip(w & 0xFFu);
                        const hip_f16x2_t kh1 = e2m1x2_to_f16x2_hip((w >> 8) & 0xFFu);
                        const hip_f16x2_t kh2 = e2m1x2_to_f16x2_hip((w >> 16) & 0xFFu);
                        const hip_f16x2_t kh3 = e2m1x2_to_f16x2_hip((w >> 24) & 0xFFu);
#pragma unroll
                        for (int h0 = 0; h0 < G; h0 += 4) {
                            float pp_ov[4];
#pragma unroll
                            for (int hh = 0; hh < 4; ++hh) {
                                const uint4 qhi_r = *reinterpret_cast<const uint4*>(&sq_hi[h0 + hh][lane * 4]);
                                const uint4 qlo_r = *reinterpret_cast<const uint4*>(&sq_lo[h0 + hh][lane * 4]);
                                hip_f16x2_t qh[4], ql[4];
                                __builtin_memcpy(qh, &qhi_r, sizeof(qh));
                                __builtin_memcpy(ql, &qlo_r, sizeof(ql));
                                float s = hip_fdot2_decode(qh[0], kh0, 0.0f);
                                s = hip_fdot2_decode(qh[1], kh1, s);
                                s = hip_fdot2_decode(qh[2], kh2, s);
                                s = hip_fdot2_decode(qh[3], kh3, s);
                                s = hip_fdot2_decode(ql[0], kh0, s);
                                s = hip_fdot2_decode(ql[1], kh1, s);
                                s = hip_fdot2_decode(ql[2], kh2, s);
                                s = hip_fdot2_decode(ql[3], kh3, s);
                                pp_ov[hh] = s * ksc_ov;
                            }
                            const float sv = reduce4_hip(pp_ov, lane);
                            if ((lane & 7) == 0) sp_ov[qi][h0 + (lane >> 3)][warp] = sv * scale;
                        }
                    } else if (lane < G) {
                        sp_ov[qi][lane][warp] = -FLT_MAX;
                    }
                }
                __syncthreads();
            }
        } else {
            float kk[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int cj = c_base_p + WARPS * j;
                if (cj < n_here && srow[cj] >= 0) load8<KV_MODE>(p, false, srow[cj], lane * 8, kk[j]);
            }
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float* q_qi = q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
                const float4* q4 = reinterpret_cast<const float4*>(q_qi);
                for (int i4 = t; i4 < G * (HD / 4); i4 += THREADS) {
                    const int h = i4 / (HD / 4);
                    const int d = (i4 % (HD / 4)) * 4;
                    *reinterpret_cast<float4*>(&sq[h][d]) = __ldg(q4 + i4);
                }
                __syncthreads();
                const uint32_t qbit = 1u << qi;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c_j = c_base_p + WARPS * j;
                    if (c_j < n_here && ((smask[c_j] & qbit) != 0u)) {
#pragma unroll
                        for (int h0 = 0; h0 < G; h0 += 4) {
                            float pp[4];
#pragma unroll
                            for (int hh = 0; hh < 4; ++hh) {
                                const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + hh][lane * 8]);
                                const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + hh][lane * 8 + 4]);
                                pp[hh] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                         kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                            }
                            const float sv = reduce4_hip(pp, lane);
                            if ((lane & 7) == 0) sp[qi][h0 + (lane >> 3)][c_j] = sv * scale;
                        }
                    } else if (lane < G) {
                        sp[qi][lane][c_j] = -FLT_MAX;
                    }
                }
                if (pass == 0 && n_ov > 0 && warp < n_ov) {
                    if ((smask_ov[warp] & qbit) != 0u && srow_ov[warp] >= 0) {
                        float k_ov[8];
                        load8<KV_MODE>(p, false, srow_ov[warp], lane * 8, k_ov);
#pragma unroll
                        for (int h0 = 0; h0 < G; h0 += 4) {
                            float pp_ov[4];
#pragma unroll
                            for (int hh = 0; hh < 4; ++hh) {
                                const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + hh][lane * 8]);
                                const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + hh][lane * 8 + 4]);
                                pp_ov[hh] = k_ov[0] * qa.x + k_ov[1] * qa.y + k_ov[2] * qa.z + k_ov[3] * qa.w +
                                            k_ov[4] * qb.x + k_ov[5] * qb.y + k_ov[6] * qb.z + k_ov[7] * qb.w;
                            }
                            const float sv = reduce4_hip(pp_ov, lane);
                            if ((lane & 7) == 0) sp_ov[qi][h0 + (lane >> 3)][warp] = sv * scale;
                        }
                    } else if (lane < G) {
                        sp_ov[qi][lane][warp] = -FLT_MAX;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Phase 2: Per-(query, head) chunk softmax using DPP warp reductions (full FP32 weights in spt).
    for (int qh = warp; qh < NQ * G; qh += WARPS) {
        const int qi = qh / G;
        const int h = qh % G;
        const uint32_t qbit = 1u << qi;
        if constexpr (CH_SZ == 32) {
            const float a = sp[qi][h][lane];
            float m = warp_max_x<true>(a);
            if (n_ov > 0) {
                for (int ov = 0; ov < n_ov; ++ov) m = fmaxf(m, sp_ov[qi][h][ov]);
            }
            const float ea = (lane < n_here && (smask[lane] & qbit) != 0u) ? __expf(a - m) : 0.0f;
            spt[lane][qi][h] = ea;
            float l = warp_sum_x<true>(ea);
            if (lane == 0) {
                if (n_ov > 0) {
                    for (int ov = 0; ov < n_ov; ++ov) {
                        const float e_ov = ((smask_ov[ov] & qbit) != 0u) ? __expf(sp_ov[qi][h][ov] - m) : 0.0f;
                        spt_ov[ov][qi][h] = e_ov;
                        l += e_ov;
                    }
                }
                part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
            }
        } else {
            const float a = sp[qi][h][lane];
            const float b = sp[qi][h][lane + 32];
            float m = warp_max_x<true>(fmaxf(a, b));
            if (n_ov > 0) {
                for (int ov = 0; ov < n_ov; ++ov) m = fmaxf(m, sp_ov[qi][h][ov]);
            }
            const float ea = (lane < n_here && (smask[lane] & qbit) != 0u) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && (smask[lane + 32] & qbit) != 0u) ? __expf(b - m) : 0.0f;
            spt[lane][qi][h] = ea;
            spt[lane + 32][qi][h] = eb;
            float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                if (n_ov > 0) {
                    for (int ov = 0; ov < n_ov; ++ov) {
                        const float e_ov = ((smask_ov[ov] & qbit) != 0u) ? __expf(sp_ov[qi][h][ov] - m) : 0.0f;
                        spt_ov[ov][qi][h] = e_ov;
                        l += e_ov;
                    }
                }
                part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
            }
        }
    }
    __syncthreads();

    // Phase 3: P*V accumulation. Each V cell is loaded ONCE across all NQ queries and G heads in exact FP32.
    float acc[NQ][G];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[qi][h] = 0.0f;

    const auto fold = [&](int c, float v) {
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float4* w4 = reinterpret_cast<const float4*>(spt[c][qi]);
#pragma unroll
            for (int q4 = 0; q4 < G / 4; ++q4) {
                const float4 wq = w4[q4];
                acc[qi][4 * q4 + 0] = fmaf(wq.x, v, acc[qi][4 * q4 + 0]);
                acc[qi][4 * q4 + 1] = fmaf(wq.y, v, acc[qi][4 * q4 + 1]);
                acc[qi][4 * q4 + 2] = fmaf(wq.z, v, acc[qi][4 * q4 + 2]);
                acc[qi][4 * q4 + 3] = fmaf(wq.w, v, acc[qi][4 * q4 + 3]);
            }
        }
    };

    if constexpr (KV_MODE == 4) {
        const uint32_t nib_shift = static_cast<uint32_t>(t & 1) << 2;
        const int qs_byte_idx = t >> 1;
        const int d_grp_idx = t >> 4;
        int c = 0;
        for (; c + 2 <= n_here; c += 2) {
            const long long r0 = srow[c], r1 = srow[c + 1];
            if ((r0 | r1) < 0) break;
            const Nvfp4KvRow* vr0 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r0 * (long long) sizeof(Nvfp4KvRow));
            const Nvfp4KvRow* vr1 = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4 + r1 * (long long) sizeof(Nvfp4KvRow));
            const uint8_t b0 = __ldg(&vr0->qs[qs_byte_idx]);
            const uint8_t b1 = __ldg(&vr1->qs[qs_byte_idx]);
            const uint8_t d0 = __ldg(&vr0->d[d_grp_idx]);
            const uint8_t d1 = __ldg(&vr1->d[d_grp_idx]);
            const uint32_t pair01 = ((static_cast<uint32_t>(b0) >> nib_shift) & 0x0Fu) |
                                    (((static_cast<uint32_t>(b1) >> nib_shift) & 0x0Fu) << 4);
            const hip_f16x2_t vh01 = e2m1x2_to_f16x2_hip(pair01) *
                                     hip_f16x2_t{ue4m3_to_f16_hip(d0), ue4m3_to_f16_hip(d1)};
            fold(c + 0, static_cast<float>(vh01[0]));
            fold(c + 1, static_cast<float>(vh01[1]));
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold(c, load_v1<4>(p, srow[c], t));
        }
    } else {
        int c = 0;
        for (; c + 2 <= n_here; c += 2) {
            const long long r0 = srow[c], r1 = srow[c + 1];
            if ((r0 | r1) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t);
            const float v1 = load_v1<KV_MODE>(p, r1, t);
            fold(c, v0);
            fold(c + 1, v1);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold(c, load_v1<KV_MODE>(p, srow[c], t));
        }
    }

    if (n_ov > 0) {
        for (int ov = 0; ov < n_ov; ++ov) {
            if (srow_ov[ov] < 0) continue;
            const float v = load_v1<KV_MODE>(p, srow_ov[ov], t);
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float4* w4 = reinterpret_cast<const float4*>(spt_ov[ov][qi]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const float4 wq = w4[q4];
                    acc[qi][4 * q4 + 0] = fmaf(wq.x, v, acc[qi][4 * q4 + 0]);
                    acc[qi][4 * q4 + 1] = fmaf(wq.y, v, acc[qi][4 * q4 + 1]);
                    acc[qi][4 * q4 + 2] = fmaf(wq.z, v, acc[qi][4 * q4 + 2]);
                    acc[qi][4 * q4 + 3] = fmaf(wq.w, v, acc[qi][4 * q4 + 3]);
                }
            }
        }
    }
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
#pragma unroll
        for (int h = 0; h < G; ++h)
            part_acc[(size_t) qi * (size_t) scratch_stride + ((size_t) slot * G + h) * HD + t] = acc[qi][h];
    }
}
#endif  // __HIPCC__ && !SLENDER_HIP_GFX906

#if !defined(__HIPCC__)
// Queue 6.15: SM80+/SM89/SM120 decode attention chunk kernel.
//   - CH_SZ = 32 (8 warps / 256 threads) on sm_120 when base_programs = n_q * n_head_kv <= 24 (SLENDER_QSA_SM120_8W=0
//     opts out), boosting SM occupancy on small-batch / long-context (32K-256K) decode.
//   - FP16_PV = true for --kv int8 (KV_MODE == 1) on sm_80+ (SLENDER_QSA_FP16_PV=0 opts out): packs dequantized int8 V
//     pairs into half2 and accumulates P * V via __hfma2 with 4-pair (8-cell) FP32-accumulated tile reduction.
//   - Optional pre-translated physical base-row slots `phys_slots` (from qsa_translate_slots) avoid redundant per-head
//     and per-split page-table indirections.
template <int G, int KV_MODE, int CH_SZ, bool FP16_PV>
__global__ void __launch_bounds__(THREADS, 2) attn_chunk_sm80_kernel(const float* q_, QsaAttnPools p,
                                                                  const int32_t* ids_,
                                                                  const int32_t* step_, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* part_acc_,
                                                                  float* part_m_,
                                                                  float* part_l_, int n_chunks,
                                                                  int cap = 0, long long scratch_stride = 0,
                                                                  const int32_t* phys_slots_ = nullptr) {
    static_assert(CH_SZ == 32 || CH_SZ == 64, "CH_SZ must be 32 or 64");
    static_assert(G % 4 == 0, "G must be a multiple of 4");
    static_assert(CH_SZ * G <= G * HD, "spt must fit in sq");
    static_assert((CH_SZ / 2) * G * sizeof(__half2) <= G * HD * sizeof(float), "spt_h2 must fit in sq");
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT q = q_ + (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    const int32_t* SLENDER_PDL_RESTRICT ids = ids_ + (size_t) blockIdx.z * (size_t) cap;
    const int32_t* SLENDER_PDL_RESTRICT phys_slots = phys_slots_ != nullptr ? (phys_slots_ + (size_t) blockIdx.z * (size_t) cap) : nullptr;
    const int32_t* SLENDER_PDL_RESTRICT step = step_ + (size_t) blockIdx.z * kStepCount;
    float* SLENDER_PDL_RESTRICT part_acc = part_acc_ + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* SLENDER_PDL_RESTRICT part_m = part_m_ + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* SLENDER_PDL_RESTRICT part_l = part_l_ + (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CH_SZ];
    __shared__ long long srow[CH_SZ];
    [[maybe_unused]] float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    [[maybe_unused]] __half2 (*const spt_h2)[G] = reinterpret_cast<__half2 (*)[G]>(&sq[0][0]);
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CH_SZ;
    const int n_here = min(CH_SZ, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        pdl_trigger();
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CH_SZ) {
        long long r = -1;
        if (t < n_here) {
            if (phys_slots != nullptr) {
                const int32_t base_row = __ldg(phys_slots + c0 + t);
                if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
            } else {
                const int cell = __ldg(ids + c0 + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();
    constexpr int NC = 2;
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CH_SZ / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<false>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<false>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        if constexpr (CH_SZ == 32) {
            const float a = sp[h][lane];
            const float m = warp_max(a);
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            if constexpr (FP16_PV && KV_MODE == 1) {
                const float ea_odd = __shfl_xor_sync(0xffffffffu, ea, 1);
                if ((lane & 1) == 0) spt_h2[lane >> 1][h] = __floats2half2_rn(ea, ea_odd);
            } else {
                spt[lane][h] = ea;
            }
            const float l = warp_sum(ea);
            if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
        } else {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            if constexpr (FP16_PV && KV_MODE == 1) {
                const float ea_odd = __shfl_xor_sync(0xffffffffu, ea, 1);
                const float eb_odd = __shfl_xor_sync(0xffffffffu, eb, 1);
                if ((lane & 1) == 0) {
                    spt_h2[lane >> 1][h] = __floats2half2_rn(ea, ea_odd);
                    spt_h2[(lane + 32) >> 1][h] = __floats2half2_rn(eb, eb_odd);
                }
            } else {
                spt[lane][h] = ea;
                spt[lane + 32][h] = eb;
            }
            const float l = warp_sum(ea + eb);
            if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
        }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    if constexpr (FP16_PV && KV_MODE == 1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        const int n_pairs = (n_here + 1) >> 1;
        const int v_grp = t / KV_Q8_GROUP;
        const __half2 hzero = __float2half2_rn(0.0f);
        for (int cp0 = 0; cp0 < n_pairs; cp0 += 4) {
            __half2 tile[G];
#pragma unroll
            for (int h = 0; h < G; ++h) tile[h] = hzero;
            const int n_tile = min(4, n_pairs - cp0);
            __half2 vh[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < n_tile) {
                    const int c0_i = (cp0 + k) * 2;
                    const int c1_i = c0_i + 1;
                    const long long r0 = srow[c0_i];
                    const long long r1 = (c1_i < n_here) ? srow[c1_i] : -1;
                    const int q0 = (r0 >= 0) ? (int) __ldg(p.v_q + r0 * HD + t) : 0;
                    const int q1 = (r1 >= 0) ? (int) __ldg(p.v_q + r1 * HD + t) : 0;
                    const uint16_t s0 = (r0 >= 0) ? __ldg(p.v_scale + r0 * (HD / KV_Q8_GROUP) + v_grp) : 0;
                    const uint16_t s1 = (r1 >= 0) ? __ldg(p.v_scale + r1 * (HD / KV_Q8_GROUP) + v_grp) : 0;
                    const __half2 vc = __halves2half2(__int2half_rn(q0), __int2half_rn(q1));
                    const __half2 vs = __halves2half2(__ushort_as_half(s0), __ushort_as_half(s1));
                    vh[k] = __hmul2(vc, vs);
                } else {
                    vh[k] = hzero;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < n_tile) {
                    const uint4* p4 = reinterpret_cast<const uint4*>(spt_h2[cp0 + k]);
#pragma unroll
                    for (int q4 = 0; q4 < G / 4; ++q4) {
                        const uint4 pq = p4[q4];
                        const __half2 h0 = *reinterpret_cast<const __half2*>(&pq.x);
                        const __half2 h1 = *reinterpret_cast<const __half2*>(&pq.y);
                        const __half2 h2 = *reinterpret_cast<const __half2*>(&pq.z);
                        const __half2 h3 = *reinterpret_cast<const __half2*>(&pq.w);
                        tile[4 * q4 + 0] = __hfma2(h0, vh[k], tile[4 * q4 + 0]);
                        tile[4 * q4 + 1] = __hfma2(h1, vh[k], tile[4 * q4 + 1]);
                        tile[4 * q4 + 2] = __hfma2(h2, vh[k], tile[4 * q4 + 2]);
                        tile[4 * q4 + 3] = __hfma2(h3, vh[k], tile[4 * q4 + 3]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float2 f = __half22float2(tile[h]);
                acc[h] += f.x + f.y;
            }
        }
#else
        const int n_pairs = (n_here + 1) >> 1;
        for (int cp = 0; cp < n_pairs; ++cp) {
            const int c0_i = cp * 2, c1_i = c0_i + 1;
            const float v0 = srow[c0_i] >= 0 ? load_v1<1>(p, srow[c0_i], t) : 0.0f;
            const float v1 = (c1_i < n_here && srow[c1_i] >= 0) ? load_v1<1>(p, srow[c1_i], t) : 0.0f;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float2 pf = __half22float2(spt_h2[cp][h]);
                acc[h] = fmaf(pf.x, v0, acc[h]);
                acc[h] = fmaf(pf.y, v1, acc[h]);
            }
        }
#endif
    } else {
        const auto fold = [&](int c, float v) {
            const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
#pragma unroll
            for (int q4 = 0; q4 < G / 4; ++q4) {
                const float4 wq = w4[q4];
                acc[4 * q4 + 0] = fmaf(wq.x, v, acc[4 * q4 + 0]);
                acc[4 * q4 + 1] = fmaf(wq.y, v, acc[4 * q4 + 1]);
                acc[4 * q4 + 2] = fmaf(wq.z, v, acc[4 * q4 + 2]);
                acc[4 * q4 + 3] = fmaf(wq.w, v, acc[4 * q4 + 3]);
            }
        };
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold(c, v0);
            fold(c + 1, v1);
            fold(c + 2, v2);
            fold(c + 3, v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold(c, load_v1<KV_MODE>(p, srow[c], t));
        }
    }
    pdl_trigger();
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// 8-head butterfly reduce-scatter with warp_sum's exact pairing order (xor 16, 8, 4, 2, 1):
// bit-identical to 8 warp_sum calls using 16 shuffles. Lanes 0,2,4,6,8,10,12,14 hold heads 0..7.
__device__ __forceinline__ float reduce8(const float* part, int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        r8[i] = part[i] + __shfl_xor_sync(0xffffffffu, part[i], 16);
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

template <int G>
__device__ __forceinline__ void reduce_store_score(const float* part, int lane, float scale,
                                                   float* __restrict__ sp_qi_row, int c, int stride_c) {
    if constexpr (G == 8) {
        const float s = reduce8(part, lane);
        if ((lane & 17) == 0) sp_qi_row[(lane >> 1) * stride_c + c] = s * scale;
    } else {
        float p16[16];
#pragma unroll
        for (int h = 0; h < G; ++h) p16[h] = part[h];
#pragma unroll
        for (int h = G; h < 16; ++h) p16[h] = 0.0f;
        const float s = reduce12<false>(p16, lane);
        const int hd = head_of_lane(lane);
        if ((lane & 1) == 0 && hd < G) sp_qi_row[hd * stride_c + c] = s * scale;
    }
}

// Wave 2A/2C: Shared-KV Multi-Query QSA Decode Attention chunk kernel (NQ = 2..8; NQ = 7, 8 for CH_SZ == 32 && G <= 8).
// Under SLENDER_QSA_MTP_SHARE=1 (selections built by qsa_share_selection_tail), rows 0..NQ-1 share
// row 0's selected KV cells [0..w0-1] (minus the tiny dropped band [sink_q, sink_q + drop_q) of <= NQ-1
// cells for long-context queries q >= 1) plus the <= NQ-1 newly appended causal tail cells pos0+1..pos0+NQ-1.
// One CTA per (chunk, kv_head) loads every K and V cell from HBM EXACTLY ONCE across all NQ queries,
// applies an exact per-cell query bitmask `smask`, and writes each query's partials into its own
// `scratch + qi * scratch_stride` slot for the unchanged merge pass.
template <int G, int KV_MODE, int CH_SZ, int NQ>
__global__ void __launch_bounds__(THREADS, 1) attn_chunk_shared_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride, const int32_t* __restrict__ phys_slots,
    bool identity_pt = false) {
    static_assert(CH_SZ == 32 || CH_SZ == 64, "CH_SZ must be 32 or 64");
    static_assert(G == 8 || G == 12, "G must be 8 or 12");
    static_assert(NQ >= 2 && NQ <= 8, "NQ must be 2..8");
    static_assert(NQ <= 6 || (CH_SZ == 32 && G <= 8), "NQ 7..8 requires CH_SZ == 32 and G <= 8");
    static_assert(KV_MODE == 0 || KV_MODE == 1 || KV_MODE == 4, "shared-KV kernel supports fp16 (0), int8 (1), and nvfp4 (4)");

    constexpr int kSmemUFloats = (G * HD > CH_SZ * NQ * G) ? (G * HD) : (CH_SZ * NQ * G);
    __shared__ __align__(16) float smem_u_raw[kSmemUFloats];
    float (*const sq)[HD] = reinterpret_cast<float (*)[HD]>(smem_u_raw);
    float (*const spt)[NQ][G] = reinterpret_cast<float (*)[NQ][G]>(smem_u_raw);
    __shared__ float sp[NQ][G][CH_SZ];
    __shared__ long long srow[CH_SZ];
    __shared__ uint32_t smask[CH_SZ];
    // Rare overflow tail slots (<= NQ-1 cells) when w0 + NQ - 1 > n_act_max * CH_SZ on the last active chunk.
    __shared__ long long srow_ov[NQ];
    __shared__ uint32_t smask_ov[NQ];
    __shared__ float sp_ov[NQ][G][NQ];
    __shared__ __align__(16) float spt_ov[NQ][NQ][G];
    __shared__ int s_pos0;
    __shared__ int s_w[NQ];
    __shared__ int s_sink[NQ];
    __shared__ int s_drop[NQ];
    __shared__ int s_is_short[NQ];
    __shared__ int s_shared_ok;
    __shared__ int s_n_act_max;
    __shared__ int s_n_here;
    __shared__ int s_n_ov;

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int c0 = chunk * CH_SZ;
    const int slot = kvh * n_chunks + chunk;

    if (t == 0) {
        const int pos0 = __ldg(steps + kStepPos);
        const int n_kv0 = __ldg(steps + kStepNKv);
        const int w0 = __ldg(steps + kStepWidth);
        bool ok = (pos0 >= 0) && (n_kv0 == pos0 + 1) && (w0 > 0) && (w0 <= cap);
        int w_max = w0;
        s_pos0 = pos0;
        s_w[0] = w0;
        s_sink[0] = w0;
        s_drop[0] = 0;
        s_is_short[0] = (n_kv0 <= w0) ? 1 : 0;
#pragma unroll
        for (int qi = 1; qi < NQ; ++qi) {
            const int32_t* stq = steps + qi * kStepCount;
            const int pos_q = __ldg(stq + kStepPos);
            const int n_kv_q = __ldg(stq + kStepNKv);
            const int w_q = __ldg(stq + kStepWidth);
            s_w[qi] = w_q;
            if (w_q > w_max) w_max = w_q;
            if (pos_q != pos0 + qi || n_kv_q != pos_q + 1 || w_q <= 0 || w_q > cap) ok = false;
            if (n_kv_q <= w_q) {
                if (n_kv_q != w_q || n_kv0 != w0) ok = false;
                s_is_short[qi] = 1;
                s_sink[qi] = w0;
                s_drop[qi] = 0;
            } else {
                const int n_new = qi;
                if (n_new > w_q) ok = false;
                const int keep = w_q - n_new;
                if (w0 < keep) ok = false;
                const int drop = w0 - keep;
                const int sink = keep < 64 ? keep : 64;
                s_is_short[qi] = 0;
                s_sink[qi] = sink;
                s_drop[qi] = drop;
            }
        }
        if (s_w[NQ - 1] < NQ - 1) ok = false;
        s_shared_ok = ok ? 1 : 0;
        const int n_act_max = (w_max > 0) ? min(n_chunks, (w_max - 1) / CH_SZ + 1) : 0;
        s_n_act_max = n_act_max;
        const int u_total = w0 + (NQ - 1);
        const int rem = u_total - c0;
        s_n_here = rem > 0 ? min(CH_SZ, rem) : 0;
        const int limit = n_act_max * CH_SZ;
        s_n_ov = (chunk == n_act_max - 1 && u_total > limit) ? min(NQ - 1, u_total - limit) : 0;
    }
    __syncthreads();

    if (!s_shared_ok) {
        // Non-contiguous or non-standard steps: fall back per-query on-device to preserve exactness.
#pragma unroll 1
        for (int qi = 0; qi < NQ; ++qi) {
            const int n_ids_q = __ldg(steps + qi * kStepCount + kStepWidth);
            const int n_here_q = min(CH_SZ, n_ids_q - c0);
            if (n_here_q <= 0) {
                if (t < G) {
                    part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = -FLT_MAX;
                    part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = 0.0f;
                }
                __syncthreads();
                continue;
            }
            const float* q_qi = q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
            const float4* q4 = reinterpret_cast<const float4*>(q_qi);
            for (int i4 = t; i4 < G * (HD / 4); i4 += THREADS) {
                const int h = i4 / (HD / 4);
                const int d = (i4 % (HD / 4)) * 4;
                *reinterpret_cast<float4*>(&sq[h][d ^ ((d >> 3) & 4)]) = __ldg(q4 + i4);
            }
            if (t < CH_SZ) {
                long long r = -1;
                if (t < n_here_q) {
                    if (identity_pt) {
                        const int cell = __ldg(ids + (size_t) qi * (size_t) cap + c0 + t);
                        r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                    } else if (phys_slots != nullptr) {
                        const int32_t base_row = __ldg(phys_slots + (size_t) qi * (size_t) cap + c0 + t);
                        if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
                    } else {
                        const int cell = __ldg(ids + (size_t) qi * (size_t) cap + c0 + t);
                        const long long page = (long long) __ldg(p.page_table + cell / page_size);
                        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                    }
                }
                srow[t] = r;
            }
            __syncthreads();
            const int qflip = lane & 4;
            for (int c = warp; c < CH_SZ; c += WARPS) {
                if (c >= n_here_q || srow[c] < 0) {
                    if (lane < G) sp[0][lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
                reduce_store_score<G>(part, lane, scale, &sp[0][0][0], c, CH_SZ);
            }
            __syncthreads();
            for (int h = warp; h < G; h += WARPS) {
                if constexpr (CH_SZ == 32) {
                    const float a = sp[0][h][lane];
                    const float m = warp_max(a);
                    const float ea = (lane < n_here_q && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
                    spt[lane][0][h] = ea;
                    const float l = warp_sum(ea);
                    if (lane == 0) {
                        part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                        part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
                    }
                } else {
                    const float a = sp[0][h][lane], b = sp[0][h][lane + 32];
                    const float m = warp_max(fmaxf(a, b));
                    const float ea = (lane < n_here_q && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
                    const float eb = (lane + 32 < n_here_q && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
                    spt[lane][0][h] = ea;
                    spt[lane + 32][0][h] = eb;
                    const float l = warp_sum(ea + eb);
                    if (lane == 0) {
                        part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                        part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
                    }
                }
            }
            __syncthreads();
            float acc_q[G];
#pragma unroll
            for (int h = 0; h < G; ++h) acc_q[h] = 0.0f;
            for (int c = 0; c < n_here_q; ++c) {
                if (srow[c] < 0) continue;
                const float v = load_v1<KV_MODE>(p, srow[c], t);
                const float4* w4 = reinterpret_cast<const float4*>(spt[c][0]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const float4 wq = w4[q4];
                    acc_q[4 * q4 + 0] = fmaf(wq.x, v, acc_q[4 * q4 + 0]);
                    acc_q[4 * q4 + 1] = fmaf(wq.y, v, acc_q[4 * q4 + 1]);
                    acc_q[4 * q4 + 2] = fmaf(wq.z, v, acc_q[4 * q4 + 2]);
                    acc_q[4 * q4 + 3] = fmaf(wq.w, v, acc_q[4 * q4 + 3]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h)
                part_acc[(size_t) qi * (size_t) scratch_stride + ((size_t) slot * G + h) * HD + t] = acc_q[h];
            __syncthreads();
        }
        return;
    }

    const int n_act_max = s_n_act_max;
    if (chunk >= n_act_max) {
        if (t < G) {
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = -FLT_MAX;
                part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + t] = 0.0f;
            }
        }
        return;
    }

    const int n_here = s_n_here;
    const int n_ov = s_n_ov;
    const int w0 = s_w[0];
    const int pos0 = s_pos0;
    const int tail_base_j = s_w[NQ - 1] - (NQ - 1);

    if (t < CH_SZ) {
        long long r = -1;
        uint32_t mask = 0u;
        if (t < n_here) {
            const int u = c0 + t;
            if (u < w0) {
                if (identity_pt) {
                    const int cell = __ldg(ids + u);
                    r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                } else if (phys_slots != nullptr) {
                    const int32_t base_row = __ldg(phys_slots + u);
                    if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
                } else {
                    const int cell = __ldg(ids + u);
                    const long long page = (long long) __ldg(p.page_table + cell / page_size);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                if (r >= 0) {
                    mask = 1u;
#pragma unroll
                    for (int qi = 1; qi < NQ; ++qi) {
                        if (s_is_short[qi] || u < s_sink[qi] || u >= s_sink[qi] + s_drop[qi])
                            mask |= (1u << qi);
                    }
                }
            } else {
                const int k = u - w0;   // 0 .. NQ - 2 -> logical cell pos0 + 1 + k
                if (identity_pt) {
                    const int cell = pos0 + 1 + k;
                    r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                } else if (phys_slots != nullptr) {
                    const int32_t base_row = __ldg(phys_slots + (size_t) (NQ - 1) * (size_t) cap + tail_base_j + k);
                    if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
                } else {
                    const int cell = pos0 + 1 + k;
                    const long long page = (long long) __ldg(p.page_table + cell / page_size);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                if (r >= 0) mask = ((1u << NQ) - 1u) & ~((1u << (k + 1)) - 1u);
            }
        }
        srow[t] = r;
        smask[t] = mask;
    }
    if (n_ov > 0 && t < n_ov) {
        const int u_ov = n_act_max * CH_SZ + t;
        const int k = u_ov - w0;
        long long r = -1;
        uint32_t mask = 0u;
        if (identity_pt) {
            const int cell = pos0 + 1 + k;
            r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
        } else if (phys_slots != nullptr) {
            const int32_t base_row = __ldg(phys_slots + (size_t) (NQ - 1) * (size_t) cap + tail_base_j + k);
            if (base_row >= 0) r = (long long) base_row + (long long) kvh * page_size;
        } else {
            const int cell = pos0 + 1 + k;
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (r >= 0) mask = ((1u << NQ) - 1u) & ~((1u << (k + 1)) - 1u);
        srow_ov[t] = r;
        smask_ov[t] = mask;
    }
    __syncthreads();

    // Phase 1: Q*K scores. Each K cell in this chunk is loaded from HBM exactly once into warp registers
    // and dotted against all NQ queries (staged one query at a time in bank-conflict-free swizzled sq).
    // (L05: keep k_ov out of the outer loop register live-set to eliminate STACK:8-16 spills!)
    constexpr int NP = CH_SZ / (WARPS * 4);   // 1 pass for CH_SZ=32, 2 passes for CH_SZ=64
    const int qflip = lane & 4;
    for (int pass = 0; pass < NP; ++pass) {
        const int c_base_p = pass * (WARPS * 4) + warp;
        float kk[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cj = c_base_p + WARPS * j;
            if (cj < n_here && srow[cj] >= 0) {
                load8<KV_MODE>(p, false, srow[cj], lane * 8, kk[j]);
            }
        }
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float* q_qi = q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
            const float4* q4 = reinterpret_cast<const float4*>(q_qi);
            for (int i4 = t; i4 < G * (HD / 4); i4 += THREADS) {
                const int h = i4 / (HD / 4);
                const int d = (i4 % (HD / 4)) * 4;
                *reinterpret_cast<float4*>(&sq[h][d ^ ((d >> 3) & 4)]) = __ldg(q4 + i4);
            }
            __syncthreads();
            const uint32_t qbit = 1u << qi;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c_j = c_base_p + WARPS * j;
                if (c_j < n_here && ((smask[c_j] & qbit) != 0u)) {
                    float pp[G];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                        pp[h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                    reduce_store_score<G>(pp, lane, scale, &sp[qi][0][0], c_j, CH_SZ);
                } else if (lane < G) {
                    sp[qi][lane][c_j] = -FLT_MAX;
                }
            }
            if (pass == 0 && n_ov > 0 && warp < n_ov) {
                if ((smask_ov[warp] & qbit) != 0u && srow_ov[warp] >= 0) {
                    float k_ov[8];
                    load8<KV_MODE>(p, false, srow_ov[warp], lane * 8, k_ov);
                    float pp_ov[G];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                        pp_ov[h] = k_ov[0] * qa.x + k_ov[1] * qa.y + k_ov[2] * qa.z + k_ov[3] * qa.w +
                                   k_ov[4] * qb.x + k_ov[5] * qb.y + k_ov[6] * qb.z + k_ov[7] * qb.w;
                    }
                    reduce_store_score<G>(pp_ov, lane, scale, &sp_ov[qi][0][0], warp, NQ);
                } else if (lane < G) {
                    sp_ov[qi][lane][warp] = -FLT_MAX;
                }
            }
            __syncthreads();
        }
    }

    // Phase 2: Per-(query, head) chunk softmax (m, exp weights in cell-major spt, l).
    // sq is dead past the final __syncthreads() above, so spt safely aliases smem_u_raw.
    for (int qh = warp; qh < NQ * G; qh += WARPS) {
        const int qi = qh / G;
        const int h = qh % G;
        const uint32_t qbit = 1u << qi;
        if constexpr (CH_SZ == 32) {
            const float a = sp[qi][h][lane];
            float m = warp_max(a);
            if (n_ov > 0) {
                for (int ov = 0; ov < n_ov; ++ov) m = fmaxf(m, sp_ov[qi][h][ov]);
            }
            const float ea = (lane < n_here && (smask[lane] & qbit) != 0u) ? __expf(a - m) : 0.0f;
            spt[lane][qi][h] = ea;
            float l = warp_sum(ea);
            if (lane == 0) {
                if (n_ov > 0) {
                    for (int ov = 0; ov < n_ov; ++ov) {
                        const float e_ov = ((smask_ov[ov] & qbit) != 0u) ? __expf(sp_ov[qi][h][ov] - m) : 0.0f;
                        spt_ov[ov][qi][h] = e_ov;
                        l += e_ov;
                    }
                }
                part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
            }
        } else {
            const float a = sp[qi][h][lane];
            const float b = sp[qi][h][lane + 32];
            float m = warp_max(fmaxf(a, b));
            if (n_ov > 0) {
                for (int ov = 0; ov < n_ov; ++ov) m = fmaxf(m, sp_ov[qi][h][ov]);
            }
            const float ea = (lane < n_here && (smask[lane] & qbit) != 0u) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && (smask[lane + 32] & qbit) != 0u) ? __expf(b - m) : 0.0f;
            spt[lane][qi][h] = ea;
            spt[lane + 32][qi][h] = eb;
            float l = warp_sum(ea + eb);
            if (lane == 0) {
                if (n_ov > 0) {
                    for (int ov = 0; ov < n_ov; ++ov) {
                        const float e_ov = ((smask_ov[ov] & qbit) != 0u) ? __expf(sp_ov[qi][h][ov] - m) : 0.0f;
                        spt_ov[ov][qi][h] = e_ov;
                        l += e_ov;
                    }
                }
                part_m[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = m;
                part_l[(size_t) qi * (size_t) scratch_stride + (size_t) slot * G + h] = l;
            }
        }
    }
    __syncthreads();

    // Phase 3: P*V accumulation. Each V cell is read from HBM once per dimension t and broadcast-folded
    // across all NQ queries and G heads in FP32.
    float acc[NQ][G];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[qi][h] = 0.0f;

    const auto fold = [&](int c, float v) {
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float4* w4 = reinterpret_cast<const float4*>(spt[c][qi]);
#pragma unroll
            for (int q4 = 0; q4 < G / 4; ++q4) {
                const float4 wq = w4[q4];
                acc[qi][4 * q4 + 0] = fmaf(wq.x, v, acc[qi][4 * q4 + 0]);
                acc[qi][4 * q4 + 1] = fmaf(wq.y, v, acc[qi][4 * q4 + 1]);
                acc[qi][4 * q4 + 2] = fmaf(wq.z, v, acc[qi][4 * q4 + 2]);
                acc[qi][4 * q4 + 3] = fmaf(wq.w, v, acc[qi][4 * q4 + 3]);
            }
        }
    };

    int c = 0;
    for (; c + 2 <= n_here; c += 2) {
        const long long r0 = srow[c], r1 = srow[c + 1];
        if ((r0 | r1) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t);
        const float v1 = load_v1<KV_MODE>(p, r1, t);
        fold(c, v0);
        fold(c + 1, v1);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
    if (n_ov > 0) {
        for (int ov = 0; ov < n_ov; ++ov) {
            if (srow_ov[ov] < 0) continue;
            const float v = load_v1<KV_MODE>(p, srow_ov[ov], t);
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float4* w4 = reinterpret_cast<const float4*>(spt_ov[ov][qi]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const float4 wq = w4[q4];
                    acc[qi][4 * q4 + 0] = fmaf(wq.x, v, acc[qi][4 * q4 + 0]);
                    acc[qi][4 * q4 + 1] = fmaf(wq.y, v, acc[qi][4 * q4 + 1]);
                    acc[qi][4 * q4 + 2] = fmaf(wq.z, v, acc[qi][4 * q4 + 2]);
                    acc[qi][4 * q4 + 3] = fmaf(wq.w, v, acc[qi][4 * q4 + 3]);
                }
            }
        }
    }
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
#pragma unroll
        for (int h = 0; h < G; ++h)
            part_acc[(size_t) qi * (size_t) scratch_stride + ((size_t) slot * G + h) * HD + t] = acc[qi][h];
    }
}
#endif  // !__HIPCC__
#endif  // SLENDER_ATTN_PRE75_BUILT

template <int G>
__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;

template <int G, int U, bool TAIL>
__device__ __forceinline__ void merge_max_block(const float* SLENDER_PDL_RESTRICT pm, int c0, int n_act, float& M) {
    float mm[U];
#pragma unroll
    for (int u = 0; u < U; ++u) mm[u] = (!TAIL || c0 + u < n_act) ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
    for (int u = 0; u < U; ++u)
        if (!TAIL || c0 + u < n_act) M = fmaxf(M, mm[u]);
}

template <int G, int U, bool TAIL>
__device__ __forceinline__ void merge_sum_block(const float* SLENDER_PDL_RESTRICT pm, const float* SLENDER_PDL_RESTRICT pl,
                                                const float* SLENDER_PDL_RESTRICT pa, int c0, int n_act, float M, float& L,
                                                float& acc) {
    float mm[U], ll[U], aa[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const bool in = !TAIL || c0 + u < n_act;
        mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
        ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
        aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const float w = __expf(mm[u] - M);
        const float L_next = fmaf(ll[u], w, L);
        const float acc_next = fmaf(aa[u], w, acc);
        const bool live = !(mm[u] == -FLT_MAX);   // attn_merge_kernel: `if (m == -FLT_MAX) continue;`
        L = live ? L_next : L;
        acc = live ? acc_next : acc;
    }
}

template <int G, int U, int CH = CHUNK, int D_TILE = HD>
__global__ void __launch_bounds__(D_TILE) attn_merge_v2_kernel(const float* part_acc_,
                                                               const float* part_m_,
                                                               const float* part_l_, int n_chunks,
                                                               const int32_t* steps_,
                                                               float* attn_, long long scratch_stride = 0) {
    static_assert(HD % D_TILE == 0, "attn_merge_v2_kernel requires head_dim % D_TILE == 0");
    const unsigned q_idx = (D_TILE == HD) ? blockIdx.y : blockIdx.z;
    const int d = (D_TILE == HD) ? (int) threadIdx.x : ((int) blockIdx.y * D_TILE + (int) threadIdx.x);
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT part_acc = part_acc_ + (size_t) q_idx * (size_t) scratch_stride;
    const float* SLENDER_PDL_RESTRICT part_m = part_m_ + (size_t) q_idx * (size_t) scratch_stride;
    const float* SLENDER_PDL_RESTRICT part_l = part_l_ + (size_t) q_idx * (size_t) scratch_stride;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    float* SLENDER_PDL_RESTRICT attn = attn_ + (size_t) q_idx * (size_t) gridDim.x * HD;
    // the step record the chunk kernel read for this query (attn_chunk_kernel: step + blockIdx.z * kStepCount)
    const int width = __ldg(steps + (size_t) q_idx * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CH + 1) : 0;
    const int h = (int) blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    // chunk c of this head: part_m / part_l [(kvh * n_chunks + c) * G + hl], part_acc [that * HD + d]
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<G, U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<G, U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<G, U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<G, U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    const float out_v = L > 0.0f ? acc / L : 0.0f;
    pdl_trigger();
    attn[(size_t) h * HD + d] = out_v;
}

#if !defined(__HIPCC__)
// =================================================================================================
// Pillar L05: SM-Matched Block-Contiguous QSA Sparse Decode Attention
//   - Dynamic n_splits matched to sm_count (72 CTAs = 2.00 waves on 36-SM 5060 Ti; 60 CTAs = 1.00
//     wave on 60-SM 4070 Ti; universal Ampere+ sm_80/86/89/120).
//   - Register-cached Q (qr[8][8] for G=8 -> zero sq SMEM & zero bank conflicts; swizzled sq for G=12).
//   - reduce8 for G=8 (16 shuffles, zero padding waste); reduce12 for G=12.
//   - 4-cell block contiguity (page_size=4) detection via __ballot_sync: 1 page_table lookup per
//     4-cell block (0 when identity_pt / kv_mode==0), vectorized load8 (uint4 FP16 / uint2 INT8 /
//     uint32 NVFP4) across consecutive K & V rows in BOTH Q*K and P*V.
//   - Online streaming softmax across TILE=64 cells (1 tile on 5060 Ti @ cap=2051, exact online
//     rescale for multi-tile on 4070 Ti / cap=32768).
//   - 1-pass non-split fused attention for short ctx (cap <= 512): zero partials, zero merge launch.
//   - Fused attn_merge + sigmoid gate + exact 0-ULP Q8_1 quantization (porting MG07
//     k_attn_local_gate_1kv_q8) with optional FP32 output for attn_output LoRA.
// =================================================================================================

struct AttnQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(AttnQ81Block) == 36 && alignof(AttnQ81Block) == 4 && offsetof(AttnQ81Block, qs) == 4,
              "AttnQ81Block must match native Q8_1 block layout");

__device__ __forceinline__ void store_q8_1_warp(AttnQ81Block* __restrict__ out_q8_1, size_t blk_idx, int lane,
                                                float y) {
    float amax = fabsf(y);
    float sum = y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    const float d_sc = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qv = q8_1_quant(y, d_sc, amax);
    out_q8_1[blk_idx].qs[lane] = qv;
    if (lane == 0) out_q8_1[blk_idx].ds = q8_1_ds(d_sc, sum);
}

__device__ __forceinline__ int sm_match_active_splits(int eff_width, int n_splits) {
    if (eff_width <= 0) return 0;
    const int need = (eff_width + 15) >> 4;
    return need < n_splits ? need : n_splits;
}

__device__ __forceinline__ float native_qsa_sigmoid_mul_exact(float out_v, float raw_g) {
    // Exact SASS match to native_qsa.cu (--use_fast_math) gate():
    //   FMUL.FTZ(raw, -log2(e)) -> MUFU.EX2 -> FADD.FTZ(1.0f) -> MUFU.RCP -> FMUL.FTZ(out_v, sig)
    float y;
    asm("mul.rn.ftz.f32 %0, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 %0, %0;\n\t"
        "add.rn.ftz.f32 %0, %0, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 %0, %0;\n\t"
        "mul.rn.ftz.f32 %0, %1, %0;"
        : "=&f"(y) : "f"(out_v), "f"(raw_g));
    return y;
}

__device__ __forceinline__ __half2 ue4m3x2_to_f16x2_fast(uint8_t a, uint8_t b) {
#if defined(__CUDA_ARCH__)
    const uint32_t ua = (a == 0x7Fu) ? 0u : (uint32_t) a;
    const uint32_t ub = (b == 0x7Fu) ? 0u : (uint32_t) b;
#if __CUDA_ARCH__ >= 890
    uint32_t h2;
    const unsigned short packed = (unsigned short) (ua | (ub << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2);
#else
    return __halves2half2(ue4m3_to_f16_fast((uint8_t) ua), ue4m3_to_f16_fast((uint8_t) ub));
#endif
#else
    (void) a; (void) b;
    return __float2half2_rn(0.0f);
#endif
}

__device__ __forceinline__ uint32_t resolve_tile64_rows(const QsaAttnPools& p, const int32_t* __restrict__ ids,
                                                        const int32_t* __restrict__ phys_slots, bool identity_pt,
                                                        int c_tile, int c_end, int n_kv_heads, int kvh, int page_size,
                                                        int t, int warp, int lane, long long* srow) {
    // Returns 16-bit `valid4_mask`: bit b is 1 iff all 4 cells [4b..4b+3] are in-bounds and resident (r >= 0),
    // whether 4-aligned contiguous OR shifted by qsa_block_topk's `cutoff_blk` (at % 4 != 0 on 75% of decode steps!).
    uint32_t valid4 = 0u;
    if (t < 16) {
        const int c4 = c_tile + (t << 2);
        if (c4 + 3 < c_end) {
            if (identity_pt) {
                const int i0 = __ldg(ids + c4);
                const int i1 = __ldg(ids + c4 + 1);
                const int i2 = __ldg(ids + c4 + 2);
                const int i3 = __ldg(ids + c4 + 3);
                if (page_size == 4 && (i0 & 3) == 0 && i1 == i0 + 1 && i2 == i0 + 2 && i3 == i0 + 3) {
                    const long long pg = (long long) (i0 >> 2);
                    const long long r0 = (pg * n_kv_heads + kvh) * 4;
                    srow[4 * t + 0] = r0;
                    srow[4 * t + 1] = r0 + 1;
                    srow[4 * t + 2] = r0 + 2;
                    srow[4 * t + 3] = r0 + 3;
                } else {
                    const int ii[4] = {i0, i1, i2, i3};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const long long pg = (long long) (ii[j] / page_size);
                        srow[4 * t + j] = (pg * n_kv_heads + kvh) * page_size + (ii[j] % page_size);
                    }
                }
                valid4 = 1u;
            } else if (phys_slots != nullptr) {
                const int32_t b0 = __ldg(phys_slots + c4);
                const int32_t b1 = __ldg(phys_slots + c4 + 1);
                const int32_t b2 = __ldg(phys_slots + c4 + 2);
                const int32_t b3 = __ldg(phys_slots + c4 + 3);
                const long long kvh_off = (long long) kvh * page_size;
                const long long r0 = b0 >= 0 ? (long long) b0 + kvh_off : -1LL;
                const long long r1 = b1 >= 0 ? (long long) b1 + kvh_off : -1LL;
                const long long r2 = b2 >= 0 ? (long long) b2 + kvh_off : -1LL;
                const long long r3 = b3 >= 0 ? (long long) b3 + kvh_off : -1LL;
                srow[4 * t + 0] = r0;
                srow[4 * t + 1] = r1;
                srow[4 * t + 2] = r2;
                srow[4 * t + 3] = r3;
                if ((b0 | b1 | b2 | b3) >= 0) valid4 = 1u;
            } else {
                const int i0 = __ldg(ids + c4);
                const int i1 = __ldg(ids + c4 + 1);
                const int i2 = __ldg(ids + c4 + 2);
                const int i3 = __ldg(ids + c4 + 3);
                if (page_size == 4 && (i0 & 3) == 0 && i1 == i0 + 1 && i2 == i0 + 2 && i3 == i0 + 3) {
                    const long long pg = (long long) __ldg(p.page_table + (i0 >> 2));
                    if (pg >= 0) {
                        const long long r0 = (pg * n_kv_heads + kvh) * 4;
                        srow[4 * t + 0] = r0;
                        srow[4 * t + 1] = r0 + 1;
                        srow[4 * t + 2] = r0 + 2;
                        srow[4 * t + 3] = r0 + 3;
                        valid4 = 1u;
                    } else {
                        srow[4 * t + 0] = -1LL;
                        srow[4 * t + 1] = -1LL;
                        srow[4 * t + 2] = -1LL;
                        srow[4 * t + 3] = -1LL;
                    }
                } else {
                    const int ii[4] = {i0, i1, i2, i3};
                    long long or_r = 0LL;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const long long pg = (long long) __ldg(p.page_table + ii[j] / page_size);
                        const long long r =
                            pg >= 0 ? ((pg * n_kv_heads + kvh) * page_size + (ii[j] % page_size)) : -1LL;
                        srow[4 * t + j] = r;
                        or_r |= r;
                    }
                    if (or_r >= 0) valid4 = 1u;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                long long r = -1LL;
                if (c4 + j < c_end) {
                    if (identity_pt) {
                        const int cell = __ldg(ids + c4 + j);
                        r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                    } else if (phys_slots != nullptr) {
                        const int32_t bs = __ldg(phys_slots + c4 + j);
                        if (bs >= 0) r = (long long) bs + (long long) kvh * page_size;
                    } else {
                        const int cell = __ldg(ids + c4 + j);
                        const long long pg = (long long) __ldg(p.page_table + cell / page_size);
                        if (pg >= 0) r = (pg * n_kv_heads + kvh) * page_size + (cell % page_size);
                    }
                }
                srow[4 * t + j] = r;
            }
        }
    }
    if (warp == 0) {
        return __ballot_sync(0xffffffffu, valid4 != 0u);
    }
    return 0u;
}

template <int G, int KV_MODE>
__global__ void __launch_bounds__(THREADS, (G == 8) ? 2 : 1) attn_sm_matched_split_kernel(
    const float* q_, QsaAttnPools p, const int32_t* ids_, const int32_t* step_, int n_kv_heads, int page_size,
    float scale, float* part_acc_, float* part_m_, float* part_l_, int n_splits, int cap, long long scratch_stride,
    const int32_t* phys_slots_, bool identity_pt) {
    static_assert(G == 8 || G == 12, "attn_sm_matched_split_kernel supports G == 8 or G == 12");
    constexpr int TILE = 64;
    constexpr int SP_STRIDE = TILE + 1;   // 65: eliminates 8-way SMEM bank conflicts on sp[h][c]
    // For NVFP4 (4) and INT8 (1), thread-per-dim P*V decodes each V cell ONCE across all G heads
    // (8x fewer dequant instructions + paired cvt.rn.f16x2.e4m3x2 / e2m1x2_to_f16x2_fast on sm_89+/sm_120!).
    // For FP16 (0), warp-per-head load8_f16 (uint4) already saturates 90% of GDDR7 peak (383 GB/s).
    constexpr bool kThreadDimV = (KV_MODE == 4 || KV_MODE == 1);

    pdl_wait();
    const float* SLENDER_PDL_RESTRICT q = q_ + (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    const int32_t* SLENDER_PDL_RESTRICT ids = ids_ != nullptr ? (ids_ + (size_t) blockIdx.z * (size_t) cap) : nullptr;
    const int32_t* SLENDER_PDL_RESTRICT phys_slots =
        phys_slots_ != nullptr ? (phys_slots_ + (size_t) blockIdx.z * (size_t) cap) : nullptr;
    const int32_t* SLENDER_PDL_RESTRICT step = step_ + (size_t) blockIdx.z * kStepCount;
    float* SLENDER_PDL_RESTRICT part_acc = part_acc_ + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* SLENDER_PDL_RESTRICT part_m = part_m_ + (size_t) blockIdx.z * (size_t) scratch_stride;
    float* SLENDER_PDL_RESTRICT part_l = part_l_ + (size_t) blockIdx.z * (size_t) scratch_stride;

    const int raw_width = __ldg(step + kStepWidth);
    const int eff_width = (cap > 0 && raw_width > cap) ? cap : raw_width;
    const int active_splits = sm_match_active_splits(eff_width, n_splits);
    const int split = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    if (split >= active_splits) {
        pdl_trigger();
        return;
    }

    const int n_blk_total = (eff_width + 3) >> 2;
    const int b0 = (split * n_blk_total) / active_splits;
    const int b1 = ((split + 1) * n_blk_total) / active_splits;
    const int c_begin = b0 << 2;
    const int c_end = min(eff_width, b1 << 2);

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    __shared__ float sp[G][SP_STRIDE];
    __shared__ __align__(16) float spt[kThreadDimV ? TILE : 1][G];
    __shared__ long long srow[TILE];
    __shared__ float s_m[G];
    __shared__ float s_l[G];
    __shared__ float s_alpha[G];
    __shared__ uint32_t s_blk4_mask;
    __shared__ __align__(16) float sq[G == 12 ? G : 1][G == 12 ? HD : 4];

    if (t < G) {
        s_m[t] = -FLT_MAX;
        s_l[t] = 0.0f;
    }

    // For G == 8 (Qwen4-35B-A3B): hold qr[8][8] directly in warp registers (ZERO sq SMEM & ZERO bank conflicts!).
    // For G == 12 (Flash-Next): stage swizzled sq[12][HD] once in SMEM (ZERO bank conflicts, STACK:0!).
    float qr[G == 8 ? 8 : 1][8];
    if constexpr (G == 8) {
        const float* q_kvh = q + (size_t) (kvh * G) * HD + (size_t) lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float4 qa = __ldg(reinterpret_cast<const float4*>(q_kvh + (size_t) h * HD));
            const float4 qb = __ldg(reinterpret_cast<const float4*>(q_kvh + (size_t) h * HD + 4));
            qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
            qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
        }
    } else {
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) (kvh * G) * HD);
        for (int i4 = t; i4 < G * (HD / 4); i4 += THREADS) {
            const int h = i4 / (HD / 4);
            const int d = (i4 % (HD / 4)) * 4;
            *reinterpret_cast<float4*>(&sq[h][d ^ ((d >> 3) & 4)]) = __ldg(q4 + i4);
        }
    }

    float acc_td[kThreadDimV ? G : 1];
    float acc0[kThreadDimV ? 1 : 8];
    float acc1[(!kThreadDimV && G == 12) ? 8 : 1];
    if constexpr (kThreadDimV) {
#pragma unroll
        for (int h = 0; h < G; ++h) acc_td[h] = 0.0f;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) acc0[k] = 0.0f;
        if constexpr (G == 12) {
#pragma unroll
            for (int k = 0; k < 8; ++k) acc1[k] = 0.0f;
        }
    }

    const int qflip = lane & 4;

    for (int c_tile = c_begin; c_tile < c_end; c_tile += TILE) {
        const int n_here = min(TILE, c_end - c_tile);
        const uint32_t m_b =
            resolve_tile64_rows(p, ids, phys_slots, identity_pt, c_tile, c_end, n_kv_heads, kvh, page_size, t, warp,
                                lane, srow);
        if (t == 0) s_blk4_mask = m_b;
        __syncthreads();
        const uint32_t blk4_mask = s_blk4_mask;

        // Phase 1: Q * K scores (each warp handles 2 four-cell blocks: blk = warp, warp + 8).
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = warp + bi * WARPS;
            const int c_base = blk << 2;
            if (((blk4_mask >> blk) & 1u) != 0u) {
                // All 4 cells in [c_base..c_base+3] are valid/resident (immune to cutoff_blk alignment shifts!).
                if constexpr (G == 12) {
                    // Single-cell loop for G=12 keeps register count <= 128 (STACK:0 on sm_80..120).
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        float k0[8];
                        load8<KV_MODE>(p, false, srow[c_base + j], lane * 8, k0);
                        float pp[G];
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                            pp[h] = k0[0] * qa.x + k0[1] * qa.y + k0[2] * qa.z + k0[3] * qa.w +
                                    k0[4] * qb.x + k0[5] * qb.y + k0[6] * qb.z + k0[7] * qb.w;
                        }
                        reduce_store_score<G>(pp, lane, scale, &sp[0][0], c_base + j, SP_STRIDE);
                    }
                } else {
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    float k0[8], k1[8];
                    load8<KV_MODE>(p, false, srow[c_base + j], lane * 8, k0);
                    load8<KV_MODE>(p, false, srow[c_base + j + 1], lane * 8, k1);
                    float pp0[G], pp1[G];
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        pp0[h] = k0[0] * qr[h][0] + k0[1] * qr[h][1] + k0[2] * qr[h][2] + k0[3] * qr[h][3] +
                                 k0[4] * qr[h][4] + k0[5] * qr[h][5] + k0[6] * qr[h][6] + k0[7] * qr[h][7];
                        pp1[h] = k1[0] * qr[h][0] + k1[1] * qr[h][1] + k1[2] * qr[h][2] + k1[3] * qr[h][3] +
                                 k1[4] * qr[h][4] + k1[5] * qr[h][5] + k1[6] * qr[h][6] + k1[7] * qr[h][7];
                    }
                    reduce_store_score<G>(pp0, lane, scale, &sp[0][0], c_base + j, SP_STRIDE);
                    reduce_store_score<G>(pp1, lane, scale, &sp[0][0], c_base + j + 1, SP_STRIDE);
                }
                }
            } else {
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float k0[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k0);
                    float pp[G];
                    if constexpr (G == 8) {
#pragma unroll
                        for (int h = 0; h < 8; ++h) {
                            pp[h] = k0[0] * qr[h][0] + k0[1] * qr[h][1] + k0[2] * qr[h][2] + k0[3] * qr[h][3] +
                                    k0[4] * qr[h][4] + k0[5] * qr[h][5] + k0[6] * qr[h][6] + k0[7] * qr[h][7];
                        }
                    } else {
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                            pp[h] = k0[0] * qa.x + k0[1] * qa.y + k0[2] * qa.z + k0[3] * qa.w +
                                    k0[4] * qb.x + k0[5] * qb.y + k0[6] * qb.z + k0[7] * qb.w;
                        }
                    }
                    reduce_store_score<G>(pp, lane, scale, &sp[0][0], c, SP_STRIDE);
                }
            }
        }
        __syncthreads();

        // Phase 2: Online streaming softmax (1 warp per head for G=8; warp w owns heads w and w+8 for G=12).
        for (int h = warp; h < G; h += WARPS) {
            const float a = (lane < n_here && srow[lane] >= 0) ? sp[h][lane] : -FLT_MAX;
            const float b = (lane + 32 < n_here && srow[lane + 32] >= 0) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_tile = warp_max(fmaxf(a, b));
            const float m_prev = s_m[h];
            const float m_new = fmaxf(m_prev, m_tile);
            const float ea = (lane < n_here && srow[lane] >= 0 && m_new > -FLT_MAX) ? __expf(a - m_new) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0 && m_new > -FLT_MAX) ? __expf(b - m_new) : 0.0f;
            if constexpr (kThreadDimV) {
                spt[lane][h] = ea;
                spt[lane + 32][h] = eb;
            } else {
                sp[h][lane] = ea;
                sp[h][lane + 32] = eb;
            }
            const float l_tile = warp_sum(ea + eb);
            const float alpha = (m_prev > -FLT_MAX && m_new > -FLT_MAX) ? __expf(m_prev - m_new) : 0.0f;
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_tile);
                s_alpha[h] = alpha;
            }
        }
        if constexpr (kThreadDimV) {
            __syncthreads();
        } else {
            // Warp w wrote ONLY sp[w][*] (and sp[w+8][*] for G=12) and reads ONLY those rows below: warp-only barrier!
            __syncwarp();
        }

        // Phase 3: P * V accumulation.
        if constexpr (kThreadDimV) {
            if (c_tile > c_begin) {
#pragma unroll
                for (int h = 0; h < G; ++h) acc_td[h] *= s_alpha[h];
            }
            const auto fold_td = [&](int c, float v) {
                const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const float4 wq = w4[q4];
                    acc_td[4 * q4 + 0] = fmaf(wq.x, v, acc_td[4 * q4 + 0]);
                    acc_td[4 * q4 + 1] = fmaf(wq.y, v, acc_td[4 * q4 + 1]);
                    acc_td[4 * q4 + 2] = fmaf(wq.z, v, acc_td[4 * q4 + 2]);
                    acc_td[4 * q4 + 3] = fmaf(wq.w, v, acc_td[4 * q4 + 3]);
                }
            };
            const int n_blk_here = (n_here + 3) >> 2;
            const int qs_idx = t >> 1;
            const int d_idx = t >> 4;
            const uint32_t nib_sh = (uint32_t) (t & 1) << 2;
            const int q8_grp = t / KV_Q8_GROUP;
            for (int blk = 0; blk < n_blk_here;) {
                const int c_base = blk << 2;
                if constexpr (KV_MODE == 4) {
                    const Nvfp4KvRow* v_base = reinterpret_cast<const Nvfp4KvRow*>(p.v_nvfp4);
                    // 2-group (8-cell) cold-GDDR7 MLP pipelined path: issues 8 loads across 2-3 independent pages!
                    if (blk + 1 < n_blk_here && ((blk4_mask >> blk) & 3u) == 3u) {
                        const long long r0 = srow[c_base + 0], r1 = srow[c_base + 1];
                        const long long r2 = srow[c_base + 2], r3 = srow[c_base + 3];
                        const long long r4 = srow[c_base + 4], r5 = srow[c_base + 5];
                        const long long r6 = srow[c_base + 6], r7 = srow[c_base + 7];
                        const uint8_t b0 = __ldg(&v_base[r0].qs[qs_idx]), b1 = __ldg(&v_base[r1].qs[qs_idx]);
                        const uint8_t b2 = __ldg(&v_base[r2].qs[qs_idx]), b3 = __ldg(&v_base[r3].qs[qs_idx]);
                        const uint8_t s0 = __ldg(&v_base[r0].d[d_idx]),   s1 = __ldg(&v_base[r1].d[d_idx]);
                        const uint8_t s2 = __ldg(&v_base[r2].d[d_idx]),   s3 = __ldg(&v_base[r3].d[d_idx]);
                        const uint8_t b4 = __ldg(&v_base[r4].qs[qs_idx]), b5 = __ldg(&v_base[r5].qs[qs_idx]);
                        const uint8_t b6 = __ldg(&v_base[r6].qs[qs_idx]), b7 = __ldg(&v_base[r7].qs[qs_idx]);
                        const uint8_t s4 = __ldg(&v_base[r4].d[d_idx]),   s5 = __ldg(&v_base[r5].d[d_idx]);
                        const uint8_t s6 = __ldg(&v_base[r6].d[d_idx]),   s7 = __ldg(&v_base[r7].d[d_idx]);
#if defined(__CUDA_ARCH__)
                        const uint32_t p01 = (((uint32_t) b0 >> nib_sh) & 0xFu) | ((((uint32_t) b1 >> nib_sh) & 0xFu) << 4);
                        const uint32_t p23 = (((uint32_t) b2 >> nib_sh) & 0xFu) | ((((uint32_t) b3 >> nib_sh) & 0xFu) << 4);
                        const float2 vf01 = __half22float2(__hmul2(e2m1x2_to_f16x2_fast(p01), ue4m3x2_to_f16x2_fast(s0, s1)));
                        const float2 vf23 = __half22float2(__hmul2(e2m1x2_to_f16x2_fast(p23), ue4m3x2_to_f16x2_fast(s2, s3)));
                        fold_td(c_base + 0, vf01.x);
                        fold_td(c_base + 1, vf01.y);
                        fold_td(c_base + 2, vf23.x);
                        fold_td(c_base + 3, vf23.y);
                        const uint32_t p45 = (((uint32_t) b4 >> nib_sh) & 0xFu) | ((((uint32_t) b5 >> nib_sh) & 0xFu) << 4);
                        const uint32_t p67 = (((uint32_t) b6 >> nib_sh) & 0xFu) | ((((uint32_t) b7 >> nib_sh) & 0xFu) << 4);
                        const float2 vf45 = __half22float2(__hmul2(e2m1x2_to_f16x2_fast(p45), ue4m3x2_to_f16x2_fast(s4, s5)));
                        const float2 vf67 = __half22float2(__hmul2(e2m1x2_to_f16x2_fast(p67), ue4m3x2_to_f16x2_fast(s6, s7)));
                        fold_td(c_base + 4, vf45.x);
                        fold_td(c_base + 5, vf45.y);
                        fold_td(c_base + 6, vf67.x);
                        fold_td(c_base + 7, vf67.y);
#else
                        (void) b0; (void) b1; (void) b2; (void) b3; (void) b4; (void) b5; (void) b6; (void) b7;
                        (void) s0; (void) s1; (void) s2; (void) s3; (void) s4; (void) s5; (void) s6; (void) s7;
                        fold_td(c_base + 0, 0.0f);
#endif
                        blk += 2;
                        continue;
                    }
                    if (((blk4_mask >> blk) & 1u) != 0u) {
                        const long long r0 = srow[c_base + 0], r1 = srow[c_base + 1];
                        const long long r2 = srow[c_base + 2], r3 = srow[c_base + 3];
                        const uint8_t b0 = __ldg(&v_base[r0].qs[qs_idx]), b1 = __ldg(&v_base[r1].qs[qs_idx]);
                        const uint8_t b2 = __ldg(&v_base[r2].qs[qs_idx]), b3 = __ldg(&v_base[r3].qs[qs_idx]);
                        const uint8_t s0 = __ldg(&v_base[r0].d[d_idx]),   s1 = __ldg(&v_base[r1].d[d_idx]);
                        const uint8_t s2 = __ldg(&v_base[r2].d[d_idx]),   s3 = __ldg(&v_base[r3].d[d_idx]);
#if defined(__CUDA_ARCH__)
                        const uint32_t p01 = (((uint32_t) b0 >> nib_sh) & 0xFu) | ((((uint32_t) b1 >> nib_sh) & 0xFu) << 4);
                        const uint32_t p23 = (((uint32_t) b2 >> nib_sh) & 0xFu) | ((((uint32_t) b3 >> nib_sh) & 0xFu) << 4);
                        const float2 vf01 = __half22float2(__hmul2(e2m1x2_to_f16x2_fast(p01), ue4m3x2_to_f16x2_fast(s0, s1)));
                        const float2 vf23 = __half22float2(__hmul2(e2m1x2_to_f16x2_fast(p23), ue4m3x2_to_f16x2_fast(s2, s3)));
                        fold_td(c_base + 0, vf01.x);
                        fold_td(c_base + 1, vf01.y);
                        fold_td(c_base + 2, vf23.x);
                        fold_td(c_base + 3, vf23.y);
#else
                        (void) b0; (void) b1; (void) b2; (void) b3; (void) s0; (void) s1; (void) s2; (void) s3;
                        fold_td(c_base + 0, 0.0f);
#endif
                        ++blk;
                        continue;
                    }
                } else {
                    if (((blk4_mask >> blk) & 1u) != 0u) {
                        const long long r0 = srow[c_base + 0], r1 = srow[c_base + 1];
                        const long long r2 = srow[c_base + 2], r3 = srow[c_base + 3];
                        const int8_t q0 = __ldg(p.v_q + r0 * HD + t), q1 = __ldg(p.v_q + r1 * HD + t);
                        const int8_t q2 = __ldg(p.v_q + r2 * HD + t), q3 = __ldg(p.v_q + r3 * HD + t);
                        const uint16_t s0 = __ldg(p.v_scale + r0 * (HD / KV_Q8_GROUP) + q8_grp);
                        const uint16_t s1 = __ldg(p.v_scale + r1 * (HD / KV_Q8_GROUP) + q8_grp);
                        const uint16_t s2 = __ldg(p.v_scale + r2 * (HD / KV_Q8_GROUP) + q8_grp);
                        const uint16_t s3 = __ldg(p.v_scale + r3 * (HD / KV_Q8_GROUP) + q8_grp);
                        fold_td(c_base + 0, (float) q0 * __half2float(__ushort_as_half(s0)));
                        fold_td(c_base + 1, (float) q1 * __half2float(__ushort_as_half(s1)));
                        fold_td(c_base + 2, (float) q2 * __half2float(__ushort_as_half(s2)));
                        fold_td(c_base + 3, (float) q3 * __half2float(__ushort_as_half(s3)));
                        ++blk;
                        continue;
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    if (c >= n_here || srow[c] < 0) continue;
                    fold_td(c, load_v1<KV_MODE>(p, srow[c], t));
                }
                ++blk;
            }
        } else {
            if (c_tile > c_begin) {
                const float a0 = s_alpha[warp];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc0[k] *= a0;
                if constexpr (G == 12) {
                    if (warp < 4) {
                        const float a1 = s_alpha[warp + 8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc1[k] *= a1;
                    }
                }
            }

            const int n_blk_here = (n_here + 3) >> 2;
            for (int blk = 0; blk < n_blk_here; ++blk) {
                const int c_base = blk << 2;
                if (((blk4_mask >> blk) & 1u) != 0u) {
                    const float p0 = sp[warp][c_base + 0];
                    const float p1 = sp[warp][c_base + 1];
                    const float p2 = sp[warp][c_base + 2];
                    const float p3 = sp[warp][c_base + 3];
                    if constexpr (G == 12 && KV_MODE == 2) {
                        const float pp_arr[4] = {p0, p1, p2, p3};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float v0[8];
                            load8<KV_MODE>(p, true, srow[c_base + j], lane * 8, v0);
#pragma unroll
                            for (int k = 0; k < 8; ++k) acc0[k] = fmaf(pp_arr[j], v0[k], acc0[k]);
                            if (warp < 4) {
                                const float qw = sp[warp + 8][c_base + j];
#pragma unroll
                                for (int k = 0; k < 8; ++k) acc1[k] = fmaf(qw, v0[k], acc1[k]);
                            }
                        }
                    } else {
                        float v0[8], v1[8];
                        load8<KV_MODE>(p, true, srow[c_base + 0], lane * 8, v0);
                        load8<KV_MODE>(p, true, srow[c_base + 1], lane * 8, v1);
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc0[k] = fmaf(p1, v1[k], fmaf(p0, v0[k], acc0[k]));
                        if constexpr (G == 12) {
                            if (warp < 4) {
                                const float q0 = sp[warp + 8][c_base + 0];
                                const float q1 = sp[warp + 8][c_base + 1];
#pragma unroll
                                for (int k = 0; k < 8; ++k) acc1[k] = fmaf(q1, v1[k], fmaf(q0, v0[k], acc1[k]));
                            }
                        }
                        load8<KV_MODE>(p, true, srow[c_base + 2], lane * 8, v0);
                        load8<KV_MODE>(p, true, srow[c_base + 3], lane * 8, v1);
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc0[k] = fmaf(p3, v1[k], fmaf(p2, v0[k], acc0[k]));
                        if constexpr (G == 12) {
                            if (warp < 4) {
                                const float q2 = sp[warp + 8][c_base + 2];
                                const float q3 = sp[warp + 8][c_base + 3];
#pragma unroll
                                for (int k = 0; k < 8; ++k) acc1[k] = fmaf(q3, v1[k], fmaf(q2, v0[k], acc1[k]));
                            }
                        }
                    }
                } else {
                    for (int j = 0; j < 4; ++j) {
                        const int c = c_base + j;
                        if (c >= n_here || srow[c] < 0) continue;
                        float v0[8];
                        load8<KV_MODE>(p, true, srow[c], lane * 8, v0);
                        const float pw = sp[warp][c];
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc0[k] = fmaf(pw, v0[k], acc0[k]);
                        if constexpr (G == 12) {
                            if (warp < 4) {
                                const float qw = sp[warp + 8][c];
#pragma unroll
                                for (int k = 0; k < 8; ++k) acc1[k] = fmaf(qw, v0[k], acc1[k]);
                            }
                        }
                    }
                }
            }
        }
        if (c_tile + TILE < c_end) __syncthreads();
    }

    // Store partials (coalesced stores) + trigger PDL merge!
    const int slot = kvh * n_splits + split;
    pdl_trigger();
    if constexpr (kThreadDimV) {
        if (t < G) {
            part_m[slot * G + t] = s_m[t];
            part_l[slot * G + t] = s_l[t];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc_td[h];
    } else {
        if (lane == 0) {
            part_m[slot * G + warp] = s_m[warp];
            part_l[slot * G + warp] = s_l[warp];
            if constexpr (G == 12) {
                if (warp < 4) {
                    part_m[slot * G + warp + 8] = s_m[warp + 8];
                    part_l[slot * G + warp + 8] = s_l[warp + 8];
                }
            }
        }
        float* dst0 = part_acc + ((size_t) slot * G + warp) * HD + (size_t) lane * 8;
        *reinterpret_cast<float4*>(dst0) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(dst0 + 4) = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
        if constexpr (G == 12) {
            if (warp < 4) {
                float* dst1 = part_acc + ((size_t) slot * G + warp + 8) * HD + (size_t) lane * 8;
                *reinterpret_cast<float4*>(dst1) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
                *reinterpret_cast<float4*>(dst1 + 4) = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
            }
        }
    }
}

// Pillar L05: 1-pass non-split fused attention for short contexts (cap <= 512).
// Grid: (n_head, n_q), Block: 256 threads (8 warps). Zero scratch partials, zero separate merge launch,
// optional fused sigmoid gate + exact 0-ULP Q8_1 quantization directly in the epilogue.
template <int G, int KV_MODE, bool FUSED_GATE_Q8>
__global__ void __launch_bounds__(THREADS, 2) attn_1pass_kernel(
    const float* q_, QsaAttnPools p, const int32_t* ids_, const int32_t* step_, int n_kv_heads, int page_size,
    float scale, int cap, const int32_t* phys_slots_, bool identity_pt, float* attn_out_,
    const float* q_full_, float* out_f32_, AttnQ81Block* out_q8_1_) {
    constexpr int TILE = 64;
    pdl_wait();
    const int n_head = n_kv_heads * G;
    const int h = (int) blockIdx.x;
    const int kvh = h / G;
    const int q_idx = (int) blockIdx.y;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    const float* SLENDER_PDL_RESTRICT q = q_ + ((size_t) q_idx * n_head + h) * HD;
    const int32_t* SLENDER_PDL_RESTRICT ids = ids_ != nullptr ? (ids_ + (size_t) q_idx * (size_t) cap) : nullptr;
    const int32_t* SLENDER_PDL_RESTRICT phys_slots =
        phys_slots_ != nullptr ? (phys_slots_ + (size_t) q_idx * (size_t) cap) : nullptr;
    const int32_t* SLENDER_PDL_RESTRICT step = step_ + (size_t) q_idx * kStepCount;

    const int raw_width = __ldg(step + kStepWidth);
    const int eff_width = (cap > 0 && raw_width > cap) ? cap : raw_width;

    // Load this head's 8 query dims into registers (only 8 regs!).
    const float4 qa = __ldg(reinterpret_cast<const float4*>(q + lane * 8));
    const float4 qb = __ldg(reinterpret_cast<const float4*>(q + lane * 8 + 4));
    const float qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

    __shared__ float sp[TILE];
    __shared__ long long srow[TILE];
    __shared__ uint32_t s_blk4_mask;
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    __shared__ float s_acc[WARPS][HD];

    if (t == 0) {
        s_m = -FLT_MAX;
        s_l = 0.0f;
        s_alpha = 1.0f;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int c_tile = 0; c_tile < eff_width; c_tile += TILE) {
        const int n_here = min(TILE, eff_width - c_tile);
        const uint32_t m_b =
            resolve_tile64_rows(p, ids, phys_slots, identity_pt, c_tile, eff_width, n_kv_heads, kvh, page_size, t,
                                warp, lane, srow);
        if (t == 0) s_blk4_mask = m_b;
        __syncthreads();
        const uint32_t blk4_mask = s_blk4_mask;

        // Q * K: each warp scores 2 four-cell blocks (8 cells).
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = warp + bi * WARPS;
            const int c_base = blk << 2;
            if (((blk4_mask >> blk) & 1u) != 0u) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float k0[8];
                    load8<KV_MODE>(p, false, srow[c_base + j], lane * 8, k0);
                    float s = k0[0] * qr[0] + k0[1] * qr[1] + k0[2] * qr[2] + k0[3] * qr[3] +
                              k0[4] * qr[4] + k0[5] * qr[5] + k0[6] * qr[6] + k0[7] * qr[7];
                    s = warp_sum(s);
                    if (lane == 0) sp[c_base + j] = s * scale;
                }
            } else {
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    if (c >= n_here || srow[c] < 0) {
                        if (lane == 0) sp[c] = -FLT_MAX;
                        continue;
                    }
                    float k0[8];
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k0);
                    float s = k0[0] * qr[0] + k0[1] * qr[1] + k0[2] * qr[2] + k0[3] * qr[3] +
                              k0[4] * qr[4] + k0[5] * qr[5] + k0[6] * qr[6] + k0[7] * qr[7];
                    s = warp_sum(s);
                    if (lane == 0) sp[c] = s * scale;
                }
            }
        }
        __syncthreads();

        // Warp 0 online softmax for this head.
        if (warp == 0) {
            const float a = (lane < n_here && srow[lane] >= 0) ? sp[lane] : -FLT_MAX;
            const float b = (lane + 32 < n_here && srow[lane + 32] >= 0) ? sp[lane + 32] : -FLT_MAX;
            const float m_tile = warp_max(fmaxf(a, b));
            const float m_prev = s_m;
            const float m_new = fmaxf(m_prev, m_tile);
            const float ea = (lane < n_here && srow[lane] >= 0 && m_new > -FLT_MAX) ? __expf(a - m_new) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0 && m_new > -FLT_MAX) ? __expf(b - m_new) : 0.0f;
            sp[lane] = ea;
            sp[lane + 32] = eb;
            const float l_tile = warp_sum(ea + eb);
            const float alpha = (m_prev > -FLT_MAX && m_new > -FLT_MAX) ? __expf(m_prev - m_new) : 0.0f;
            if (lane == 0) {
                s_m = m_new;
                s_l = fmaf(s_l, alpha, l_tile);
                s_alpha = alpha;
            }
        }
        __syncthreads();

        // P * V: each warp handles its own 2 four-cell blocks (8 cells) -> 1x V read per cell!
        if (c_tile > 0) {
            const float alpha = s_alpha;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] *= alpha;
        }
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int blk = warp + bi * WARPS;
            const int c_base = blk << 2;
            if (((blk4_mask >> blk) & 1u) != 0u) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0[8];
                    load8<KV_MODE>(p, true, srow[c_base + j], lane * 8, v0);
                    const float pw = sp[c_base + j];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] = fmaf(pw, v0[k], acc[k]);
                }
            } else {
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    if (c >= n_here || srow[c] < 0) continue;
                    float v0[8];
                    load8<KV_MODE>(p, true, srow[c], lane * 8, v0);
                    const float pw = sp[c];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[k] = fmaf(pw, v0[k], acc[k]);
                }
            }
        }
        if (c_tile + TILE < eff_width) __syncthreads();
    }

    // Reduce acc across the 8 warps via s_acc[8][256].
    *reinterpret_cast<float4*>(&s_acc[warp][lane * 8]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&s_acc[warp][lane * 8 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) tot += s_acc[w][t];
    const float L = s_l;
    const float out_v = L > 0.0f ? tot / L : 0.0f;

    pdl_trigger();
    const size_t head_row = (size_t) q_idx * (size_t) n_head + (size_t) h;
    if constexpr (!FUSED_GATE_Q8) {
        attn_out_[head_row * HD + t] = out_v;
    } else {
        const float raw_g = __ldg(q_full_ + head_row * (2 * HD) + HD + t);
        const float y = native_qsa_sigmoid_mul_exact(out_v, raw_g);
        if (out_f32_ != nullptr) out_f32_[head_row * HD + t] = y;
        store_q8_1_warp(out_q8_1_, head_row * (HD / 32) + (size_t) warp, lane, y);
    }
}

// Pillar L05: Fused merge + sigmoid gate + exact 0-ULP Q8_1 quantization (porting MG07 k_attn_local_gate_1kv_q8).
// Also handles plain (non-gated) merge for SM-matched dynamic splits when FUSED_GATE_Q8 == false.
template <int G, int U, int CH, int D_TILE, bool SM_MATCH, bool FUSED_GATE_Q8>
__global__ void __launch_bounds__(D_TILE) attn_merge_l05_kernel(
    const float* part_acc_, const float* part_m_, const float* part_l_, int n_chunks, const int32_t* steps_,
    int cap, long long scratch_stride, float* attn_out_, const float* q_full_, float* out_f32_,
    AttnQ81Block* out_q8_1_) {
    static_assert(HD % D_TILE == 0 && (D_TILE % 32 == 0), "D_TILE must divide HD and be a multiple of 32");
    const unsigned q_idx = (D_TILE == HD) ? blockIdx.y : blockIdx.z;
    const int d = (D_TILE == HD) ? (int) threadIdx.x : ((int) blockIdx.y * D_TILE + (int) threadIdx.x);
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT part_acc = part_acc_ + (size_t) q_idx * (size_t) scratch_stride;
    const float* SLENDER_PDL_RESTRICT part_m = part_m_ + (size_t) q_idx * (size_t) scratch_stride;
    const float* SLENDER_PDL_RESTRICT part_l = part_l_ + (size_t) q_idx * (size_t) scratch_stride;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;

    const int raw_width = __ldg(steps + (size_t) q_idx * kStepCount + kStepWidth);
    int n_act = 0;
    if constexpr (SM_MATCH) {
        const int eff_width = (cap > 0 && raw_width > cap) ? cap : raw_width;
        n_act = sm_match_active_splits(eff_width, n_chunks);
    } else {
        n_act = raw_width > 0 ? min(n_chunks, (raw_width - 1) / CH + 1) : 0;
    }

    const int n_head = (int) gridDim.x;
    const int h = (int) blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;

    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<G, U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<G, U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<G, U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<G, U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    const float out_v = L > 0.0f ? acc / L : 0.0f;

    pdl_trigger();
    const size_t head_row = (size_t) q_idx * (size_t) n_head + (size_t) h;
    if constexpr (!FUSED_GATE_Q8) {
        attn_out_[head_row * HD + d] = out_v;
    } else {
        const float raw_g = __ldg(q_full_ + head_row * (2 * HD) + HD + d);
        const float y = native_qsa_sigmoid_mul_exact(out_v, raw_g);
        if (out_f32_ != nullptr) out_f32_[head_row * HD + d] = y;
        store_q8_1_warp(out_q8_1_, head_row * (HD / 32) + (size_t) (d >> 5), d & 31, y);
    }
}
#endif  // !__HIPCC__

#if defined(SLENDER_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): SLENDER_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// SLENDER_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); SLENDER_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && slender::sm120_default(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(SLENDER_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or SLENDER_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// SLENDER_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("SLENDER_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(SLENDER_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless SLENDER_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is SLENDER_ATTN_CHUNK.
#if defined(__HIPCC__)
#define SLENDER_ATTN_CHUNK_SEL(G_, M, PRE) ((PRE) ? attn_chunk_kernel_pre75<G_, M, 8, true> : attn_chunk_kernel<G_, M>)
#else
#define SLENDER_ATTN_CHUNK_SEL(G_, M, PRE) ((PRE) ? attn_chunk_kernel_pre75<G_, M> : attn_chunk_kernel<G_, M>)
#endif
#define SLENDER_ATTN_CHUNK(G_, M) SLENDER_ATTN_CHUNK_SEL(G_, M, pre75_attn())
#else
#define SLENDER_ATTN_CHUNK_SEL(G_, M, PRE) attn_chunk_kernel<G_, M>
#define SLENDER_ATTN_CHUNK(G_, M) attn_chunk_kernel<G_, M>
#endif

// S25: SLENDER_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
// Pillar A07: Coalesced NC=4 fdot2 NVFP4 decode kernel enabled by default on all wave32 HIP GPUs
// (gfx103x/gfx11xx/gfx120x); SLENDER_ATTN_PRE75=0 or SLENDER_HIP_NVFP4_FAST=0 opts out for A/B.
bool hip_nvfp4_fast_on() {
    static const bool on = [] {
        const char* e0 = std::getenv("SLENDER_ATTN_PRE75");
        if (e0 != nullptr && e0[0] == '0' && e0[1] == '\0') return false;
        const char* e1 = std::getenv("SLENDER_HIP_NVFP4_FAST");
        if (e1 != nullptr && e1[0] == '0' && e1[1] == '\0') return false;
        return true;
    }();
    return on;
}
#endif

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, 4 nvfp4
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_nvfp4 != nullptr ? 4 : (p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0)));
}

// SLENDER_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// SLENDER_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

// Queue 6.15 + 8.6: 8-warp split-KV heuristic (CHUNK=32 / 256 threads when base_programs = n_q * n_head_kv <= 24).
// Default ON on sm_120, any cc >= 89 CUDA card with >= 48 SMs (RTX 4070 Super 56, RTX 4070 Ti 60, RTX 4080 76,
// RTX 4090 128, H100, GB10 48), or any cc >= 80 CUDA card with >= 80 SMs (RTX 3090 82, A6000 84, A100 108);
// SLENDER_QSA_SM120_8W=0 opts out, =1 enables on any CUDA card; off on HIP.
bool sm120_8w_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QSA_SM120_8W");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64] = {};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (per_dev[dev] == 0) {
        int maj = 0, mnr = 0, sms = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        const int cc = ok ? 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr) : 0;
        per_dev[dev] = (ok && (slender::is_sm120(maj, mnr) || (cc >= 80 && sms >= 80) || (cc >= 89 && sms >= 48))) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

// Queue 6.15: FP16 half2 P@V dot opt-in path for --kv int8 (SLENDER_QSA_FP16_PV=1 enables on sm_80+ CUDA).
// Default OFF because FP32 P@V is faster (21.3 vs 23.5 ms @ 32K) and 800x closer to FP64 (2.4e-6 vs 1.6e-3) on sm_120.
bool fp16_pv_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QSA_FP16_PV");
        if (v == nullptr || v[0] == '\0') return 0;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cc[dev] = 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr);
        } else {
            cudaGetLastError();
            return false;
        }
    }
    return env > 0 ? (cc[dev] >= 70) : (cc[dev] >= 80);
#endif
}

// Wave 2A / Pillar A07: Shared-KV multi-query QSA decode attention (default ON on CUDA and wave32 HIP;
// SLENDER_QSA_SHARED_KV=0 / SLENDER_QSA_SHARED_KV=0 opts out; off on gfx906).
bool shared_kv_on() {
#if defined(__HIPCC__) && defined(SLENDER_HIP_GFX906)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_SHARED_KV");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_QSA_SHARED_KV");
        if (v == nullptr || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "OFF") != 0;
    }();
    return on;
#endif
}

// Pillar L05: SM-matched dynamic split-K + block-contiguous QSA decode attention.
// Default ON (=1) on Ampere+ (cc >= 80) CUDA cards.
// Opt-out via SLENDER_QSA_ATTN_SM_MATCH=0 (clean A/B), OR when SLENDER_QSA_ATTN_SM_MATCH is unset and
// SLENDER_QSA_SM120_8W=0 is explicitly set (keeps ctest qsa_merge_daily_parity_* bit-exact).
bool sm_match_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QSA_ATTN_SM_MATCH");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0 ? 1 : 0;
        const char* v8w = std::getenv("SLENDER_QSA_SM120_8W");
        if (v8w != nullptr && v8w[0] != '\0' && std::atoi(v8w) == 0) return 0;
        return -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64] = {};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (per_dev[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        const int cc = ok ? 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr) : 0;
        per_dev[dev] = (ok && cc >= 80) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

// Pillar L05: Fused attn_merge + qsa_gate_apply + quantize_q8_1 (default ON when sm_match_on();
// SLENDER_QSA_FUSE_GATE_Q8=0 opts out for ablation).
bool fuse_gate_q8_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QSA_FUSE_GATE_Q8");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return sm_match_on();
#endif
}

int device_sm_count() {
#if defined(__HIPCC__)
    return 0;
#else
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (sms[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0)
            sms[dev] = n;
        else {
            cudaGetLastError();
            return 0;
        }
    }
    return sms[dev];
#endif
}

int compute_sm_matched_splits(int sm_count, int64_t n_head_kv, int64_t n_q, int64_t cap) {
    if (sm_count <= 0 || n_head_kv <= 0 || n_q <= 0) return 32;
    const int base_progs = (int) (n_head_kv * n_q);
    // Exact full-wave SM matching:
    //   - 36-SM 5060 Ti (n_head_kv=2, n_q=1): waves=2 -> n_splits=36 (72 CTAs = 2.00 full waves)
    //   - 60-SM 4070 Ti (n_head_kv=2, n_q=1): waves=1 -> n_splits=30 (60 CTAs = 1.00 full wave)
    //   - General Ampere+: waves = (sm_count <= 48) ? 2 : 1; bump waves if n_q==1 yields < 16 splits.
    int waves = (sm_count <= 48) ? 2 : 1;
    if (n_q == 1 && (sm_count * waves) / base_progs < 16) waves = 2;
    int n_splits = (sm_count * waves) / base_progs;
    const int min_splits = (n_q == 1) ? 16 : 4;
    if (n_splits < min_splits) n_splits = min_splits;
    if (n_splits > 64) n_splits = 64;
    const int64_t scr_ch = (sm120_8w_on() || sm_match_on()) ? 32 : CHUNK;
    const int max_scr_splits = (int) ((cap + scr_ch - 1) / scr_ch);
    if (n_splits > max_scr_splits) n_splits = max_scr_splits;
    if (n_splits < 1) n_splits = 1;
    return n_splits;
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
template <int G>
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st,
                  int ch_sz = CHUNK) {
    if (v2) {
        // Wave 3B: at T=1 split HD=256 across 4 CTAs of 64 threads (dim3(n_head, 4) -> 64 CTAs on Qwen3.5) with PDL; 0-ULP bit-exact.
        const bool split64 = (n_q == 1u) && (HD % 64 == 0);
#if !defined(__HIPCC__)
        if (split64) {
            const dim3 g64(n_head, (unsigned) (HD / 64), 1u);
            if (ch_sz == 32)
                launch_pdl(attn_merge_v2_kernel<G, kMergeU, 32, 64>, g64, dim3(64), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, attn, stride);
            else
                launch_pdl(attn_merge_v2_kernel<G, kMergeU, CHUNK, 64>, g64, dim3(64), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, attn, stride);
        } else {
            const dim3 gfull(n_head, n_q);
            if (ch_sz == 32)
                launch_pdl(attn_merge_v2_kernel<G, kMergeU, 32, HD>, gfull, dim3(HD), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, attn, stride);
            else
                launch_pdl(attn_merge_v2_kernel<G, kMergeU, CHUNK, HD>, gfull, dim3(HD), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, attn, stride);
        }
#else
        if (split64) {
            const dim3 g64(n_head, (unsigned) (HD / 64), 1u);
            if (ch_sz == 32)
                attn_merge_v2_kernel<G, kMergeU, 32, 64><<<g64, 64, 0, st>>>(part_acc, part_m, part_l, n_chunks,
                                                                             steps, attn, stride);
            else
                attn_merge_v2_kernel<G, kMergeU, CHUNK, 64><<<g64, 64, 0, st>>>(part_acc, part_m, part_l, n_chunks,
                                                                                steps, attn, stride);
        } else {
            if (ch_sz == 32)
                attn_merge_v2_kernel<G, kMergeU, 32, HD><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l,
                                                                                           n_chunks, steps, attn, stride);
            else
                attn_merge_v2_kernel<G, kMergeU, CHUNK, HD><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l,
                                                                                              n_chunks, steps, attn, stride);
        }
#endif
    } else {
        attn_merge_kernel<G><<<dim3(n_head, n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn, stride);
    }
}

#if !defined(__HIPCC__)
template <int G, bool SM_MATCH, bool FUSED_GATE_Q8>
void launch_merge_l05(const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                      const int32_t* steps, int cap, long long stride, unsigned n_head, unsigned n_q,
                      float* attn_out, const float* q_full, float* out_f32, void* out_q8_1, cudaStream_t st,
                      int ch_sz = CHUNK) {
    AttnQ81Block* q8_ptr = static_cast<AttnQ81Block*>(out_q8_1);
    const bool split64 = (n_q == 1u) && (HD % 64 == 0);
    if constexpr (SM_MATCH) {
        if (split64) {
            const dim3 g64(n_head, (unsigned) (HD / 64), 1u);
            launch_pdl(attn_merge_l05_kernel<G, kMergeU, CHUNK, 64, true, FUSED_GATE_Q8>, g64, dim3(64), 0, st,
                       part_acc, part_m, part_l, n_chunks, steps, cap, stride, attn_out, q_full, out_f32, q8_ptr);
        } else {
            const dim3 gfull(n_head, n_q);
            launch_pdl(attn_merge_l05_kernel<G, kMergeU, CHUNK, HD, true, FUSED_GATE_Q8>, gfull, dim3(HD), 0, st,
                       part_acc, part_m, part_l, n_chunks, steps, cap, stride, attn_out, q_full, out_f32, q8_ptr);
        }
    } else {
        if (split64) {
            const dim3 g64(n_head, (unsigned) (HD / 64), 1u);
            if (ch_sz == 32)
                launch_pdl(attn_merge_l05_kernel<G, kMergeU, 32, 64, false, FUSED_GATE_Q8>, g64, dim3(64), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, cap, stride, attn_out, q_full, out_f32, q8_ptr);
            else
                launch_pdl(attn_merge_l05_kernel<G, kMergeU, CHUNK, 64, false, FUSED_GATE_Q8>, g64, dim3(64), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, cap, stride, attn_out, q_full, out_f32, q8_ptr);
        } else {
            const dim3 gfull(n_head, n_q);
            if (ch_sz == 32)
                launch_pdl(attn_merge_l05_kernel<G, kMergeU, 32, HD, false, FUSED_GATE_Q8>, gfull, dim3(HD), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, cap, stride, attn_out, q_full, out_f32, q8_ptr);
            else
                launch_pdl(attn_merge_l05_kernel<G, kMergeU, CHUNK, HD, false, FUSED_GATE_Q8>, gfull, dim3(HD), 0, st,
                           part_acc, part_m, part_l, n_chunks, steps, cap, stride, attn_out, q_full, out_f32, q8_ptr);
        }
    }
}

template <int G, bool FUSED_GATE_Q8>
void launch_sm_matched_g(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, float* attn_out, const float* q_full,
                         float* out_f32, void* out_q8_1, int64_t n_q, cudaStream_t st, const int32_t* phys_slots,
                         bool identity_pt) {
    const int kv_mode = attn_kv_mode(pools);
    const float scale = 1.0f / sqrtf((float) HD);
    AttnQ81Block* q8_ptr = static_cast<AttnQ81Block*>(out_q8_1);

    // Tiny-context 1-pass non-split fused attention (cap <= 64): 1 tile, zero partials, zero merge launch!
    // For cap > 64 (including cap == 512), SM-matched split-K saturates all SMs and beats 1-pass cleanly.
    if (cap <= 64) {
        const dim3 grid((unsigned) s.n_head, (unsigned) n_q);
#define SLENDER_ATTN_1PASS(M)                                                                                        \
    launch_pdl(attn_1pass_kernel<G, M, FUSED_GATE_Q8>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,            \
               (int) s.n_head_kv, (int) s.page_size, scale, (int) cap, phys_slots, identity_pt, attn_out, q_full,   \
               out_f32, q8_ptr)
        if (kv_mode == 4) SLENDER_ATTN_1PASS(4);
        else if (kv_mode == 3) SLENDER_ATTN_1PASS(3);
        else if (kv_mode == 2) SLENDER_ATTN_1PASS(2);
        else if (kv_mode == 1) SLENDER_ATTN_1PASS(1);
        else SLENDER_ATTN_1PASS(0);
#undef SLENDER_ATTN_1PASS
        return;
    }

    const int n_splits = compute_sm_matched_splits(device_sm_count(), s.n_head_kv, n_q, cap);
    const long long stride = (n_q > 1) ? (long long) qsa_decode_attn_scratch_floats(cap, s) : 0LL;
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_splits * (size_t) s.n_head * HD;
    float* part_l = part_m + (size_t) n_splits * (size_t) s.n_head;
    const dim3 grid((unsigned) n_splits, (unsigned) s.n_head_kv, (unsigned) n_q);
#define SLENDER_ATTN_SM_MATCH(M)                                                                                     \
    launch_pdl(attn_sm_matched_split_kernel<G, M>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,                \
               (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride,  \
               phys_slots, identity_pt)
    if (kv_mode == 4) SLENDER_ATTN_SM_MATCH(4);
    else if (kv_mode == 3) SLENDER_ATTN_SM_MATCH(3);
    else if (kv_mode == 2) SLENDER_ATTN_SM_MATCH(2);
    else if (kv_mode == 1) SLENDER_ATTN_SM_MATCH(1);
    else SLENDER_ATTN_SM_MATCH(0);
#undef SLENDER_ATTN_SM_MATCH

    launch_merge_l05<G, true, FUSED_GATE_Q8>(part_acc, part_m, part_l, n_splits, steps, (int) cap, stride,
                                             (unsigned) s.n_head, (unsigned) n_q, attn_out, q_full, out_f32, out_q8_1,
                                             st);
}

template <int G, int KV_MODE, int CH_SZ>
void launch_shared_nq(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                      int64_t cap, const QsaShapes& s, float* part_acc, float* part_m, float* part_l, int n_chunks,
                      int64_t n_q, float scale, dim3 grid, long long stride, const int32_t* phys_slots,
                      cudaStream_t st, bool identity_pt = false) {
#define SLENDER_ATTN_SHARED_NQ(NQ_)                                                                                  \
    attn_chunk_shared_kernel<G, KV_MODE, CH_SZ, NQ_><<<grid, THREADS, 0, st>>>(                                     \
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,      \
        (int) cap, stride, phys_slots, identity_pt)
    switch (n_q) {
        case 2: SLENDER_ATTN_SHARED_NQ(2); break;
        case 3: SLENDER_ATTN_SHARED_NQ(3); break;
        case 4: SLENDER_ATTN_SHARED_NQ(4); break;
        case 5: SLENDER_ATTN_SHARED_NQ(5); break;
        case 6: SLENDER_ATTN_SHARED_NQ(6); break;
        case 7:
            if constexpr (CH_SZ == 32 && G <= 8) { SLENDER_ATTN_SHARED_NQ(7); }
            break;
        case 8:
            if constexpr (CH_SZ == 32 && G <= 8) { SLENDER_ATTN_SHARED_NQ(8); }
            break;
        default: break;
    }
#undef SLENDER_ATTN_SHARED_NQ
}

template <int G>
void launch_shared_g(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                     int64_t cap, const QsaShapes& s, float* part_acc, float* part_m, float* part_l, float* out,
                     int n_chunks, int ch_sz, int kv_mode, int64_t n_q, float scale, dim3 grid, long long stride,
                     const int32_t* phys_slots, cudaStream_t st, bool identity_pt = false,
                     const float* q_full = nullptr, float* out_f32 = nullptr, void* out_q8_1 = nullptr) {
    if (ch_sz == 32) {
        if (kv_mode == 4)
            launch_shared_nq<G, 4, 32>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                       grid, stride, phys_slots, st, identity_pt);
        else if (kv_mode == 1)
            launch_shared_nq<G, 1, 32>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                       grid, stride, phys_slots, st, identity_pt);
        else
            launch_shared_nq<G, 0, 32>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                       grid, stride, phys_slots, st, identity_pt);
    } else {
        if (kv_mode == 4)
            launch_shared_nq<G, 4, CHUNK>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                          grid, stride, phys_slots, st, identity_pt);
        else if (kv_mode == 1)
            launch_shared_nq<G, 1, CHUNK>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                          grid, stride, phys_slots, st, identity_pt);
        else
            launch_shared_nq<G, 0, CHUNK>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                          grid, stride, phys_slots, st, identity_pt);
    }
    if (out_q8_1 != nullptr) {
        launch_merge_l05<G, false, true>(part_acc, part_m, part_l, n_chunks, steps, (int) cap, stride,
                                         (unsigned) s.n_head, (unsigned) n_q, nullptr, q_full, out_f32, out_q8_1, st,
                                         ch_sz);
    } else {
        launch_merge<G>(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, out, stride, (unsigned) s.n_head,
                        (unsigned) n_q, st, ch_sz);
    }
}
#elif !defined(SLENDER_HIP_GFX906)
template <int G, int KV_MODE, int CH_SZ>
void launch_shared_nq_hip(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                          int64_t cap, const QsaShapes& s, float* part_acc, float* part_m, float* part_l, int n_chunks,
                          int64_t n_q, float scale, dim3 grid, long long stride, const int32_t* phys_slots,
                          cudaStream_t st) {
#define SLENDER_ATTN_SHARED_HIP_NQ(NQ_)                                                                              \
    attn_chunk_shared_hip_kernel<G, KV_MODE, CH_SZ, NQ_><<<grid, THREADS, 0, st>>>(                                 \
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,      \
        (int) cap, stride, phys_slots)
    switch (n_q) {
        case 2: SLENDER_ATTN_SHARED_HIP_NQ(2); break;
        case 3: SLENDER_ATTN_SHARED_HIP_NQ(3); break;
        case 4: SLENDER_ATTN_SHARED_HIP_NQ(4); break;
        case 5: SLENDER_ATTN_SHARED_HIP_NQ(5); break;
        case 6: SLENDER_ATTN_SHARED_HIP_NQ(6); break;
        case 7:
            if constexpr (G <= 8) { SLENDER_ATTN_SHARED_HIP_NQ(7); }
            break;
        case 8:
            if constexpr (G <= 8) { SLENDER_ATTN_SHARED_HIP_NQ(8); }
            break;
        default: break;
    }
#undef SLENDER_ATTN_SHARED_HIP_NQ
}

template <int G>
void launch_shared_g_hip(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* part_acc, float* part_m, float* part_l, float* out,
                         int n_chunks, int ch_sz, int kv_mode, int64_t n_q, float scale, dim3 grid, long long stride,
                         const int32_t* phys_slots, cudaStream_t st) {
    if (ch_sz == 32) {
        if (kv_mode == 4)
            launch_shared_nq_hip<G, 4, 32>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                           grid, stride, phys_slots, st);
        else if (kv_mode == 1)
            launch_shared_nq_hip<G, 1, 32>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                           grid, stride, phys_slots, st);
        else
            launch_shared_nq_hip<G, 0, 32>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                           grid, stride, phys_slots, st);
    } else {
        if (kv_mode == 4)
            launch_shared_nq_hip<G, 4, CHUNK>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                              grid, stride, phys_slots, st);
        else if (kv_mode == 1)
            launch_shared_nq_hip<G, 1, CHUNK>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                              grid, stride, phys_slots, st);
        else
            launch_shared_nq_hip<G, 0, CHUNK>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, n_chunks, n_q, scale,
                                              grid, stride, phys_slots, st);
    }
    launch_merge<G>(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, out, stride, (unsigned) s.n_head,
                    (unsigned) n_q, st, ch_sz);
}
#endif

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, SM120 8W / FP16 PV, SLENDER_ATTN_DAILY / PR #540); 0 is
// attn_chunk_kernel and 1 PR #540's kernel where it is built (the parity harness: never the environment).
template <int G>
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel,
                         int ch_sz = CHUNK, const int32_t* phys_slots = nullptr) {
    const int kv_mode = attn_kv_mode(pools);
    const int n_chunks = (int) ((cap + ch_sz - 1) / ch_sz);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(SLENDER_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: SLENDER_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    // Pillar A07: Disable LANE_CELL for KV_MODE == 4 (--kv nvfp4) on HIP (avoids 96-VGPR scalar uncoalesced loads).
#if defined(__HIPCC__)
    const bool lane_cell = kernel < 0 && lane_cell_attn() && kv_mode != 4;
#else
    const bool lane_cell = kernel < 0 && lane_cell_attn();
#endif
#if defined(SLENDER_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("SLENDER_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("SLENDER_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "slender attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define SLENDER_ATTN_LC(M) attn_chunk_kernel<G, M, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, phys_slots)
    if (lane_cell) {
        if (kv_mode == 4) SLENDER_ATTN_LC(4);
        else if (kv_mode == 3) SLENDER_ATTN_LC(3);
        else if (kv_mode == 2) SLENDER_ATTN_LC(2);
        else if (kv_mode == 1) SLENDER_ATTN_LC(1);
        else SLENDER_ATTN_LC(0);
    } else
#undef SLENDER_ATTN_LC
#if defined(SLENDER_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("SLENDER_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            attn_chunk_kernel<G, 1, false, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, phys_slots);
            static const bool trace = [] {
                const char* v = std::getenv("SLENDER_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "slender attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            attn_chunk_kernel<G, 1, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, phys_slots);
        }
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && (ch_sz == 32 || (kv_mode == 1 && fp16_pv_on()))) {
        const bool use_fp16_pv = (kv_mode == 1) && fp16_pv_on();
#define SLENDER_ATTN_SM80(M, CH_, FP16_) \
    launch_pdl(attn_chunk_sm80_kernel<G, M, CH_, FP16_>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, phys_slots)
        if (ch_sz == 32) {
            if (use_fp16_pv) SLENDER_ATTN_SM80(1, 32, true);
            else if (kv_mode == 4) SLENDER_ATTN_SM80(4, 32, false);
            else if (kv_mode == 3) SLENDER_ATTN_SM80(3, 32, false);
            else if (kv_mode == 2) SLENDER_ATTN_SM80(2, 32, false);
            else if (kv_mode == 1) SLENDER_ATTN_SM80(1, 32, false);
            else SLENDER_ATTN_SM80(0, 32, false);
        } else {
            SLENDER_ATTN_SM80(1, 64, true);
        }
#undef SLENDER_ATTN_SM80
    } else if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        attn_chunk_q8_v3_kernel<G><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                             scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, phys_slots);
    else
#endif
    if (kv_mode == 4) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
        if (kernel < 0 && hip_nvfp4_fast_on()) {
            attn_chunk_nvfp4_hip_kernel<G><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                     (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                     n_chunks, (int) cap, stride, phys_slots);
        } else
#endif
        SLENDER_ATTN_CHUNK_SEL(G, 4, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                   (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                   n_chunks, (int) cap, stride, phys_slots);
    } else if (kv_mode == 3)
        SLENDER_ATTN_CHUNK_SEL(G, 3, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                   (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                   n_chunks, (int) cap, stride, phys_slots);
    else if (kv_mode == 2)
        SLENDER_ATTN_CHUNK_SEL(G, 2, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                   (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                   n_chunks, (int) cap, stride, phys_slots);
    else if (kv_mode == 1)
        SLENDER_ATTN_CHUNK_SEL(G, 1, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                   (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                   n_chunks, (int) cap, stride, phys_slots);
    else
        SLENDER_ATTN_CHUNK_SEL(G, 0, pre)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                   (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                   n_chunks, (int) cap, stride, phys_slots);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
template <int G>
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st, int ch_sz = CHUNK) {
    const int n_chunks = (int) ((cap + ch_sz - 1) / ch_sz);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge<G>(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st, ch_sz);
}

template <int G>
void launch_slots_g(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, int kv_mode,
                    bool lane_cell, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#define SLENDER_ATTN_SLOTS(M, LC) attn_chunk_slots_kernel<G, M, LC><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 4) SLENDER_ATTN_SLOTS(4, true);
        else if (kv_mode == 3) SLENDER_ATTN_SLOTS(3, true);
        else if (kv_mode == 2) SLENDER_ATTN_SLOTS(2, true);
        else if (kv_mode == 1) SLENDER_ATTN_SLOTS(1, true);
        else SLENDER_ATTN_SLOTS(0, true);
    } else {
        if (kv_mode == 4) SLENDER_ATTN_SLOTS(4, false);
        else if (kv_mode == 3) SLENDER_ATTN_SLOTS(3, false);
        else if (kv_mode == 2) SLENDER_ATTN_SLOTS(2, false);
        else if (kv_mode == 1) SLENDER_ATTN_SLOTS(1, false);
        else SLENDER_ATTN_SLOTS(0, false);
    }
#undef SLENDER_ATTN_SLOTS
    launch_merge<G>(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                    (unsigned) n_q, st);
}

template <int G>
void launch_rows_g(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                   int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, int kv_mode,
                   cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#define SLENDER_ATTN_ROWS(M) attn_chunk_rows_kernel<G, M><<<grid, THREADS, 0, st>>>(q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (kv_mode == 4) SLENDER_ATTN_ROWS(4);
    else if (kv_mode == 3) SLENDER_ATTN_ROWS(3);
    else if (kv_mode == 2) SLENDER_ATTN_ROWS(2);
    else if (kv_mode == 1) SLENDER_ATTN_ROWS(1);
    else SLENDER_ATTN_ROWS(0);
#undef SLENDER_ATTN_ROWS
    launch_merge<G>(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                    (unsigned) n_q, st);
}

template <int G>
void launch_step_g(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                   int64_t cap, const QsaShapes& s, float* scratch, float* attn, int kv_mode, cudaStream_t st,
                   const int32_t* phys_slots = nullptr) {
    const int ch_sz = (sm120_8w_on() && s.n_head_kv <= 24) ? 32 : CHUNK;
    const int n_chunks = (int) ((cap + ch_sz - 1) / ch_sz);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
#if !defined(__HIPCC__)
    if (ch_sz == 32 || (kv_mode == 1 && fp16_pv_on())) {
        const bool use_fp16_pv = (kv_mode == 1) && fp16_pv_on();
#define SLENDER_ATTN_STEP_SM80(M, CH_, FP16_) \
    launch_pdl(attn_chunk_sm80_kernel<G, M, CH_, FP16_>, grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0LL, phys_slots)
        if (ch_sz == 32) {
            if (use_fp16_pv) SLENDER_ATTN_STEP_SM80(1, 32, true);
            else if (kv_mode == 4) SLENDER_ATTN_STEP_SM80(4, 32, false);
            else if (kv_mode == 3) SLENDER_ATTN_STEP_SM80(3, 32, false);
            else if (kv_mode == 2) SLENDER_ATTN_STEP_SM80(2, 32, false);
            else if (kv_mode == 1) SLENDER_ATTN_STEP_SM80(1, 32, false);
            else SLENDER_ATTN_STEP_SM80(0, 32, false);
        } else {
            SLENDER_ATTN_STEP_SM80(1, 64, true);
        }
#undef SLENDER_ATTN_STEP_SM80
    } else if (kv_mode == 1 && attn_v3_on())
        attn_chunk_q8_v3_kernel<G><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                             scale, part_acc, part_m, part_l, n_chunks, 0, 0, phys_slots);
    else
#endif
    if (kv_mode == 4) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
        if (hip_nvfp4_fast_on()) {
            attn_chunk_nvfp4_hip_kernel<G><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv,
                                                                     (int) s.page_size, scale, part_acc, part_m, part_l,
                                                                     n_chunks, 0, 0, phys_slots);
        } else
#endif
        SLENDER_ATTN_CHUNK(G, 4)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0, phys_slots);
    } else if (kv_mode == 3)
        SLENDER_ATTN_CHUNK(G, 3)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0, phys_slots);
    else if (kv_mode == 2)
        SLENDER_ATTN_CHUNK(G, 2)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0, phys_slots);
    else if (kv_mode == 1)
        SLENDER_ATTN_CHUNK(G, 1)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0, phys_slots);
    else
        SLENDER_ATTN_CHUNK(G, 0)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                          scale, part_acc, part_m, part_l, n_chunks, 0, 0, phys_slots);
    launch_merge<G>(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st, ch_sz);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, nullptr);
}

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           const int32_t* phys_slots) {
    if (n_q <= 0) return;
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || cap <= 0 || !scratch || (!ids && !phys_slots) || !steps ||
        (!pools.page_table && !phys_slots) || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int ch_sz = (!lane_cell_attn() && sm120_8w_on() && (n_q * s.n_head_kv <= 24)) ? 32 : CHUNK;
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    const int kv_mode = attn_kv_mode(pools);
    if (!lane_cell_attn() && sm_match_on() && !(kv_mode == 1 && fp16_pv_on())) {
        if (g == 12)
            launch_sm_matched_g<12, false>(q, pools, ids, steps, cap, s, scratch, attn, nullptr, nullptr, nullptr, n_q,
                                           st, phys_slots, false);
        else
            launch_sm_matched_g<8, false>(q, pools, ids, steps, cap, s, scratch, attn, nullptr, nullptr, nullptr, n_q,
                                          st, phys_slots, false);
    } else
#endif
    if (g == 12) {
        launch_chunks_batch<12>(q, pools, ids, steps, cap, s, scratch, n_q, st, -1, ch_sz, phys_slots);
        launch_merge_batch<12>(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st, ch_sz);
    } else {
        launch_chunks_batch<8>(q, pools, ids, steps, cap, s, scratch, n_q, st, -1, ch_sz, phys_slots);
        launch_merge_batch<8>(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st, ch_sz);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_batch_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                    const float* q_full, float* out_f32, void* out_q8_1, int64_t n_q, void* stream,
                                    const int32_t* phys_slots, bool identity_pt) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) scratch; (void) q_full;
    (void) out_f32; (void) out_q8_1; (void) n_q; (void) stream; (void) phys_slots; (void) identity_pt;
    return false;
#else
    if (!sm_match_on() || !fuse_gate_q8_on() || lane_cell_attn()) return false;
    if (n_q <= 0 || n_q > 65535) return false;
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || s.n_head_kv <= 0 || s.n_head_kv > 65535 || s.page_size <= 0 ||
        cap <= 0 || cap > 2147483647LL)
        return false;
    if (!q || !steps || !scratch || !q_full || !out_q8_1) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u) return false;
    if (!identity_pt && phys_slots == nullptr && (!ids || !pools.page_table)) return false;
    if (identity_pt && !ids) return false;
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 1 && fp16_pv_on()) return false;
    const bool incomplete =
        kv_mode == 4 ? (!pools.k_nvfp4 || !pools.v_nvfp4)
      : kv_mode == 3 ? (!pools.k_q || !pools.k_scale || !pools.v_q4)
      : kv_mode == 2 ? (!pools.k_q4 || !pools.v_q4)
      : kv_mode == 1 ? (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale)
                     : (!pools.k_pool || !pools.v_pool);
    if (incomplete) return false;

    cudaStream_t st = (cudaStream_t) stream;
    if (g == 12)
        launch_sm_matched_g<12, true>(q, pools, ids, steps, cap, s, scratch, nullptr, q_full, out_f32, out_q8_1, n_q,
                                      st, phys_slots, identity_pt);
    else
        launch_sm_matched_g<8, true>(q, pools, ids, steps, cap, s, scratch, nullptr, q_full, out_f32, out_q8_1, n_q,
                                     st, phys_slots, identity_pt);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

bool qsa_decode_attn_batch_shared_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                           const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                           uint64_t scratch_stride_floats, const float* q_full, float* out_f32,
                                           void* out_q8_1, int64_t n_q, void* stream, const int32_t* phys_slots,
                                           bool identity_pt) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) scratch;
    (void) scratch_stride_floats; (void) q_full; (void) out_f32; (void) out_q8_1; (void) n_q;
    (void) stream; (void) phys_slots; (void) identity_pt;
    return false;
#else
    if (!shared_kv_on() || !fuse_gate_q8_on() || lane_cell_attn()) return false;
    if (n_q < 2 || n_q > 8) return false;
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || s.n_head_kv <= 0 || s.n_head_kv > 65535 || s.page_size <= 0 ||
        cap <= 0 || cap > 2147483647LL)
        return false;
    if (!q || !steps || !scratch || !q_full || !out_q8_1) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u) return false;
    if (!identity_pt && phys_slots == nullptr && (!ids || !pools.page_table)) return false;
    if (identity_pt && !ids) return false;

    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode != 4 && kv_mode != 1 && kv_mode != 0) return false;
    if (kv_mode == 4 && (!pools.k_nvfp4 || !pools.v_nvfp4)) return false;
    if (kv_mode == 1 && (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    if (kv_mode == 1 && fp16_pv_on()) return false;

    const int64_t chunks32 = (cap + 31) / 32;
    const int64_t chunks64 = (cap + CHUNK - 1) / CHUNK;
    const uint64_t need32 = (uint64_t) chunks32 * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    const uint64_t need64 = (uint64_t) chunks64 * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    int ch_sz = 0;
    if (scratch_stride_floats >= need32) {
        ch_sz = 32;
    } else if (scratch_stride_floats >= need64) {
        ch_sz = CHUNK;
    } else {
        return false;
    }
    if (n_q > 6 && (ch_sz != 32 || g > 8)) return false;

    const int n_chunks = (int) ((cap + ch_sz - 1) / ch_sz);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * (size_t) s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * (size_t) s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 1u);
    const long long stride = (long long) scratch_stride_floats;
    cudaStream_t st = (cudaStream_t) stream;

    if (g == 8) {
        launch_shared_g<8>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, nullptr, n_chunks, ch_sz,
                           kv_mode, n_q, scale, grid, stride, phys_slots, st, identity_pt, q_full, out_f32, out_q8_1);
    } else {
        launch_shared_g<12>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, nullptr, n_chunks, ch_sz,
                            kv_mode, n_q, scale, grid, stride, phys_slots, st, identity_pt, q_full, out_f32, out_q8_1);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_shared_gated_q8: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

bool qsa_decode_attn_batch_shared(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                  const int32_t* steps, int64_t cap, const QsaShapes& s,
                                  float* scratch, uint64_t scratch_stride_floats, float* out,
                                  int64_t n_q, void* stream, const int32_t* phys_slots) {
#if defined(__HIPCC__) && defined(SLENDER_HIP_GFX906)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) scratch; (void) scratch_stride_floats; (void) out; (void) n_q;
    (void) stream; (void) phys_slots;
    return false;
#elif defined(__HIPCC__)
    if (!shared_kv_on()) return false;
    if (n_q < 2 || n_q > 8) return false;
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || s.n_head_kv <= 0 || s.n_head_kv > 65535 || s.page_size <= 0 ||
        cap <= 0 || cap > 2147483647LL)
        return false;
    if (!q || !steps || !scratch || !out) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u) return false;
    if (phys_slots == nullptr && (!ids || !pools.page_table)) return false;

    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode != 4 && kv_mode != 1 && kv_mode != 0) return false;
    if (lane_cell_attn() && kv_mode != 4) return false;
    if (kv_mode == 4 && (!pools.k_nvfp4 || !pools.v_nvfp4)) return false;
    if (kv_mode == 1 && (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    if (n_q > 6 && g > 8) return false;

    const int64_t chunks32 = (cap + 31) / 32;
    const int64_t chunks64 = (cap + CHUNK - 1) / CHUNK;
    const uint64_t need32 = (uint64_t) chunks32 * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    const uint64_t need64 = (uint64_t) chunks64 * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    int ch_sz = 0;
    if (scratch_stride_floats >= need32) {
        ch_sz = 32;
    } else if (scratch_stride_floats >= need64) {
        ch_sz = CHUNK;
    } else {
        return false;
    }

    const int n_chunks = (int) ((cap + ch_sz - 1) / ch_sz);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * (size_t) s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * (size_t) s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 1u);
    const long long stride = (long long) scratch_stride_floats;
    cudaStream_t st = (cudaStream_t) stream;

    if (g == 8) {
        launch_shared_g_hip<8>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, out, n_chunks, ch_sz,
                               kv_mode, n_q, scale, grid, stride, phys_slots, st);
    } else {
        launch_shared_g_hip<12>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, out, n_chunks, ch_sz,
                                kv_mode, n_q, scale, grid, stride, phys_slots, st);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    if (!shared_kv_on() || lane_cell_attn()) return false;
    if (n_q < 2 || n_q > 8) return false;
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || s.n_head_kv <= 0 || s.n_head_kv > 65535 || s.page_size <= 0 ||
        cap <= 0 || cap > 2147483647LL)
        return false;
    if (!q || !steps || !scratch || !out) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15u) != 0u) return false;
    if (phys_slots == nullptr && (!ids || !pools.page_table)) return false;

    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode != 4 && kv_mode != 1 && kv_mode != 0) return false;
    if (kv_mode == 4 && (!pools.k_nvfp4 || !pools.v_nvfp4)) return false;
    if (kv_mode == 1 && (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    if (kv_mode == 1 && fp16_pv_on()) return false;

    const int64_t chunks32 = (cap + 31) / 32;
    const int64_t chunks64 = (cap + CHUNK - 1) / CHUNK;
    const uint64_t need32 = (uint64_t) chunks32 * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    const uint64_t need64 = (uint64_t) chunks64 * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    int ch_sz = 0;
    if (scratch_stride_floats >= need32) {
        ch_sz = 32;
    } else if (scratch_stride_floats >= need64) {
        ch_sz = CHUNK;
    } else {
        return false;
    }
    if (n_q > 6 && (ch_sz != 32 || g > 8)) return false;

    const int n_chunks = (int) ((cap + ch_sz - 1) / ch_sz);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * (size_t) s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * (size_t) s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 1u);
    const long long stride = (long long) scratch_stride_floats;
    cudaStream_t st = (cudaStream_t) stream;

    if (g == 8) {
        launch_shared_g<8>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, out, n_chunks, ch_sz,
                           kv_mode, n_q, scale, grid, stride, phys_slots, st);
    } else {
        launch_shared_g<12>(q, pools, ids, steps, cap, s, part_acc, part_m, part_l, out, n_chunks, ch_sz,
                            kv_mode, n_q, scale, grid, stride, phys_slots, st);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kv_mode(pools.p[z]) != kv_mode) return false;
    }
#if defined(__HIPCC__)
    const bool lane_cell = lane_cell_attn() && kv_mode != 4;
#else
    const bool lane_cell = lane_cell_attn();
#endif
    // only where qsa_decode_attn_batch runs attn_chunk_kernel; its other variants keep the per-query calls
#if !defined(__HIPCC__)
    if (!lane_cell && (sm_match_on() || (sm120_8w_on() && s.n_head_kv <= 24) ||
                       (kv_mode == 1 && (fp16_pv_on() || attn_v3_on()))))
        return false;
#elif !defined(SLENDER_HIP_GFX906)
    if (kv_mode == 4 && hip_nvfp4_fast_on()) return false;
#endif
#if defined(SLENDER_ATTN_PRE75_BUILT)
    if (!lane_cell && pre75_attn()) return false;
#endif
#if defined(SLENDER_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("SLENDER_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    cudaStream_t st = (cudaStream_t) stream;
    if (g == 12) launch_slots_g<12>(q, pools, ids, steps, cap, s, scratch, attn, n_q, kv_mode, lane_cell, st);
    else launch_slots_g<8>(q, pools, ids, steps, cap, s, scratch, attn, n_q, kv_mode, lane_cell, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    const int g = qsa_group_size(s);
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || g == 0 || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("SLENDER_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
#if !defined(__HIPCC__)
    per_row = per_row || (!lane_cell_rows && (sm_match_on() || (sm120_8w_on() && s.n_head_kv <= 24) ||
                                              (kv_mode == 1 && (fp16_pv_on() || attn_v3_on()))));
#elif !defined(SLENDER_HIP_GFX906)
    per_row = per_row || (kv_mode == 4 && hip_nvfp4_fast_on());
#endif
#if defined(SLENDER_ATTN_PRE75_BUILT)
    per_row = per_row || pre75_attn();
#endif
#if defined(SLENDER_HIP_GFX906)
    per_row = true;
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
    if (g == 12) launch_rows_g<12>(q, rows, ids, steps, cap, s, scratch, attn, n_q, kv_mode, st);
    else launch_rows_g<8>(q, rows, ids, steps, cap, s, scratch, attn, n_q, kv_mode, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t ch = (sm120_8w_on() || sm_match_on()) ? 32 : CHUNK;
    const int64_t chunks = (cap + ch - 1) / ch;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream, nullptr);
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream,
                          const int32_t* phys_slots) {
    const int g = qsa_group_size(s);
    if (s.head_dim != HD || g == 0 || cap <= 0 || !scratch || (!ids && !phys_slots) || !step ||
        (!pools.page_table && !phys_slots)) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    const bool incomplete =
        kv_mode == 4 ? (!pools.k_nvfp4 || !pools.v_nvfp4)
      : kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
      : kv_mode == 2 ? (!pools.v_q4)
      : kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                     : (!pools.k_pool || !pools.v_pool);
    if (incomplete) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (!lane_cell_attn() && sm_match_on() && !(kv_mode == 1 && fp16_pv_on())) {
        if (g == 12)
            launch_sm_matched_g<12, false>(q, pools, ids, step, cap, s, scratch, attn, nullptr, nullptr, nullptr, 1, st,
                                           phys_slots, false);
        else
            launch_sm_matched_g<8, false>(q, pools, ids, step, cap, s, scratch, attn, nullptr, nullptr, nullptr, 1, st,
                                          phys_slots, false);
    } else
#endif
    if (g == 12) launch_step_g<12>(q, pools, ids, step, cap, s, scratch, attn, kv_mode, st, phys_slots);
    else launch_step_g<8>(q, pools, ids, step, cap, s, scratch, attn, kv_mode, st, phys_slots);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    const int g = qsa_group_size(s);
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || g == 0 || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || (daily_chunk != 0 && daily_chunk != 1)) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    if (g == 12) launch_chunks_batch<12>(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    else launch_chunks_batch<8>(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    const int g = qsa_group_size(s);
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || g == 0 || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    if (g == 12) launch_merge_batch<12>(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    else launch_merge_batch<8>(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace slender::kernels
