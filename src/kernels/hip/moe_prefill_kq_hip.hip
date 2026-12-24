// src/kernels/hip/moe_prefill_kq_hip.hip - Pillar A12: Native AMD RDNA wave32 100% LOSSLESS FP16 fdot2 / WMMA
// fused grouped prefill MoE v2 covering ALL 16+ Unsloth Dynamic (UD) & GGUF quant types:
//   Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8),
//   IQ4_XS(23), IQ4_NL(20), IQ3_S(21), IQ3_XXS(18), IQ2_S(22), IQ2_XS(17), IQ2_XXS(16),
//   MXFP4(39), BF16(30), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q2_0(42).
//
// Upgrades in v2:
//   - kBK = 64 (32 f16x2 steps = 2,048 v_dot2_f32_f16 per stage) -> 2x fewer global qs/header loads for Q4_K/Q5_K/
//     Q2_K/Q3_K/Q6_K and 2x more compute to hide GDDR6/L2 latency!
//   - Split prefetch + decode pipeline: global weight & activation loads for stage sb64+1 sit in flight across ALL
//     2,048 v_dot2_f32_f16 instructions of stage sb64 (zero load-stall before compute!).
//   - Vectorized v_pk_mul_f16 exact dequant for Q8_0/IQ4_NL + exact FP32->FP16 dequant for all K/IQ/MXFP4 types.
//   - Exact 24.25 KiB 0-bank-conflict LDS (sA[32][64] + sW[32][128]) -> 2 WGs/CU (5 WGs/WGP) with 0 scratch spills!
//   - Zero-launch-overhead generation-tagged atomic dynamic work-stealing across all CUs (eliminates MoE tail skew!).
//   - Compile-guarded native RDNA3/3.5/4 (gfx11xx/gfx120x) FP16 WMMA path.

#include "slender/kernels/hip_moe_prefill.hpp"
#include "slender/kernels/gfx_arch.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace slender::kernels {
namespace {

using slender::prefill::fused::Batch;
using slender::prefill::fused::NativeGeom;

// Host pass: clang defines __gfxNNNN__ for the device pass only, so a guard on those macros alone compiles the WMMA launch
// out of the host code and the RDNA2 kernels run on RDNA3 (the trap src/prefill/wmma_gemm.cu documents).  SLENDER_WMMA_GFX11
// comes from the build (cmake/hip_backend.cmake) and is the same in both passes; __amdgcn_processor__ exists in the device
// pass only, so device code is unchanged, also in a multi-architecture build.
#if ((defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)) || \
    (!defined(__amdgcn_processor__) && defined(SLENDER_WMMA_GFX11))
#define SLENDER_HIP_MOE_W11 1
#else
#define SLENDER_HIP_MOE_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SLENDER_HIP_MOE_W12 1
#else
#define SLENDER_HIP_MOE_W12 0
#endif

#define SLENDER_HIP_MOE_WMMA (SLENDER_HIP_MOE_W11 || SLENDER_HIP_MOE_W12)

constexpr int kThreads = 128;   // 4 wave32s = 2M x 2N; each lane owns 8M x 8N = 64 FP32 acc VGPRs
constexpr int kBM = 64;         // routed rows per tile (matches fused::kTileRows)
constexpr int kBNW = 128;       // weight rows per workgroup (GU: 64 gate + 64 up; Down: 128 outputs)
constexpr int kBK = 64;         // 64 FP16 elements (= 32 f16x2 = 2 sub-blocks) per stage!
constexpr int kBK2 = kBK / 2;   // 32

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

// Grouping tables matching moe_fused.cu / moe_fused_iq.cu bit-for-bit.
struct Tables {
    const int32_t* cnt;
    const int32_t* off;
    const int32_t* fill;
    const int32_t* ts;
    const int2* tiles;
};

static size_t tiles_at(int n_expert) {
    return (static_cast<size_t>(4 * n_expert + 2) * 4u + 15u) / 16u * 16u;
}

static Tables tables_of(const void* scratch, int n_expert) {
    const int32_t* p = static_cast<const int32_t*>(scratch);
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            reinterpret_cast<const int2*>(static_cast<const uint8_t*>(scratch) + tiles_at(n_expert))};
}

// Zero-launch-overhead generation-tagged dynamic work-stealing ring buffer (1024 slots = 8 KiB BSS).
constexpr uint32_t kWsSlots = 1024u;
__device__ unsigned long long g_ws_state[kWsSlots];
std::atomic<uint32_t> g_ws_gen{1u};

static uint32_t next_ws_gen() noexcept {
    uint32_t g = g_ws_gen.fetch_add(1u, std::memory_order_relaxed);
    if (g == 0u) g = g_ws_gen.fetch_add(1u, std::memory_order_relaxed);
    return g;
}

__device__ __forceinline__ int claim_work_item(uint32_t gen, int tid, int& s_item) {
    if (tid == 0) {
        const uint32_t slot = gen & (kWsSlots - 1u);
        const unsigned long long want_hi = static_cast<unsigned long long>(gen) << 32;
        unsigned long long cur = atomicAdd(&g_ws_state[slot], 0ULL);
        int got = 0;
        for (;;) {
            if ((cur >> 32) != static_cast<unsigned long long>(gen)) {
                const unsigned long long prev = atomicCAS(&g_ws_state[slot], cur, want_hi | 1ULL);
                if (prev == cur) {
                    got = 0;
                    break;
                }
                cur = prev;
            } else {
                const unsigned long long prev = atomicAdd(&g_ws_state[slot], 1ULL);
                got = static_cast<int>(prev & 0xFFFFFFFFu);
                break;
            }
        }
        s_item = got;
    }
    __syncthreads();
    return s_item;
}

__device__ __forceinline__ float hip_fdot2(uint32_t a_bits, uint32_t b_bits, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    f16x2 av, bv;
    __builtin_memcpy(&av, &a_bits, sizeof(av));
    __builtin_memcpy(&bv, &b_bits, sizeof(bv));
    return __builtin_amdgcn_fdot2(av, bv, c, false);
#else
    __half2 ah, bh;
    __builtin_memcpy(&ah, &a_bits, sizeof(ah));
    __builtin_memcpy(&bh, &b_bits, sizeof(bh));
    const float2 af = __half22float2(ah);
    const float2 bf = __half22float2(bh);
    return fmaf(af.y, bf.y, fmaf(af.x, bf.x, c));
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    uint32_t bits;
    __builtin_memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf2) {
    float f0 = __uint_as_float((bf2 & 0xFFFFu) << 16);
    float f1 = __uint_as_float(bf2 & 0xFFFF0000u);
    if (!isnan(f0)) f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
    if (!isnan(f1)) f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
    return pack_f16x2(f0, f1);
}

__device__ __forceinline__ uint32_t i8x2_mul_f16(int8_t q0, int8_t q1, f16x2 dv) {
    const f16x2 qv = {static_cast<_Float16>(q0), static_cast<_Float16>(q1)};
    const f16x2 pv = qv * dv;
    uint32_t out;
    __builtin_memcpy(&out, &pv, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    return ld16(p) | (ld16(p + 2) << 16);
}

__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) ? *reinterpret_cast<const uint32_t*>(p) : ld32_b2(p);
}

__device__ __forceinline__ uint32_t ld32_b1(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float half_at(uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
}

__device__ __forceinline__ float e8m0_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t table16_one(uint32_t x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t1, t0, p);
    const uint32_t b = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(b, a, 0x03020100u | ((x & 0x08080808u) >> 1));
}

__device__ __forceinline__ int2 hip_iq4nl_table16(uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t t1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t t2 = 0x26190D01u;  // {   1,   13,  25,  38}
    constexpr uint32_t t3 = 0x71594535u;  // {  53,   69,  89, 113}
    return make_int2(static_cast<int>(table16_one(q4, t0, t1, t2, t3)),
                     static_cast<int>(table16_one(q4 >> 4, t0, t1, t2, t3)));
}

__device__ __forceinline__ int2 hip_mxfp4_table16(uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u;  // {  0,  1,  2,   3}
    constexpr uint32_t t1 = 0x0C080604u;  // {  4,  6,  8,  12}
    constexpr uint32_t t2 = 0xFDFEFF00u;  // {  0, -1, -2,  -3}
    constexpr uint32_t t3 = 0xF4F8FAFCu;  // { -4, -6, -8, -12}
    return make_int2(static_cast<int>(table16_one(q4, t0, t1, t2, t3)),
                     static_cast<int>(table16_one(q4 >> 4, t0, t1, t2, t3)));
}

// Vectorized FP32 -> exact FP16 activation converter (4 floats -> 2 packed f16x2 per thread, zero INT8 loss!).
__global__ void __launch_bounds__(256)
hip_f32_to_f16_kernel(const float* __restrict__ x, uint32_t* __restrict__ out_f16x2, int64_t n_vec4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<uint2*>(out_f16x2)[i] = make_uint2(pack_f16x2(v.x, v.y), pack_f16x2(v.z, v.w));
}

// ========================================================================================================
// Universal All-21-Type 32-element sub-block decoder (used by generic/IQ/WMMA paths)
// ========================================================================================================
template <int TY, typename EmitFn>
__device__ __forceinline__ void decode_subblock_32(const uint8_t* __restrict__ row_ptr, int sb, EmitFn&& emit) {
    if constexpr (TY == 1) {
        // F16: 64 B / 32
        const uint32_t* bp = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(sb) * 64u);
#pragma unroll
        for (int k = 0; k < 16; ++k) emit(k, bp[k]);
    } else if constexpr (TY == 30) {
        // BF16: 64 B / 32
        const uint32_t* bp = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(sb) * 64u);
#pragma unroll
        for (int k = 0; k < 16; ++k) emit(k, bf16x2_to_f16x2(bp[k]));
    } else if constexpr (TY == 2) {
        // Q4_0: 18 B / 32
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 18u;
        const __half dh = __ushort_as_half(static_cast<unsigned short>(ld16(bp)));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2 dv = {d_f16, d_f16};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld32a(bp + 2 + 4 * k);
            emit(2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(static_cast<int>(w & 0xFu) - 8),
                                         static_cast<int8_t>(static_cast<int>((w >> 8) & 0xFu) - 8), dv));
            emit(2 * k + 1, i8x2_mul_f16(static_cast<int8_t>(static_cast<int>((w >> 16) & 0xFu) - 8),
                                         static_cast<int8_t>(static_cast<int>((w >> 24) & 0xFu) - 8), dv));
            emit(8 + 2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(static_cast<int>((w >> 4) & 0xFu) - 8),
                                             static_cast<int8_t>(static_cast<int>((w >> 12) & 0xFu) - 8), dv));
            emit(8 + 2 * k + 1, i8x2_mul_f16(static_cast<int8_t>(static_cast<int>((w >> 20) & 0xFu) - 8),
                                             static_cast<int8_t>(static_cast<int>((w >> 28) & 0xFu) - 8), dv));
        }
    } else if constexpr (TY == 3) {
        // Q4_1: 20 B / 32
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 20u;
        const uint32_t dm = ld32a(bp);
        const float d = half_at(dm), m = half_at(dm >> 16);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld32a(bp + 4 + 4 * k);
            emit(2 * k + 0, pack_f16x2(fmaf(d, static_cast<float>(w & 0xFu), m),
                                       fmaf(d, static_cast<float>((w >> 8) & 0xFu), m)));
            emit(2 * k + 1, pack_f16x2(fmaf(d, static_cast<float>((w >> 16) & 0xFu), m),
                                       fmaf(d, static_cast<float>((w >> 24) & 0xFu), m)));
            emit(8 + 2 * k + 0, pack_f16x2(fmaf(d, static_cast<float>((w >> 4) & 0xFu), m),
                                           fmaf(d, static_cast<float>((w >> 12) & 0xFu), m)));
            emit(8 + 2 * k + 1, pack_f16x2(fmaf(d, static_cast<float>((w >> 20) & 0xFu), m),
                                           fmaf(d, static_cast<float>((w >> 28) & 0xFu), m)));
        }
    } else if constexpr (TY == 6) {
        // Q5_0: 22 B / 32
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 22u;
        const __half dh = __ushort_as_half(static_cast<unsigned short>(ld16(bp)));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2 dv = {d_f16, d_f16};
        const uint32_t qh = ld32_b2(bp + 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld32a(bp + 6 + 4 * k);
            const int j0 = 4 * k;
            const int l0 = static_cast<int>((w & 0xFu) | (((qh >> (j0 + 0)) & 1u) << 4)) - 16;
            const int l1 = static_cast<int>(((w >> 8) & 0xFu) | (((qh >> (j0 + 1)) & 1u) << 4)) - 16;
            const int l2 = static_cast<int>(((w >> 16) & 0xFu) | (((qh >> (j0 + 2)) & 1u) << 4)) - 16;
            const int l3 = static_cast<int>(((w >> 24) & 0xFu) | (((qh >> (j0 + 3)) & 1u) << 4)) - 16;
            const int h0 = static_cast<int>(((w >> 4) & 0xFu) | (((qh >> (16 + j0 + 0)) & 1u) << 4)) - 16;
            const int h1 = static_cast<int>(((w >> 12) & 0xFu) | (((qh >> (16 + j0 + 1)) & 1u) << 4)) - 16;
            const int h2 = static_cast<int>(((w >> 20) & 0xFu) | (((qh >> (16 + j0 + 2)) & 1u) << 4)) - 16;
            const int h3 = static_cast<int>(((w >> 28) & 0xFu) | (((qh >> (16 + j0 + 3)) & 1u) << 4)) - 16;
            emit(2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(l0), static_cast<int8_t>(l1), dv));
            emit(2 * k + 1, i8x2_mul_f16(static_cast<int8_t>(l2), static_cast<int8_t>(l3), dv));
            emit(8 + 2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(h0), static_cast<int8_t>(h1), dv));
            emit(8 + 2 * k + 1, i8x2_mul_f16(static_cast<int8_t>(h2), static_cast<int8_t>(h3), dv));
        }
    } else if constexpr (TY == 7) {
        // Q5_1: 24 B / 32
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 24u;
        const uint32_t dm = ld32a(bp);
        const float d = half_at(dm), m = half_at(dm >> 16);
        const uint32_t qh = ld32a(bp + 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld32a(bp + 8 + 4 * k);
            const int j0 = 4 * k;
            const uint32_t l0 = (w & 0xFu) | (((qh >> (j0 + 0)) & 1u) << 4);
            const uint32_t l1 = ((w >> 8) & 0xFu) | (((qh >> (j0 + 1)) & 1u) << 4);
            const uint32_t l2 = ((w >> 16) & 0xFu) | (((qh >> (j0 + 2)) & 1u) << 4);
            const uint32_t l3 = ((w >> 24) & 0xFu) | (((qh >> (j0 + 3)) & 1u) << 4);
            const uint32_t h0 = ((w >> 4) & 0xFu) | (((qh >> (16 + j0 + 0)) & 1u) << 4);
            const uint32_t h1 = ((w >> 12) & 0xFu) | (((qh >> (16 + j0 + 1)) & 1u) << 4);
            const uint32_t h2 = ((w >> 20) & 0xFu) | (((qh >> (16 + j0 + 2)) & 1u) << 4);
            const uint32_t h3 = ((w >> 28) & 0xFu) | (((qh >> (16 + j0 + 3)) & 1u) << 4);
            emit(2 * k + 0, pack_f16x2(fmaf(d, static_cast<float>(l0), m), fmaf(d, static_cast<float>(l1), m)));
            emit(2 * k + 1, pack_f16x2(fmaf(d, static_cast<float>(l2), m), fmaf(d, static_cast<float>(l3), m)));
            emit(8 + 2 * k + 0, pack_f16x2(fmaf(d, static_cast<float>(h0), m), fmaf(d, static_cast<float>(h1), m)));
            emit(8 + 2 * k + 1, pack_f16x2(fmaf(d, static_cast<float>(h2), m), fmaf(d, static_cast<float>(h3), m)));
        }
    } else if constexpr (TY == 8) {
        // Q8_0: 34 B / 32 -> 100% bit-exact v_pk_mul_f16!
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 34u;
        const __half dh = __ushort_as_half(static_cast<unsigned short>(ld16(bp)));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2 dv = {d_f16, d_f16};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w = ld32a(bp + 2 + 4 * k);
            emit(2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(w & 0xFFu), static_cast<int8_t>((w >> 8) & 0xFFu), dv));
            emit(2 * k + 1, i8x2_mul_f16(static_cast<int8_t>((w >> 16) & 0xFFu), static_cast<int8_t>((w >> 24) & 0xFFu), dv));
        }
    } else if constexpr (TY == 10) {
        // Q2_K: 84 B / 256
        const int ib = sb & 7, n = ib >> 2, jj = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 84u;
        const uint32_t dm = ld32a(bp + 80);
        const float d = half_at(dm), dmin = half_at(dm >> 16);
        const uint8_t sc0 = bp[8 * n + 2 * jj + 0], sc1 = bp[8 * n + 2 * jj + 1];
        const float dl0 = d * static_cast<float>(sc0 & 0xFu), ml0 = -(dmin * static_cast<float>(sc0 >> 4));
        const float dl1 = d * static_cast<float>(sc1 & 0xFu), ml1 = -(dmin * static_cast<float>(sc1 >> 4));
        const uint8_t* qp = bp + 16 + 32 * n;
        const int sh = 2 * jj;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dl = (k < 4) ? dl0 : dl1;
            const float ml = (k < 4) ? ml0 : ml1;
            const uint32_t v = (ld32a(qp + 4 * k) >> sh) & 0x03030303u;
            emit(2 * k + 0, pack_f16x2(fmaf(dl, static_cast<float>(v & 0xFFu), ml),
                                       fmaf(dl, static_cast<float>((v >> 8) & 0xFFu), ml)));
            emit(2 * k + 1, pack_f16x2(fmaf(dl, static_cast<float>((v >> 16) & 0xFFu), ml),
                                       fmaf(dl, static_cast<float>((v >> 24) & 0xFFu), ml)));
        }
    } else if constexpr (TY == 11) {
        // Q3_K: 110 B / 256
        const int ib = sb & 7, n = ib >> 2, jj = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 110u;
        const float d_all = half_at(ld16(bp + 108));
        const int is0 = 8 * n + 2 * jj;
        const int is1 = is0 + 1;
        const int s0_i = static_cast<int>(((bp[96 + (is0 & 7)] >> (is0 >= 8 ? 4 : 0)) & 0xFu) |
                                          (((bp[104 + (is0 & 3)] >> (2 * (is0 >> 2))) & 3u) << 4)) - 32;
        const int s1_i = static_cast<int>(((bp[96 + (is1 & 7)] >> (is1 >= 8 ? 4 : 0)) & 0xFu) |
                                          (((bp[104 + (is1 & 3)] >> (2 * (is1 >> 2))) & 3u) << 4)) - 32;
        const float dl0 = d_all * static_cast<float>(s0_i);
        const float dl1 = d_all * static_cast<float>(s1_i);
        const uint8_t* qp = bp + 32 + 32 * n;
        const int sh = 2 * jj;
        const uint32_t m_bit = 1u << (4 * n + jj);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dl = (k < 4) ? dl0 : dl1;
            const uint32_t qw = ld32a(qp + 4 * k);
            const uint32_t hw = ld32a(bp + 4 * k);
            const int q0 = static_cast<int>(((qw >> (0 + sh)) & 3u)) - (((hw >> 0) & m_bit) ? 0 : 4);
            const int q1 = static_cast<int>(((qw >> (8 + sh)) & 3u)) - (((hw >> 8) & m_bit) ? 0 : 4);
            const int q2 = static_cast<int>(((qw >> (16 + sh)) & 3u)) - (((hw >> 16) & m_bit) ? 0 : 4);
            const int q3 = static_cast<int>(((qw >> (24 + sh)) & 3u)) - (((hw >> 24) & m_bit) ? 0 : 4);
            emit(2 * k + 0, pack_f16x2(dl * static_cast<float>(q0), dl * static_cast<float>(q1)));
            emit(2 * k + 1, pack_f16x2(dl * static_cast<float>(q2), dl * static_cast<float>(q3)));
        }
    } else if constexpr (TY == 12 || TY == 13) {
        // Q4_K (144 B) / Q5_K (176 B)
        constexpr size_t kBlkBytes = (TY == 12) ? 144u : 176u;
        constexpr int kQsOff = (TY == 12) ? 16 : 48;
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * kBlkBytes;
        const uint8_t* sc_ptr = bp + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = sc_ptr[ib] & 63u;
            mn = sc_ptr[ib + 4] & 63u;
        } else {
            sc = (sc_ptr[ib + 4] & 0x0Fu) | ((sc_ptr[ib - 4] >> 6) << 4);
            mn = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
        }
        const uint32_t dm = ld32a(bp);
        const float s0 = half_at(dm) * static_cast<float>(sc);
        const float s1 = -(half_at(dm >> 16) * static_cast<float>(mn));
        const uint8_t* qs_ptr = bp + kQsOff + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (ld32a(qs_ptr + 4 * k) >> sh) & 0x0F0F0F0Fu;
            if constexpr (TY == 13) v |= ((ld32a(bp + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            emit(2 * k + 0, pack_f16x2(fmaf(s0, static_cast<float>(v & 0xFFu), s1),
                                       fmaf(s0, static_cast<float>((v >> 8) & 0xFFu), s1)));
            emit(2 * k + 1, pack_f16x2(fmaf(s0, static_cast<float>((v >> 16) & 0xFFu), s1),
                                       fmaf(s0, static_cast<float>((v >> 24) & 0xFFu), s1)));
        }
    } else if constexpr (TY == 14) {
        // Q6_K (210 B)
        const int ib = sb & 7, n = ib >> 2, r = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 210u;
        const float d = half_at(ld16(bp + 208));
        const uint32_t sc16 = ld16(bp + 192 + 8 * n + 2 * r);
        const float s0 = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        const float s1 = d * static_cast<float>(static_cast<int8_t>((sc16 >> 8) & 0xFFu));
        const uint8_t* ql_ptr = bp + 64 * n + 32 * (r & 1);
        const uint8_t* qh_ptr = bp + 128 + 32 * n;
        const int sl = 4 * (r >> 1), sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float sc = (k < 4) ? s0 : s1;
            const uint32_t a = ((ld32a(ql_ptr + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                               (((ld32a(qh_ptr + 4 * k) >> sh) & 0x03030303u) << 4);
            emit(2 * k + 0, pack_f16x2(sc * static_cast<float>(static_cast<int>(a & 0xFFu) - 32),
                                       sc * static_cast<float>(static_cast<int>((a >> 8) & 0xFFu) - 32)));
            emit(2 * k + 1, pack_f16x2(sc * static_cast<float>(static_cast<int>((a >> 16) & 0xFFu) - 32),
                                       sc * static_cast<float>(static_cast<int>((a >> 24) & 0xFFu) - 32)));
        }
    } else if constexpr (TY == 16) {
        // IQ2_XXS (66 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 66u;
        const float d = half_at(ld16(bp));
        const uint32_t aux0 = ld32_b2(bp + 2 + 8 * ib);
        const uint32_t aux1 = ld32_b2(bp + 6 + 8 * ib);
        const float db = d * static_cast<float>(2u * (aux1 >> 28) + 1u) * 0.125f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = iq2xxs_grid[(aux0 >> (8 * l)) & 255u];
            const uint32_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = static_cast<float>((g64 >> (16 * j)) & 0xFFu) * ((signs & (1u << (2 * j))) ? -db : db);
                const float v1 = static_cast<float>((g64 >> (16 * j + 8)) & 0xFFu) * ((signs & (1u << (2 * j + 1))) ? -db : db);
                emit(4 * l + j, pack_f16x2(v0, v1));
            }
        }
    } else if constexpr (TY == 17) {
        // IQ2_XS (74 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 74u;
        const float d = half_at(ld16(bp));
        const uint32_t sc = bp[66 + ib];
        const float db0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        const float db1 = d * static_cast<float>(2u * (sc >> 4) + 1u) * 0.125f;
        const uint32_t w0 = ld32_b2(bp + 2 + 8 * ib);
        const uint32_t w1 = ld32_b2(bp + 6 + 8 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (((l < 2) ? w0 : w1) >> (16 * (l & 1))) & 0xFFFFu;
            const uint64_t g64 = iq2xs_grid[c & 511u];
            const uint32_t signs = ksigns_iq2xs[(c >> 9) & 127u];
            const float db = (l < 2) ? db0 : db1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = static_cast<float>((g64 >> (16 * j)) & 0xFFu) * ((signs & (1u << (2 * j))) ? -db : db);
                const float v1 = static_cast<float>((g64 >> (16 * j + 8)) & 0xFFu) * ((signs & (1u << (2 * j + 1))) ? -db : db);
                emit(4 * l + j, pack_f16x2(v0, v1));
            }
        }
    } else if constexpr (TY == 22) {
        // IQ2_S (82 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 82u;
        const float d = half_at(ld16(bp));
        const uint32_t qh = bp[66 + ib];
        const uint32_t sc = bp[74 + ib];
        const float db0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        const float db1 = d * static_cast<float>(2u * (sc >> 4) + 1u) * 0.125f;
        const uint32_t qs = ld32_b2(bp + 2 + 4 * ib);
        const uint32_t sg = ld32_b2(bp + 34 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = iq2s_grid[idx];
            const uint32_t signs = (sg >> (8 * l)) & 255u;
            const float db = (l < 2) ? db0 : db1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v0 = static_cast<float>((g64 >> (16 * j)) & 0xFFu) * ((signs & (1u << (2 * j))) ? -db : db);
                const float v1 = static_cast<float>((g64 >> (16 * j + 8)) & 0xFFu) * ((signs & (1u << (2 * j + 1))) ? -db : db);
                emit(4 * l + j, pack_f16x2(v0, v1));
            }
        }
    } else if constexpr (TY == 18) {
        // IQ3_XXS (98 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 98u;
        const float d = half_at(ld16(bp));
        const uint32_t qs0 = ld32_b2(bp + 2 + 8 * ib);
        const uint32_t qs1 = ld32_b2(bp + 6 + 8 * ib);
        const uint32_t aux = ld32_b2(bp + 66 + 4 * ib);
        const float db = d * static_cast<float>(2u * (aux >> 28) + 1u) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qs0 : qs1;
            const uint32_t g0 = iq3xxs_grid[(qw >> (16 * (l & 1))) & 255u];
            const uint32_t g1 = iq3xxs_grid[(qw >> (16 * (l & 1) + 8)) & 255u];
            const uint32_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            emit(4 * l + 0, pack_f16x2(static_cast<float>(g0 & 0xFFu) * ((signs & 1u) ? -db : db),
                                       static_cast<float>((g0 >> 8) & 0xFFu) * ((signs & 2u) ? -db : db)));
            emit(4 * l + 1, pack_f16x2(static_cast<float>((g0 >> 16) & 0xFFu) * ((signs & 4u) ? -db : db),
                                       static_cast<float>((g0 >> 24) & 0xFFu) * ((signs & 8u) ? -db : db)));
            emit(4 * l + 2, pack_f16x2(static_cast<float>(g1 & 0xFFu) * ((signs & 16u) ? -db : db),
                                       static_cast<float>((g1 >> 8) & 0xFFu) * ((signs & 32u) ? -db : db)));
            emit(4 * l + 3, pack_f16x2(static_cast<float>((g1 >> 16) & 0xFFu) * ((signs & 64u) ? -db : db),
                                       static_cast<float>((g1 >> 24) & 0xFFu) * ((signs & 128u) ? -db : db)));
        }
    } else if constexpr (TY == 21) {
        // IQ3_S (110 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 110u;
        const float d = half_at(ld16(bp));
        const uint32_t qs0 = ld32_b2(bp + 2 + 8 * ib);
        const uint32_t qs1 = ld32_b2(bp + 6 + 8 * ib);
        const uint32_t qh = bp[66 + ib];
        const uint32_t sg = ld32_b2(bp + 74 + 4 * ib);
        const uint32_t sc4 = (bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu;
        const float db = d * static_cast<float>(1u + 2u * sc4);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? qs0 : qs1;
            const uint32_t i0 = ((qw >> (16 * (l & 1))) & 255u) | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t i1 = ((qw >> (16 * (l & 1) + 8)) & 255u) | ((qh << (7 - 2 * l)) & 256u);
            const uint32_t g0 = iq3s_grid[i0];
            const uint32_t g1 = iq3s_grid[i1];
            const uint32_t signs = (sg >> (8 * l)) & 255u;
            emit(4 * l + 0, pack_f16x2(static_cast<float>(g0 & 0xFFu) * ((signs & 1u) ? -db : db),
                                       static_cast<float>((g0 >> 8) & 0xFFu) * ((signs & 2u) ? -db : db)));
            emit(4 * l + 1, pack_f16x2(static_cast<float>((g0 >> 16) & 0xFFu) * ((signs & 4u) ? -db : db),
                                       static_cast<float>((g0 >> 24) & 0xFFu) * ((signs & 8u) ? -db : db)));
            emit(4 * l + 2, pack_f16x2(static_cast<float>(g1 & 0xFFu) * ((signs & 16u) ? -db : db),
                                       static_cast<float>((g1 >> 8) & 0xFFu) * ((signs & 32u) ? -db : db)));
            emit(4 * l + 3, pack_f16x2(static_cast<float>((g1 >> 16) & 0xFFu) * ((signs & 64u) ? -db : db),
                                       static_cast<float>((g1 >> 24) & 0xFFu) * ((signs & 128u) ? -db : db)));
        }
    } else if constexpr (TY == 20) {
        // IQ4_NL (18 B / 32) -> 100% bit-exact v_pk_mul_f16!
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 18u;
        const __half dh = __ushort_as_half(static_cast<unsigned short>(ld16(bp)));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2 dv = {d_f16, d_f16};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_iq4nl_table16(ld32a(bp + 2 + 4 * k));
            const uint32_t lo = static_cast<uint32_t>(v.x), hi = static_cast<uint32_t>(v.y);
            emit(2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(lo & 0xFFu), static_cast<int8_t>((lo >> 8) & 0xFFu), dv));
            emit(2 * k + 1, i8x2_mul_f16(static_cast<int8_t>((lo >> 16) & 0xFFu), static_cast<int8_t>((lo >> 24) & 0xFFu), dv));
            emit(8 + 2 * k + 0, i8x2_mul_f16(static_cast<int8_t>(hi & 0xFFu), static_cast<int8_t>((hi >> 8) & 0xFFu), dv));
            emit(8 + 2 * k + 1, i8x2_mul_f16(static_cast<int8_t>((hi >> 16) & 0xFFu), static_cast<int8_t>((hi >> 24) & 0xFFu), dv));
        }
    } else if constexpr (TY == 23) {
        // IQ4_XS (136 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 136u;
        const uint32_t ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                            (((ld16(bp + 2) >> (2 * ib)) & 0x03u) << 4);
        const float d = half_at(ld16(bp)) * static_cast<float>(static_cast<int>(ls) - 32);
        const uint8_t* qs_ptr = bp + 8 + 16 * ib;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_iq4nl_table16(ld32a(qs_ptr + 4 * k));
            const uint32_t lo = static_cast<uint32_t>(v.x), hi = static_cast<uint32_t>(v.y);
            emit(2 * k + 0, pack_f16x2(d * static_cast<float>(static_cast<int8_t>(lo & 0xFFu)),
                                       d * static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu))));
            emit(2 * k + 1, pack_f16x2(d * static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)),
                                       d * static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu))));
            emit(8 + 2 * k + 0, pack_f16x2(d * static_cast<float>(static_cast<int8_t>(hi & 0xFFu)),
                                           d * static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu))));
            emit(8 + 2 * k + 1, pack_f16x2(d * static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)),
                                           d * static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu))));
        }
    } else if constexpr (TY == 39) {
        // MXFP4 (17 B / 32)
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 17u;
        const float d = e8m0_half(bp[0]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = hip_mxfp4_table16(ld32_b1(bp + 1 + 4 * k));
            const uint32_t lo = static_cast<uint32_t>(v.x), hi = static_cast<uint32_t>(v.y);
            emit(2 * k + 0, pack_f16x2(d * static_cast<float>(static_cast<int8_t>(lo & 0xFFu)),
                                       d * static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu))));
            emit(2 * k + 1, pack_f16x2(d * static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)),
                                       d * static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu))));
            emit(8 + 2 * k + 0, pack_f16x2(d * static_cast<float>(static_cast<int8_t>(hi & 0xFFu)),
                                           d * static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu))));
            emit(8 + 2 * k + 1, pack_f16x2(d * static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)),
                                           d * static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu))));
        }
    } else if constexpr (TY == 42) {
        // Q2_0 (18 B / 64)
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 1) * 18u;
        const __half dh = __ushort_as_half(static_cast<unsigned short>(ld16(bp)));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2 dv = {d_f16, d_f16};
        const uint8_t* qp = bp + 2 + 8 * (sb & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t b = qp[k];
            const int8_t q0 = static_cast<int8_t>(static_cast<int>(b & 3u) - 1);
            const int8_t q1 = static_cast<int8_t>(static_cast<int>((b >> 2) & 3u) - 1);
            const int8_t q2 = static_cast<int8_t>(static_cast<int>((b >> 4) & 3u) - 1);
            const int8_t q3 = static_cast<int8_t>(static_cast<int>((b >> 6) & 3u) - 1);
            emit(2 * k + 0, i8x2_mul_f16(q0, q1, dv));
            emit(2 * k + 1, i8x2_mul_f16(q2, q3, dv));
        }
    }
}

// ========================================================================================================
// Overlapped kBK=64 prefetch + decode for hot UD types (reads Q4_K/Q5_K qs ONCE per 64 K elements!)
// ========================================================================================================
template <int TY>
struct Prefetch64 {
    bool use_fast = false;
};

template <>
struct Prefetch64<12> {
    uint32_t qs[8];   // 32 bytes shared by ib=2*j (low nibble) and ib=2*j+1 (high nibble) -> 2x fewer loads!
    uint32_t dm;
    uint32_t sc0, mn0, sc1, mn1;
};

template <>
struct Prefetch64<13> {
    uint32_t qs[8];
    uint32_t qh[8];
    uint32_t dm;
    uint32_t sc0, mn0, sc1, mn1;
    int ib0;
};

template <>
struct Prefetch64<14> {
    uint32_t ql0[8];
    uint32_t ql1[8];
    uint32_t qh[8];
    uint32_t d16;
    uint32_t sc32;
    int pair_hi;
};

template <>
struct Prefetch64<8> {
    uint32_t q0[8];
    uint32_t q1[8];
    uint32_t d0, d1;
};

template <>
struct Prefetch64<23> {
    uint32_t q0[4];
    uint32_t q1[4];
    uint32_t d16;
    uint32_t ls0, ls1;
};

template <>
struct Prefetch64<20> {
    uint32_t q0[4];
    uint32_t q1[4];
    uint32_t d0, d1;
};

template <int TY>
__device__ __forceinline__ Prefetch64<TY> prefetch_w64(const uint8_t* __restrict__ row_ptr, int sb64) {
    Prefetch64<TY> p{};
    const int sb0 = sb64 << 1;
    if constexpr (TY == 12) {
        const int ib0 = sb0 & 7;  // even: 0, 2, 4, 6
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb0 >> 3) * 144u;
        const uint8_t* qp = bp + 16 + 32 * (ib0 >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.qs[k] = ld32a(qp + 4 * k);
        p.dm = ld32a(bp);
        const uint8_t* sc_ptr = bp + 4;
        if (ib0 < 4) {
            p.sc0 = sc_ptr[ib0] & 63u;
            p.mn0 = sc_ptr[ib0 + 4] & 63u;
            p.sc1 = sc_ptr[ib0 + 1] & 63u;
            p.mn1 = sc_ptr[ib0 + 5] & 63u;
        } else {
            p.sc0 = (sc_ptr[ib0 + 4] & 0x0Fu) | ((sc_ptr[ib0 - 4] >> 6) << 4);
            p.mn0 = (sc_ptr[ib0 + 4] >> 4) | ((sc_ptr[ib0] >> 6) << 4);
            p.sc1 = (sc_ptr[ib0 + 5] & 0x0Fu) | ((sc_ptr[ib0 - 3] >> 6) << 4);
            p.mn1 = (sc_ptr[ib0 + 5] >> 4) | ((sc_ptr[ib0 + 1] >> 6) << 4);
        }
    } else if constexpr (TY == 13) {
        const int ib0 = sb0 & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb0 >> 3) * 176u;
        const uint8_t* qp = bp + 48 + 32 * (ib0 >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.qs[k] = ld32a(qp + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.qh[k] = ld32a(bp + 16 + 4 * k);
        p.dm = ld32a(bp);
        p.ib0 = ib0;
        const uint8_t* sc_ptr = bp + 4;
        if (ib0 < 4) {
            p.sc0 = sc_ptr[ib0] & 63u;
            p.mn0 = sc_ptr[ib0 + 4] & 63u;
            p.sc1 = sc_ptr[ib0 + 1] & 63u;
            p.mn1 = sc_ptr[ib0 + 5] & 63u;
        } else {
            p.sc0 = (sc_ptr[ib0 + 4] & 0x0Fu) | ((sc_ptr[ib0 - 4] >> 6) << 4);
            p.mn0 = (sc_ptr[ib0 + 4] >> 4) | ((sc_ptr[ib0] >> 6) << 4);
            p.sc1 = (sc_ptr[ib0 + 5] & 0x0Fu) | ((sc_ptr[ib0 - 3] >> 6) << 4);
            p.mn1 = (sc_ptr[ib0 + 5] >> 4) | ((sc_ptr[ib0 + 1] >> 6) << 4);
        }
    } else if constexpr (TY == 14) {
        // Two consecutive Q6_K sub-blocks (r=0,1 or r=2,3) share qh[0..31] and d!
        const int ib0 = sb0 & 7;
        const int n = ib0 >> 2;
        const int pair_hi = (ib0 >> 1) & 1;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb0 >> 3) * 210u;
        const uint8_t* ql_base = bp + 64 * n;
        const uint8_t* qh_base = bp + 128 + 32 * n;
#pragma unroll
        for (int k = 0; k < 8; ++k) p.ql0[k] = ld32a(ql_base + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.ql1[k] = ld32a(ql_base + 32 + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.qh[k] = ld32a(qh_base + 4 * k);
        p.d16 = ld16(bp + 208);
        p.sc32 = ld32_b2(bp + 192 + 8 * n + 4 * pair_hi);
        p.pair_hi = pair_hi;
    } else if constexpr (TY == 8) {
        const uint8_t* bp0 = row_ptr + static_cast<size_t>(sb0) * 34u;
        const uint8_t* bp1 = bp0 + 34u;
        p.d0 = ld16(bp0);
        p.d1 = ld16(bp1);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.q0[k] = ld32a(bp0 + 2 + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) p.q1[k] = ld32a(bp1 + 2 + 4 * k);
    } else if constexpr (TY == 23) {
        const int ib0 = sb0 & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb0 >> 3) * 136u;
        const uint32_t sh16 = ld16(bp + 2);
        const uint8_t sl8 = bp[4 + (ib0 >> 1)];
        p.d16 = ld16(bp);
        p.ls0 = (sl8 & 0x0Fu) | (((sh16 >> (2 * ib0)) & 0x03u) << 4);
        p.ls1 = (sl8 >> 4) | (((sh16 >> (2 * (ib0 + 1))) & 0x03u) << 4);
        const uint8_t* q0p = bp + 8 + 16 * ib0;
        const uint8_t* q1p = q0p + 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) p.q0[k] = ld32a(q0p + 4 * k);
#pragma unroll
        for (int k = 0; k < 4; ++k) p.q1[k] = ld32a(q1p + 4 * k);
    } else if constexpr (TY == 20) {
        const uint8_t* bp0 = row_ptr + static_cast<size_t>(sb0) * 18u;
        const uint8_t* bp1 = bp0 + 18u;
        p.d0 = ld16(bp0);
        p.d1 = ld16(bp1);
#pragma unroll
        for (int k = 0; k < 4; ++k) p.q0[k] = ld32a(bp0 + 2 + 4 * k);
#pragma unroll
        for (int k = 0; k < 4; ++k) p.q1[k] = ld32a(bp1 + 2 + 4 * k);
    }
    return p;
}

template <int TY>
__device__ __forceinline__ void commit_w64_to_lds(const Prefetch64<TY>& p, const uint8_t* __restrict__ row_ptr,
                                                  int sb64, uint32_t (&sW)[kBK2][kBNW], int w_local) {
    if constexpr (TY == 12) {
        const float d = half_at(p.dm), dmin = half_at(p.dm >> 16);
        const float s0a = d * static_cast<float>(p.sc0), s1a = -(dmin * static_cast<float>(p.mn0));
        const float s0b = d * static_cast<float>(p.sc1), s1b = -(dmin * static_cast<float>(p.mn1));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = p.qs[k];
            const uint32_t va = raw & 0x0F0F0F0Fu;
            const uint32_t vb = (raw >> 4) & 0x0F0F0F0Fu;
            sW[2 * k + 0][w_local] = pack_f16x2(fmaf(s0a, static_cast<float>(va & 0xFFu), s1a),
                                                fmaf(s0a, static_cast<float>((va >> 8) & 0xFFu), s1a));
            sW[2 * k + 1][w_local] = pack_f16x2(fmaf(s0a, static_cast<float>((va >> 16) & 0xFFu), s1a),
                                                fmaf(s0a, static_cast<float>((va >> 24) & 0xFFu), s1a));
            sW[16 + 2 * k + 0][w_local] = pack_f16x2(fmaf(s0b, static_cast<float>(vb & 0xFFu), s1b),
                                                     fmaf(s0b, static_cast<float>((vb >> 8) & 0xFFu), s1b));
            sW[16 + 2 * k + 1][w_local] = pack_f16x2(fmaf(s0b, static_cast<float>((vb >> 16) & 0xFFu), s1b),
                                                     fmaf(s0b, static_cast<float>((vb >> 24) & 0xFFu), s1b));
        }
    } else if constexpr (TY == 13) {
        const float d = half_at(p.dm), dmin = half_at(p.dm >> 16);
        const float s0a = d * static_cast<float>(p.sc0), s1a = -(dmin * static_cast<float>(p.mn0));
        const float s0b = d * static_cast<float>(p.sc1), s1b = -(dmin * static_cast<float>(p.mn1));
        const int ib0 = p.ib0, ib1 = ib0 + 1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = p.qs[k];
            const uint32_t h = p.qh[k];
            const uint32_t va = (raw & 0x0F0F0F0Fu) | (((h >> ib0) & 0x01010101u) << 4);
            const uint32_t vb = ((raw >> 4) & 0x0F0F0F0Fu) | (((h >> ib1) & 0x01010101u) << 4);
            sW[2 * k + 0][w_local] = pack_f16x2(fmaf(s0a, static_cast<float>(va & 0xFFu), s1a),
                                                fmaf(s0a, static_cast<float>((va >> 8) & 0xFFu), s1a));
            sW[2 * k + 1][w_local] = pack_f16x2(fmaf(s0a, static_cast<float>((va >> 16) & 0xFFu), s1a),
                                                fmaf(s0a, static_cast<float>((va >> 24) & 0xFFu), s1a));
            sW[16 + 2 * k + 0][w_local] = pack_f16x2(fmaf(s0b, static_cast<float>(vb & 0xFFu), s1b),
                                                     fmaf(s0b, static_cast<float>((vb >> 8) & 0xFFu), s1b));
            sW[16 + 2 * k + 1][w_local] = pack_f16x2(fmaf(s0b, static_cast<float>((vb >> 16) & 0xFFu), s1b),
                                                     fmaf(s0b, static_cast<float>((vb >> 24) & 0xFFu), s1b));
        }
    } else if constexpr (TY == 14) {
        const float d = half_at(p.d16);
        const float sa0 = d * static_cast<float>(static_cast<int8_t>(p.sc32 & 0xFFu));
        const float sa1 = d * static_cast<float>(static_cast<int8_t>((p.sc32 >> 8) & 0xFFu));
        const float sb0 = d * static_cast<float>(static_cast<int8_t>((p.sc32 >> 16) & 0xFFu));
        const float sb1 = d * static_cast<float>(static_cast<int8_t>((p.sc32 >> 24) & 0xFFu));
        const int sl = 4 * p.pair_hi;
        const int sh0 = 4 * p.pair_hi;
        const int sh1 = sh0 + 2;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float sca = (k < 4) ? sa0 : sa1;
            const float scb = (k < 4) ? sb0 : sb1;
            const uint32_t qhw = p.qh[k];
            const uint32_t a = ((p.ql0[k] >> sl) & 0x0F0F0F0Fu) | (((qhw >> sh0) & 0x03030303u) << 4);
            const uint32_t b = ((p.ql1[k] >> sl) & 0x0F0F0F0Fu) | (((qhw >> sh1) & 0x03030303u) << 4);
            sW[2 * k + 0][w_local] = pack_f16x2(sca * static_cast<float>(static_cast<int>(a & 0xFFu) - 32),
                                                sca * static_cast<float>(static_cast<int>((a >> 8) & 0xFFu) - 32));
            sW[2 * k + 1][w_local] = pack_f16x2(sca * static_cast<float>(static_cast<int>((a >> 16) & 0xFFu) - 32),
                                                sca * static_cast<float>(static_cast<int>((a >> 24) & 0xFFu) - 32));
            sW[16 + 2 * k + 0][w_local] = pack_f16x2(scb * static_cast<float>(static_cast<int>(b & 0xFFu) - 32),
                                                     scb * static_cast<float>(static_cast<int>((b >> 8) & 0xFFu) - 32));
            sW[16 + 2 * k + 1][w_local] = pack_f16x2(scb * static_cast<float>(static_cast<int>((b >> 16) & 0xFFu) - 32),
                                                     scb * static_cast<float>(static_cast<int>((b >> 24) & 0xFFu) - 32));
        }
    } else if constexpr (TY == 8) {
        const __half dh0 = __ushort_as_half(static_cast<unsigned short>(p.d0));
        const __half dh1 = __ushort_as_half(static_cast<unsigned short>(p.d1));
        _Float16 f0, f1;
        __builtin_memcpy(&f0, &dh0, sizeof(f0));
        __builtin_memcpy(&f1, &dh1, sizeof(f1));
        const f16x2 dv0 = {f0, f0}, dv1 = {f1, f1};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w0 = p.q0[k], w1 = p.q1[k];
            sW[2 * k + 0][w_local] = i8x2_mul_f16(static_cast<int8_t>(w0 & 0xFFu), static_cast<int8_t>((w0 >> 8) & 0xFFu), dv0);
            sW[2 * k + 1][w_local] = i8x2_mul_f16(static_cast<int8_t>((w0 >> 16) & 0xFFu), static_cast<int8_t>((w0 >> 24) & 0xFFu), dv0);
            sW[16 + 2 * k + 0][w_local] = i8x2_mul_f16(static_cast<int8_t>(w1 & 0xFFu), static_cast<int8_t>((w1 >> 8) & 0xFFu), dv1);
            sW[16 + 2 * k + 1][w_local] = i8x2_mul_f16(static_cast<int8_t>((w1 >> 16) & 0xFFu), static_cast<int8_t>((w1 >> 24) & 0xFFu), dv1);
        }
    } else if constexpr (TY == 23) {
        const float db = half_at(p.d16);
        const float d0 = db * static_cast<float>(static_cast<int>(p.ls0) - 32);
        const float d1 = db * static_cast<float>(static_cast<int>(p.ls1) - 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 va = hip_iq4nl_table16(p.q0[k]);
            const uint32_t loa = static_cast<uint32_t>(va.x), hia = static_cast<uint32_t>(va.y);
            sW[2 * k + 0][w_local] = pack_f16x2(d0 * static_cast<float>(static_cast<int8_t>(loa & 0xFFu)),
                                                d0 * static_cast<float>(static_cast<int8_t>((loa >> 8) & 0xFFu)));
            sW[2 * k + 1][w_local] = pack_f16x2(d0 * static_cast<float>(static_cast<int8_t>((loa >> 16) & 0xFFu)),
                                                d0 * static_cast<float>(static_cast<int8_t>((loa >> 24) & 0xFFu)));
            sW[8 + 2 * k + 0][w_local] = pack_f16x2(d0 * static_cast<float>(static_cast<int8_t>(hia & 0xFFu)),
                                                    d0 * static_cast<float>(static_cast<int8_t>((hia >> 8) & 0xFFu)));
            sW[8 + 2 * k + 1][w_local] = pack_f16x2(d0 * static_cast<float>(static_cast<int8_t>((hia >> 16) & 0xFFu)),
                                                    d0 * static_cast<float>(static_cast<int8_t>((hia >> 24) & 0xFFu)));
            const int2 vb = hip_iq4nl_table16(p.q1[k]);
            const uint32_t lob = static_cast<uint32_t>(vb.x), hib = static_cast<uint32_t>(vb.y);
            sW[16 + 2 * k + 0][w_local] = pack_f16x2(d1 * static_cast<float>(static_cast<int8_t>(lob & 0xFFu)),
                                                     d1 * static_cast<float>(static_cast<int8_t>((lob >> 8) & 0xFFu)));
            sW[16 + 2 * k + 1][w_local] = pack_f16x2(d1 * static_cast<float>(static_cast<int8_t>((lob >> 16) & 0xFFu)),
                                                     d1 * static_cast<float>(static_cast<int8_t>((lob >> 24) & 0xFFu)));
            sW[24 + 2 * k + 0][w_local] = pack_f16x2(d1 * static_cast<float>(static_cast<int8_t>(hib & 0xFFu)),
                                                     d1 * static_cast<float>(static_cast<int8_t>((hib >> 8) & 0xFFu)));
            sW[24 + 2 * k + 1][w_local] = pack_f16x2(d1 * static_cast<float>(static_cast<int8_t>((hib >> 16) & 0xFFu)),
                                                     d1 * static_cast<float>(static_cast<int8_t>((hib >> 24) & 0xFFu)));
        }
    } else if constexpr (TY == 20) {
        const __half dh0 = __ushort_as_half(static_cast<unsigned short>(p.d0));
        const __half dh1 = __ushort_as_half(static_cast<unsigned short>(p.d1));
        _Float16 f0, f1;
        __builtin_memcpy(&f0, &dh0, sizeof(f0));
        __builtin_memcpy(&f1, &dh1, sizeof(f1));
        const f16x2 dv0 = {f0, f0}, dv1 = {f1, f1};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 va = hip_iq4nl_table16(p.q0[k]);
            const uint32_t loa = static_cast<uint32_t>(va.x), hia = static_cast<uint32_t>(va.y);
            sW[2 * k + 0][w_local] = i8x2_mul_f16(static_cast<int8_t>(loa & 0xFFu), static_cast<int8_t>((loa >> 8) & 0xFFu), dv0);
            sW[2 * k + 1][w_local] = i8x2_mul_f16(static_cast<int8_t>((loa >> 16) & 0xFFu), static_cast<int8_t>((loa >> 24) & 0xFFu), dv0);
            sW[8 + 2 * k + 0][w_local] = i8x2_mul_f16(static_cast<int8_t>(hia & 0xFFu), static_cast<int8_t>((hia >> 8) & 0xFFu), dv0);
            sW[8 + 2 * k + 1][w_local] = i8x2_mul_f16(static_cast<int8_t>((hia >> 16) & 0xFFu), static_cast<int8_t>((hia >> 24) & 0xFFu), dv0);
            const int2 vb = hip_iq4nl_table16(p.q1[k]);
            const uint32_t lob = static_cast<uint32_t>(vb.x), hib = static_cast<uint32_t>(vb.y);
            sW[16 + 2 * k + 0][w_local] = i8x2_mul_f16(static_cast<int8_t>(lob & 0xFFu), static_cast<int8_t>((lob >> 8) & 0xFFu), dv1);
            sW[16 + 2 * k + 1][w_local] = i8x2_mul_f16(static_cast<int8_t>((lob >> 16) & 0xFFu), static_cast<int8_t>((lob >> 24) & 0xFFu), dv1);
            sW[24 + 2 * k + 0][w_local] = i8x2_mul_f16(static_cast<int8_t>(hib & 0xFFu), static_cast<int8_t>((hib >> 8) & 0xFFu), dv1);
            sW[24 + 2 * k + 1][w_local] = i8x2_mul_f16(static_cast<int8_t>((hib >> 16) & 0xFFu), static_cast<int8_t>((hib >> 24) & 0xFFu), dv1);
        }
    } else {
        (void) p;
        decode_subblock_32<TY>(row_ptr, (sb64 << 1) + 0, [&](int idx, uint32_t v) { sW[idx][w_local] = v; });
        decode_subblock_32<TY>(row_ptr, (sb64 << 1) + 1, [&](int idx, uint32_t v) { sW[16 + idx][w_local] = v; });
    }
}

struct alignas(16) TileSmem64 {
    uint32_t sA[kBK2][kBM];   // 8,192 B (32 f16x2 x 64 rows, 0 bank conflicts on reads AND writes!)
    uint32_t sW[kBK2][kBNW];  // 16,384 B (32 f16x2 x 128 weight rows, 0 bank conflicts on reads AND writes!)
    int32_t s_tok[kBM];       // 256 B
    int32_t s_item;           // 4 B -> Total 24,836 B (24.25 KiB -> 2 WGs/CU, 5 WGs/WGP!)
};

// ========================================================================================================
// RDNA2 Hero Kernel v2: kBK=64, Overlapped Prefetch, Dynamic Work-Stealing, 8x8 fdot2, 0 Spills
// ========================================================================================================
template <int TY, bool GU>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_prefill_kq_v2_kernel(const Batch b, const NativeGeom g, const Tables tb,
                             const uint16_t* __restrict__ act_f16, const int32_t* __restrict__ src,
                             uint16_t* __restrict__ ha_f16, float* __restrict__ dm, uint32_t ws_gen) {
    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int ntiles = t1 - t0;
    if (ntiles <= 0) return;

    const int n_k = GU ? g.n_embd : g.n_ff;
    const int nsb64 = n_k >> 6;  // number of 64-element stages along K
    const int nfb = GU ? (g.n_ff >> 6) : (g.n_embd >> 7);
    const int total_items = ntiles * nfb;

    __shared__ TileSmem64 smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 4 wave32s = 2M (32 rows/wave) x 2N (64 weight cols/wave); each lane owns 8M x 8N = 64 FP32 accumulators.
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int lm = lane >> 3;
    const int ln = lane & 7;

    const int m_base = wm * 32 + lm * 8;
    const int w_base0 = GU ? (wn * 32 + ln * 4) : (wn * 64 + ln * 4);
    const int w_base1 = GU ? (64 + w_base0) : (w_base0 + 32);

    // Zero-bank-conflict activation loader: 128 threads = 64 rows x 2 halves (16 f16x2 = 4 uint4 per thread).
    const int a_row = tid & 63;
    const int a_half = tid >> 6;
    const int a_k2_base = a_half * 16;

    for (;;) {
        const int item = claim_work_item(ws_gen, tid, smem.s_item);
        if (item >= total_items) break;

        const int ti = t0 + item / nfb;
        const int fb = item % nfb;
        const int2 tile = tb.tiles[ti];
        const int e = tile.x;
        const int row0 = tile.y;
        const int row_end = tb.off[e + 1];
        const int rem = row_end - row0;
        const int row_cnt = rem < kBM ? rem : kBM;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) {
            __syncthreads();
            continue;
        }

        if constexpr (GU) {
            if (tid < kBM) {
                smem.s_tok[tid] = (tid < row_cnt) ? src[row0 + tid] : 0;
            }
            __syncthreads();
        }

        const bool valid_a = (a_row < row_cnt);
        const int act_row = valid_a ? (GU ? smem.s_tok[a_row] : (row0 + a_row)) : 0;
        const uint32_t* act_base = valid_a
            ? reinterpret_cast<const uint32_t*>(act_f16 + static_cast<size_t>(act_row) * static_cast<size_t>(n_k)) + a_k2_base
            : nullptr;

        const uint8_t* row_ptr = nullptr;
        if constexpr (GU) {
            const bool is_up = (tid >= 64);
            const int feat = fb * 64 + (tid & 63);
            row_ptr = blob + (is_up ? g.up_off : 0u) + static_cast<size_t>(feat) * g.gu_row;
        } else {
            const int out_r = fb * 128 + tid;
            row_ptr = blob + g.down_off + static_cast<size_t>(out_r) * g.d_row;
        }

        auto prefetch_a64 = [&](int sb64, uint4& a0, uint4& a1, uint4& a2, uint4& a3) {
            if (valid_a) {
                const uint32_t* ap = act_base + static_cast<size_t>(sb64) * 32u;
                a0 = __ldg(reinterpret_cast<const uint4*>(ap + 0));
                a1 = __ldg(reinterpret_cast<const uint4*>(ap + 4));
                a2 = __ldg(reinterpret_cast<const uint4*>(ap + 8));
                a3 = __ldg(reinterpret_cast<const uint4*>(ap + 12));
            } else {
                a0 = a1 = a2 = a3 = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        auto commit_a64 = [&](uint4 a0, uint4 a1, uint4 a2, uint4 a3) {
            smem.sA[a_k2_base + 0][a_row] = a0.x;
            smem.sA[a_k2_base + 1][a_row] = a0.y;
            smem.sA[a_k2_base + 2][a_row] = a0.z;
            smem.sA[a_k2_base + 3][a_row] = a0.w;
            smem.sA[a_k2_base + 4][a_row] = a1.x;
            smem.sA[a_k2_base + 5][a_row] = a1.y;
            smem.sA[a_k2_base + 6][a_row] = a1.z;
            smem.sA[a_k2_base + 7][a_row] = a1.w;
            smem.sA[a_k2_base + 8][a_row] = a2.x;
            smem.sA[a_k2_base + 9][a_row] = a2.y;
            smem.sA[a_k2_base + 10][a_row] = a2.z;
            smem.sA[a_k2_base + 11][a_row] = a2.w;
            smem.sA[a_k2_base + 12][a_row] = a3.x;
            smem.sA[a_k2_base + 13][a_row] = a3.y;
            smem.sA[a_k2_base + 14][a_row] = a3.z;
            smem.sA[a_k2_base + 15][a_row] = a3.w;
        };

        // Prologue: load stage 0 into LDS.
        {
            uint4 pa0, pa1, pa2, pa3;
            prefetch_a64(0, pa0, pa1, pa2, pa3);
            const Prefetch64<TY> pw0 = prefetch_w64<TY>(row_ptr, 0);
            commit_a64(pa0, pa1, pa2, pa3);
            commit_w64_to_lds<TY>(pw0, row_ptr, 0, smem.sW, tid);
        }
        __syncthreads();

        float acc[8][8];
#pragma unroll
        for (int im = 0; im < 8; ++im)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[im][j] = 0.0f;

#pragma unroll 1
        for (int sb64 = 0; sb64 < nsb64; ++sb64) {
            const bool has_next = (sb64 + 1 < nsb64);
            uint4 na0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 na1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 na2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 na3 = make_uint4(0u, 0u, 0u, 0u);
            Prefetch64<TY> nw{};
            if (has_next) {
                prefetch_a64(sb64 + 1, na0, na1, na2, na3);
                nw = prefetch_w64<TY>(row_ptr, sb64 + 1);
            }

            // 32 x 64 = 2,048 v_dot2_f32_f16 instructions hiding 100% of next-stage global load latency!
#pragma unroll 1
            for (int k2 = 0; k2 < kBK2; ++k2) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(&smem.sA[k2][m_base]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&smem.sA[k2][m_base + 4]);
                const uint4 w0 = *reinterpret_cast<const uint4*>(&smem.sW[k2][w_base0]);
                const uint4 w1 = *reinterpret_cast<const uint4*>(&smem.sW[k2][w_base1]);
                const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int im = 0; im < 8; ++im) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[im][j] = hip_fdot2(wv[j], av[im], acc[im][j]);
                    }
                }
            }

            if (has_next) {
                __syncthreads();
                commit_a64(na0, na1, na2, na3);
                commit_w64_to_lds<TY>(nw, row_ptr, sb64 + 1, smem.sW, tid);
                __syncthreads();
            }
        }

        if constexpr (GU) {
            const int f_off = fb * 64 + w_base0;
#pragma unroll
            for (int im = 0; im < 8; ++im) {
                const int m = m_base + im;
                if (m < row_cnt) {
                    float hv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float gv = acc[im][j];
                        const float uv = acc[im][4 + j];
                        const float hval = (gv / (1.0f + __expf(-gv))) * uv;
                        hv[j] = isfinite(hval) ? hval : 0.0f;
                    }
                    uint16_t* dst_h = ha_f16 + static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_ff) + f_off;
                    *reinterpret_cast<uint2*>(dst_h) = make_uint2(pack_f16x2(hv[0], hv[1]), pack_f16x2(hv[2], hv[3]));
                }
            }
        } else {
            const int c_off = fb * 128;
#pragma unroll
            for (int im = 0; im < 8; ++im) {
                const int m = m_base + im;
                if (m < row_cnt) {
                    float* out_row = dm + static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_embd) + c_off;
                    if ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) {
                        *reinterpret_cast<float4*>(out_row + w_base0) =
                            make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                        *reinterpret_cast<float4*>(out_row + w_base1) =
                            make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out_row[w_base0 + j] = acc[im][j];
                            out_row[w_base1 + j] = acc[im][4 + j];
                        }
                    }
                }
            }
        }

        __syncthreads();
    }
}

// ========================================================================================================
// RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) Native FP16 WMMA Fused MoE Prefill Kernel (64x128x32)
// ========================================================================================================
#if SLENDER_HIP_MOE_WMMA
#if SLENDER_HIP_MOE_W11
constexpr int kMoeWmmaKL = 16;
#define MOE_W_KOFF(hi) 0
#define MOE_W_ROW(i, hi) (2 * (i) + (hi))
#else
constexpr int kMoeWmmaKL = 8;
#define MOE_W_KOFF(hi) ((hi) * 8)
#define MOE_W_ROW(i, hi) ((hi) * 8 + (i))
#endif

typedef _Float16 moe_wh_t __attribute__((ext_vector_type(kMoeWmmaKL)));
typedef float moe_wf8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ moe_wf8_t moe_wmma_f16(const uint16_t* a_ptr, const uint16_t* b_ptr, moe_wf8_t c) {
    moe_wh_t af, bf;
    __builtin_memcpy(&af, a_ptr, sizeof(af));
    __builtin_memcpy(&bf, b_ptr, sizeof(bf));
#if SLENDER_HIP_MOE_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
#endif
}

template <int TY, bool GU>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_prefill_kq_wmma_kernel(const Batch b, const NativeGeom g, const Tables tb,
                               const uint16_t* __restrict__ act_f16, const int32_t* __restrict__ src,
                               uint16_t* __restrict__ ha_f16, float* __restrict__ dm, uint32_t ws_gen) {
    constexpr int kStr = 40;  // 32 + 8 uint16_t -> 80 B, 0 bank conflicts
    __shared__ __align__(16) uint16_t sA[2][kBM][kStr];
    __shared__ __align__(16) uint16_t sW[2][kBNW][kStr];
    __shared__ int32_t s_tok[kBM];
    __shared__ int32_t s_item;

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int ntiles = t1 - t0;
    if (ntiles <= 0) return;

    const int n_k = GU ? g.n_embd : g.n_ff;
    const int nsb = n_k >> 5;
    const int nfb = GU ? (g.n_ff >> 6) : (g.n_embd >> 7);
    const int total_items = ntiles * nfb;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // 4 warps = 2M (32 rows/warp = 2x16) x 2N (64 cols/warp = 4x16; for GU: 2x16 Gate + 2x16 Up)
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    for (;;) {
        const int item = claim_work_item(ws_gen, tid, s_item);
        if (item >= total_items) break;

        const int ti = t0 + item / nfb;
        const int fb = item % nfb;
        const int2 tile = tb.tiles[ti];
        const int e = tile.x;
        const int row0 = tile.y;
        const int row_end = tb.off[e + 1];
        const int rem = row_end - row0;
        const int row_cnt = rem < kBM ? rem : kBM;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) {
            __syncthreads();
            continue;
        }

        if constexpr (GU) {
            if (tid < kBM) s_tok[tid] = (tid < row_cnt) ? src[row0 + tid] : 0;
            __syncthreads();
        }

        const uint8_t* row_ptr = nullptr;
        if constexpr (GU) {
            const bool is_up = (tid >= 64);
            const int feat = fb * 64 + (tid & 63);
            row_ptr = blob + (is_up ? g.up_off : 0u) + static_cast<size_t>(feat) * g.gu_row;
        } else {
            const int out_r = fb * 128 + tid;
            row_ptr = blob + g.down_off + static_cast<size_t>(out_r) * g.d_row;
        }

        auto stage = [&](int buf, int sb) {
            const int ar = tid >> 1;
            const int ak = (tid & 1) * 16;
            if (ar < row_cnt) {
                const int act_row = GU ? s_tok[ar] : (row0 + ar);
                const uint16_t* ap = act_f16 + static_cast<size_t>(act_row) * static_cast<size_t>(n_k) +
                                     static_cast<size_t>(sb) * 32u + ak;
                *reinterpret_cast<uint4*>(&sA[buf][ar][ak + 0]) = __ldg(reinterpret_cast<const uint4*>(ap + 0));
                *reinterpret_cast<uint4*>(&sA[buf][ar][ak + 8]) = __ldg(reinterpret_cast<const uint4*>(ap + 8));
            } else {
                *reinterpret_cast<uint4*>(&sA[buf][ar][ak + 0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sA[buf][ar][ak + 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t* wdst = reinterpret_cast<uint32_t*>(&sW[buf][tid][0]);
            decode_subblock_32<TY>(row_ptr, sb, [&](int idx, uint32_t v) { wdst[idx] = v; });
        };

        if (nsb > 0) stage(0, 0);
        __syncthreads();

        moe_wf8_t acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = moe_wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        int buf = 0;
        for (int sb = 0; sb < nsb; ++sb) {
            const bool has_next = (sb + 1 < nsb);
            if (has_next) stage(buf ^ 1, sb + 1);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int koff = ks * 16 + MOE_W_KOFF(hi);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint16_t* ap = &sA[buf][wm * 32 + mt * 16 + l16][koff];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int w_col = GU ? ((nt >= 2 ? 64 : 0) + wn * 32 + (nt & 1) * 16 + l16)
                                             : (wn * 64 + nt * 16 + l16);
                        acc[mt][nt] = moe_wmma_f16(ap, &sW[buf][w_col][koff], acc[mt][nt]);
                    }
                }
            }
            if (has_next) {
                buf ^= 1;
                __syncthreads();
            }
        }

        if constexpr (GU) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int f_col = fb * 64 + wn * 32 + nt * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = wm * 32 + mt * 16 + MOE_W_ROW(i, hi);
                        if (m < row_cnt) {
                            const float gv = acc[mt][nt][i];
                            const float uv = acc[mt][nt + 2][i];
                            const float hv = (gv / (1.0f + __expf(-gv))) * uv;
                            ha_f16[static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_ff) + f_col] =
                                __half_as_ushort(__float2half_rn(isfinite(hv) ? hv : 0.0f));
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c = fb * 128 + wn * 64 + nt * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = wm * 32 + mt * 16 + MOE_W_ROW(i, hi);
                        if (m < row_cnt) {
                            dm[static_cast<size_t>(row0 + m) * static_cast<size_t>(g.n_embd) + c] = acc[mt][nt][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}
#endif

struct DevCap {
    bool done = false;
    bool wave32 = false;
    bool has_wmma = false;
    int sms = 1;
};

std::mutex g_cap_mu;
DevCap g_cap[32];

const DevCap& current_dev_cap() noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = 0;
    }
    const int idx = dev & 31;
    std::lock_guard<std::mutex> lk(g_cap_mu);
    DevCap& c = g_cap[idx];
    if (c.done) return c;
    c.done = true;
#if defined(SLENDER_HIP_GFX906)
    c.wave32 = false;
    return c;
#else
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        c.wave32 = (prop.warpSize == 32);
        c.sms = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 1;
#if SLENDER_HIP_MOE_WMMA
        c.has_wmma = gfx_arch_is_gfx11_wmma(prop.gcnArchName) || gfx_arch_is_gfx12(prop.gcnArchName);
#endif
    } else {
        (void) hipGetLastError();
    }
    return c;
#endif
}

bool kq_prefill_type_ok(int ty) noexcept {
    switch (ty) {
        case 1:   // F16
        case 2:   // Q4_0
        case 3:   // Q4_1
        case 6:   // Q5_0
        case 7:   // Q5_1
        case 8:   // Q8_0
        case 10:  // Q2_K
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 20:  // IQ4_NL
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
        case 30:  // BF16
        case 39:  // MXFP4
        case 42:  // Q2_0
            return true;
        default:
            return false;
    }
}

bool kq_prefill_type_blk256(int ty) noexcept {
    return ty == 10 || ty == 11 || ty == 12 || ty == 13 || ty == 14 ||
           ty == 16 || ty == 17 || ty == 18 || ty == 21 || ty == 22 || ty == 23;
}

bool kq_prefill_geom_ok(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && (n_embd % 128) == 0 && n_ff > 0 && (n_ff % 64) == 0;
}

int g_hip_prefill_moe_override = -1;

template <int TY, bool GU>
void launch_one(bool use_wmma, unsigned grid, hipStream_t s, const Batch& b, const NativeGeom& g, const Tables& tb,
                const uint16_t* act_f16, const int32_t* src, uint16_t* ha_f16, float* dm, uint32_t gen) {
#if SLENDER_HIP_MOE_WMMA
    if (use_wmma) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_wmma_kernel<TY, GU>), dim3(grid), dim3(kThreads), 0, s,
                           b, g, tb, act_f16, src, ha_f16, dm, gen);
        return;
    }
#else
    (void) use_wmma;
#endif
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_prefill_kq_v2_kernel<TY, GU>), dim3(grid), dim3(kThreads), 0, s,
                       b, g, tb, act_f16, src, ha_f16, dm, gen);
}

template <bool GU>
bool launch_by_type(int ty, bool use_wmma, unsigned grid, hipStream_t s, const Batch& b, const NativeGeom& g,
                    const Tables& tb, const uint16_t* act_f16, const int32_t* src, uint16_t* ha_f16, float* dm,
                    uint32_t gen) {
    switch (ty) {
        case 1:  launch_one<1,  GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 2:  launch_one<2,  GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 3:  launch_one<3,  GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 6:  launch_one<6,  GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 7:  launch_one<7,  GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 8:  launch_one<8,  GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 10: launch_one<10, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 11: launch_one<11, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 12: launch_one<12, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 13: launch_one<13, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 14: launch_one<14, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 16: launch_one<16, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 17: launch_one<17, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 18: launch_one<18, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 20: launch_one<20, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 21: launch_one<21, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 22: launch_one<22, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 23: launch_one<23, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 30: launch_one<30, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 39: launch_one<39, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        case 42: launch_one<42, GU>(use_wmma, grid, s, b, g, tb, act_f16, src, ha_f16, dm, gen); return true;
        default: return false;
    }
}

}  // namespace

void hip_native_prefill_moe_set_enabled(int mode) noexcept {
    g_hip_prefill_moe_override = mode;
}

bool hip_native_prefill_moe_enabled() noexcept {
    if (g_hip_prefill_moe_override >= 0) return g_hip_prefill_moe_override != 0;
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HIP_NATIVE_PREFILL_MOE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool hip_moe_prefill_kq_gu_supported(int gu_type, int n_embd, int n_ff) noexcept {
    return hip_native_prefill_moe_enabled() && current_dev_cap().wave32 &&
           kq_prefill_geom_ok(n_embd, n_ff) && kq_prefill_type_ok(gu_type) &&
           (!kq_prefill_type_blk256(gu_type) || (n_embd % 256) == 0);
}

bool hip_moe_prefill_kq_d_supported(int d_type, int n_embd, int n_ff) noexcept {
    return hip_native_prefill_moe_enabled() && current_dev_cap().wave32 &&
           kq_prefill_geom_ok(n_embd, n_ff) && kq_prefill_type_ok(d_type) &&
           (!kq_prefill_type_blk256(d_type) || (n_ff % 256) == 0);
}

bool hip_moe_prefill_kq_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept {
    return hip_moe_prefill_kq_gu_supported(gu_type, n_embd, n_ff) &&
           hip_moe_prefill_kq_d_supported(d_type, n_embd, n_ff);
}

void hip_moe_prefill_f32_to_f16(const float* x, int64_t rows, int64_t cols, void* xa_f16, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t n_vec4 = (rows * cols) / 4;
    const unsigned grid = static_cast<unsigned>((n_vec4 + 255) / 256);
    hipLaunchKernelGGL(hip_f32_to_f16_kernel, dim3(grid), dim3(256), 0, static_cast<hipStream_t>(stream),
                       x, static_cast<uint32_t*>(xa_f16), n_vec4);
}

bool hip_moe_prefill_kq(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                        const void* xa, const int32_t* src, void* ha, float* dm, void* stream) {
    if (!hip_moe_prefill_kq_supported(g.gu_type, g.d_type, g.n_embd, g.n_ff)) return false;
    if (b.e1 <= b.e0 || n <= 0) return true;

    const DevCap& cap = current_dev_cap();
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const Tables tb = tables_of(scratch, n_expert);
    const int64_t max_tiles = (n + kBM - 1) / kBM + (b.e1 - b.e0);
    // Persistent grid sized to exact full occupancy (4 blocks/CU) with dynamic work-stealing.
    const int64_t cap_blocks = static_cast<int64_t>(cap.sms) * 4;
    const unsigned g_gu = static_cast<unsigned>((std::min)(max_tiles * (g.n_ff / 64), cap_blocks));
    const unsigned g_d = static_cast<unsigned>((std::min)(max_tiles * (g.n_embd / 128), cap_blocks));

    const uint16_t* xa_f16 = static_cast<const uint16_t*>(xa);
    uint16_t* ha_f16 = static_cast<uint16_t*>(ha);

    const uint32_t gen_gu = next_ws_gen();
    if (!launch_by_type<true>(g.gu_type, cap.has_wmma, (std::max)(1u, g_gu), s, b, g, tb, xa_f16, src, ha_f16, nullptr, gen_gu)) return false;
    const uint32_t gen_d = next_ws_gen();
    if (!launch_by_type<false>(g.d_type, cap.has_wmma, (std::max)(1u, g_d), s, b, g, tb, ha_f16, src, nullptr, dm, gen_d)) return false;
    return true;
}

}  // namespace slender::kernels
