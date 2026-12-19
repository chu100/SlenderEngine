// src/prefill/moe_nvfp4_tc.cu - Portable NVFP4 Tensor Core grouped MoE prefill for SlenderEngine.
//
// Targets:
//   - Qwen4-35B-A3B     (n_embd = 2048, n_ff = 512, type 40 NVFP4)
//   - Qwen3.8-Flash-Next (n_embd = 2560, n_ff = 640, type 40 NVFP4)
//
// Two architecture paths compiled cleanly in one translation unit (0 B register spills on sm_120a & sm_89/sm_86):
//   1. Blackwell sm_120a/sm_121a (`SLENDER_HAS_SM120A_FP4 == 1`):
//      256 weight rows x 128 tokens (2x64) x K=128, 2-term shared-g FP4 activation decomposition (x = q0 + q1),
//      2-stage `cp.async.cg 16B` coalesced pipeline, `ldmatrix.x4` XOR-swizzled A loads, and
//      `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`.
//   2. Ada sm_89 / Ampere sm_86 & sm_80 / plain sm_120 (`__CUDA_ARCH__ >= 800`):
//      128 weight rows x 64 tokens x K=64, 2-stage `cp.async.cg 16B` coalesced pipeline (28 KiB static SMEM ->
//      2-3 CTAs/SM), `ldmatrix.x4` XOR-swizzled FP16 A loads, `__constant__` 2^-4-prescaled UE4M3->FP16 LUT
//      staged to SMEM + branchless `__byte_perm` E2M1->FP16 decode (0-ULP exact normal FP16 product), and
//      `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (160 TFLOPS on Ada) promoted to FP32 per K-tile.

#include "slender/core/emulate.hpp"
#include "slender/prefill/moe_nvfp4_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Hardware `mxf4nvf4` MMA and `cvt.rn.satfinite.e2m1x2.f32` exist only on arch/family-specific Blackwell targets
// (sm_120a / sm_120f / sm_121a / sm_121f), NOT on plain sm_120. Guarding with the arch-specific macros guarantees
// clean compilation under `-arch=sm_120`, `-arch=sm_89`, `-arch=sm_86`, and `-arch=sm_80` with zero PTX errors.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define SLENDER_HAS_SM120A_FP4 1
#else
#define SLENDER_HAS_SM120A_FP4 0
#endif

namespace slender::prefill::nvfp4_tc {
namespace {

constexpr int kNvfp4Type = 40;

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;                       // 128 tokens per sm_120a GEMM CTA
constexpr int kKTile = 128;                          // values per sm_120a pipeline stage
constexpr int kThreads = 256;                        // 8 warps per GEMM CTA

constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4,096 B
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512 B
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4,608 B
[[maybe_unused]] constexpr int kBRowBytes = (kKTile / 64) * 36;  // 72 B
constexpr int kBRowStride = 112;                        // 16B-aligned, holds 72B from any 4B offset with 0 bank conflicts

// Blackwell sm_120a tile: 256 weight rows x 128 tokens x K=128, 2 terms, 2 stages (92 KiB dynamic SMEM)
constexpr int kRows256 = 256;
constexpr int kBStage256 = kRows256 * kBRowStride;                    // 28,672 B
constexpr int kSmem256 = 2 * (2 * kBlockTiles * kAStage + kBStage256); // 94,208 B

// Ada/Ampere sm_80+/sm_86/sm_89 tile: 128 weight rows x 64 tokens x K=64, 2 stages (28 KiB static SMEM -> 3 CTAs/SM)
constexpr int kRows128 = 128;
constexpr int kSm89KTile = 64;                           // 1 NVFP4 36B block per row per stage
constexpr int kSm89BRowStride = 48;                      // 3x16B cp.async.cg; 48%128==48 -> 0 bank conflicts across 8 rows
constexpr int kSm89AStage = kTileTokens * kSm89KTile * 2; // 8,192 B (64 x 64 FP16)
constexpr int kSm89BStage = kRows128 * kSm89BRowStride;   // 6,144 B (128 x 48 B)
constexpr int kSmemSm89 = 2 * (kSm89AStage + kSm89BStage); // 28,672 B (28 KiB)

static_assert(kSmemSm89 == 28672, "sm89 static SMEM must stay 28 KiB");

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

[[maybe_unused]] __device__ __forceinline__ void cp_async8(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
#else
    (void) dst; (void) src;
#endif
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
#else
    (void) dst; (void) src;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
#endif

// XOR-swizzled byte offset within a 64-byte tile row: eliminates ldmatrix bank conflicts.
__device__ __forceinline__ int swz(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

// ---------------------------------------------------------------------------------------------------------------
// E2M1 & UE4M3 encode/decode helpers
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;  // m * 2^-9
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (!(x > 0.0f)) return 0;
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return (uint8_t) (s & 0x7Fu);
#else
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7E;
    const uint32_t bits = __float_as_uint(x);
    const int exp_unbiased = (int) ((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -10) return 0;
    if (exp_unbiased < -6) {
        const int q = (int) rintf(x * 512.0f);
        if (q <= 0) return 0;
        if (q >= 8) return 0x08;
        return (uint8_t) q;
    }
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = (uint32_t) (exp_unbiased + 7);
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t m3 = mant >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) { m3 = 0u; ++e; }
    }
    if (e >= 15u && m3 >= 7u) return 0x7Eu;
    return (uint8_t) ((e << 3) | m3);
#endif
}

#if !SLENDER_HAS_SM120A_FP4
__device__ __forceinline__ uint32_t f32_to_e2m1_scalar(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t c;
    if (a <= 0.25f)      c = 0u;
    else if (a < 0.75f)  c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f)  c = 3u;
    else if (a <= 2.5f)  c = 4u;
    else if (a < 3.5f)   c = 5u;
    else if (a <= 5.0f)  c = 6u;
    else                 c = 7u;
    return sgn | c;
}
#endif

__device__ __forceinline__ float e2m1_mag(uint32_t c) {
    const uint32_t m = c & 7u;
    if (m < 2u) return 0.5f * (float) m;
    return ((m & 1u) ? 1.5f : 1.0f) * (float) (1u << ((m >> 1) - 1u));
}

// Quantize 16 floats * inv into NVFP4 split-half sub-block layout (8 bytes = uint32_t w[2]).
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = 0u;
    w[1] = 0u;
#if SLENDER_HAS_SM120A_FP4
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned short c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        w[j >> 2] |= (uint32_t) (c & 0xFFu) << (8 * (j & 3));
    }
#else
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t lo = f32_to_e2m1_scalar(x[j] * inv);
        const uint32_t hi = f32_to_e2m1_scalar(x[j + 8] * inv);
        w[j >> 2] |= (lo | (hi << 4)) << (8 * (j & 3));
    }
#endif
}

// Subtract dequantized term-0 sub-block from x[0..15] in place and return max |residual|.
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_mag(c) * sd_g;
        x[j] -= (c & 8u) ? -d : d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}

// Exact IEEE FP16 bit patterns for `ue4m3(u) * 2^-4` (`u = 0..127`; `0x0000` for `u == 0` and `u == 0x7F` NaN).
// Prescaling by `2^-4 = 0.0625f` keeps even min UE4M3 (`2^-9 * 2^-4 = 2^-13`) and min non-zero `e2m1 * sb`
// (`0.5 * 2^-13 = 2^-14`) in normal FP16 (0-ULP exact!) while preventing FP16 overflow during K-tile `mma.f16`
// accumulation; compensated by `* 16.0f` in the FP32 epilogue.
__constant__ uint16_t kUe4m3ToF16Prescaled[128] = {
    0x0000u, 0x0800u, 0x0C00u, 0x0E00u, 0x1000u, 0x1100u, 0x1200u, 0x1300u,
    0x1400u, 0x1480u, 0x1500u, 0x1580u, 0x1600u, 0x1680u, 0x1700u, 0x1780u,
    0x1800u, 0x1880u, 0x1900u, 0x1980u, 0x1A00u, 0x1A80u, 0x1B00u, 0x1B80u,
    0x1C00u, 0x1C80u, 0x1D00u, 0x1D80u, 0x1E00u, 0x1E80u, 0x1F00u, 0x1F80u,
    0x2000u, 0x2080u, 0x2100u, 0x2180u, 0x2200u, 0x2280u, 0x2300u, 0x2380u,
    0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u,
    0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u,
    0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u,
    0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u,
    0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u,
    0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x0000u,
};

// Branchless 1-PRMT decode of 2 split-half NVFP4 bytes into exact FP16x2 pairs:
//   b0 = (elem 2t, elem 2t+1), b1 = (elem 8+2t, elem 9+2t).
__device__ __forceinline__ void e2m1_u16_to_f16x2_pair(uint32_t u16, __half2& b0, __half2& b1) {
    const uint32_t sel0 = ((u16 & 0x0700u) << 4) | ((u16 & 0x0007u) << 4);
    uint32_t h0 = __byte_perm(0x3E3C3800u, 0x46444240u, sel0);
    h0 |= ((u16 & 0x0008u) << 12) | ((u16 & 0x0800u) << 20);
    const uint32_t sel1 = u16 & 0x7070u;
    uint32_t h1 = __byte_perm(0x3E3C3800u, 0x46444240u, sel1);
    h1 |= ((u16 & 0x0080u) << 8) | ((u16 & 0x8000u) << 16);
    b0 = *reinterpret_cast<const __half2*>(&h0);
    b1 = *reinterpret_cast<const __half2*>(&h1);
}

__device__ __forceinline__ float swiglu_act(float gv, float uv) {
    return (gv / (1.0f + expf(-gv))) * uv;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 0: Vectorized FP32 -> FP16 activation cast (for sm_80+/sm_86/sm_89 path)
// ---------------------------------------------------------------------------------------------------------------
__global__ void cast_f32_to_f16_vec_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int n_elem) {
    const int i = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) * 4;
    if (i >= n_elem) return;
    const float4 v = *reinterpret_cast<const float4*>(src + i);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst + i) = out;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1a/1b: Device-side MoE planners (zero host syncs, supports up to kMaxExperts = 1024)
// ---------------------------------------------------------------------------------------------------------------
__global__ void moe_plan_from_ids_kernel(const int32_t* __restrict__ ids, const float* __restrict__ w_in,
                                         int n_tokens, int top_k, int n_experts,
                                         int32_t* __restrict__ bounds, int32_t* __restrict__ tile_off,
                                         int32_t* __restrict__ blk_off, int32_t* __restrict__ tok_idx,
                                         int32_t* __restrict__ slot_out, int32_t* __restrict__ dst_ids,
                                         float* __restrict__ row_w_out) {
    __shared__ int32_t sh_cnt[kMaxExperts];
    __shared__ int32_t sh_fill[kMaxExperts];

    const int tid = (int) threadIdx.x;
    for (int e = tid; e < n_experts; e += 256) sh_cnt[e] = 0;
    __syncthreads();

    const int n_jobs = n_tokens * top_k;
    for (int i = tid; i < n_jobs; i += 256) {
        const int e = ids[i];
        if ((uint32_t) e < (uint32_t) n_experts) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, tacc = 0, bacc = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int cnt = sh_cnt[e];
            sh_fill[e] = acc;
            bounds[e] = acc;
            tile_off[e] = tacc;
            blk_off[e] = bacc;
            acc += cnt;
            tacc += (cnt + kTileTokens - 1) / kTileTokens;
            bacc += (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
        }
        bounds[n_experts] = acc;
        tile_off[n_experts] = tacc;
        blk_off[n_experts] = bacc;
    }
    __syncthreads();

    for (int i = tid; i < n_jobs; i += 256) {
        const int e = ids[i];
        if ((uint32_t) e >= (uint32_t) n_experts) continue;
        const int slot = atomicAdd(&sh_fill[e], 1);
        tok_idx[slot] = i / top_k;
        if (slot_out) slot_out[i] = slot;
        if (dst_ids) dst_ids[slot] = i;
        if (row_w_out && w_in) row_w_out[slot] = w_in[i];
    }
}

__global__ void moe_plan_from_offsets_kernel(const int32_t* __restrict__ row_offsets, int n_experts,
                                             int32_t* __restrict__ tile_off, int32_t* __restrict__ blk_off) {
    if (threadIdx.x != 0) return;
    int tacc = 0, bacc = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int cnt = row_offsets[e + 1] - row_offsets[e];
        tile_off[e] = tacc;
        blk_off[e] = bacc;
        if (cnt > 0) {
            tacc += (cnt + kTileTokens - 1) / kTileTokens;
            bacc += (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
        }
    }
    tile_off[n_experts] = tacc;
    blk_off[n_experts] = bacc;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Token-space 2-term NVFP4 quantizer (`x[n_tokens][n_embd]` -> `a4_x` token planes + `gs_x[n_tokens]`)
// ---------------------------------------------------------------------------------------------------------------
template <int NBL>
__global__ void quantize_x_tokens_kernel(const float* __restrict__ x, uint8_t* __restrict__ a4,
                                         float* __restrict__ gs, int cols, int rows) {
    const int lane = (int) threadIdx.x & 31;
    const int r = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    if (r >= rows) return;

    const int nb = cols / 16;  // 128 for N=2048, 160 for N=2560
    const float* xr = x + (size_t) r * cols;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const float4* p = reinterpret_cast<const float4*>(xr + 16 * b);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = p[q];
                m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? (1.0f / g) : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    uint8_t* codes = a4 + (size_t) r * (size_t) cols;
    uint8_t* scales = a4 + (size_t) rows * (size_t) cols + (size_t) r * (size_t) (2 * nb);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const uint8_t sb = f32_to_ue4m3(bm[i] * inv_g * (1.0f / 6.0f));
        const float sd_g = ue4m3_to_f32(sb) * g;
        const float raw_inv = sd_g > 0.0f ? (1.0f / sd_g) : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        const float4* p = reinterpret_cast<const float4*>(xr + 16 * b);
        float xv[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 t = p[q];
            xv[4 * q + 0] = t.x; xv[4 * q + 1] = t.y; xv[4 * q + 2] = t.z; xv[4 * q + 3] = t.w;
        }
        uint32_t w[2];
        e2m1_block(xv, inv, w);
        const float m2 = e2m1_residual(xv, w, sd_g);
        const uint8_t sb2 = f32_to_ue4m3(m2 * inv_g * (1.0f / 6.0f));
        const float sd2_g = ue4m3_to_f32(sb2) * g;
        const float raw_inv2 = sd2_g > 0.0f ? (1.0f / sd2_g) : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv, inv2, w2);

        const int b1 = (b / 8) * 16 + (b % 8);
        const int b2 = b1 + 8;
        *reinterpret_cast<uint2*>(codes + 8 * b1) = make_uint2(w[0], w[1]);
        *reinterpret_cast<uint2*>(codes + 8 * b2) = make_uint2(w2[0], w2[1]);
        scales[b1] = sb;
        scales[b2] = sb2;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: FP16 -> tiled XOR-swizzled 2-term NVFP4 quantizer (`H_f16` -> `a4_h` + `gs_h`)
// ---------------------------------------------------------------------------------------------------------------
template <int NBL>
__global__ __launch_bounds__(256, 5) void quantize_h_f16_tiled_kernel(
    const uint16_t* __restrict__ h_f16, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tile_off, uint8_t* __restrict__ a4,
    float* __restrict__ gs, int e0, int e1, int cols) {
    const int lane = (int) threadIdx.x & 31;
    const int r_rel = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int row_base = bounds[e0];
    const int row_end = bounds[e1];
    const int r_abs = row_base + r_rel;
    if (r_abs >= row_end) return;

    int lo = e0, hi = e1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r_abs) lo = mid; else hi = mid;
    }
    const int pos = (tile_off[lo] - tile_off[e0]) * kTileTokens + (r_abs - bounds[lo]);
    const int tile = pos / kTileTokens;
    const int rr = pos % kTileTokens;
    const int nkt = (cols / kKTile) * 2;
    const int nb = cols / 16;  // 32 for FF=512, 40 for FF=640
    const uint16_t* xr = h_f16 + (size_t) r_rel * cols;

    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
            const uint4 u0 = p[0], u1 = p[1];
            const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
                m = fmaxf(m, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? (1.0f / g) : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    uint8_t* tbase = a4 + (size_t) tile * ((size_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
        const uint4 u0 = p[0], u1 = p[1];
        const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float xv[16];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
            xv[2 * q + 0] = fv.x;
            xv[2 * q + 1] = fv.y;
        }
        const uint8_t sb = f32_to_ue4m3(bm[i] * inv_g * (1.0f / 6.0f));
        const float sd_g = ue4m3_to_f32(sb) * g;
        const float raw_inv = sd_g > 0.0f ? (1.0f / sd_g) : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2];
        e2m1_block(xv, inv, w);
        const float m2 = e2m1_residual(xv, w, sd_g);
        const uint8_t sb2 = f32_to_ue4m3(m2 * inv_g * (1.0f / 6.0f));
        const float sd2_g = ue4m3_to_f32(sb2) * g;
        const float raw_inv2 = sd2_g > 0.0f ? (1.0f / sd2_g) : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv, inv2, w2);

        const int lb = (b % 8) * 8;
        uint8_t* k1 = tbase + (size_t) (2 * (b / 8)) * kAStage;
        uint8_t* k2 = k1 + kAStage;
        *reinterpret_cast<uint2*>(k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        k1[kACodeBytes + rr * 8 + (b % 8)] = sb;
        *reinterpret_cast<uint2*>(k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
        k2[kACodeBytes + rr * 8 + (b % 8)] = sb2;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MMA primitives
// ---------------------------------------------------------------------------------------------------------------

#if SLENDER_HAS_SM120A_FP4
__device__ __forceinline__ void mma_fp4_k64(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}
#endif

__device__ __forceinline__ void mma_f16_k16_f16acc_init(uint32_t& d0, uint32_t& d1,
                                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0u), "r"(0u));
#else
    (void) d0; (void) d1; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void mma_f16_k16_f16acc(uint32_t& c0, uint32_t& c1,
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c0; (void) c1; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Shared GEMM parameter block and row-mapping helpers
// ---------------------------------------------------------------------------------------------------------------

struct GemmParams {
    const uint8_t* const* w_ptrs;  // [n_experts] or [e1 - e0]
    const int32_t* expert_ids;     // optional: group `ex` -> index in w_ptrs (nullptr => ex - e0)
    int e0;
    int e1;
    int w_cols;                    // n_embd (Gate/Up) or n_ff (Down)
    uint64_t up_off;               // byte offset of Up inside expert blob
    uint64_t down_off;             // byte offset of Down inside expert blob
    uint64_t tail_off;             // byte offset of 16B FP32 scale tail inside expert blob
    const uint8_t* a4;             // sm_120a: a4_x or a4_h; sm_89: x_f16 or h_f16
    const uint8_t* a4s;            // sm_120a GATHER: token scale plane
    const float* gs;               // sm_120a: gs_x or gs_h
    const int32_t* bounds;         // [n_experts + 1]
    const int32_t* tile_off;       // [n_experts + 1]
    const int32_t* blk_off;        // [n_experts + 1]
    const int32_t* tok_idx;        // sorted row -> token index (used by GATHER and SCATTER_ADD)
    const int32_t* dst_ids;        // optional: sorted row -> direct output row (nullptr => sorted row)
    const float* router_w;         // optional: router weight per sorted row (used by SCATTER_ADD)
    uint16_t* dst_f16;             // SWIGLU: H_f16 [batch_rows][n_ff]
    float* dst_f32;                // !SWIGLU: y_out [n_tokens or n_rows][n_embd]
    int ld_dst;
};

template <bool SWIGLU, int ROWS>
__device__ __forceinline__ const uint8_t* b_row_ptr(const uint8_t* w_base, uint64_t up_off,
                                                    size_t row_bytes, int rb, int sr) {
    if constexpr (!SWIGLU) {
        return w_base + (size_t) ((int64_t) rb * ROWS + sr) * row_bytes;
    } else {
        constexpr int H = ROWS / 2;
        if (sr < H) return w_base + (size_t) ((int64_t) rb * H + sr) * row_bytes;
        return w_base + up_off + (size_t) ((int64_t) rb * H + (sr - H)) * row_bytes;
    }
}

template <bool SWIGLU, int ROWS>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    constexpr int W = ROWS / 4;  // rows per warp_n (64 for 256, 32 for 128)
    if constexpr (!SWIGLU) {
        return warp_n * W + r * 8;
    } else {
        constexpr int H = ROWS / 2;
        constexpr int WH = W / 2;
        constexpr int RH = WH / 8;  // 4 for 256, 2 for 128
        return r < RH ? (warp_n * WH + r * 8) : (H + warp_n * WH + (r - RH) * 8);
    }
}

#if SLENDER_HAS_SM120A_FP4
template <bool GATHER, bool SWIGLU, int ROWS>
__device__ __forceinline__ void load_stage_2term(int stage, int kt, uint8_t* smem, const uint8_t* a_src,
                                                 size_t tile_stride, int ntiles,
                                                 const uint8_t* const* a_code, const int* a_dst,
                                                 const uint8_t* a_scale, int s_dst,
                                                 const uint8_t* w_src, uint64_t up_off, size_t row_bytes, int rb) {
    constexpr int kBStg = ROWS * kBRowStride;
    uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage;
    uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStg;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        uint8_t* as = as0 + u * kBlockTiles * kAStage;
        const int ka = 2 * kt + u;
        if constexpr (GATHER) {
#pragma unroll
            for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i)
                if (i < ntiles) cp_async16(as + a_dst[i], a_code[i] + (size_t) ka * 64);
            if ((int) threadIdx.x < ntiles * kTileTokens) cp_async8(as + s_dst, a_scale + (size_t) ka * 8);
        } else {
            for (int i = (int) threadIdx.x; i < ntiles * (kAStage / 16); i += kThreads) {
                const int t = i / (kAStage / 16), c = i % (kAStage / 16);
                cp_async16(as + t * kAStage + 16 * c,
                           a_src + (size_t) t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // Coalesced weight load: 8 lanes per row, 5-6x cp.async16 (128B cache lines).
    // Cap unroll at 2 to keep live ranges tight (0 B register spills on sm_120a).
#pragma unroll 2
    for (int p = 0; p < ROWS / (kThreads / 8); ++p) {
        const int row = p * (kThreads / 8) + ((int) threadIdx.x >> 3);
        const int c = (int) threadIdx.x & 7;
        const uintptr_t src = (uintptr_t) (b_row_ptr<SWIGLU, ROWS>(w_src, up_off, row_bytes, rb, row) +
                                           (size_t) kt * kBRowBytes);
        const int shift = (int) (src & 15u);
        if (c < (shift + kBRowBytes + 15) / 16) {
            cp_async16(bs + row * kBRowStride + 16 * c, (const void*) (src - shift + 16 * c));
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4a: Blackwell sm_120a 256-row x 128-token x K=128 2-stage cp.async16 mxf4nvf4 GEMM (92 KiB SMEM, 0 B spill)
// ---------------------------------------------------------------------------------------------------------------
template <bool GATHER, bool SWIGLU, bool SCATTER_ADD>
__global__ __launch_bounds__(kThreads, 1) void nvfp4_gemm_256_sm120_kernel(const GemmParams a) {
#if SLENDER_HAS_SM120A_FP4
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];

    const int rb = (int) blockIdx.x;
    const int y = a.blk_off[a.e0] + (int) blockIdx.y;
    if (y >= a.blk_off[a.e1]) return;

    int lo = a.e0, hi = a.e1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int ex = lo;
    const int tp = y - a.blk_off[lo];
    const int cnt = a.bounds[ex + 1] - a.bounds[ex];
    const int first = tp * kBlockTiles * kTileTokens;
    if (first >= cnt) return;

    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) 2 * nkt * kAStage;
    const int ptr_idx = a.expert_ids ? a.expert_ids[ex] : (ex - a.e0);
    const uint8_t* blob = a.w_ptrs[ptr_idx];
    const uint8_t* w_src = SWIGLU ? blob : (blob + a.down_off);
    const int64_t tile0 = GATHER ? 0 : ((int64_t) (a.tile_off[ex] - a.tile_off[a.e0]) + kBlockTiles * tp);
    const uint8_t* a_src = GATHER ? nullptr : (a.a4 + tile0 * (int64_t) tile_stride);
    const int64_t brow0 = a.bounds[ex] + first;

    const uint8_t* a_code[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    int a_dst[kBlockTiles * kTileTokens * 4 / kThreads] = {};
    const uint8_t* a_scale = nullptr;
    int s_dst = 0;
    if constexpr (GATHER) {
        if ((int) threadIdx.x < kBlockTiles * kTileTokens) {
            const int idx = first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0;
            tok_s[threadIdx.x] = a.tok_idx[brow0 + idx];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kBlockTiles * kTileTokens * 4 / kThreads; ++i) {
            const int c = (int) threadIdx.x + i * kThreads;
            const int r = c >> 2, q = c & 3, rr = r % kTileTokens;
            a_code[i] = a.a4 + (size_t) tok_s[r] * (size_t) a.w_cols + 16 * q;
            a_dst[i] = (r / kTileTokens) * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
        }
        if ((int) threadIdx.x < kBlockTiles * kTileTokens) {
            const int r = (int) threadIdx.x;
            a_scale = a.a4s + (size_t) tok_s[r] * (size_t) (2 * (a.w_cols / 16));
            s_dst = (r / kTileTokens) * kAStage + kACodeBytes + (r % kTileTokens) * 8;
        }
    }

    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    // Every tile/half row offset is a multiple of 8, up_off & down_off are 16B-aligned, and row_bytes is a multiple
    // of 8 (1152/1440/288/360), so every r in 0..7 shares one 16B alignment shift determined solely by w_src & group.
    const int row_shift = (int) (((uintptr_t) w_src & 15u) ^ (((group & 1) && (row_bytes & 8u)) ? 8u : 0u));

    float acc[4][8][4] = {};
    load_stage_2term<GATHER, SWIGLU, kRows256>(0, 0, smem, a_src, tile_stride, ntiles,
                                               a_code, a_dst, a_scale, s_dst, w_src, a.up_off, row_bytes, rb);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage_2term<GATHER, SWIGLU, kRows256>((kt + 1) & 1, kt + 1, smem, a_src, tile_stride, ntiles,
                                                       a_code, a_dst, a_scale, s_dst, w_src, a.up_off, row_bytes, rb);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (live) {
            const int stage = kt & 1;
            const uint8_t* as0 = smem + stage * 2 * kBlockTiles * kAStage + warp_m * kAStage;
            const uint8_t* bs = smem + 2 * 2 * kBlockTiles * kAStage + stage * kBStage256;
            const int b_shift = (row_shift + 8 * kt) & 15;
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                // Split r = 0..7 into two 4-row groups so B live registers halve (12 instead of 24) -> 0 B spill!
#pragma unroll
                for (int rg = 0; rg < 2; ++rg) {
                    uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int sr = b_tile_row<SWIGLU, kRows256>(warp_n, rg * 4 + r) + group;
                        const uint8_t* p = bs + sr * kBRowStride + b_shift + s * 36;
                        b0[r] = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig);
                        b1[r] = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
                        const uint32_t v = *reinterpret_cast<const uint32_t*>(p) & 0x7F7F7F7Fu;
                        sb[r] = v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
                    }
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const uint8_t* as = as0 + u * kBlockTiles * kAStage;
#pragma unroll
                        for (int mt = 0; mt < 4; ++mt) {
                            uint32_t af[4];
                            const int row = mt * 16 + a_row;
                            ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                            const uint32_t asc = *reinterpret_cast<const uint32_t*>(
                                as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                                mma_fp4_k64(acc[mt][rg * 4 + r], af, b0[r], b1[r], asc, sb[r]);
                        }
                    }
                }
            }
        }
        if (has_next) __syncthreads();
    }
    if (!live) return;

    const int tl = kBlockTiles * tp + warp_m;
    const int64_t tile = tile0 + warp_m;
    const int64_t row0 = a.bounds[ex] + (int64_t) tl * kTileTokens;
    const float* tail = reinterpret_cast<const float*>(w_src + (SWIGLU ? a.tail_off : (a.tail_off - a.down_off)));
    const float s_gate = tail[0];
    const float s_up = tail[1];
    const float s_down = tail[2];
    const int64_t batch_row0 = a.bounds[a.e0];

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g_act = GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t];
            if constexpr (SWIGLU) {
                const float gg = g_act * s_gate;
                const float gu = g_act * s_up;
                const int64_t h_row = (row0 - batch_row0) + t;
                uint16_t* out = a.dst_f16 + h_row * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v0 = swiglu_act(acc[mt][r][2 * h + 0] * gg, acc[mt][r + 4][2 * h + 0] * gu);
                    const float v1 = swiglu_act(acc[mt][r][2 * h + 1] * gg, acc[mt][r + 4][2 * h + 1] * gu);
                    const __half2 h2 = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else if constexpr (SCATTER_ADD) {
                const int64_t srow = row0 + t;
                const int64_t tok = (int64_t) a.tok_idx[srow];
                const float gd = g_act * s_down * a.router_w[srow];
                float* out = a.dst_f32 + tok * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    atomicAdd(out + 8 * r + 0, acc[mt][r][2 * h + 0] * gd);
                    atomicAdd(out + 8 * r + 1, acc[mt][r][2 * h + 1] * gd);
                }
            } else {
                const int64_t orow = a.dst_ids ? (int64_t) a.dst_ids[row0 + t] : (row0 + t);
                const float gd = g_act * s_down;
                float* out = a.dst_f32 + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    *reinterpret_cast<float2*>(out + 8 * r) =
                        make_float2(acc[mt][r][2 * h + 0] * gd, acc[mt][r][2 * h + 1] * gd);
                }
            }
        }
    }
#else
    (void) a;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4b: Portable sm_80+/sm_86/sm_89/sm_120 128-row x 64-token x K=64 FP16-inner-acc TC GEMM (28 KiB SMEM, 0 B spill)
// ---------------------------------------------------------------------------------------------------------------
template <bool GATHER, bool SWIGLU, bool SCATTER_ADD>
__global__ __launch_bounds__(kThreads, 2) void nvfp4_gemm_f16_sm89_kernel(const GemmParams a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) uint8_t smem[kSmemSm89];
    __shared__ int32_t tok_s[kTileTokens];
    __shared__ uint32_t lut_s[128];

    const int rb = (int) blockIdx.x;
    const int y = a.tile_off[a.e0] + (int) blockIdx.y;
    if (y >= a.tile_off[a.e1]) return;

    int lo = a.e0, hi = a.e1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.tile_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int ex = lo;
    const int tl = y - a.tile_off[lo];
    const int cnt = a.bounds[ex + 1] - a.bounds[ex];
    const int first = tl * kTileTokens;
    if (first >= cnt) return;

    const int nkt = a.w_cols / kSm89KTile;
    const size_t row_bytes = (size_t) nkt * 36;
    const int ptr_idx = a.expert_ids ? a.expert_ids[ex] : (ex - a.e0);
    const uint8_t* blob = a.w_ptrs[ptr_idx];
    const uint8_t* w_src = SWIGLU ? blob : (blob + a.down_off);
    const uint16_t* a_f16 = reinterpret_cast<const uint16_t*>(a.a4);
    const int64_t brow0 = a.bounds[ex] + first;
    const int64_t batch_row0 = a.bounds[a.e0];

    const int tid = (int) threadIdx.x;
    if (tid < 128) {
        const uint32_t h16 = kUe4m3ToF16Prescaled[tid];
        lut_s[tid] = h16 | (h16 << 16);
    }
    if constexpr (GATHER) {
        if (tid < kTileTokens) {
            const int idx = first + tid < cnt ? tid : 0;
            tok_s[tid] = a.tok_idx[brow0 + idx];
        }
        __syncthreads();
    }

    // Precompute A global row bases & XOR-swizzled SMEM destinations (2 cp.async16 ops per thread)
    const uint16_t* a_ptr[2];
    int a_off[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * kThreads;
        const int r = c >> 3;           // 0..63
        const int q = c & 7;            // 0..7 (each = 8 FP16 = 16 B)
        const int64_t row_id = GATHER
                                   ? (int64_t) tok_s[r]
                                   : ((brow0 - batch_row0) + (first + r < cnt ? r : 0));
        a_ptr[i] = a_f16 + row_id * a.w_cols + q * 8;
        a_off[i] = r * 128 + ((q ^ (r & 7)) << 4);
    }

    // Precompute B row pointers for loading (128 rows x 3 chunks of 16B = 384 ops across 256 threads)
    const int b_idx0 = tid;
    const int b_row0 = b_idx0 / 3, b_q0 = b_idx0 % 3;
    const uint8_t* b_src0 = b_row_ptr<SWIGLU, kRows128>(w_src, a.up_off, row_bytes, rb, b_row0);
    const int b_dst0 = b_row0 * kSm89BRowStride + b_q0 * 16;

    const int b_idx1 = tid + kThreads;
    const bool has_b1 = b_idx1 < kRows128 * 3;
    const int b_row1 = has_b1 ? (b_idx1 / 3) : 0;
    const int b_q1 = has_b1 ? (b_idx1 % 3) : 0;
    const uint8_t* b_src1 = has_b1 ? b_row_ptr<SWIGLU, kRows128>(w_src, a.up_off, row_bytes, rb, b_row1) : nullptr;
    const int b_dst1 = b_row1 * kSm89BRowStride + b_q1 * 16;

    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3;
    const int ld_row_base = warp_m * 32 + (lane & 15);
    const int ld_col_base = (lane >> 4) << 4;

    const int row_shift = (int) (((uintptr_t) w_src & 15u) ^ (((group & 1) && (row_bytes & 8u)) ? 8u : 0u));

    auto load_stage = [&](int stage, int kt) {
        uint8_t* as = smem + stage * kSm89AStage;
        uint8_t* bs = smem + 2 * kSm89AStage + stage * kSm89BStage;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async16(as + a_off[i], a_ptr[i] + kt * kSm89KTile);
        }
        {
            const uintptr_t p0 = (uintptr_t) (b_src0 + (size_t) kt * 36);
            cp_async16(bs + b_dst0, (const void*) ((p0 & ~(uintptr_t) 15) + (size_t) b_q0 * 16));
        }
        if (has_b1) {
            const uintptr_t p1 = (uintptr_t) (b_src1 + (size_t) kt * 36);
            cp_async16(bs + b_dst1, (const void*) ((p1 & ~(uintptr_t) 15) + (size_t) b_q1 * 16));
        }
    };

    float acc[2][4][4] = {};
    load_stage(0, 0);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int stage = kt & 1;
        const uint8_t* as = smem + stage * kSm89AStage;
        const uint8_t* bs = smem + 2 * kSm89AStage + stage * kSm89BStage;
        const int b_shift = (row_shift + 4 * kt) & 15;

        uint32_t acc16[2][4][2];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t a_frag[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rr = ld_row_base + mt * 16;
                const int cc = sub * 32 + ld_col_base;
                ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            smem_addr(as + rr * 128 + (cc ^ ((rr & 7) << 4))));
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU, kRows128>(warp_n, r) + group;
                const uint8_t* p = bs + sr * kSm89BRowStride + b_shift;
                const uint32_t u16 = *reinterpret_cast<const uint16_t*>(p + 4 + sub * 8 + 2 * tig);
                const uint32_t sb_u32 = lut_s[p[sub] & 0x7Fu];
                const __half2 sb = *reinterpret_cast<const __half2*>(&sb_u32);
                __half2 bh0, bh1;
                e2m1_u16_to_f16x2_pair(u16, bh0, bh1);
                bh0 = __hmul2(bh0, sb);
                bh1 = __hmul2(bh1, sb);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (sub == 0) {
                        mma_f16_k16_f16acc_init(acc16[mt][r][0], acc16[mt][r][1],
                                                a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b0, b1);
                    } else {
                        mma_f16_k16_f16acc(acc16[mt][r][0], acc16[mt][r][1],
                                           a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3], b0, b1);
                    }
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc16[mt][r][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc16[mt][r][1]));
                acc[mt][r][0] += f0.x;
                acc[mt][r][1] += f0.y;
                acc[mt][r][2] += f1.x;
                acc[mt][r][3] += f1.y;
            }
        }
        if (has_next) __syncthreads();
    }

    // Undo the exact 2^-4 prescale baked into kUe4m3ToF16Prescaled and apply per-expert global scales.
    const float* tail = reinterpret_cast<const float*>(w_src + (SWIGLU ? a.tail_off : (a.tail_off - a.down_off)));
    const float sw_g = tail[0] * 16.0f;
    const float sw_u = tail[1] * 16.0f;
    const float sw_d = tail[2] * 16.0f;

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = warp_m * 32 + mt * 16 + group + 8 * h;
            if (first + t >= cnt) continue;
            if constexpr (SWIGLU) {
                const int64_t h_row = (brow0 - batch_row0) + t;
                uint16_t* out = a.dst_f16 + h_row * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float v0 = swiglu_act(acc[mt][r][2 * h + 0] * sw_g, acc[mt][r + 2][2 * h + 0] * sw_u);
                    const float v1 = swiglu_act(acc[mt][r][2 * h + 1] * sw_g, acc[mt][r + 2][2 * h + 1] * sw_u);
                    const __half2 h2 = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else if constexpr (SCATTER_ADD) {
                const int64_t srow = brow0 + t;
                const int64_t tok = (int64_t) a.tok_idx[srow];
                const float wd = sw_d * a.router_w[srow];
                float* out = a.dst_f32 + tok * a.ld_dst + rb * kRows128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    atomicAdd(out + 8 * r + 0, acc[mt][r][2 * h + 0] * wd);
                    atomicAdd(out + 8 * r + 1, acc[mt][r][2 * h + 1] * wd);
                }
            } else {
                const int64_t orow = a.dst_ids ? (int64_t) a.dst_ids[brow0 + t] : (brow0 + t);
                float* out = a.dst_f32 + orow * a.ld_dst + rb * kRows128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    *reinterpret_cast<float2*>(out + 8 * r) =
                        make_float2(acc[mt][r][2 * h + 0] * sw_d, acc[mt][r][2 * h + 1] * sw_d);
                }
            }
        }
    }
#else
    (void) a;
#endif
}

__global__ void fp4_tc_probe_kernel(int* out) {
#if SLENDER_HAS_SM120A_FP4
    *out = 1;
#else
    *out = 0;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Launch helpers & scratch sizing
// ---------------------------------------------------------------------------------------------------------------

inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

inline size_t a4_x_bytes(int n_tokens, int n_embd) {
    return (size_t) n_tokens * (size_t) (n_embd + 2 * (n_embd / 16));
}

inline size_t a4_h_bytes(int max_rows, int n_ff, int max_experts) {
    const size_t max_tiles = (size_t) ((max_rows + kTileTokens - 1) / kTileTokens + max_experts);
    return max_tiles * (size_t) (2 * (n_ff / kKTile)) * (size_t) kAStage;
}

inline size_t gs_h_count(int max_rows, int max_experts) {
    return (size_t) ((max_rows + kTileTokens - 1) / kTileTokens + max_experts) * (size_t) kTileTokens;
}

bool probe_sm120a_device() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev == 2;
    int* d = nullptr;
    int h = 0;
    bool ok = false;
    if (cudaMalloc(&d, sizeof(int)) == cudaSuccess) {
        fp4_tc_probe_kernel<<<1, 1>>>(d);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
             h == 1;
        cudaFree(d);
    }
    (void) cudaGetLastError();
    cached[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

template <bool GATHER, bool SWIGLU, bool SCATTER_ADD>
bool launch_sm120(const GemmParams& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> cfg[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev >= 0 && dev < 64 && !cfg[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(nvfp4_gemm_256_sm120_kernel<GATHER, SWIGLU, SCATTER_ADD>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256) != cudaSuccess) {
            return false;
        }
        cfg[dev].store(true, std::memory_order_release);
    }
    nvfp4_gemm_256_sm120_kernel<GATHER, SWIGLU, SCATTER_ADD><<<grid, kThreads, kSmem256, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

template <bool GATHER, bool SWIGLU, bool SCATTER_ADD>
bool launch_sm89(const GemmParams& a, dim3 grid, cudaStream_t s) {
    nvfp4_gemm_f16_sm89_kernel<GATHER, SWIGLU, SCATTER_ADD><<<grid, kThreads, 0, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

void launch_quantize_x(const float* x, uint8_t* a4, float* gs, int n_embd, int n_tokens, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n_tokens + 7) / 8);
    if (n_embd == 2048) {
        quantize_x_tokens_kernel<4><<<blocks, 256, 0, s>>>(x, a4, gs, n_embd, n_tokens);
    } else {
        quantize_x_tokens_kernel<5><<<blocks, 256, 0, s>>>(x, a4, gs, n_embd, n_tokens);
    }
}

void launch_quantize_h(const uint16_t* h_f16, const int32_t* bounds, const int32_t* tile_off,
                       uint8_t* a4_h, float* gs_h, int e0, int e1, int n_ff, int max_rows, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((max_rows + 7) / 8);
    if (n_ff == 512) {
        quantize_h_f16_tiled_kernel<1><<<blocks, 256, 0, s>>>(h_f16, bounds, tile_off, a4_h, gs_h, e0, e1, n_ff);
    } else {
        quantize_h_f16_tiled_kernel<2><<<blocks, 256, 0, s>>>(h_f16, bounds, tile_off, a4_h, gs_h, e0, e1, n_ff);
    }
}

}  // namespace

bool available() {
    const char* env = std::getenv("SLENDER_PF_NVFP4_TC");
    if (env != nullptr && env[0] == '0') return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return slender::cc_major_of(major) >= 8;
}

bool sm120_fp4_active() {
    const char* force_f16 = std::getenv("SLENDER_PF_NVFP4_TC_FORCE_F16");
    if (force_f16 != nullptr && force_f16[0] == '1') return false;
    return available() && probe_sm120a_device();
}

bool supported(int n_embd, int n_ff, int gu_type, int down_type) {
    if (gu_type != kNvfp4Type || down_type != kNvfp4Type) return false;
    return (n_embd == 2048 && n_ff == 512) || (n_embd == 2560 && n_ff == 640);
}

size_t act_bytes(int n_tokens, int n_embd) {
    if (n_tokens <= 0 || n_embd <= 0) return 0;
    const size_t f16_sz = align256((size_t) n_tokens * (size_t) n_embd * sizeof(uint16_t));
    const size_t fp4_sz = align256((size_t) n_tokens * sizeof(float)) + align256(a4_x_bytes(n_tokens, n_embd));
    return std::max(f16_sz, fp4_sz);
}

size_t plan_bytes(int n_experts) {
    const size_t e1 = (size_t) (std::max(n_experts, 1) + 1) * sizeof(int32_t);
    return 3 * align256(e1);  // bounds + tile_off + blk_off
}

size_t batch_work_bytes(int max_rows, int n_ff, int max_experts) {
    if (max_rows <= 0 || n_ff <= 0) return 0;
    const int ne = std::clamp(max_experts, 1, kMaxExperts);
    size_t off = 0;
    off = align256(off + (size_t) max_rows * (size_t) n_ff * sizeof(uint16_t));  // h_f16
    off = align256(off + gs_h_count(max_rows, ne) * sizeof(float));              // gs_h
    off = align256(off + a4_h_bytes(max_rows, n_ff, ne));                        // a4_h
    off = align256(off + (size_t) ne * sizeof(const uint8_t*));                  // blob_ptrs_d
    return off;
}

size_t scratch_bytes(int max_rows, int n_embd, int n_ff, int max_experts) {
    if (max_rows <= 0 || n_embd <= 0 || n_ff <= 0) return 0;
    const int ne = std::clamp(max_experts, 1, kMaxExperts);
    size_t off = 0;
    off = align256(off + plan_bytes(ne));                                        // bounds, tile_off, blk_off
    off = align256(off + (size_t) max_rows * sizeof(int32_t));                   // tok_idx (for un-grouped mode)
    off = align256(off + (size_t) max_rows * sizeof(int32_t));                   // dst_ids (for un-grouped mode)
    off = align256(off + (size_t) max_rows * sizeof(float));                     // row_w (for un-grouped mode)
    off = align256(off + (size_t) max_rows * sizeof(float));                     // gs_x
    off = align256(off + gs_h_count(max_rows, ne) * sizeof(float));              // gs_h
    off = align256(off + (size_t) max_rows * (size_t) n_ff * sizeof(uint16_t));  // h_f16
    // Shared activation payload: x_f16 (sm_89), a4_x (sm_120a GU), or a4_h (sm_120a Down)
    const size_t x_f16_sz = (size_t) max_rows * (size_t) n_embd * sizeof(uint16_t);
    const size_t payload_sz = std::max({x_f16_sz, a4_x_bytes(max_rows, n_embd), a4_h_bytes(max_rows, n_ff, ne)});
    off = align256(off + payload_sz);
    return off;
}

size_t scratch_bytes(int max_rows, int n_embd, int n_ff) {
    return scratch_bytes(max_rows, n_embd, n_ff, 512);
}

void prepare_act(const float* x_in, int n_tokens, int n_embd, void* act_buf, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0 || x_in == nullptr || act_buf == nullptr) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (sm120_fp4_active()) {
        uint8_t* p = static_cast<uint8_t*>(act_buf);
        float* gs_x = reinterpret_cast<float*>(p);
        uint8_t* a4_x = p + align256((size_t) n_tokens * sizeof(float));
        launch_quantize_x(x_in, a4_x, gs_x, n_embd, n_tokens, s);
    } else {
        const int n_elem = n_tokens * n_embd;
        cast_f32_to_f16_vec_kernel<<<(unsigned) ((n_elem / 4 + 255) / 256), 256, 0, s>>>(
            x_in, reinterpret_cast<uint16_t*>(act_buf), n_elem);
    }
}

void plan_from_ids(const int32_t* ids_d, int n_tokens, int top_k, int n_experts,
                   void* plan_buf, int32_t* slot_dev, int32_t* src_dev, void* stream) {
    if (n_tokens <= 0 || top_k <= 0 || n_experts <= 0 || n_experts > kMaxExperts) return;
    uint8_t* p = static_cast<uint8_t*>(plan_buf);
    const size_t step = align256((size_t) (n_experts + 1) * sizeof(int32_t));
    int32_t* bounds = reinterpret_cast<int32_t*>(p);
    int32_t* tile_off = reinterpret_cast<int32_t*>(p + step);
    int32_t* blk_off = reinterpret_cast<int32_t*>(p + 2 * step);
    moe_plan_from_ids_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        ids_d, nullptr, n_tokens, top_k, n_experts, bounds, tile_off, blk_off, src_dev, slot_dev, nullptr, nullptr);
}

bool run_batch_dm(const ExpertBatch& batch, int n_experts, int n_tokens, int top_k, int n_embd, int n_ff,
                  uint64_t up_off, uint64_t down_off,
                  const void* plan_buf, const void* act_buf, const int32_t* src_dev,
                  void* work_buf, size_t work_sz, float* dm_out, void* stream) {
    const int batch_n = batch.e1 - batch.e0;
    if (batch_n <= 0 || n_tokens <= 0 || top_k <= 0) return true;
    if (!available() || !supported(n_embd, n_ff, kNvfp4Type, kNvfp4Type)) return false;
    if (batch.e0 < 0 || batch.e1 > n_experts || batch_n > kMaxBatchExperts || n_experts > kMaxExperts) return false;
    if ((up_off & 15u) != 0 || (down_off & 15u) != 0) return false;
    if (!plan_buf || !act_buf || !src_dev || !work_buf || !dm_out) return false;

    const int n_jobs = n_tokens * top_k;
    const size_t need = batch_work_bytes(n_jobs, n_ff, batch_n);
    if (work_sz < need) return false;

    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* pb = static_cast<const uint8_t*>(plan_buf);
    const size_t pstep = align256((size_t) (n_experts + 1) * sizeof(int32_t));
    const int32_t* bounds = reinterpret_cast<const int32_t*>(pb);
    const int32_t* tile_off = reinterpret_cast<const int32_t*>(pb + pstep);
    const int32_t* blk_off = reinterpret_cast<const int32_t*>(pb + 2 * pstep);

    uint8_t* wp = static_cast<uint8_t*>(work_buf);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = wp + off;
        off = align256(off + bytes);
        return r;
    };
    uint16_t* h_f16 = static_cast<uint16_t*>(take((size_t) n_jobs * (size_t) n_ff * sizeof(uint16_t)));
    float* gs_h = static_cast<float*>(take(gs_h_count(n_jobs, batch_n) * sizeof(float)));
    uint8_t* a4_h = static_cast<uint8_t*>(take(a4_h_bytes(n_jobs, n_ff, batch_n)));
    const uint8_t** blob_ptrs_d = static_cast<const uint8_t**>(take((size_t) batch_n * sizeof(const uint8_t*)));

    if (cudaMemcpyAsync(blob_ptrs_d, batch.blob, (size_t) batch_n * sizeof(const uint8_t*),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return false;
    }

    const uint64_t d_row = (uint64_t) (n_ff / 64) * 36u;
    const uint64_t tail_off = down_off + (uint64_t) n_embd * d_row;

    if (sm120_fp4_active()) {
        const uint8_t* ab = static_cast<const uint8_t*>(act_buf);
        const float* gs_x = reinterpret_cast<const float*>(ab);
        const uint8_t* a4_x = ab + align256((size_t) n_tokens * sizeof(float));
        const int max_blocks = batch_n + (n_jobs + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);

        GemmParams gu{};
        gu.w_ptrs = blob_ptrs_d;
        gu.expert_ids = nullptr;
        gu.e0 = batch.e0;
        gu.e1 = batch.e1;
        gu.w_cols = n_embd;
        gu.up_off = up_off;
        gu.down_off = down_off;
        gu.tail_off = tail_off;
        gu.a4 = a4_x;
        gu.a4s = a4_x + (size_t) n_tokens * (size_t) n_embd;
        gu.gs = gs_x;
        gu.bounds = bounds;
        gu.tile_off = tile_off;
        gu.blk_off = blk_off;
        gu.tok_idx = src_dev;
        gu.dst_f16 = h_f16;
        gu.ld_dst = n_ff;
        if (!launch_sm120<true, true, false>(gu, dim3((unsigned) ((2 * n_ff) / kRows256), (unsigned) max_blocks, 1), s)) {
            return false;
        }

        launch_quantize_h(h_f16, bounds, tile_off, a4_h, gs_h, batch.e0, batch.e1, n_ff, n_jobs, s);
        if (cudaGetLastError() != cudaSuccess) return false;

        GemmParams dn{};
        dn.w_ptrs = blob_ptrs_d;
        dn.expert_ids = nullptr;
        dn.e0 = batch.e0;
        dn.e1 = batch.e1;
        dn.w_cols = n_ff;
        dn.up_off = up_off;
        dn.down_off = down_off;
        dn.tail_off = tail_off;
        dn.a4 = a4_h;
        dn.gs = gs_h;
        dn.bounds = bounds;
        dn.tile_off = tile_off;
        dn.blk_off = blk_off;
        dn.dst_f32 = dm_out;
        dn.ld_dst = n_embd;
        return launch_sm120<false, false, false>(dn, dim3((unsigned) (n_embd / kRows256), (unsigned) max_blocks, 1), s);
    } else {
        const int max_tiles = batch_n + (n_jobs + kTileTokens - 1) / kTileTokens;

        GemmParams gu{};
        gu.w_ptrs = blob_ptrs_d;
        gu.expert_ids = nullptr;
        gu.e0 = batch.e0;
        gu.e1 = batch.e1;
        gu.w_cols = n_embd;
        gu.up_off = up_off;
        gu.down_off = down_off;
        gu.tail_off = tail_off;
        gu.a4 = static_cast<const uint8_t*>(act_buf);
        gu.bounds = bounds;
        gu.tile_off = tile_off;
        gu.tok_idx = src_dev;
        gu.dst_f16 = h_f16;
        gu.ld_dst = n_ff;
        if (!launch_sm89<true, true, false>(gu, dim3((unsigned) ((2 * n_ff) / kRows128), (unsigned) max_tiles, 1), s)) {
            return false;
        }

        GemmParams dn{};
        dn.w_ptrs = blob_ptrs_d;
        dn.expert_ids = nullptr;
        dn.e0 = batch.e0;
        dn.e1 = batch.e1;
        dn.w_cols = n_ff;
        dn.up_off = up_off;
        dn.down_off = down_off;
        dn.tail_off = tail_off;
        dn.a4 = reinterpret_cast<const uint8_t*>(h_f16);
        dn.bounds = bounds;
        dn.tile_off = tile_off;
        dn.dst_f32 = dm_out;
        dn.ld_dst = n_embd;
        return launch_sm89<false, false, false>(dn, dim3((unsigned) (n_embd / kRows128), (unsigned) max_tiles, 1), s);
    }
}

bool run_grouped(const uint8_t* const* expert_blobs_d, int n_experts,
                 const int32_t* expert_ids_d, const int32_t* row_offsets_d, const int32_t* token_idx_d,
                 const float* router_w_d, const float* x_in, float* y_out,
                 int n_tokens, int top_k, int n_embd, int n_ff,
                 uint64_t up_off, uint64_t down_off,
                 void* scratch, size_t scratch_sz, void* stream) {
    if (!available() || !supported(n_embd, n_ff, kNvfp4Type, kNvfp4Type)) return false;
    if (n_tokens < 0 || top_k < 0 || n_experts < 0 || n_experts > kMaxExperts) return false;
    if (n_tokens == 0 || top_k == 0) return true;
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_experts == 0) {
        if (router_w_d != nullptr && y_out != nullptr) {
            return cudaMemsetAsync(y_out, 0, (size_t) n_tokens * (size_t) n_embd * sizeof(float), s) == cudaSuccess;
        }
        return true;
    }
    if (!expert_blobs_d || !x_in || !y_out || !scratch) return false;
    if ((up_off & 15u) != 0 || (down_off & 15u) != 0) return false;

    const bool pregrouped = (row_offsets_d != nullptr && token_idx_d != nullptr);
    if (!pregrouped && expert_ids_d == nullptr) return false;

    const int n_jobs = n_tokens * top_k;
    const size_t need = scratch_bytes(n_jobs, n_embd, n_ff, n_experts);
    if (scratch_sz < need) return false;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = p + off;
        off = align256(off + bytes);
        return r;
    };

    const size_t e_step = align256((size_t) (n_experts + 1) * sizeof(int32_t));
    int32_t* bounds_s = static_cast<int32_t*>(take(e_step));
    int32_t* tile_off = static_cast<int32_t*>(take(e_step));
    int32_t* blk_off = static_cast<int32_t*>(take(e_step));
    int32_t* tok_idx_s = static_cast<int32_t*>(take((size_t) n_jobs * sizeof(int32_t)));
    int32_t* dst_ids_s = static_cast<int32_t*>(take((size_t) n_jobs * sizeof(int32_t)));
    float* row_w_s = static_cast<float*>(take((size_t) n_jobs * sizeof(float)));
    float* gs_x = static_cast<float*>(take((size_t) n_jobs * sizeof(float)));
    float* gs_h = static_cast<float*>(take(gs_h_count(n_jobs, n_experts) * sizeof(float)));
    uint16_t* h_f16 = static_cast<uint16_t*>(take((size_t) n_jobs * (size_t) n_ff * sizeof(uint16_t)));
    const size_t x_f16_sz = (size_t) n_jobs * (size_t) n_embd * sizeof(uint16_t);
    const size_t payload_sz = std::max({x_f16_sz, a4_x_bytes(n_jobs, n_embd), a4_h_bytes(n_jobs, n_ff, n_experts)});
    uint8_t* payload = static_cast<uint8_t*>(take(payload_sz));

    const int32_t* bounds = nullptr;
    const int32_t* tok_idx = nullptr;
    const int32_t* dst_ids = nullptr;
    const float* row_w = nullptr;
    const int32_t* grp_expert_ids = nullptr;

    if (pregrouped) {
        moe_plan_from_offsets_kernel<<<1, 1, 0, s>>>(row_offsets_d, n_experts, tile_off, blk_off);
        if (cudaGetLastError() != cudaSuccess) return false;
        bounds = row_offsets_d;
        tok_idx = token_idx_d;
        dst_ids = nullptr;
        row_w = router_w_d;
        grp_expert_ids = expert_ids_d;
    } else {
        moe_plan_from_ids_kernel<<<1, 256, 0, s>>>(
            expert_ids_d, router_w_d, n_tokens, top_k, n_experts,
            bounds_s, tile_off, blk_off, tok_idx_s, nullptr, dst_ids_s, row_w_s);
        if (cudaGetLastError() != cudaSuccess) return false;
        bounds = bounds_s;
        tok_idx = tok_idx_s;
        dst_ids = (router_w_d == nullptr) ? dst_ids_s : nullptr;
        row_w = (router_w_d != nullptr) ? row_w_s : nullptr;
        grp_expert_ids = nullptr;
    }

    const bool do_scatter = (router_w_d != nullptr);
    if (do_scatter) {
        if (cudaMemsetAsync(y_out, 0, (size_t) n_tokens * (size_t) n_embd * sizeof(float), s) != cudaSuccess) {
            return false;
        }
    }

    const uint64_t d_row = (uint64_t) (n_ff / 64) * 36u;
    const uint64_t tail_off = down_off + (uint64_t) n_embd * d_row;

    if (sm120_fp4_active()) {
        const int max_blocks = n_experts + (n_jobs + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
        launch_quantize_x(x_in, payload, gs_x, n_embd, n_tokens, s);
        if (cudaGetLastError() != cudaSuccess) return false;

        GemmParams gu{};
        gu.w_ptrs = expert_blobs_d;
        gu.expert_ids = grp_expert_ids;
        gu.e0 = 0;
        gu.e1 = n_experts;
        gu.w_cols = n_embd;
        gu.up_off = up_off;
        gu.down_off = down_off;
        gu.tail_off = tail_off;
        gu.a4 = payload;
        gu.a4s = payload + (size_t) n_tokens * (size_t) n_embd;
        gu.gs = gs_x;
        gu.bounds = bounds;
        gu.tile_off = tile_off;
        gu.blk_off = blk_off;
        gu.tok_idx = tok_idx;
        gu.dst_f16 = h_f16;
        gu.ld_dst = n_ff;
        if (!launch_sm120<true, true, false>(gu, dim3((unsigned) ((2 * n_ff) / kRows256), (unsigned) max_blocks, 1), s)) {
            return false;
        }

        launch_quantize_h(h_f16, bounds, tile_off, payload, gs_h, 0, n_experts, n_ff, n_jobs, s);
        if (cudaGetLastError() != cudaSuccess) return false;

        GemmParams dn{};
        dn.w_ptrs = expert_blobs_d;
        dn.expert_ids = grp_expert_ids;
        dn.e0 = 0;
        dn.e1 = n_experts;
        dn.w_cols = n_ff;
        dn.up_off = up_off;
        dn.down_off = down_off;
        dn.tail_off = tail_off;
        dn.a4 = payload;
        dn.gs = gs_h;
        dn.bounds = bounds;
        dn.tile_off = tile_off;
        dn.blk_off = blk_off;
        dn.tok_idx = tok_idx;
        dn.dst_ids = dst_ids;
        dn.router_w = row_w;
        dn.dst_f32 = y_out;
        dn.ld_dst = n_embd;
        const dim3 grid_dn((unsigned) (n_embd / kRows256), (unsigned) max_blocks, 1);
        return do_scatter ? launch_sm120<false, false, true>(dn, grid_dn, s)
                          : launch_sm120<false, false, false>(dn, grid_dn, s);
    } else {
        const int max_tiles = n_experts + (n_jobs + kTileTokens - 1) / kTileTokens;
        const int n_x = n_tokens * n_embd;
        cast_f32_to_f16_vec_kernel<<<(unsigned) ((n_x / 4 + 255) / 256), 256, 0, s>>>(
            x_in, reinterpret_cast<uint16_t*>(payload), n_x);
        if (cudaGetLastError() != cudaSuccess) return false;

        GemmParams gu{};
        gu.w_ptrs = expert_blobs_d;
        gu.expert_ids = grp_expert_ids;
        gu.e0 = 0;
        gu.e1 = n_experts;
        gu.w_cols = n_embd;
        gu.up_off = up_off;
        gu.down_off = down_off;
        gu.tail_off = tail_off;
        gu.a4 = payload;
        gu.bounds = bounds;
        gu.tile_off = tile_off;
        gu.tok_idx = tok_idx;
        gu.dst_f16 = h_f16;
        gu.ld_dst = n_ff;
        if (!launch_sm89<true, true, false>(gu, dim3((unsigned) ((2 * n_ff) / kRows128), (unsigned) max_tiles, 1), s)) {
            return false;
        }

        GemmParams dn{};
        dn.w_ptrs = expert_blobs_d;
        dn.expert_ids = grp_expert_ids;
        dn.e0 = 0;
        dn.e1 = n_experts;
        dn.w_cols = n_ff;
        dn.up_off = up_off;
        dn.down_off = down_off;
        dn.tail_off = tail_off;
        dn.a4 = reinterpret_cast<const uint8_t*>(h_f16);
        dn.bounds = bounds;
        dn.tile_off = tile_off;
        dn.tok_idx = tok_idx;
        dn.dst_ids = dst_ids;
        dn.router_w = row_w;
        dn.dst_f32 = y_out;
        dn.ld_dst = n_embd;
        const dim3 grid_dn((unsigned) (n_embd / kRows128), (unsigned) max_tiles, 1);
        return do_scatter ? launch_sm89<false, false, true>(dn, grid_dn, s)
                          : launch_sm89<false, false, false>(dn, grid_dn, s);
    }
}

}  // namespace slender::prefill::nvfp4_tc
