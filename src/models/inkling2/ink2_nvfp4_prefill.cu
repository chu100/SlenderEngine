// MR-7c P8 Step 3 + Stage 2 Prefill: high-throughput 2-term NVFP4 grouped MoE prefill.
//
// Compiled in its own static target `slender_ink2_fp4` with `12x -> 12xa` CUDA arch rewriting (identical to
// `slender_mmq_w4a4`):
//   - Blackwell (`sm_120a`): 256 weight rows x 128 tokens (2x64 tiles) x K=128, 2-term shared-g activation planes,
//     2-stage `cp.async.cg 16B` coalesced pipeline, `ldmatrix.x4` XOR-swizzled A loads, `mxf4nvf4` Tensor Cores,
//     token-space X quantization (8x fewer quantize rows), FP16 H intermediate, and FP16 rank-ordered combine.
//   - Ada/Ampere (`sm_89`/`sm_80+`): 128 weight rows x 64 tokens x K=64, 2-stage `cp.async.cg 16B` coalesced pipeline
//     (28 KiB static SMEM -> 2+ CTAs/SM), `ldmatrix.x4` XOR-swizzled FP16 A loads, `__constant__` 2^-4-prescaled
//     UE4M3->FP16 LUT + branchless `__byte_perm` E2M1->FP16 decode (exact 0-ULP normal FP16 product), and
//     `mma.m16n8k16.f16.f16.f16.f16` (160 TFLOPS on Ada) inner accumulation promoted to FP32 once per K-tile.

#include "ink2_nvfp4_prefill.hpp"
#include "ink2_kernels.hpp"
#include "slender/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace slender::ink2gpu::fp4pf {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;                       // 128 tokens per GEMM CTA
constexpr int kKTile = 128;                          // values per pipeline stage
constexpr int kThreads = 256;                        // 8 warps per GEMM CTA

constexpr int kACodeBytes = kTileTokens * kKTile / 2;    // 4096 B
constexpr int kAScaleBytes = kTileTokens * kKTile / 16;  // 512 B
constexpr int kAStage = kACodeBytes + kAScaleBytes;      // 4608 B
[[maybe_unused]] constexpr int kBRowBytes = (kKTile / 64) * 36;           // 72 B
constexpr int kBRowStride = 112;                         // 16B-aligned, holds 72B from any 4B offset with zero bank conflicts

// Blackwell sm_120a tile: 256 weight rows x 128 tokens x K=128, 2 terms, 2 stages (92 KiB SMEM)
constexpr int kRows256 = 256;
constexpr int kBStage256 = kRows256 * kBRowStride;                    // 28,672 B
constexpr int kSmem256 = 2 * (2 * kBlockTiles * kAStage + kBStage256); // 94,208 B

// Ada/Ampere sm_89 tile: 128 weight rows x 64 tokens x K=64, 2 stages (28 KiB SMEM -> 3 CTAs/SM)
constexpr int kRows128 = 128;
constexpr int kSm89KTile = 64;                           // 1 NVFP4 36B block per row per stage
constexpr int kSm89BRowStride = 48;                      // 3x16B cp.async.cg; 48%128==48 -> 0 bank conflicts across 8 rows
constexpr int kSm89AStage = kTileTokens * kSm89KTile * 2; // 8,192 B (64 x 64 FP16)
constexpr int kSm89BStage = kRows128 * kSm89BRowStride;   // 6,144 B (128 x 48 B)
constexpr int kSmemSm89 = 2 * (kSm89AStage + kSm89BStage); // 28,672 B (28 KiB)

static_assert(NE % kKTile == 0 && NFF % kKTile == 0, "NE and NFF must be multiples of kKTile (128)");
static_assert((2 * NFF) % kRows256 == 0 && NE % kRows256 == 0, "2*NFF and NE must be multiples of 256");

// Compact 36-byte 64-value NVFP4 block (exact same layout as ggml `block_nvfp4` / `ink2_nvfp4.hpp`):
//   d[0..3]: four UE4M3 sub-block scales (16 values each)
//   qs[0..31]: 8 uint32_t words; for sub-block `sub` (0..3), words `2*sub + 0` (`q0`) and `2*sub + 1` (`q1`) hold:
//     q0 byte k (0..3): lo = elem k,     hi = elem k + 8
//     q1 byte k (0..3): lo = elem k + 4, hi = elem k + 12
struct NvFp4Blk {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(NvFp4Blk) == 36, "NvFp4Blk must be 36 bytes");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ink2 fp4pf: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
[[maybe_unused]] __device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
#endif

// XOR-swizzled byte offset within a 64-byte tile row: rotates 16B chunks with row to eliminate ldmatrix bank conflicts.
__device__ __forceinline__ int swz(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

// ---------------------------------------------------------------------------------------------------------------
// E2M1 & UE4M3 encode/decode helpers (fast hardware PTX on sm_120a, clean portable fallback on sm_80+/sm_89)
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
    uint32_t mant = bits & 0x7FFFFFu;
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

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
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

// Quantize 16 floats * inv into NVFP4 sub-block layout (8 bytes = uint32_t w[2]).
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = 0u;
    w[1] = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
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

// Subtract dequantized term-0 block from x[0..15] in place and return max |residual|.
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

// Decode 2 NVFP4 bytes packed in `u16 = (B1 << 8) | B0` (where B0 = (elem 8+2t)<<4 | elem 2t,
// B1 = (elem 9+2t)<<4 | elem 2t+1) into two exact __half2 registers:
//   b0 = (elem 2t, elem 2t+1), b1 = (elem 8+2t, elem 9+2t).
// Every E2M1 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} has FP16 low byte 0x00 and high byte in
// {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}, so __byte_perm decodes 2 nibbles in 1 PRMT!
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

__device__ __forceinline__ float situ_act(float gv, float uv) {
    constexpr float kInvBeta = 1.0f / SITU_BETA;
    constexpr float kInvLb = 1.0f / SITU_LB;
    return SITU_BETA * tanhf(gv * kInvBeta) * (1.0f / (1.0f + expf(-gv))) * (SITU_LB * tanhf(uv * kInvLb));
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: Device-side MoE planner (counts, bounds, tile_off, blk_off, tok_idx, dst_ids) — ZERO host syncs
// ---------------------------------------------------------------------------------------------------------------
// `dst_ids[slot] = t * TOPK + r` maps each expert-sorted job back to its contiguous `(token, rank)` slot in `parts`
// so the final combine reads 8 contiguous FP16 rows per token in exact deterministic router-rank order!
__global__ void moe_plan_kernel(const int32_t* __restrict__ ids, int ncols, int ids_stride,
                                int32_t* __restrict__ bounds, int32_t* __restrict__ tile_off,
                                int32_t* __restrict__ blk_off, int32_t* __restrict__ tok_idx,
                                int32_t* __restrict__ dst_ids) {
    const int tid = threadIdx.x;  // 128 threads = 1 thread per expert
    __shared__ int32_t sh_cnt[NEXP];
    __shared__ int32_t sh_fill[NEXP];

    if (tid < NEXP) sh_cnt[tid] = 0;
    __syncthreads();

    const int n_jobs = ncols * TOPK;
    for (int i = tid; i < n_jobs; i += 128) {
        const int r = i / ncols;
        const int t = i % ncols;
        const int e = ids[(size_t) r * ids_stride + t];
        atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, tacc = 0, bacc = 0;
        for (int e = 0; e < NEXP; ++e) {
            const int cnt = sh_cnt[e];
            sh_fill[e] = acc;
            bounds[e] = acc;
            tile_off[e] = tacc;
            blk_off[e] = bacc;
            acc += cnt;
            tacc += (cnt + kTileTokens - 1) / kTileTokens;
            bacc += (cnt + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);
        }
        bounds[NEXP] = acc;
        tile_off[NEXP] = tacc;
        blk_off[NEXP] = bacc;
    }
    __syncthreads();

    for (int i = tid; i < n_jobs; i += 128) {
        const int t = i / TOPK;
        const int r = i % TOPK;
        const int e = ids[(size_t) r * ids_stride + t];
        const int slot = atomicAdd(&sh_fill[e], 1);
        tok_idx[slot] = t;
        dst_ids[slot] = t * TOPK + r;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Token-space 2-term NVFP4 quantizer (`x[ncols][NE]` -> `a4_x` token planes + `gs_x[ncols]`)
// ---------------------------------------------------------------------------------------------------------------
// 1 warp per token (8 warps = 256 threads per block). Shared per-row global scale `g` for both terms -> single pass
// after amax, zero shared memory, 8x fewer rows than per-job quantization!
template <int NBL>
__global__ void quantize_x_tokens_kernel(const float* __restrict__ x, uint8_t* __restrict__ a4,
                                         float* __restrict__ gs, int cols, int rows) {
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;

    const int nb = cols / 16;  // 144 for NE=2304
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

    uint8_t* codes = a4 + (size_t) r * (size_t) cols;                     // 2 terms * (cols / 2) = cols bytes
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
// Kernel 3: Single-pass FP16 -> tiled swizzled 2-term NVFP4 quantizer (`H_f16[n_jobs][NFF]` -> `a4_h` + `gs_h`)
// ---------------------------------------------------------------------------------------------------------------
// Reads each 16-value FP16 sub-block ONCE into registers via 2x uint4 (32 B), computes amax, and writes BOTH terms
// directly into XOR-swizzled 64-token tiles ready for `cp.async16` + `ldmatrix.x4`.
template <int NBL>
__global__ __launch_bounds__(256, 5) void quantize_h_f16_tiled_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                            const int32_t* __restrict__ tile_off, uint8_t* __restrict__ a4,
                                            float* __restrict__ gs, int cols, int rows) {
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;

    int lo = 0, hi = NEXP;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid; else hi = mid;
    }
    const int pos = tile_off[lo] * kTileTokens + (r - bounds[lo]);
    const int tile = pos / kTileTokens;
    const int rr = pos % kTileTokens;
    const int nkt = (cols / kKTile) * 2;
    const int nb = cols / 16;  // 72 for NFF=1152
    const uint16_t* xr = x + (size_t) r * cols;

    // Pass 1: compute per-subblock max and row amax via vectorized uint4 FP16 loads (stays hot in L1 for pass 2,
    // cutting register footprint from 78 -> ~46 regs to double SM occupancy while keeping exact 2-term math).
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

// Legacy row-major 2-term quantizer (kept for API compatibility with `quantize_2term_f32`).
__global__ void quantize_2term_legacy_kernel(const float* __restrict__ x, const int32_t* __restrict__ gather_tok,
                                             int n_rows, int K,
                                             NvFp4Blk* __restrict__ q0_out, float* __restrict__ gs0_out,
                                             NvFp4Blk* __restrict__ q1_out, float* __restrict__ gs1_out) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int src_row = gather_tok != nullptr ? gather_tok[row] : row;
    const float* xr = x + (size_t) src_row * K;
    const int nb64 = K / 64;
    const int nsub = K / 16;

    __shared__ float sh_wmax[4];
    __shared__ float sh_gs;
    float amax = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int i = tid; i < (K >> 2); i += 128) {
        const float4 v = x4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    if (lane == 0) sh_wmax[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
        sh_gs = m * (1.0f / (6.0f * 448.0f));
        gs0_out[row] = sh_gs;
        gs1_out[row] = sh_gs;
    }
    __syncthreads();
    const float g = sh_gs;
    const float inv_g = g > 0.0f ? (1.0f / g) : 0.0f;
    NvFp4Blk* b0_row = q0_out + (size_t) row * nb64;
    NvFp4Blk* b1_row = q1_out + (size_t) row * nb64;
    for (int s = tid; s < nsub; s += 128) {
        float vals[16];
        float smax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = xr[s * 16 + i];
            smax = fmaxf(smax, fabsf(vals[i]));
        }
        const uint8_t d0 = f32_to_ue4m3(smax * inv_g * (1.0f / 6.0f));
        const float d0_eff = ue4m3_to_f32(d0) * g;
        const float inv0 = d0_eff > 0.0f ? (1.0f / d0_eff) : 0.0f;
        uint32_t w0[2];
        e2m1_block(vals, inv0, w0);
        const float m2 = e2m1_residual(vals, w0, d0_eff);
        const uint8_t d1 = f32_to_ue4m3(m2 * inv_g * (1.0f / 6.0f));
        const float d1_eff = ue4m3_to_f32(d1) * g;
        const float inv1 = d1_eff > 0.0f ? (1.0f / d1_eff) : 0.0f;
        uint32_t w1[2];
        e2m1_block(vals, inv1, w1);
        const int blk = s >> 2, sub = s & 3;
        b0_row[blk].d[sub] = d0;
        reinterpret_cast<uint32_t*>(b0_row[blk].qs)[2 * sub + 0] = w0[0];
        reinterpret_cast<uint32_t*>(b0_row[blk].qs)[2 * sub + 1] = w0[1];
        b1_row[blk].d[sub] = d1;
        reinterpret_cast<uint32_t*>(b1_row[blk].qs)[2 * sub + 0] = w1[0];
        reinterpret_cast<uint32_t*>(b1_row[blk].qs)[2 * sub + 1] = w1[1];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MMA primitives
// ---------------------------------------------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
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
// Kernel 4a: Blackwell sm_120a 256-row x 128-token x K=128 2-stage cp.async16 mxf4nvf4 GEMM (92 KiB SMEM)
// ---------------------------------------------------------------------------------------------------------------
struct GemmParams {
    const uint8_t* w_base;
    size_t w_stride;
    const uint8_t* const* w_ptrs;
    const float* w_scale;          // per-expert scale [NEXP] (optional)
    int w_cols;                    // NE (2304) or NFF (1152)
    int half;                      // NFF (1152) for SITU
    const uint8_t* a4;             // token planes (GATHER) or tiled planes (!GATHER)
    const uint8_t* a4s;            // GATHER: token scale plane
    const float* gs;               // gs_x (GATHER) or gs_h (!GATHER)
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* tok_idx;        // GATHER: sorted slot -> token
    const int32_t* dst_ids;        // !GATHER: sorted slot -> parts row (t * TOPK + r)
    uint16_t* dst_f16;             // H_f16 (SITU) or parts_f16 (!SITU)
    int ld_dst;
};

template <bool SITU, int ROWS>
__device__ __forceinline__ int64_t b_row_idx(int rb, int sr, int half) {
    if constexpr (!SITU) {
        return (int64_t) rb * ROWS + sr;
    } else {
        constexpr int H = ROWS / 2;
        return sr < H ? (int64_t) rb * H + sr : (int64_t) half + (int64_t) rb * H + (sr - H);
    }
}

template <bool SITU, int ROWS>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    constexpr int W = ROWS / 4;  // rows per warp_n (64 for 256, 32 for 128)
    if constexpr (!SITU) {
        return warp_n * W + r * 8;
    } else {
        constexpr int H = ROWS / 2;
        constexpr int WH = W / 2;
        constexpr int RH = WH / 8;  // 4 for 256, 2 for 128
        return r < RH ? (warp_n * WH + r * 8) : (H + warp_n * WH + (r - RH) * 8);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool GATHER, bool SITU, int ROWS>
__device__ __forceinline__ void load_stage_2term(int stage, int kt, uint8_t* smem, const uint8_t* a_src,
                                                 size_t tile_stride, int ntiles,
                                                 const uint8_t* const* a_code, const int* a_dst,
                                                 const uint8_t* a_scale, int s_dst,
                                                 const uint8_t* w_src, size_t row_bytes, int rb, int half) {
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
                cp_async16(as + t * kAStage + 16 * c, a_src + (size_t) t * tile_stride + (size_t) ka * kAStage + 16 * c);
            }
        }
    }
    // Coalesced weight load: 8 lanes per row, 5-6x cp.async16 (128B cache lines!)
    // Cap unroll at 2 so NVCC doesn't explode live ranges across all 8 rows in sm_120a GEMM.
#pragma unroll 2
    for (int p = 0; p < ROWS / (kThreads / 8); ++p) {
        const int row = p * (kThreads / 8) + ((int) threadIdx.x >> 3);
        const int c = (int) threadIdx.x & 7;
        const uintptr_t src = (uintptr_t) (w_src + (size_t) b_row_idx<SITU, ROWS>(rb, row, half) * row_bytes +
                                           (size_t) kt * kBRowBytes);
        const int shift = (int) (src & 15u);
        if (c < (shift + kBRowBytes + 15) / 16) {
            cp_async16(bs + row * kBRowStride + 16 * c, (const void*) (src - shift + 16 * c));
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4a: Blackwell sm_120a 256-row x 128-token x K=128 2-stage cp.async16 mxf4nvf4 GEMM (92 KiB SMEM)
// ---------------------------------------------------------------------------------------------------------------
// (Compiled via `nvfp4_gemm_256_dispatch_kernel` below so sm_89 builds compile cleanly with zero sm_120a PTX.)

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4b: Portable sm_80+/sm_89 (Ada RTX 4070 Ti) 128-row x 64-token x K=64 FP16-inner-acc TC GEMM (160 TFLOPS)
// ---------------------------------------------------------------------------------------------------------------
// 28 KiB static SMEM (2+ CTAs/SM), <= 128 regs, STACK: 0, zero 2-term overhead, zero H quantize kernel.
// Uses `__constant__` 2^-4-prescaled UE4M3->FP16 LUT (0-ULP exact normal FP16 `e2m1 * sb` product), inner
// `mma.m16n8k16.f16.f16.f16.f16` (2x Ada TC rate = 160.4 TFLOPS), and FP32 promotion once per K-tile.
template <bool GATHER, bool SITU>
__global__ __launch_bounds__(kThreads, 2) void nvfp4_gemm_f16_sm89_kernel(const GemmParams a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) uint8_t smem[kSmemSm89];
    __shared__ int32_t tok_s[kTileTokens];
    __shared__ uint32_t lut_s[128];

    const int rb = (int) blockIdx.x;
    const int y = (int) blockIdx.y;
    if (y >= a.tile_off[NEXP]) return;

    int lo = 0, hi = NEXP;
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
    const uint8_t* w_src = a.w_ptrs ? a.w_ptrs[ex] : (a.w_base + (size_t) ex * a.w_stride);
    const uint16_t* a_f16 = reinterpret_cast<const uint16_t*>(a.a4);
    const int64_t brow0 = a.bounds[ex] + first;

    const int tid = (int) threadIdx.x;
    // Stage __constant__ prescaled UE4M3->FP16x2 LUT into 512B SMEM once per active CTA (reuses the pipeline
    // __syncthreads before kt=0 compute -> 0 extra barriers, avoids divergent constant-cache LDC replay & f16x2 pack).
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
        const int64_t row_id = GATHER ? (int64_t) tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        a_ptr[i] = a_f16 + row_id * a.w_cols + q * 8;
        a_off[i] = r * 128 + ((q ^ (r & 7)) << 4);
    }

    // Precompute B row pointers for loading (128 rows x 3 chunks of 16B = 384 ops across 256 threads)
    const int b_idx0 = tid;
    const int b_row0 = b_idx0 / 3, b_q0 = b_idx0 % 3;
    const uint8_t* b_src0 = w_src + (size_t) b_row_idx<SITU, kRows128>(rb, b_row0, a.half) * row_bytes;
    const int b_dst0 = b_row0 * kSm89BRowStride + b_q0 * 16;

    const int b_idx1 = tid + kThreads;
    const bool has_b1 = b_idx1 < kRows128 * 3;
    const int b_row1 = has_b1 ? (b_idx1 / 3) : 0;
    const int b_q1 = has_b1 ? (b_idx1 % 3) : 0;
    const uint8_t* b_src1 = has_b1 ? (w_src + (size_t) b_row_idx<SITU, kRows128>(rb, b_row1, a.half) * row_bytes) : nullptr;
    const int b_dst1 = b_row1 * kSm89BRowStride + b_q1 * 16;

    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3;
    const int ld_row_base = warp_m * 32 + (lane & 15);
    const int ld_col_base = (lane >> 4) << 4;

    // All tile/half row offsets are multiples of 8 and row_bytes is 1296 (%16==0) or 648 (%16==8),
    // so every r in 0..3 shares the exact same 16-byte alignment shift determined solely by w_src and group parity.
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
                const int sr = b_tile_row<SITU, kRows128>(warp_n, r) + group;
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

    // Undo the exact 2^-4 prescale baked into kUe4m3ToF16Prescaled.
    const float sw = (a.w_scale ? a.w_scale[ex] : 1.0f) * 16.0f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = warp_m * 32 + mt * 16 + group + 8 * h;
            if (first + t >= cnt) continue;
            if constexpr (SITU) {
                uint16_t* out = a.dst_f16 + (brow0 + t) * a.ld_dst + rb * 64 + warp_n * 16 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float v0 = situ_act(acc[mt][r][2 * h + 0] * sw, acc[mt][r + 2][2 * h + 0] * sw);
                    const float v1 = situ_act(acc[mt][r][2 * h + 1] * sw, acc[mt][r + 2][2 * h + 1] * sw);
                    const __half2 h2 = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                const int64_t orow = a.dst_ids ? (int64_t) a.dst_ids[brow0 + t] : (brow0 + t);
                uint16_t* out = a.dst_f16 + orow * a.ld_dst + rb * kRows128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const __half2 h2 = __floats2half2_rn(acc[mt][r][2 * h + 0] * sw, acc[mt][r][2 * h + 1] * sw);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            }
        }
    }
#else
    (void) a;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 5: Vectorized FP16 rank-order combine (288 threads/block = 8 channels/thread, 1 uint4 FP16 -> 2 float4)
// ---------------------------------------------------------------------------------------------------------------
constexpr int kCombThreads = NE / 8;  // 288
static_assert(NE % 8 == 0 && kCombThreads <= 1024, "NE must split into 8-half uint4s");

__global__ __launch_bounds__(kCombThreads)
void combine_f16_rank_order_kernel(const uint16_t* __restrict__ parts_f16, const float* __restrict__ weights,
                                   int ids_stride, float* __restrict__ out) {
    __shared__ float sw[TOPK];
    const int tok = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (tid < TOPK) sw[tid] = weights[(size_t) tid * ids_stride + tok];
    __syncthreads();

    const uint4* p8 = reinterpret_cast<const uint4*>(parts_f16);
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int r = 0; r < TOPK; ++r) {
        const float w = sw[r];
        const uint4 u = p8[((size_t) tok * TOPK + r) * kCombThreads + tid];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        a0.x = fmaf(w, f0.x, a0.x); a0.y = fmaf(w, f0.y, a0.y);
        a0.z = fmaf(w, f1.x, a0.z); a0.w = fmaf(w, f1.y, a0.w);
        a1.x = fmaf(w, f2.x, a1.x); a1.y = fmaf(w, f2.y, a1.y);
        a1.z = fmaf(w, f3.x, a1.z); a1.w = fmaf(w, f3.y, a1.w);
    }
    float4* o4 = reinterpret_cast<float4*>(out + (size_t) tok * NE);
    o4[2 * tid + 0] = a0;
    o4[2 * tid + 1] = a1;
}

__global__ void fp4_tc_probe_kernel(int* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    *out = 1;
#else
    *out = 0;
#endif
}

#if defined(__CUDA_ARCH__)
// Host helpers live outside __CUDA_ARCH__ guards below.
#endif

template <bool GATHER, bool SITU>
void launch_sm89(const GemmParams& a, dim3 grid, cudaStream_t s) {
    nvfp4_gemm_f16_sm89_kernel<GATHER, SITU><<<grid, kThreads, 0, s>>>(a);
    ck(cudaGetLastError(), "gemm sm89");
}

#if defined(__CUDACC__)
// Launch helper for sm_120a kernel (only compiled when targeting sm_120a via __CUDA_ARCH__ inside kernel).
// We guard the kernel instantiation with a small dispatch wrapper so sm_89 builds never instantiate sm_120a PTX!
#endif

// Because NVCC compiles host code once while compiling device code per arch, `nvfp4_gemm_256_sm120_kernel` must
// exist as a symbol even when compiling for sm_89 (where it is never launched because `fp4_tc_available() == false`).
template <bool GATHER, bool SITU>
__global__ __launch_bounds__(kThreads, 1) void nvfp4_gemm_256_dispatch_kernel(const GemmParams a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBlockTiles * kTileTokens];

    const int rb = (int) blockIdx.x;
    const int y = (int) blockIdx.y;
    if (y >= a.blk_off[NEXP]) return;

    int lo = 0, hi = NEXP;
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
    const uint8_t* w_src = a.w_ptrs ? a.w_ptrs[ex] : (a.w_base + (size_t) ex * a.w_stride);
    const int64_t tile0 = GATHER ? 0 : ((int64_t) a.tile_off[ex] + kBlockTiles * tp);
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

    // All tile/half row offsets are multiples of 8 and row_bytes is 1296 (%16==0) for NE=2304 or 648 (%16==8) for
    // NFF=1152, so every r in 0..7 shares the exact same 16-byte alignment shift (eliminating row_shift[8], -8 regs).
    const int row_shift = (int) (((uintptr_t) w_src & 15u) ^ (((group & 1) && (row_bytes & 8u)) ? 8u : 0u));

    float acc[4][8][4] = {};
    load_stage_2term<GATHER, SITU, kRows256>(0, 0, smem, a_src, tile_stride, ntiles,
                                             a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage_2term<GATHER, SITU, kRows256>((kt + 1) & 1, kt + 1, smem, a_src, tile_stride, ntiles,
                                                     a_code, a_dst, a_scale, s_dst, w_src, row_bytes, rb, a.half);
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
                // Split r = 0..7 into two 4-row groups so B live registers halve (12 instead of 24) -> 0 local spill!
#pragma unroll
                for (int rg = 0; rg < 2; ++rg) {
                    uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int sr = b_tile_row<SITU, kRows256>(warp_n, rg * 4 + r) + group;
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
    const float sw = a.w_scale ? a.w_scale[ex] : 1.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (tl * kTileTokens + t >= cnt) continue;
            const float g = (GATHER ? a.gs[tok_s[warp_m * kTileTokens + t]] : a.gs[tile * kTileTokens + t]) * sw;
            if constexpr (SITU) {
                uint16_t* out = a.dst_f16 + (row0 + t) * a.ld_dst + rb * 128 + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float v0 = situ_act(acc[mt][r][2 * h + 0] * g, acc[mt][r + 4][2 * h + 0] * g);
                    const float v1 = situ_act(acc[mt][r][2 * h + 1] * g, acc[mt][r + 4][2 * h + 1] * g);
                    const __half2 h2 = __floats2half2_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            } else {
                const int64_t orow = a.dst_ids ? (int64_t) a.dst_ids[row0 + t] : (row0 + t);
                uint16_t* out = a.dst_f16 + orow * a.ld_dst + rb * kRows256 + warp_n * 64 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const __half2 h2 = __floats2half2_rn(acc[mt][r][2 * h + 0] * g, acc[mt][r][2 * h + 1] * g);
                    *reinterpret_cast<uint32_t*>(out + 8 * r) = *reinterpret_cast<const uint32_t*>(&h2);
                }
            }
        }
    }
#else
    (void) a;
#endif
}

template <bool GATHER, bool SITU>
void launch_sm120(const GemmParams& a, dim3 grid, cudaStream_t s) {
    static std::atomic<bool> cfg[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "getDevice");
    if (dev >= 0 && dev < 64 && !cfg[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(nvfp4_gemm_256_dispatch_kernel<GATHER, SITU>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256), "smem sm120");
        cfg[dev].store(true, std::memory_order_release);
    }
    nvfp4_gemm_256_dispatch_kernel<GATHER, SITU><<<grid, kThreads, kSmem256, s>>>(a);
    ck(cudaGetLastError(), "gemm sm120");
}

size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

size_t a4_x_bytes(int ncols) {
    return (size_t) ncols * (size_t) (NE + 2 * (NE / 16));
}

size_t a4_h_bytes(int n_jobs) {
    const size_t max_tiles = (size_t) ((n_jobs + kTileTokens - 1) / kTileTokens + NEXP);
    return max_tiles * (size_t) (2 * (NFF / kKTile)) * (size_t) kAStage;
}

size_t gs_h_count(int n_jobs) {
    return (size_t) ((n_jobs + kTileTokens - 1) / kTileTokens + NEXP) * (size_t) kTileTokens;
}

size_t payload_bytes_for(int ncols) {
    const size_t x_f16 = (size_t) ncols * (size_t) NE * sizeof(uint16_t);
    if (!fp4_tc_available()) return x_f16;
    const int n_jobs = ncols * TOPK;
    return (std::max)(x_f16, (std::max)(a4_x_bytes(ncols), a4_h_bytes(n_jobs)));
}

}  // namespace

bool fp4_tc_available() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    if (slender::emulated_cc() > 0 && slender::emulated_cc() < 120) {
        cached = 0;
        return false;
    }
    int* d = nullptr;
    int h = 0;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) {
        (void) cudaGetLastError();
        cached = 0;
        return false;
    }
    fp4_tc_probe_kernel<<<1, 1>>>(d);
    const bool ok = cudaGetLastError() == cudaSuccess &&
                    cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
    (void) cudaGetLastError();
    cudaFree(d);
    cached = (ok && h == 1) ? 1 : 0;
    return cached == 1;
}

void warmup() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, moe_plan_kernel);
    (void) cudaFuncGetAttributes(&attr, quantize_x_tokens_kernel<5>);
    (void) cudaFuncGetAttributes(&attr, quantize_h_f16_tiled_kernel<3>);
    (void) cudaFuncGetAttributes(&attr, combine_f16_rank_order_kernel);
    if (fp4_tc_available()) {
        (void) cudaFuncSetAttribute(nvfp4_gemm_256_dispatch_kernel<true, true>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256);
        (void) cudaFuncSetAttribute(nvfp4_gemm_256_dispatch_kernel<false, false>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem256);
    } else {
        (void) cudaFuncGetAttributes(&attr, cast_f32_to_f16_vec_kernel);
        (void) cudaFuncGetAttributes(&attr, nvfp4_gemm_f16_sm89_kernel<true, true>);
        (void) cudaFuncGetAttributes(&attr, nvfp4_gemm_f16_sm89_kernel<false, false>);
    }
    (void) cudaGetLastError();
}

size_t scratch_bytes(int max_ncols) {
    const int n_jobs = max_ncols * TOPK;
    size_t off = 0;
    off = align256(off + (size_t) (NEXP + 1) * sizeof(int32_t));   // bounds
    off = align256(off + (size_t) (NEXP + 1) * sizeof(int32_t));   // tile_off
    off = align256(off + (size_t) (NEXP + 1) * sizeof(int32_t));   // blk_off
    off = align256(off + (size_t) n_jobs * sizeof(int32_t));       // tok_idx
    off = align256(off + (size_t) n_jobs * sizeof(int32_t));       // dst_ids
    off = align256(off + (size_t) max_ncols * sizeof(float));      // gs_x
    if (fp4_tc_available()) {
        off = align256(off + gs_h_count(n_jobs) * sizeof(float));  // gs_h (Blackwell sm_120a only)
    }
    // On Blackwell (`fp4_tc_available()`), `a4_x` (Gate/Up) and `a4_h` (quantize_h + Down) share the payload slab.
    // On Ada/Ampere (`!fp4_tc_available()`), only `x_f16` (`ncols * NE * 2`, ~9 MiB at 2048) is stored here,
    // avoiding 31.85 MiB of unused Blackwell `a4_h_bytes` that would otherwise halve `slice` from 2048 -> 1024!
    off = align256(off + payload_bytes_for(max_ncols));
    return off;
}

void quantize_2term_f32(const float* x, const int32_t* gather_tok, int n_rows, int K,
                        void* q0_out, float* gs0_out, void* q1_out, float* gs1_out, void* stream) {
    if (n_rows <= 0) return;
    quantize_2term_legacy_kernel<<<(unsigned) n_rows, 128, 0, (cudaStream_t) stream>>>(
        x, gather_tok, n_rows, K, (NvFp4Blk*) q0_out, gs0_out, (NvFp4Blk*) q1_out, gs1_out);
}

void moe_2term_grouped(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                       const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                       const float* s_gu, const float* s_dn,
                       const int32_t* ids, const float* weights,
                       const float* x, float* out,
                       float* parts_buf, void* scratch, size_t scratch_sz,
                       int ncols, void* stream, bool force_f16_fallback,
                       int ids_stride) {
    if (ncols <= 0) return;
    if (ids_stride <= 0) ids_stride = ncols;
    const size_t need = scratch_bytes(ncols);
    if (scratch == nullptr || scratch_sz < need) {
        std::fprintf(stderr, "ink2: fp4pf::moe_2term_grouped scratch too small (%zu < %zu for ncols=%d)\n",
                     scratch_sz, need, ncols);
        std::exit(1);
    }

    const cudaStream_t s = (cudaStream_t) stream;
    const int n_jobs = ncols * TOPK;
    const int max_blocks = NEXP + (n_jobs + kBlockTiles * kTileTokens - 1) / (kBlockTiles * kTileTokens);

    uint8_t* p = (uint8_t*) scratch;
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = p + off;
        off = align256(off + bytes);
        return r;
    };

    int32_t* bounds   = (int32_t*) take((size_t) (NEXP + 1) * sizeof(int32_t));
    int32_t* tile_off = (int32_t*) take((size_t) (NEXP + 1) * sizeof(int32_t));
    int32_t* blk_off  = (int32_t*) take((size_t) (NEXP + 1) * sizeof(int32_t));
    int32_t* tok_idx  = (int32_t*) take((size_t) n_jobs * sizeof(int32_t));
    int32_t* dst_ids  = (int32_t*) take((size_t) n_jobs * sizeof(int32_t));
    float* gs_x       = (float*)   take((size_t) ncols * sizeof(float));
    float* gs_h       = fp4_tc_available() ? (float*) take(gs_h_count(n_jobs) * sizeof(float)) : nullptr;
    uint8_t* payload  = (uint8_t*) take(payload_bytes_for(ncols));

    // `h_f16` [n_jobs][NFF] and `parts_f16` [n_jobs][NE] have non-overlapping lifetimes inside `parts_buf`.
    uint16_t* h_f16     = reinterpret_cast<uint16_t*>(parts_buf);
    uint16_t* parts_f16 = reinterpret_cast<uint16_t*>(parts_buf);

    // 1. Device-side MoE plan (0 host syncs)
    moe_plan_kernel<<<1, NEXP, 0, s>>>(ids, ncols, ids_stride, bounds, tile_off, blk_off, tok_idx, dst_ids);

    const bool use_tc = fp4_tc_available() && !force_f16_fallback;

    if (use_tc) {
        // Blackwell sm_120a path: 2-term NVFP4 mxf4nvf4 TC (256x128x128)
        quantize_x_tokens_kernel<5><<<(unsigned) ((ncols + 7) / 8), 256, 0, s>>>(x, payload, gs_x, NE, ncols);

        GemmParams gu{};
        gu.w_base   = (const uint8_t*) gu_w;
        gu.w_stride = gu_stride;
        gu.w_ptrs   = gu_ptrs;
        gu.w_scale  = s_gu;
        gu.w_cols   = NE;
        gu.half     = NFF;
        gu.a4       = payload;
        gu.a4s      = payload + (size_t) ncols * (size_t) NE;
        gu.gs       = gs_x;
        gu.bounds   = bounds;
        gu.tile_off = tile_off;
        gu.blk_off  = blk_off;
        gu.tok_idx  = tok_idx;
        gu.dst_ids  = nullptr;
        gu.dst_f16  = h_f16;
        gu.ld_dst   = NFF;
        launch_sm120<true, true>(gu, dim3((unsigned) ((2 * NFF) / kRows256), (unsigned) max_blocks, 1), s);

        quantize_h_f16_tiled_kernel<3><<<(unsigned) ((n_jobs + 7) / 8), 256, 0, s>>>(
            h_f16, bounds, tile_off, payload, gs_h, NFF, n_jobs);

        GemmParams dn{};
        dn.w_base   = (const uint8_t*) dn_w;
        dn.w_stride = dn_stride;
        dn.w_ptrs   = dn_ptrs;
        dn.w_scale  = s_dn;
        dn.w_cols   = NFF;
        dn.half     = NE / 2;
        dn.a4       = payload;
        dn.a4s      = nullptr;
        dn.gs       = gs_h;
        dn.bounds   = bounds;
        dn.tile_off = tile_off;
        dn.blk_off  = blk_off;
        dn.tok_idx  = nullptr;
        dn.dst_ids  = dst_ids;
        dn.dst_f16  = parts_f16;
        dn.ld_dst   = NE;
        launch_sm120<false, false>(dn, dim3((unsigned) (NE / kRows256), (unsigned) max_blocks, 1), s);
    } else {
        // Portable sm_80+/sm_89 path (Ada RTX 4070 Ti): direct FP16 TC (128x64x64, 28 KiB SMEM, 0 H-quantize).
        // `parts_buf` holds `n_jobs * NE` floats = `2 * n_jobs * NE` uint16_ts:
        //   [0 .. n_jobs * NE)               -> parts_f16 (Down output)
        //   [n_jobs * NE .. n_jobs*(NE+NFF)) -> h_f16_hi  (Gate/Up output, Down input; completely disjoint!)
        const int max_tiles = NEXP + (n_jobs + kTileTokens - 1) / kTileTokens;
        uint16_t* h_f16_hi = parts_f16 + (size_t) n_jobs * NE;
        const int n_x = ncols * NE;
        cast_f32_to_f16_vec_kernel<<<(unsigned) ((n_x / 4 + 255) / 256), 256, 0, s>>>(
            x, reinterpret_cast<uint16_t*>(payload), n_x);

        GemmParams gu{};
        gu.w_base   = (const uint8_t*) gu_w;
        gu.w_stride = gu_stride;
        gu.w_ptrs   = gu_ptrs;
        gu.w_scale  = s_gu;
        gu.w_cols   = NE;
        gu.half     = NFF;
        gu.a4       = payload;
        gu.bounds   = bounds;
        gu.tile_off = tile_off;
        gu.tok_idx  = tok_idx;
        gu.dst_f16  = h_f16_hi;
        gu.ld_dst   = NFF;
        launch_sm89<true, true>(gu, dim3((unsigned) ((2 * NFF) / kRows128), (unsigned) max_tiles, 1), s);

        GemmParams dn{};
        dn.w_base   = (const uint8_t*) dn_w;
        dn.w_stride = dn_stride;
        dn.w_ptrs   = dn_ptrs;
        dn.w_scale  = s_dn;
        dn.w_cols   = NFF;
        dn.half     = NE / 2;
        dn.a4       = reinterpret_cast<const uint8_t*>(h_f16_hi);
        dn.bounds   = bounds;
        dn.tile_off = tile_off;
        dn.dst_ids  = dst_ids;
        dn.dst_f16  = parts_f16;
        dn.ld_dst   = NE;
        launch_sm89<false, false>(dn, dim3((unsigned) (NE / kRows128), (unsigned) max_tiles, 1), s);
    }

    // 6. Vectorized deterministic rank-order FP16 combine -> `out[ncols][NE]`
    combine_f16_rank_order_kernel<<<(unsigned) ncols, kCombThreads, 0, s>>>(parts_f16, weights, ids_stride, out);
}

}  // namespace slender::ink2gpu::fp4pf
