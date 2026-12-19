// src/prefill/moe_fused_iq.cu - see include/slender/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "slender/prefill/moe_fused_iq.hpp"
#include "slender/prefill/gemm.hpp"
#include "slender/prefill/pf_fused_override.hpp"
#include "slender/prefill/fused_tile_rule.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/core/emulate.hpp"
#include "slender/core/lora.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/core/gfx12_platform_defaults.hpp"

#if defined(__HIPCC__)
#include "moe_f16_common.cuh"
#include "moe_f16_kq.hpp"
#if !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/hip_moe_prefill.hpp"
#endif
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace slender::prefill::fused {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ void slender_red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

__global__ void scatter_row_weights_kernel(const int32_t* __restrict__ slot,
                                           const float* __restrict__ w_in,
                                           float* __restrict__ row_w,
                                           int64_t n_rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    const int32_t pos = slot[i];
    if ((uint32_t) pos < (uint32_t) n_rows) row_w[pos] = w_in[i];
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww, int nt = THREADS) { return nt / 32 / ww * 16; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
constexpr int GU_ROWS_K = 2560, D_ROWS_K = 640;   // K of gate/up (n_embd) and of down (n_ff)

// the formats (ggml type ids)
static_assert(GGML_TYPE_IQ2_XXS == slender::prefill::fused_tile::kTypeIq2Xxs &&
              GGML_TYPE_IQ2_XS == slender::prefill::fused_tile::kTypeIq2Xs &&
              GGML_TYPE_IQ2_S == slender::prefill::fused_tile::kTypeIq2S &&
              GGML_TYPE_IQ3_XXS == slender::prefill::fused_tile::kTypeIq3Xxs &&
              GGML_TYPE_IQ3_S == slender::prefill::fused_tile::kTypeIq3S &&
              GGML_TYPE_IQ4_XS == slender::prefill::fused_tile::kTypeIq4Xs,
              "fused_tile_rule.hpp's default_gate_format uses ggml's type ids");
static_assert(GGML_TYPE_Q5_1 == slender::prefill::fused_tile::kTypeQ5_1 &&
              GGML_TYPE_Q8_0 == slender::prefill::fused_tile::kTypeQ8_0 &&
              GGML_TYPE_Q4_K == slender::prefill::fused_tile::kTypeQ4K &&
              GGML_TYPE_Q5_K == slender::prefill::fused_tile::kTypeQ5K &&
              GGML_TYPE_Q6_K == slender::prefill::fused_tile::kTypeQ6K,
              "fused_tile_rule.hpp's wide_pair and kq_flash_kind use ggml's type ids");
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS, T_IQ2_XS = GGML_TYPE_IQ2_XS, T_IQ2_S = GGML_TYPE_IQ2_S,
              T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S, T_IQ4_XS = GGML_TYPE_IQ4_XS,
              T_IQ4_NL = GGML_TYPE_IQ4_NL, T_Q2_0 = GGML_TYPE_Q2_0,
              // K-quant / Q5_0 / Q5_1 / Q8_0 formats.  Formats with a minimum (Q4_K / Q5_K / Q5_1): w = d_w q + m_w, so
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it; no other format reads it)
              T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q6_K = GGML_TYPE_Q6_K,
              T_Q5_0 = GGML_TYPE_Q5_0, T_Q5_1 = GGML_TYPE_Q5_1, T_Q8_0 = GGML_TYPE_Q8_0;
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 && sizeof(block_q5_0) == 22 &&
              sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34,
              "the block layouts this file decodes");

// block bytes, elements per block, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q6_K ? 210 : t == T_Q5_0 ? 22
         : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34 : 18;
}
__host__ __device__ constexpr int blk_elems(int t) {
    return (t == T_IQ4_NL || t == T_Q5_0 || t == T_Q5_1 || t == T_Q8_0) ? 32 : t == T_Q2_0 ? 64 : 256;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q6_K ? 18 : t == T_Q5_0 ? 6 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : 5;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S || t == T_Q6_K; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : 0;
}
// ---- weight staging (CUDA sm_80+): the 512-thread 128-row (WW=2) instances of the formats below copy each weight
// row's slot into shared memory with 16-byte cp.async (a ring of two slots, issued two slots ahead) instead of every
// decode thread reading it from global memory in 2- and 4-byte loads; the decode then runs the same load_unit /
// kq_lean_load on the shared-memory address, so the output bits are 0-ULP identical.
// A slot is the bytes of SPB stages (64 values of K each) of a row: a 256-value block for the gate/up i-quants and
// Q4_K, two stages of 32-value blocks (four blocks) for IQ4_NL / Q5_0 / Q8_0 on either side, and half a super-block
// gathered from three windows for Q6_K and Q5_K.  The GGUF blocks are 2-byte aligned, so each window is copied as the
// 16-byte chunks covering it (SW_CHUNKS of them).
constexpr int kSwAst = 3;               // the staged instances' activation stages (the ring needs SPB >= AST - 1)
constexpr size_t kSmemOptIn = 101376;   // 99 KB: the opt-in shared memory a block gets on sm_86 / sm_89 / sm_120 / sm_121
__host__ __device__ constexpr bool sw_on(int t, bool gu, int n_ff) {
#if defined(__HIPCC__)
    (void) t; (void) gu; (void) n_ff;
    return false;
#else
    return gu ? (t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS || t == T_Q8_0 || t == T_Q6_K || t == T_Q4_K || t == T_Q5_K)
              : (t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0 || ((t == T_Q5_K || t == T_Q6_K) && (n_ff % 256 == 0)));
#endif
}
__host__ __device__ constexpr bool sw_inst(int t, bool gu, int ww, int nt, bool f16, int n_ff) {
    return sw_on(t, gu, n_ff) && ww == 2 && nt == THREADS && !f16;
}
__host__ __device__ constexpr bool sw_b32(int t) { return t == T_IQ4_NL || t == T_Q5_0 || t == T_Q8_0; }
__host__ __device__ constexpr bool sw_gu256(int t, bool gu, int n_ff) {
    return (gu || ((t == T_Q5_K || t == T_Q6_K) && (n_ff % 256 == 0))) && t != T_Q2_0 && t != T_Q8_0;
}
// stages per slot: a whole 256-value block (gate/up i-quants, Q4_K), else two (four 32-value blocks, or half a super-block for Q5_K / Q6_K)
__host__ __device__ constexpr int sw_spb(int t, bool gu, int n_ff) {
    return sw_gu256(t, gu, n_ff) && t != T_Q6_K && t != T_Q5_K ? 4 : 2;
}
__host__ __device__ constexpr int sw_slot_bytes(int t, bool gu, int n_ff) {
    return sw_gu256(t, gu, n_ff) ? block_bytes(t) : sw_spb(t, gu, n_ff) * 2 * block_bytes(t);
}
// 16-byte chunks of a row's slot: the aligned window is at most slot + 14 bytes; Q6_K: ql 64 B (5) + qh 32 B (3) + scales+d <=18 B (2) = 10;
// Q5_K: qs 64 B (5) + qh 32 B (3) + d, dmin, scales 16 B (2) = 10.
__host__ __device__ constexpr int sw_chunks(int t, bool gu, int n_ff) {
    return (t == T_Q6_K || t == T_Q5_K) ? 10 : (sw_slot_bytes(t, gu, n_ff) + 14 + 15) / 16;
}
constexpr int WLDH = 144;               // F16: bytes per decoded weight row of a stage: 64 halves + 16 (ldmatrix rows apart)
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages, int nt, bool f16, bool gu, int n_ff) {
    const bool sw = sw_inst(t, gu, ww, nt, f16, n_ff) && astages == ASTAGES;
    return (size_t) 2 * weight_rows(ww) * (f16 ? WLDH : WLD + 16) +
           (size_t) (sw ? kSwAst : astages) * tile_rows(ww, nt) * AB +
           (size_t) tile_rows(ww, nt) * 4 + grid_bytes(t) +
           (sw ? (size_t) 2 * weight_rows(ww) * 16 * sw_chunks(t, gu, n_ff) : 0);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x / 32);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + threadIdx.x / 32; w < nblk; w += stride) {
        const float r0 = x[w * 64 + lane], r1 = x[w * 64 + 32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f, v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        uint8_t* out = xa + w * AB;
        const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
        const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
        out[lane] = (uint8_t) (int8_t) c0;
        out[32 + lane] = (uint8_t) (int8_t) c1;
        int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) *(float4*) (out + 64) = make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f, isfinite(a1) ? a1 / 127.0f : 0.0f, (float) s0, (float) s1);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// F16 (SLENDER_PF_FUSED_F16): d += A (16 x 16 f16, row) * B (16 x 8 f16, col), FP32 accumulators in place
__device__ __forceinline__ void mma16h(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// four int8 (bytes 0-3) times a scale as two half2: lo = bytes 0, 1, hi = bytes 2, 3.  The flipped sign bit makes
// x + 128 the mantissa of 1024 (exact), minus 1152 is x, then one packed multiply.
__device__ __forceinline__ void i8x4_h2(uint32_t w, __half2 sc, uint32_t& lo, uint32_t& hi) {
    const uint32_t c = w ^ 0x80808080u;
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const uint32_t l = __byte_perm(c, 0x64646464u, 0x4140), h = __byte_perm(c, 0x64646464u, 0x4342);
    const __half2 lv = __hmul2(__hsub2(*(const __half2*) &l, m), sc), hv = __hmul2(__hsub2(*(const __half2*) &h, m), sc);
    lo = *(const uint32_t*) &lv;
    hi = *(const uint32_t*) &hv;
}
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing (SLENDER_PF_FUSED_SM75): plain copies instead of cp.async (the same bytes; the barriers around them stay), and
// the s8 MMAs as m8n8k16 - m16n8k32 is four (rows g / g + 8 by k 0-15 / 16-31), m16n8k16 two (rows g / g + 8), each
// pair starting from MAGIC.  The int32 sums are exact in any order: the same d as the sm_80 instructions.
__device__ __forceinline__ void cp16(void* dst, const void* src) { *(uint4*) dst = __ldg((const uint4*) src); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void mma8_s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, uint32_t a, uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, MAGIC);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, MAGIC);
    mma8_s8(d[2], d[3], a[3], b1);
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, MAGIC);
    mma8_s8_c(d[2], d[3], a1, b0, MAGIC);
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// F16 (SLENDER_PF_FUSED_F16) is sm_80+ only (dev_info stops before the NT = 256 setup on Turing): stubs so that its
// native_kernel instantiations compile here
__device__ __forceinline__ void mma16h(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { __trap(); }
__device__ __forceinline__ void i8x4_h2(uint32_t, __half2, uint32_t&, uint32_t&) { __trap(); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
#endif
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || defined(__HIPCC__)
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif
// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
#if defined(__HIPCC__)
// gfx11 (Aurora): the signs from a shared-memory table instead of the compare / subtract emulation.  An entry (one per
// sign byte b; for the 7-bit sign formats per 7 bits, the parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in the
// bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y), c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign
// is set - the two's complement, byte-wise - and g elsewhere; no byte carries into the next, because no codebook entry
// has a zero byte (256 - g with g in 1..127; the grids' bytes are 1..62), so it is the bytes signed8 gives.
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint4 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + sg.y;
    qy = (gy ^ sg.z) + sg.w;
}
__host__ __device__ constexpr int sign_entries(int t) { return t == T_IQ2_S || t == T_IQ3_S ? 256 : 128; }
__device__ __forceinline__ uint4 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint4(m0, m0 & 0x01010101u, m1, m1 & 0x01010101u);
}
#endif
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSLENDER_W_NO_T16.
#if defined(__HIPCC__) && !defined(SLENDER_W_NO_T16)
__device__ __forceinline__ uint32_t table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    lo = table16_one(q4, t);
    hi = table16_one(q4 >> 4, t);
}
#else
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}
#endif

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t*) p : ld32(p);
}
template <int T, int NW> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 8 + 16 * ib + 4 * k);
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        // qs: 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16; w[9]: the
        // scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4], sc[ib]), ib << 24
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const uint8_t* sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[10 + k] = ld32a(bp + 16 + 4 * k);   // qh
        }
    } else if constexpr (T == T_Q6_K) {   // ql[128], qh[64], scales[16] int8, d fp16 (210 B, 2-byte aligned)
        const int n = ib >> 2, r = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 64 * n + 32 * (r & 1) + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[8 + k] = ld32(bp + 128 + 32 * n + 4 * k);
        w[16] = ld16(bp + 208) | (ld16(bp + 192 + 8 * n + 2 * r) << 16);
        w[17] = (uint32_t) r;
    } else if constexpr (T == T_Q5_0) {   // d, qh, qs[16] (22 bytes: 2-byte aligned only)
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 6 + 4 * k);
        w[4] = ld32(bp + 2);
        w[5] = ld16(bp);
    } else if constexpr (T == T_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 8 + 4 * k);
        w[4] = ld32a(bp + 4);
        w[5] = ld32a(bp);
    } else if constexpr (T == T_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[8] = ld16(bp);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// load_unit's bytes in two passes (native_kernel's opt-in NT = 256 instances only, CUDA): `issue` loads the 16-bit and
// 8-bit pieces into registers and `take` assembles the words from them a stage later, so no instruction waits on the
// loads in the stage that issues them (in one pass the shifts and ORs right after the loads stalled every stage on a
// memory round trip).  The same bytes in the same words as load_unit.
constexpr int NP = 12;   // pieces: at most IQ4_XS's 10 halves and a byte
struct LdIssue {
    uint32_t* pc; int k;
    __device__ __forceinline__ uint32_t h(const uint8_t* p) { pc[k++] = *(const uint16_t*) p; return 0; }
    __device__ __forceinline__ uint32_t b(const uint8_t* p) { pc[k++] = *p; return 0; }
};
struct LdTake {
    const uint32_t* pc; int k;
    __device__ __forceinline__ uint32_t h(const uint8_t*) { return pc[k++]; }
    __device__ __forceinline__ uint32_t b(const uint8_t*) { return pc[k++]; }
};
template <class L> __device__ __forceinline__ uint32_t lw(L& l, const uint8_t* p) {
    const uint32_t lo = l.h(p);
    const uint32_t hi = l.h(p + 2);
    return lo | (hi << 16);
}
template <int T, class L, int NW> __device__ __forceinline__ void load_unit_l(L& l, const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ2_XXS || T == T_Q2_0) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib); w[2] = l.h(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib);
        const uint32_t d = l.h(bp); const uint32_t s = l.b(bp + 66 + ib);
        w[2] = d | (s << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = lw(l, bp + 2 + 4 * ib); w[1] = lw(l, bp + 34 + 4 * ib);
        const uint32_t d = l.h(bp); const uint32_t qh = l.b(bp + 66 + ib); const uint32_t sc = l.b(bp + 74 + ib);
        w[2] = d | (qh << 16) | (sc << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib); w[2] = lw(l, bp + 66 + 4 * ib); w[3] = l.h(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib); w[2] = lw(l, bp + 74 + 4 * ib);
        const uint32_t d = l.h(bp); const uint32_t qh = l.b(bp + 66 + ib); const uint32_t sc = l.b(bp + 106 + ib / 2);
        w[3] = d | (qh << 16) | (((sc >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = lw(l, bp + 8 + 16 * ib + 4 * k);
        const uint32_t lo = l.b(bp + 4 + ib / 2); const uint32_t hi = l.h(bp + 2); const uint32_t d = l.h(bp);
        const uint32_t ls = ((lo >> (4 * (ib & 1))) & 15) | (((hi >> (2 * ib)) & 3) << 4);
        w[4] = d | (ls << 16);
    } else {   // IQ4_NL
        static_assert(T == T_IQ4_NL, "the CUDA native formats");
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = lw(l, bp + 2 + 4 * k);
        w[4] = l.h(bp);
    }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1, const uint4* sgn = nullptr) {
    if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int ib4 = (int) (w[9] >> 24), sh = 4 * (ib4 & 1);
        uint32_t sc, mn;
        if (ib4 < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));   // sc[ib + 4] & 15 | (sc[ib - 4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);   // sc[ib + 4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) q[k] |= ((w[10 + k] >> ib4) & 0x01010101u) << 4;
        }
        s0 = half_at(w[8]) * (float) sc;
        s1 = -(half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == T_Q6_K) {   // w = d sc (q - 32): the signed codes, an int8 scale per 16 values, no minimum
        const int r = (int) w[17], sl = 4 * (r >> 1), sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = ((w[k] >> sl) & 0x0F0F0F0Fu) | (((w[8 + k] >> sh) & 0x03030303u) << 4);
            q[k] = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = half_at(w[16]);
        s0 = d * (float) (int8_t) (uint8_t) (w[16] >> 16);
        s1 = d * (float) (int8_t) (uint8_t) (w[16] >> 24);
    } else if constexpr (T == T_Q5_0) {   // w = d (q - 16): the signed codes (like Q8_0's), no minimum
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            const uint32_t a = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            const uint32_t b = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
            q[k] = ((a | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            q[4 + k] = ((b | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        s0 = s1 = half_at(w[5]);
    } else if constexpr (T == T_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k] = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = half_at(w[5]);
        s1 = half_at(w[5] >> 16);
    } else if constexpr (T == T_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        s0 = s1 = half_at(w[8]);
    } else if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(c >> 9) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0], g[i1], sgn[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                     sgn[(w[2] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}
#endif

// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
// NT (SLENDER_PF_FUSED_NT=256, sm_80+ opt-in): 256 threads, two blocks a multiprocessor - one block's products run while
// the other waits at a barrier.  WW 2 only (its 2 WR = 256 decode units are the block's threads); a work item is 128
// weight rows x one 64-row tile.  Every output is the same thread's sum in the same order: the same bits.  The NT = 256
// instances take a WideBatch (SLENDER_PF_BATCH up to kBatchRoom experts a launch), the default ones Batch.
//
// F16 (SLENDER_PF_FUSED_F16=1, NT 256 only; changes the output at rounding level): the decoded weights times their
// scales as F16 and the activations times theirs as F16, m16n8k16 F16 products into FP32 accumulators - no FP32 work
// per 32 values.  The k order inside a 16-value group is permuted the same way for both operands (stored half2 word t
// holds values 4t, 4t + 1 and word 4 + t values 4t + 2, 4t + 3), so the activations' int8 ldmatrix fragments become
// the F16 B fragments in registers; the accumulator layout, and so the epilogues, are the int8 kernel's.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Register-lean load of the K-quant (Q4_K / Q5_K / Q6_K) sub-blocks: the row's two decode threads (uj 0 and 1,
// adjacent lanes) share the 32 qs/qh bytes, so each loads half (16 bytes) and swaps with lane ^ 1 in kq_lean_expand.
// Cuts live raw registers across a stage from 10/18/18 -> 6/10/14 (0 spills under __launch_bounds__(512, 1)).
template <int T> __host__ __device__ constexpr int kq_lean_words() { return T == T_Q4_K ? 6 : 10; }
template <int T> __device__ __forceinline__ void kq_lean_load(const uint8_t* bp, int ib, int uj, uint32_t (&w)[kq_lean_words<T>()]) {
    constexpr int QS = T == T_Q4_K ? 16 : 48;
    const uint8_t* q = bp + QS + 32 * (ib >> 1) + 16 * uj;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = ld32a(q + 4 * k);
    w[4] = ld32a(bp);
    const uint8_t* sc = bp + 4;
    w[5] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                  : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
    w[5] |= (uint32_t) ib << 24;
    if constexpr (T == T_Q5_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[6 + k] = ld32a(bp + 16 + 16 * uj + 4 * k);   // qh
    }
}
template <int T> __device__ __forceinline__ void kq_lean_expand(const uint32_t (&w)[kq_lean_words<T>()], int uj, uint32_t (&f)[raw_words(T)]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, w[k], 1);
        f[k] = uj ? o : w[k];
        f[4 + k] = uj ? w[k] : o;
    }
    f[8] = w[4];
    f[9] = w[5];
    if constexpr (T == T_Q5_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, w[6 + k], 1);
            f[10 + k] = uj ? o : w[6 + k];
            f[14 + k] = uj ? w[6 + k] : o;
        }
    }
}
template <> __host__ __device__ constexpr int kq_lean_words<T_Q6_K>() { return 14; }
template <> __device__ __forceinline__ void kq_lean_load<T_Q6_K>(const uint8_t* bp, int ib, int uj, uint32_t (&w)[14]) {
    const int n = ib >> 2, r = ib & 3;
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 64 * n + 32 * (r & 1) + 4 * k);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[8 + k] = ld32(bp + 128 + 32 * n + 16 * uj + 4 * k);
    w[12] = ld16(bp + 208) | (ld16(bp + 192 + 8 * n + 2 * r) << 16);
    w[13] = (uint32_t) r;
}
template <> __device__ __forceinline__ void kq_lean_expand<T_Q6_K>(const uint32_t (&w)[14], int uj, uint32_t (&f)[raw_words(T_Q6_K)]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) f[k] = w[k];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, w[8 + k], 1);
        f[8 + k] = uj ? o : w[8 + k];
        f[12 + k] = uj ? w[8 + k] : o;
    }
    f[16] = w[12];
    f[17] = w[13];
}
#endif

template <int NT> using BatchOf = std::conditional_t<NT == THREADS, Batch, WideBatch>;
template <int WT, bool GU, int WW, int NT = THREADS, bool F16 = false, int N_EMBD = 2560, int N_FF = 640>
__global__ void __launch_bounds__(NT, NT == THREADS ? 1 : 2)
native_kernel(const BatchOf<NT> b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int TR = tile_rows(WW, NT), WR = weight_rows(WW);
    static_assert(2 * WR <= NT, "every decode unit is a thread of the block");
    constexpr int WLDX = F16 ? WLDH : WLD;
    constexpr int WT_BYTES = WR * WLDX, WS_FLOATS = F16 ? 0 : WR * 4, ACT_STAGE = TR * AB;
    constexpr bool TWO_PASS = (NT != THREADS) &&
                              !(WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0);
    constexpr bool SWT = sw_inst(WT, GU, WW, NT, F16, N_FF) && ASTAGES_DEV == ASTAGES;   // 16B cp.async weight staging
    constexpr bool KLEAN = (WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K);               // register-lean K-quant loads
    constexpr int RAW = KLEAN ? kq_lean_words<WT>() : (raw_words(WT) > 5 ? raw_words(WT) : 5);
    constexpr int K_DIM = GU ? N_EMBD : N_FF;
    constexpr int NS = K_DIM / 64;                        // 64-value stages along K
    constexpr int NFB = (GU ? 2 * N_FF : N_EMBD) / WR;    // weight-row blocks per tile
    constexpr int ACT_LD = NS * AB;                       // bytes per activation row
    constexpr int BS = block_bytes(WT);
    constexpr int BE = blk_elems(WT);
    static_assert(K_DIM % BE == 0, "K_DIM must be a whole number of weight blocks");
    static_assert((GU ? 2 * N_FF : N_EMBD) % WR == 0, "output dim must be a multiple of WR");
    constexpr bool K16 = per16(WT);
    // weight staging (see sw_on): activation depth, ring dimensions, and SMEM budget check (including sm_120 +1,024 B headroom)
    constexpr int AST = SWT ? kSwAst : ASTAGES_DEV;
    constexpr int SW_SPB = sw_spb(WT, GU, N_FF), SW_SB = sw_slot_bytes(WT, GU, N_FF),
                  SW_NCH = sw_chunks(WT, GU, N_FF), SW_ROW = 16 * SW_NCH;
    static_assert(!SWT || (NS % SW_SPB == 0 && SW_SPB >= AST - 1),
                  "staging: whole slots a row, and deep enough for the ring");
    static_assert(!SWT || smem_bytes(WT, WW, ASTAGES, NT, F16, GU, N_FF) + 1024 <= kSmemOptIn,
                  "staging: the ring (+1 KB sm_120 driver headroom) must fit 99 KB opt-in SMEM");
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                               // [2][WR][WLD] decoded int8 weights
    float* ws = (float*) (smem + 2 * WT_BYTES);                       // [2][WR][4] their scales per 16 values
    uint8_t* stages = (uint8_t*) (ws + 2 * WS_FLOATS);                // [AST][TR][AB] activations
    int* srow = (int*) (stages + AST * ACT_STAGE);                    // [TR] the activation row of each tile row
    uint8_t* sgrid = (uint8_t*) (srow + TR);                          // the codebook
    uint8_t* sraw = sgrid + grid_bytes(WT);                           // staged: [2][WR][SW_ROW] raw weight bytes (16B-aligned)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid)[i] = gs[i];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    // Local weight rows: m tile i of warp wf is rows 64 wf + 16 i.. (mma rows g and g + 8: rows +g and +8+g).  For
    // gate/up a tile is 8 features, its gate rows then its up rows, so a lane holds gate and up of one feature.  The
    // fragments come by ldmatrix: lane l gives the address of row (l & 7) of matrix l >> 3 - A: {rows 0-7, rows 8-15}
    // x {bytes 0-15, 16-31} of a 32-value chunk; B: {tokens nb0 + 0-7, + 8-15} x {bytes 0-15, 16-31}.
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLDX + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    // this thread's decode unit (the first 2 WR threads): local weight row ur, sub-block uj of each stage
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        if ((row0 - tb.off[e]) % TR != 0) continue;              // a 64-row tile inside an earlier item's TR rows
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;
        const int rbase = fb * WR;
        // local row ur: gate/up - feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7), its up row when bit 3 is set
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        // key block/sub-block indexing off blk_elems(WT) (32: IQ4_NL/Q5_0/Q5_1/Q8_0, 64: Q2_0, 256: IQ*/Q4_K/Q5_K/Q6_K)
        auto unit = [&](int s) -> const uint8_t* {                  // the block of stage s's sub-block
            if constexpr (BE == 256) return wrow + (s >> 2) * BS;
            else if constexpr (BE == 64) return wrow + s * BS;
            else return wrow + (2 * s + uj) * BS;
        };
        auto sub = [&](int s) -> int {
            if constexpr (BE == 256) return 2 * (s & 3) + uj;
            else if constexpr (BE == 64) return uj;
            else return 0;
        };
        // (staging) slot j of every weight row of the item into ring slot j & 1: 16-byte chunks covering the aligned
        // window around each row's bytes (chunks starting past the window end are skipped).
        auto sw_copy = [&](int j) {
            if constexpr (SWT) {
                if (j >= NS / SW_SPB) return;
                uint8_t* d = sraw + (j & 1) * (WR * SW_ROW);
                for (int c = tid; c < WR * SW_NCH; c += NT) {
                    const int rr = c / SW_NCH, k = c - SW_NCH * rr;
                    const uint8_t* rp = GU ? blob + ((rr & 8) ? geo.up_off : 0) +
                                                 (size_t) (fb * (WR / 2) + 8 * (rr >> 4) + (rr & 7)) * geo.gu_row
                                           : blob + geo.down_off + (size_t) (rbase + rr) * geo.d_row;
                    if constexpr (WT == T_Q6_K) {   // half n of super-block j/2: ql 64B (0..4), qh 32B (5..7), scales+d (8..9)
                        const uint8_t* bb = rp + (size_t) (j >> 1) * BS;
                        const int n = j & 1;
                        const uint8_t *a, *e;
                        int dk;
                        if (k < 5) { a = bb + 64 * n; e = a + 64; dk = k; }
                        else if (k < 8) { a = bb + 128 + 32 * n; e = a + 32; dk = k - 5; }
                        else { a = bb + 192 + 8 * n; e = bb + 210; dk = k - 8; }
                        const uint8_t* cs = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 15) + 16 * dk;
                        if (cs < e) cp16(d + rr * SW_ROW + 16 * k, cs);
                    } else if constexpr (WT == T_Q5_K) {   // half n of super-block j/2: qs 64B (0..4), qh 32B (5..7), d/dmin/scales 16B (8..9)
                        const uint8_t* bb = rp + (size_t) (j >> 1) * BS;
                        const int n = j & 1;
                        const uint8_t *a, *e;
                        int dk;
                        if (k < 5) { a = bb + 48 + 64 * n; e = a + 64; dk = k; }
                        else if (k < 8) { a = bb + 16; e = a + 32; dk = k - 5; }
                        else { a = bb; e = a + 16; dk = k - 8; }
                        const uint8_t* cs = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 15) + 16 * dk;
                        if (cs < e) cp16(d + rr * SW_ROW + 16 * k, cs);
                    } else {
                        const uint8_t* a = rp + (size_t) j * SW_SB;
                        const uint8_t* cs = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 15) + 16 * k;
                        if (cs < a + SW_SB) cp16(d + rr * SW_ROW + 16 * k, cs);
                    }
                }
            }
        };
        // (staging) shared-memory address corresponding to unit(s) inside ring slot (j & 1)
        auto sw_unit = [&](int s) -> const uint8_t* {
            static_assert(!SWT || BE == 256 || sw_b32(WT), "staging: 256-value super-blocks or 32-value blocks only");
            const int j = s / SW_SPB, si = s - SW_SPB * j;
            const uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW + ((uintptr_t) (wrow + (size_t) j * SW_SB) & 15);
            if constexpr (BE == 256) return p0;
            else return p0 + (2 * si + uj) * BS;
        };
        // (staging, Q6_K) kq_lean_load<T_Q6_K>'s 14 words from the three gathered windows
        auto sw_q6 = [&](int s, uint32_t (&w)[RAW]) {
            if constexpr (SWT && WT == T_Q6_K) {
                const int j = s >> 1, n = j & 1, r = sub(s) & 3;
                const uint8_t* slot = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW;
                const uint8_t* bb = wrow + (size_t) (j >> 1) * BS;
                const uint8_t* pa = slot + ((uintptr_t) (bb + 64 * n) & 15);
                const uint8_t* pb = slot + 80 + ((uintptr_t) (bb + 128 + 32 * n) & 15);
                const uint8_t* pq = slot + 128 + ((uintptr_t) (bb + 192 + 8 * n) & 15);
#pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = ld32(pa + 32 * (r & 1) + 4 * k);
#pragma unroll
                for (int k = 0; k < 4; ++k) w[8 + k] = ld32(pb + 16 * uj + 4 * k);
                w[12] = ld16(pq + 16 - 8 * n) | (ld16(pq + 2 * r) << 16);
                w[13] = (uint32_t) r;
            }
        };
        // (staging, Q5_K) kq_lean_load<T_Q5_K>'s 10 words from the three gathered windows
        auto sw_q5 = [&](int s, uint32_t (&w)[RAW]) {
            if constexpr (SWT && WT == T_Q5_K) {
                const int j = s >> 1, n = j & 1, ib = sub(s);
                const uint8_t* slot = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW;
                const uint8_t* bb = wrow + (size_t) (j >> 1) * BS;
                const uint8_t* pq = slot + ((uintptr_t) (bb + 48 + 64 * n) & 15) + 32 * (s & 1) + 16 * uj;
                const uint8_t* ph = slot + 80 + ((uintptr_t) (bb + 16) & 15) + 16 * uj;
                const uint8_t* pd = slot + 128 + ((uintptr_t) bb & 15);
#pragma unroll
                for (int k = 0; k < 4; ++k) w[k] = ld32a(pq + 4 * k);
                w[4] = ld32a(pd);
                const uint8_t* sc = pd + 4;
                w[5] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                              : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
                w[5] |= (uint32_t) ib << 24;
#pragma unroll
                for (int k = 0; k < 4; ++k) w[6 + k] = ld32a(ph + 4 * k);
            }
        };
        auto load_sw = [&](int s, uint32_t (&w)[RAW]) {
            if constexpr (SWT) {
                if constexpr (WT == T_Q5_K) sw_q5(s, w);
                else if constexpr (WT == T_Q6_K) sw_q6(s, w);
                else if constexpr (WT == T_Q4_K) kq_lean_load<WT>(sw_unit(s), sub(s), uj, w);
                else load_unit<WT>(sw_unit(s), sub(s), w);
            }
        };
        // the weight bytes into L2 ahead of the register loads (unstaged only; staged reads arrive via cp.async)
        constexpr int PF = 2;
        constexpr int SBB = (256 / BE) * BS;                         // bytes per 256 values of a row
        auto prefetch_sb = [&](int sb) {
            if (dec && sb < K_DIM / 256) pf_l2(wrow + sb * SBB + (uj ? SBB - 1 : 0));
        };
        if constexpr (SWT) {
        } else if constexpr (GU) {
#pragma unroll
            for (int sb = 0; sb < PF; ++sb) prefetch_sb(sb);
        } else if (dec) {
            for (size_t o = 128 * (size_t) uj; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, geo.d_row - 1));
        }
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();                                          // srow
        // the rows past the item's end are not loaded: a warp entirely past it skips the products, and the columns
        // of a partial one are never written (no reduction mixes columns)
        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % AST) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += NT) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
        auto put = [&](const uint32_t (&raw)[RAW], int buf) {
            if (!dec) return;
            uint32_t q[8];
            float s0, s1;
            if constexpr (KLEAN) {
                uint32_t f[raw_words(WT)];
                kq_lean_expand<WT>(raw, uj, f);
                convert<WT>(f, sgrid, kv, q, s0, s1);
            } else {
                convert<WT>(raw, sgrid, kv, q, s0, s1);
            }
            if constexpr (F16) {   // two 16-value groups of 8 half2 words (the permuted order above)
                uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLDX + 64 * uj);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const __half2 sc = __float2half2_rn(k ? s1 : s0);
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int w = 0; w < 4; ++w) i8x4_h2(q[4 * k + w], sc, lo[w], hi[w]);
                    d[2 * k] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                    d[2 * k + 1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                }
            } else {
            uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
            }
        };
#pragma unroll
        for (int s = 0; s < AST - 1; ++s) {
            if (s < NS) load_act(s);
            if constexpr (SWT) { if (s < 2) sw_copy(s); }   // slots 0 and 1 go with the first two activation groups
            cp_commit();
        }
        if constexpr (SWT) {   // slot 0 in; with two-stage slots slot 1 too (its first stage, 2, is read before any later wait)
            if constexpr (SW_SPB == 2) cp_wait<0>(); else cp_wait<AST - 2>();
            __syncthreads();
        }
        uint32_t raw[RAW] = {};
        uint32_t pc[TWO_PASS ? NP : 1];   // stage s + 2's pieces in flight (load_unit_l)
        auto issue = [&](int s) {
            if constexpr (TWO_PASS) { LdIssue l{pc, 0}; uint32_t w[RAW]; load_unit_l<WT>(l, unit(s), sub(s), w); }
        };
        auto take = [&](int s) {
            if constexpr (TWO_PASS) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); }
        };
        if constexpr (SWT) { if (dec) load_sw(0, raw); }
        else if constexpr (KLEAN) { if (dec) kq_lean_load<WT>(unit(0), sub(0), uj, raw); }
        else { if (dec) load_unit<WT>(unit(0), sub(0), raw); }
        if constexpr (TWO_PASS) {
            if (dec && 2 < NS) issue(2);
        }
        put(raw, 0);
        if (dec && 1 < NS) {
            if constexpr (SWT) load_sw(1, raw);
            else if constexpr (KLEAN) kq_lean_load<WT>(unit(1), sub(1), uj, raw);
            else load_unit<WT>(unit(1), sub(1), raw);
        }
        // a warp whose rows are all past the tile's end only takes part in the loads
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) load_act(s + AST - 1);
            if constexpr (SWT) { if (s % SW_SPB == SW_SPB - 2) sw_copy(s / SW_SPB + 2); }
            cp_commit();
            if constexpr (!SWT && GU) {
                if ((s & 3) == 0) prefetch_sb((s >> 2) + PF);
            }
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + (s % AST) * ACT_STAGE;
                // the stage's scales: per weight row 4 (per 16 values), per routed row 2 (per 32)
                float2 dx[2][2];                                  // [n8 tile][column 2 tig + cc]
                float2 sx[2][2];                                  // [n8 tile][column 2 tig + cc] d_x * sum_a (has_min only)
                (void) sx;
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        dx[n][cc] = F16 ? float2{} : *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                        if constexpr (has_min(WT) && !F16) {
                            const float2 sm = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 72);
                            sx[n][cc] = make_float2(dx[n][cc].x * sm.x, dx[n][cc].y * sm.y);
                        }
                    }
                if constexpr (F16) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t bq[4];                           // {n0 k 0-15, n0 16-31, n1 0-15, n1 16-31}: token nb0 + 8 n + g
                        ldsm4(bq, sa + b_off + 32 * h);
                        uint32_t bh[2][2][2];                     // [n][16-value group][b0, b1]
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const __half2 dxh = __float2half2_rn(*(const float*) (sa + (nb0 + 8 * n + g) * AB + 64 + 4 * h));
#pragma unroll
                            for (int k = 0; k < 2; ++k) i8x4_h2(bq[2 * n + k], dxh, bh[n][k][0], bh[n][k][1]);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                uint32_t a[4];
                                ldsm4(a, W + a_off + 16 * i * WLDX + 64 * h + 32 * k);
                                mma16h(acc[i][0], a, bh[0][k][0], bh[0][k][1]);
                                if (on1) mma16h(acc[i][1], a, bh[1][k][0], bh[1][k][1]);
                            }
                    }
                } else
                if constexpr (WT == T_Q2_0 && T75_DEV) {
                    // Turing, Q2_0: one d per 64 values, so the stage's two halves share their weight scale - each row's dot
                    // is d (dx_0 dot_0 + dx_1 dot_1): the activation scales per half, then d once
                    uint32_t bq0[4], bq1[4];                      // the two halves' {n0 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq0, sa + b_off);
                    ldsm4(bq1, sa + b_off + 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a0[4], a1[4];
                        ldsm4(a0, W + a_off + 16 * i * WLD);
                        ldsm4(a1, W + a_off + 16 * i * WLD + 32);
                        const float wa = S[(64 * wf + 16 * i + g) * 4], wb = S[(64 * wf + 16 * i + 8 + g) * 4];
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            int d0[4], d1[4];
                            mma32(d0, a0, bq0[2 * n], bq0[2 * n + 1]);
                            mma32(d1, a1, bq1[2 * n], bq1[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float t = fmaf(dx[n][q & 1].y, dotf(d1[q]), dx[n][q & 1].x * dotf(d0[q]));
                                acc[i][n][q] = fmaf(q < 2 ? wa : wb, t, acc[i][n][q]);
                            }
                        }
                    }
                } else
#pragma unroll
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];                            // {rows g, g + 8} x {bytes 0-15, 16-31}
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *(const float2*) (S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *(const float2*) (S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            if constexpr (K16) {
                                // a scale per 16 weights: the two halves' dots, each times its scale, then d_x
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]), (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                    if constexpr (has_min(WT))
                                        acc[i][n][q] = fmaf(q < 2 ? wa1 : wb1, h ? sx[n][q & 1].y : sx[n][q & 1].x, acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier)
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) {
                    if constexpr (TWO_PASS) {
                        take(s + 2);
                        if (s + 3 < NS) issue(s + 3);
                    } else if constexpr (SWT) {
                        load_sw(s + 2, raw);
                    } else if constexpr (KLEAN) {
                        kq_lean_load<WT>(unit(s + 2), sub(s + 2), uj, raw);
                    } else {
                        load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    }
                }
            }
        }
        if (!on0) continue;
        if constexpr (GU) {
            // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g (lane g of m tile i: rows 64 wf + 16 i + g and + 8), tile
            // rows nb0 + 8 n + 2 tig + c; H to int8 per row over the warp's 32 features (one 32-value half-block of the
            // down product's K)
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        const float hv = gt / (1.0f + __expf(-gt)) * up;
                        h[i] = isfinite(hv) ? hv : 0.0f;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = (am > 0.0f && isfinite(am)) ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if constexpr (has_min(WT) || (N_FF % 256 == 0)) {
                        // Formats with a minimum (Q4_K / Q5_K GU -> Q5_1/Q5_K/Q4_K down) and all n_ff % 256 == 0 GU
                        // (e.g. IQ4_XS -> Q4_K down) write the code sum per 32 features into H's spare bytes 72-79.
                        int qv[4], cs = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            qv[i] = __float2int_rn(h[i] * inv);
                            cs += qv[i];
                        }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
                        if (r < nrows) {
                            uint8_t* o = out + (size_t) (row0 + r) * ((N_FF / 64) * AB) + (blk >> 1) * AB;
                            const int hh = blk & 1;
#pragma unroll
                            for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) qv[i];
                            if (g == 0) {
                                *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                                *(float*) (o + 72 + 4 * hh) = (float) cs;
                            }
                        }
                    } else if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * ((N_FF / 64) * AB) + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else if (b.scatter_acc != nullptr) {
            int32_t tok_r[2][2];
            float w_r[2][2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const bool n_ok = (n == 0 || on1);
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int r = nb0 + 8 * n + 2 * tig + p;
                    const bool ok = n_ok && (r < nrows);
                    tok_r[n][p] = ok ? __ldg(b.scatter_tok + (row0 + r)) : -1;
                    w_r[n][p] = ok ? __ldg(b.scatter_w + (row0 + r)) : 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int32_t tok = tok_r[n][q & 1];
                        if (tok >= 0) {
                            const int col = rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g;
                            slender_red_add_f32(b.scatter_acc + (size_t) tok * N_EMBD + col, acc[i][n][q] * w_r[n][q & 1]);
                        }
                    }
                }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * N_EMBD + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = acc[i][n][q];
                    }
                }
        }
    }
#endif
}

#if !defined(__HIPCC__)
// ---- Phase 2 (v2) direct-register-unpack INT8 TC kernel (sm_80+):
// Eliminates the decoded-weight SMEM roundtrip of v1 by staging raw GGUF weight blocks via 16B cp.async (single-stage
// weight buffer -> <= 48 KB SMEM -> 2 CTAs/SM on sm_86 / sm_89 / sm_120) and unpacking directly into m16n8k32 / m16n8k16
// B operands in registers, with kBK = 128 activations (XOR-swizzled for bank-conflict-free ldmatrix.x4).
// Orientation: A = activations (MT * 16 routed rows per warp), B = weights (NR * 8 weight rows per warp).
// For GU = true, local weight rows interleave gate (2*f) and up (2*f + 1), so each lane holds (gate, up) of the same
// feature in acc[mt][r][0..1] (token group) and acc[mt][r][2..3] (token group + 8).
// Arithmetic per 32-element sub-block matches v1 bit-for-bit (0-ULP identical output).
template <int WT>
struct V2Traits {
    static constexpr bool kSupported = false;
    static constexpr int kBK_W = 128;
    static constexpr int kWBytes = 16;
    static constexpr int kChunks = 1;
    static constexpr int kStride = 16;
    static constexpr bool kHasMin = false;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 4;
};
template <> struct V2Traits<T_Q4_K> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 256;
    static constexpr int kWBytes = 144;
    static constexpr int kChunks = 10;   // (144 + 14 + 15) / 16
    static constexpr int kStride = 176;  // 44 u32 words -> 0 bank conflicts across 8 rows
    static constexpr bool kHasMin = true;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 8;
};
template <> struct V2Traits<T_Q5_K> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 256;
    static constexpr int kWBytes = 176;
    static constexpr int kChunks = 12;   // (176 + 14 + 15) / 16
    static constexpr int kStride = 208;  // 52 u32 words -> 0 bank conflicts across 8 rows
    static constexpr bool kHasMin = true;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 8;
};
template <> struct V2Traits<T_Q6_K> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 256;
    static constexpr int kWBytes = 210;
    static constexpr int kChunks = 14;   // (210 + 14 + 15) / 16
    static constexpr int kStride = 240;  // 60 u32 words -> 0 bank conflicts across 8 rows (48.25 KB SMEM -> 2 CTAs/SM!)
    static constexpr bool kHasMin = false;
    static constexpr bool kPer16 = true;
    static constexpr int kMetaFloats = 4;
};
template <> struct V2Traits<T_Q8_0> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 128;
    static constexpr int kWBytes = 136;  // 4 * 34
    static constexpr int kChunks = 10;   // (136 + 14 + 15) / 16
    static constexpr int kStride = 176;  // 44 u32 words -> 0 bank conflicts
    static constexpr bool kHasMin = false;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 4;
};
template <> struct V2Traits<T_IQ4_XS> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 256;
    static constexpr int kWBytes = 136;
    static constexpr int kChunks = 10;   // (136 + 14 + 15) / 16
    static constexpr int kStride = 176;  // 44 u32 words -> 0 bank conflicts
    static constexpr bool kHasMin = false;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 4;
};
template <> struct V2Traits<T_IQ4_NL> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 128;
    static constexpr int kWBytes = 72;   // 4 * 18
    static constexpr int kChunks = 6;    // (72 + 14 + 15) / 16
    static constexpr int kStride = 112;  // 28 u32 words -> 0 bank conflicts
    static constexpr bool kHasMin = false;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 4;
};
template <> struct V2Traits<T_IQ3_S> {
    static constexpr bool kSupported = true;
    static constexpr int kBK_W = 256;
    static constexpr int kWBytes = 110;  // d(2) + qs(64) + qh(8) + signs(32) + scales(4)
    static constexpr int kChunks = 8;    // (110 + 14 + 15) / 16 = 8
    static constexpr int kStride = 144;  // 36 u32 words -> 0 bank conflicts across 8 rows (38.25 KB SMEM -> 2 CTAs/SM!)
    static constexpr bool kHasMin = false;
    static constexpr bool kPer16 = false;
    static constexpr int kMetaFloats = 4;
};

constexpr int kV2BK = 128;

template <int WT, bool CompactB = false>
__host__ __device__ constexpr int v2_b_chunks() {
    if constexpr (CompactB && (WT == T_Q4_K || WT == T_Q8_0 || WT == T_IQ4_XS)) return 9;
    if constexpr (CompactB && WT == T_Q5_K) return 11;
    return V2Traits<WT>::kChunks;
}
template <int WT, bool CompactB = false>
__host__ __device__ constexpr int v2_b_stride() {
    if constexpr (CompactB && (WT == T_Q4_K || WT == T_Q8_0 || WT == T_IQ4_XS)) return 144;
    if constexpr (CompactB && WT == T_Q5_K) return 176;
    return V2Traits<WT>::kStride;
}

template <int WT, int BT, int BN, bool CompactB>
__host__ __device__ constexpr bool v2_use_predecode_scales() {
    if constexpr (WT == T_Q4_K) return (BT == 128);
    if constexpr (WT == T_Q5_K) return (BT == 128) && CompactB;
    if constexpr (WT == T_IQ4_XS || WT == T_Q8_0) return (BT == 128) || CompactB;
    return false;
}

template <int WT, int BT, int BN, int NT, bool CompactB>
__host__ __device__ constexpr size_t v2_scale_smem_bytes() {
    if constexpr (!v2_use_predecode_scales<WT, BT, BN, CompactB>()) return 0u;
    constexpr int kWarps = NT / 32;
    constexpr int kWM = BT / 64;
    constexpr int kWN = kWarps / kWM;
    constexpr int kWarpRows = BN / kWN;
    constexpr int kArrays = V2Traits<WT>::kHasMin ? 2 : 1;
    return (size_t) kWarps * 4u * (size_t) kWarpRows * 4u * (size_t) kArrays;
}

template <int WT, bool GU, int BT, int BN, int NT, int NST_A, int NST_B, bool CompactB = false>
__host__ __device__ constexpr size_t v2_smem_bytes() {
    constexpr size_t aq_stage = (size_t) BT * kV2BK;
    constexpr size_t am_stage = (size_t) BT * V2Traits<WT>::kMetaFloats * 4;
    constexpr size_t b_stage = (size_t) BN * (size_t) v2_b_stride<WT, CompactB>();
    constexpr size_t srow_bytes = ((size_t) BT * 4 + 15) / 16 * 16;
    constexpr size_t grid_bytes = (WT == T_IQ3_S) ? (512 * 4) : 0;
    constexpr size_t scale_bytes = v2_scale_smem_bytes<WT, BT, BN, NT, CompactB>();
    constexpr size_t loop_bytes = (size_t) NST_A * (aq_stage + am_stage) + (size_t) NST_B * b_stage +
                                  srow_bytes + grid_bytes + scale_bytes;
    constexpr size_t epi_bytes = GU ? (size_t) BT * (BN / 2) * 4 : 0;
    return loop_bytes > epi_bytes ? loop_bytes : epi_bytes;
}
static_assert(v2_smem_bytes<T_Q4_K,   true,  64, 128, 128, 1, 2, true>()  == 47360u, "BT=64 BN=128 Q4_K CompactB NST_B=2 = 46.25 KiB (2 CTAs/SM <= 49.5 KiB)");
static_assert(v2_smem_bytes<T_IQ4_XS, true,  64, 128, 128, 1, 2, true>()  == 48384u, "BT=64 BN=128 IQ4_XS CompactB NST_B=2 + s_scales = 47.25 KiB (2 CTAs/SM <= 49.5 KiB)");
static_assert(v2_smem_bytes<T_Q8_0,   true,  64, 128, 128, 1, 2, true>()  == 48384u, "BT=64 BN=128 Q8_0 CompactB NST_B=2 + s_scales = 47.25 KiB (2 CTAs/SM <= 49.5 KiB)");
static_assert(v2_smem_bytes<T_Q4_K,   true, 128, 128, 256, 2, 2, true>()  == 86528u, "BT=128 Q4_K CompactB NST_A=2 NST_B=2 + s_scales = 84.5 KiB <= 99 KiB");
static_assert(v2_smem_bytes<T_IQ4_XS, true, 128, 128, 256, 2, 2, true>()  == 78336u, "BT=128 IQ4_XS CompactB NST_A=2 NST_B=2 + s_scales = 76.5 KiB <= 99 KiB");
static_assert(v2_smem_bytes<T_Q5_K,   true, 128, 128, 256, 2, 2, true>()  == 94720u, "BT=128 Q5_K CompactB NST_A=2 NST_B=2 + s_scales = 92.5 KiB <= 99 KiB");
static_assert(v2_smem_bytes<T_Q8_0,   true, 128, 128, 256, 2, 2, true>()  == 78336u, "BT=128 Q8_0 CompactB NST_A=2 NST_B=2 + s_scales = 76.5 KiB <= 99 KiB");
static_assert(v2_smem_bytes<T_Q6_K,   true, 128, 128, 256, 2, 2, false>() == 98816u, "BT=128 Q6_K NST_A=2 NST_B=2 = 96.5 KiB <= 99 KiB");
static_assert(v2_smem_bytes<T_IQ3_S,  true, 128, 128, 256, 2, 2, false>() == 76288u, "BT=128 IQ3_S NST_A=2 NST_B=2 = 74.5 KiB <= 99 KiB");
static_assert(v2_smem_bytes<T_IQ4_NL, false,128, 128, 256, 2, 2, false>() == 66048u, "BT=128 IQ4_NL NST_A=2 NST_B=2 = 64.5 KiB <= 99 KiB");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int v2_sw_a(int row, int byte) {
    return row * kV2BK + (byte ^ ((row & 7) << 4));
}

__device__ __forceinline__ void v2_mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}

__device__ __forceinline__ void v2_mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}

// Compile-time aligned/unaligned SMEM u32 load: Mode 0 = exact 4B aligned, Mode 1 = exact 2-mod-4, Mode 2 = runtime 2B aligned.
template <int AlignMode>
__device__ __forceinline__ uint32_t v2_load_u32(const uint8_t* base, int off) {
    if constexpr (AlignMode == 0) {
        return *reinterpret_cast<const uint32_t*>(base + off);
    } else if constexpr (AlignMode == 1) {
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(base + off - 2);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(base + off + 2);
        return __funnelshift_r(w0, w1, 16);
    } else {
        const int off4 = off & ~3;
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(base + off4);
        if ((off & 2) == 0) return w0;
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(base + off4 + 4);
        return __funnelshift_r(w0, w1, 16);
    }
}

template <int AlignMode>
__device__ __forceinline__ void v2_load_pair_u32(const uint8_t* base, int off, int tig, int lane, uint32_t& w0, uint32_t& w1) {
    if constexpr (AlignMode == 0) {
        w0 = *reinterpret_cast<const uint32_t*>(base + off + (tig << 2));
        w1 = *reinterpret_cast<const uint32_t*>(base + off + 16 + (tig << 2));
    } else if constexpr (AlignMode == 1) {
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(base + off - 2 + (tig << 2));
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(base + off + 14 + (tig << 2));
        uint32_t tail = 0;
        if (tig == 3) tail = *reinterpret_cast<const uint16_t*>(base + off + 30);
        const int next_lane = (lane & ~3) + ((tig + 1) & 3);
        const uint32_t n0 = __shfl_sync(0xffffffffu, (tig == 0) ? u1 : u0, next_lane);
        const uint32_t n1_shfl = __shfl_sync(0xffffffffu, u1, next_lane);
        w0 = __funnelshift_r(u0, n0, 16);
        w1 = __funnelshift_r(u1, (tig < 3) ? n1_shfl : tail, 16);
    } else {
        w0 = v2_load_u32<2>(base, off + (tig << 2));
        w1 = v2_load_u32<2>(base, off + 16 + (tig << 2));
    }
}

template <int WT, int MT, int NR>
__device__ __forceinline__ void v2_mma_step(const uint8_t* aq_ptr0, const float* am_st, int sl, int warp_rows,
                                            int warp_m, int group, uint32_t (&af)[4],
                                            const uint32_t (&b0)[NR], const uint32_t (&b1)[NR],
                                            const float (&bd0)[NR], const float (&bd1)[NR],
                                            const float (&bm0)[NR], const float (&bm1)[NR],
                                            float (&acc)[MT][NR][4]) {
    constexpr bool kHasMin = V2Traits<WT>::kHasMin;
    constexpr bool kPer16 = V2Traits<WT>::kPer16;
    constexpr int kMF = V2Traits<WT>::kMetaFloats;
    const int d_off = kHasMin ? ((sl >> 1) * 4 + (sl & 1)) : sl;
    const int s_off = d_off + 2;

    const int t0_warp = warp_m * (MT * 16);
    const float* am_ptr0 = am_st + (t0_warp + group) * kMF;

    // Exact IEEE-754 FMA cancellation of MAGIC (12582912.0f = 3*2^22, 2 mantissa bits; bd <= 19 mantissa bits ->
    // neg_m = -bd * MAGIC is 100% exact with zero rounding error). Cuts FP32 ops/MMA by 25-33% (16->12, 12->8).
    float neg_m0[kPer16 ? 1 : NR];
    float neg_m1[kPer16 ? 1 : NR];
    if constexpr (!kPer16) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            neg_m0[r] = bd0[r] * (-12582912.0f);
            neg_m1[r] = bd1[r] * (-12582912.0f);
        }
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0 && mt * 16 >= warp_rows) break;
        const float ad0 = am_ptr0[mt * (16 * kMF) + d_off];
        const float ad1 = am_ptr0[(mt * 16 + 8) * kMF + d_off];
        float s0 = 0.0f, s1 = 0.0f;
        if constexpr (kHasMin) {
            s0 = am_ptr0[mt * (16 * kMF) + s_off];
            s1 = am_ptr0[(mt * 16 + 8) * kMF + s_off];
        }
        uint32_t af_nxt[4];
        if constexpr (kPer16) {
            if (mt + 1 < MT && (mt + 1) * 16 < warp_rows) {
                ldsm4(af_nxt, aq_ptr0 + (mt + 1) * (16 * kV2BK));
            }
            // Batch 2 rows at a time (16 live int32 regs instead of 32) to keep Q6_K well under 255 regs
#pragma unroll
            for (int r0 = 0; r0 < NR; r0 += 2) {
                int id0[2][4], id1[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    v2_mma16(id0[j], af[0], af[1], b0[r0 + j]);
                    v2_mma16(id1[j], af[2], af[3], b1[r0 + j]);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = r0 + j;
                    acc[mt][r][0] = fmaf(ad0, fmaf(bm0[r], dotf(id1[j][0]), bd0[r] * dotf(id0[j][0])), acc[mt][r][0]);
                    acc[mt][r][1] = fmaf(ad0, fmaf(bm1[r], dotf(id1[j][1]), bd1[r] * dotf(id0[j][1])), acc[mt][r][1]);
                    acc[mt][r][2] = fmaf(ad1, fmaf(bm0[r], dotf(id1[j][2]), bd0[r] * dotf(id0[j][2])), acc[mt][r][2]);
                    acc[mt][r][3] = fmaf(ad1, fmaf(bm1[r], dotf(id1[j][3]), bd1[r] * dotf(id0[j][3])), acc[mt][r][3]);
                }
            }
        } else {
            int id[NR][4];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                v2_mma32(id[r], af, b0[r], b1[r]);
            }
            if (mt + 1 < MT && (mt + 1) * 16 < warp_rows) {
                ldsm4(af_nxt, aq_ptr0 + (mt + 1) * (16 * kV2BK));
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                float t0 = fmaf(bd0[r], __int_as_float(id[r][0]), neg_m0[r]);
                float t1 = fmaf(bd1[r], __int_as_float(id[r][1]), neg_m1[r]);
                float t2 = fmaf(bd0[r], __int_as_float(id[r][2]), neg_m0[r]);
                float t3 = fmaf(bd1[r], __int_as_float(id[r][3]), neg_m1[r]);
                if constexpr (kHasMin) {
                    t0 = fmaf(bm0[r], s0, t0);
                    t1 = fmaf(bm1[r], s0, t1);
                    t2 = fmaf(bm0[r], s1, t2);
                    t3 = fmaf(bm1[r], s1, t3);
                }
                acc[mt][r][0] = fmaf(ad0, t0, acc[mt][r][0]);
                acc[mt][r][1] = fmaf(ad0, t1, acc[mt][r][1]);
                acc[mt][r][2] = fmaf(ad1, t2, acc[mt][r][2]);
                acc[mt][r][3] = fmaf(ad1, t3, acc[mt][r][3]);
            }
        }
        if constexpr (MT > 1) {
            if (mt + 1 < MT) {
                af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
            }
        }
    }
}

template <int WT, int HALF, int SL, int MT, int NR, int AlignMode, bool PredecodeScales>
__device__ __forceinline__ void v2_sub_step(const uint8_t* aq_st, const float* am_st, const uint8_t* b_st,
                                            const int (&bp_off)[NR], const uint32_t (&kv)[4],
                                            const float* warp_sbd, int warp_rows,
                                            int warp_m, int group, int tig, int lane, int a_row, int a_col,
                                            int shfl_c0, int shfl_c1, float (&acc)[MT][NR][4]) {
    constexpr int kWarpRows = NR * 8;
    const uint8_t* aq_ptr0 = aq_st + v2_sw_a(warp_m * (MT * 16) + a_row, SL * 32 + a_col);
    uint32_t af[4];
    ldsm4(af, aq_ptr0);
    uint32_t b0[NR], b1[NR];
    float bd0[NR], bd1[NR], bm0[NR], bm1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int bpo = bp_off[r];
        if constexpr (WT == T_Q8_0) {
            const int sb_off = bpo + SL * 34;
            float bd_self = 0.0f;
            if constexpr (AlignMode == 0 && (SL & 1) == 1) {
                if constexpr (!PredecodeScales) bd_self = half_at(*reinterpret_cast<const uint16_t*>(b_st + sb_off));
                v2_load_pair_u32<0>(b_st, sb_off + 2, tig, lane, b0[r], b1[r]);
            } else if constexpr (AlignMode == 0 && (SL & 1) == 0) {
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(b_st + sb_off + (tig << 2));
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(b_st + sb_off + 16 + (tig << 2));
                if constexpr (!PredecodeScales) bd_self = half_at(u0);
                uint32_t tail = 0;
                if (tig == 3) tail = *reinterpret_cast<const uint16_t*>(b_st + sb_off + 32);
                const int next_lane = (lane & ~3) + ((tig + 1) & 3);
                const uint32_t n0 = __shfl_sync(0xffffffffu, (tig == 0) ? u1 : u0, next_lane);
                const uint32_t n1_shfl = __shfl_sync(0xffffffffu, u1, next_lane);
                b0[r] = __funnelshift_r(u0, n0, 16);
                b1[r] = __funnelshift_r(u1, (tig < 3) ? n1_shfl : tail, 16);
            } else {
                if constexpr (!PredecodeScales) bd_self = half_at(*reinterpret_cast<const uint16_t*>(b_st + sb_off));
                v2_load_pair_u32<2>(b_st, sb_off + 2, tig, lane, b0[r], b1[r]);
            }
            if constexpr (PredecodeScales) {
                const float2 bdv = *reinterpret_cast<const float2*>(warp_sbd + SL * kWarpRows + r * 8 + 2 * tig);
                bd0[r] = bdv.x;
                bd1[r] = bdv.y;
            } else {
                bd0[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c0);
                bd1[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c1);
            }
            bm0[r] = 0.0f; bm1[r] = 0.0f;
        } else if constexpr (WT == T_IQ4_NL) {
            const int sb_off = bpo + SL * 18;
            float bd_self;
            uint32_t q4;
            if constexpr (AlignMode == 0 && (SL & 1) == 1) {
                bd_self = half_at(*reinterpret_cast<const uint16_t*>(b_st + sb_off));
                q4 = v2_load_u32<0>(b_st, sb_off + 2 + (tig << 2));
            } else if constexpr (AlignMode == 0 && (SL & 1) == 0) {
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(b_st + sb_off + (tig << 2));
                bd_self = half_at(u0);
                uint32_t tail = 0;
                if (tig == 3) tail = *reinterpret_cast<const uint16_t*>(b_st + sb_off + 16);
                const uint32_t n0_shfl = __shfl_sync(0xffffffffu, u0, (lane & ~3) + ((tig + 1) & 3));
                q4 = __funnelshift_r(u0, (tig < 3) ? n0_shfl : tail, 16);
            } else {
                bd_self = half_at(*reinterpret_cast<const uint16_t*>(b_st + sb_off));
                q4 = v2_load_u32<2>(b_st, sb_off + 2 + (tig << 2));
            }
            table16(q4, kv, b0[r], b1[r]);
            bd0[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c0);
            bd1[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c1);
            bm0[r] = 0.0f; bm1[r] = 0.0f;
        }
    }
    v2_mma_step<WT, MT, NR>(aq_ptr0, am_st, SL, warp_rows, warp_m, group, af, b0, b1, bd0, bd1, bm0, bm1, acc);
}

template <int WT, int HALF, int MT, int NR, int AlignMode, bool PredecodeScales>
__device__ __forceinline__ void v2_compute_half(const uint8_t* aq_st, const float* am_st, const uint8_t* b_st,
                                                const int (&bp_off)[NR], int lane_bpo, float* warp_sbd,
                                                const uint32_t (&kv)[4], const uint32_t* s_grid, int warp_rows,
                                                int warp_m, int group, int tig, int lane, int a_row, int a_col,
                                                int shfl_c0, int shfl_c1, float (&acc)[MT][NR][4]) {
    (void) s_grid;
    (void) lane_bpo;
    (void) warp_sbd;
    constexpr int kWarpRows = NR * 8;
    if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
        // Pair-reused qs (50% fewer qs SMEM loads) + either per-warp SMEM pre-decoded scales (0 shfl_sync, -20 regs)
        // or hoisted d/m/scales in registers; qh hoisted once per half for Q5_K.
        constexpr int qs_base = (WT == T_Q4_K) ? 16 : 48;
        float* warp_sbm = PredecodeScales ? (warp_sbd + 4 * kWarpRows) : nullptr;
        float d_val[PredecodeScales ? 1 : NR];
        float m_val[PredecodeScales ? 1 : NR];
        uint32_t sc0[PredecodeScales ? 1 : NR];
        uint32_t sc1[PredecodeScales ? 1 : NR];
        uint32_t sc2[PredecodeScales ? 1 : NR];
        uint32_t wh0[NR], wh1[NR];
        if constexpr (PredecodeScales) {
            if (lane < kWarpRows) {
                const uint32_t dd = v2_load_u32<AlignMode>(b_st, lane_bpo);
                const float dv = half_at(dd);
                const float mv = half_at(dd >> 16);
                const uint32_t s0w = v2_load_u32<AlignMode>(b_st, lane_bpo + 4);
                const uint32_t s1w = v2_load_u32<AlignMode>(b_st, lane_bpo + 8);
                const uint32_t s2w = (HALF == 1) ? v2_load_u32<AlignMode>(b_st, lane_bpo + 12) : 0u;
#pragma unroll
                for (int sl = 0; sl < 4; ++sl) {
                    const int sh = sl << 3;
                    uint32_t sc_i, mn_i;
                    if constexpr (HALF == 0) {
                        sc_i = (s0w >> sh) & 63u;
                        mn_i = (s1w >> sh) & 63u;
                    } else {
                        const uint32_t s8 = (s2w >> sh) & 0xFFu;
                        sc_i = (s8 & 0xFu) | (((s0w >> (sh + 6)) & 3u) << 4);
                        mn_i = (s8 >> 4) | (((s1w >> (sh + 6)) & 3u) << 4);
                    }
                    warp_sbd[sl * kWarpRows + lane] = dv * (float) sc_i;
                    warp_sbm[sl * kWarpRows + lane] = -(mv * (float) mn_i);
                }
            }
            __syncwarp();
            if constexpr (WT == T_Q5_K) {
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    v2_load_pair_u32<AlignMode>(b_st, bp_off[r] + 16, tig, lane, wh0[r], wh1[r]);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int bpo = bp_off[r];
                const uint32_t dd = v2_load_u32<AlignMode>(b_st, bpo);
                d_val[r] = half_at(dd);
                m_val[r] = half_at(dd >> 16);
                sc0[r] = v2_load_u32<AlignMode>(b_st, bpo + 4);
                sc1[r] = v2_load_u32<AlignMode>(b_st, bpo + 8);
                sc2[r] = (HALF == 1) ? v2_load_u32<AlignMode>(b_st, bpo + 12) : 0u;
                if constexpr (WT == T_Q5_K) {
                    v2_load_pair_u32<AlignMode>(b_st, bpo + 16, tig, lane, wh0[r], wh1[r]);
                } else {
                    wh0[r] = 0; wh1[r] = 0;
                }
            }
        }
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int j64 = HALF * 2 + p;
            const int sl0 = p * 2;
            const int s0 = HALF * 4 + sl0;
            const int sh0 = sl0 << 3;
            const uint8_t* aq_ptr0 = aq_st + v2_sw_a(warp_m * (MT * 16) + a_row, sl0 * 32 + a_col);
            uint32_t af0[4];
            ldsm4(af0, aq_ptr0);
            uint32_t wl0[NR], wl1[NR];
            uint32_t b0[NR], b1[NR];
            float bd0[NR], bd1[NR], bm0[NR], bm1[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int bpo = bp_off[r];
                v2_load_pair_u32<AlignMode>(b_st, bpo + qs_base + (j64 << 5), tig, lane, wl0[r], wl1[r]);
                uint32_t v0 = wl0[r] & 0x0F0F0F0Fu;
                uint32_t v1 = wl1[r] & 0x0F0F0F0Fu;
                if constexpr (WT == T_Q5_K) {
                    v0 |= ((wh0[r] >> s0) & 0x01010101u) << 4;
                    v1 |= ((wh1[r] >> s0) & 0x01010101u) << 4;
                }
                b0[r] = v0; b1[r] = v1;
                if constexpr (PredecodeScales) {
                    const float2 bdv = *reinterpret_cast<const float2*>(warp_sbd + sl0 * kWarpRows + r * 8 + 2 * tig);
                    const float2 bmv = *reinterpret_cast<const float2*>(warp_sbm + sl0 * kWarpRows + r * 8 + 2 * tig);
                    bd0[r] = bdv.x; bd1[r] = bdv.y;
                    bm0[r] = bmv.x; bm1[r] = bmv.y;
                } else {
                    uint32_t sc_i, mn_i;
                    if constexpr (HALF == 0) {
                        sc_i = (sc0[r] >> sh0) & 63u;
                        mn_i = (sc1[r] >> sh0) & 63u;
                    } else {
                        const uint32_t s8 = (sc2[r] >> sh0) & 0xFFu;
                        sc_i = (s8 & 0xFu) | (((sc0[r] >> (sh0 + 6)) & 3u) << 4);
                        mn_i = (s8 >> 4) | (((sc1[r] >> (sh0 + 6)) & 3u) << 4);
                    }
                    const float bd_self = d_val[r] * (float) sc_i;
                    const float bm_self = -(m_val[r] * (float) mn_i);
                    bd0[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c0);
                    bd1[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c1);
                    bm0[r] = __shfl_sync(0xffffffffu, bm_self, shfl_c0);
                    bm1[r] = __shfl_sync(0xffffffffu, bm_self, shfl_c1);
                }
            }
            v2_mma_step<WT, MT, NR>(aq_ptr0, am_st, sl0, warp_rows, warp_m, group, af0, b0, b1, bd0, bd1, bm0, bm1, acc);
            const int sl1 = sl0 + 1;
            const int s1 = s0 + 1;
            const int sh1 = sl1 << 3;
            const uint8_t* aq_ptr1 = aq_st + v2_sw_a(warp_m * (MT * 16) + a_row, sl1 * 32 + a_col);
            uint32_t af1[4];
            ldsm4(af1, aq_ptr1);
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                uint32_t v0 = (wl0[r] >> 4) & 0x0F0F0F0Fu;
                uint32_t v1 = (wl1[r] >> 4) & 0x0F0F0F0Fu;
                if constexpr (WT == T_Q5_K) {
                    v0 |= ((wh0[r] >> s1) & 0x01010101u) << 4;
                    v1 |= ((wh1[r] >> s1) & 0x01010101u) << 4;
                }
                b0[r] = v0; b1[r] = v1;
                if constexpr (PredecodeScales) {
                    const float2 bdv = *reinterpret_cast<const float2*>(warp_sbd + sl1 * kWarpRows + r * 8 + 2 * tig);
                    const float2 bmv = *reinterpret_cast<const float2*>(warp_sbm + sl1 * kWarpRows + r * 8 + 2 * tig);
                    bd0[r] = bdv.x; bd1[r] = bdv.y;
                    bm0[r] = bmv.x; bm1[r] = bmv.y;
                } else {
                    uint32_t sc_i, mn_i;
                    if constexpr (HALF == 0) {
                        sc_i = (sc0[r] >> sh1) & 63u;
                        mn_i = (sc1[r] >> sh1) & 63u;
                    } else {
                        const uint32_t s8 = (sc2[r] >> sh1) & 0xFFu;
                        sc_i = (s8 & 0xFu) | (((sc0[r] >> (sh1 + 6)) & 3u) << 4);
                        mn_i = (s8 >> 4) | (((sc1[r] >> (sh1 + 6)) & 3u) << 4);
                    }
                    const float bd_self = d_val[r] * (float) sc_i;
                    const float bm_self = -(m_val[r] * (float) mn_i);
                    bd0[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c0);
                    bd1[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c1);
                    bm0[r] = __shfl_sync(0xffffffffu, bm_self, shfl_c0);
                    bm1[r] = __shfl_sync(0xffffffffu, bm_self, shfl_c1);
                }
            }
            v2_mma_step<WT, MT, NR>(aq_ptr1, am_st, sl1, warp_rows, warp_m, group, af1, b0, b1, bd0, bd1, bm0, bm1, acc);
        }
    } else if constexpr (WT == T_Q6_K) {
        // Hoisted d, scales, qh + shfl-coalesced odd-kb loads + low register pressure
        float d_val[NR];
        uint32_t sc_lo[NR], sc_hi[NR];
        uint32_t wh0[NR], wh1[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int bpo = bp_off[r];
            d_val[r] = half_at(*reinterpret_cast<const uint16_t*>(b_st + bpo + 208));
            sc_lo[r] = v2_load_u32<AlignMode>(b_st, bpo + 192 + HALF * 8);
            sc_hi[r] = v2_load_u32<AlignMode>(b_st, bpo + 196 + HALF * 8);
            v2_load_pair_u32<AlignMode>(b_st, bpo + 128 + 32 * HALF, tig, lane, wh0[r], wh1[r]);
        }
#pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sh4 = (sl >> 1) << 2;
            const int sh2 = sl << 1;
            const int sc_sh = (sl & 1) << 4;
            const uint8_t* aq_ptr0 = aq_st + v2_sw_a(warp_m * (MT * 16) + a_row, sl * 32 + a_col);
            uint32_t af[4];
            ldsm4(af, aq_ptr0);
            uint32_t b0[NR], b1[NR];
            float bd0[NR], bd1[NR], bm0[NR], bm1[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                uint32_t wl0, wl1;
                v2_load_pair_u32<AlignMode>(b_st, bp_off[r] + 64 * HALF + ((sl & 1) << 5), tig, lane, wl0, wl1);
                const uint32_t a0 = ((wl0 >> sh4) & 0x0F0F0F0Fu) | (((wh0[r] >> sh2) & 0x03030303u) << 4);
                const uint32_t a1 = ((wl1 >> sh4) & 0x0F0F0F0Fu) | (((wh1[r] >> sh2) & 0x03030303u) << 4);
                b0[r] = __vsub4(a0, 0x20202020u);
                b1[r] = __vsub4(a1, 0x20202020u);
                const uint32_t scw = (sl < 2) ? sc_lo[r] : sc_hi[r];
                const float bs0_self = d_val[r] * (float) (int8_t) (uint8_t) ((scw >> sc_sh) & 0xFFu);
                const float bs1_self = d_val[r] * (float) (int8_t) (uint8_t) ((scw >> (sc_sh + 8)) & 0xFFu);
                bd0[r] = __shfl_sync(0xffffffffu, bs0_self, shfl_c0);
                bd1[r] = __shfl_sync(0xffffffffu, bs0_self, shfl_c1);
                bm0[r] = __shfl_sync(0xffffffffu, bs1_self, shfl_c0);
                bm1[r] = __shfl_sync(0xffffffffu, bs1_self, shfl_c1);
            }
            v2_mma_step<WT, MT, NR>(aq_ptr0, am_st, sl, warp_rows, warp_m, group, af, b0, b1, bd0, bd1, bm0, bm1, acc);
        }
    } else if constexpr (WT == T_IQ4_XS) {
        float d_val[PredecodeScales ? 1 : NR];
        uint32_t sh_val[PredecodeScales ? 1 : NR];
        uint32_t sl_val[PredecodeScales ? 1 : NR];
        if constexpr (PredecodeScales) {
            if (lane < kWarpRows) {
                const uint32_t hdr = v2_load_u32<AlignMode>(b_st, lane_bpo);
                const float dv = half_at(hdr);
                const uint32_t shv = hdr >> 16;
                const uint32_t slv = v2_load_u32<AlignMode>(b_st, lane_bpo + 4);
#pragma unroll
                for (int sl = 0; sl < 4; ++sl) {
                    const int S = HALF * 4 + sl;
                    const uint32_t ls = ((slv >> (4 * S)) & 15u) | (((shv >> (2 * S)) & 3u) << 4);
                    warp_sbd[sl * kWarpRows + lane] = dv * (float) ((int) ls - 32);
                }
            }
            __syncwarp();
        } else {
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int bpo = bp_off[r];
                const uint32_t hdr = v2_load_u32<AlignMode>(b_st, bpo);
                d_val[r] = half_at(hdr);
                sh_val[r] = hdr >> 16;
                sl_val[r] = v2_load_u32<AlignMode>(b_st, bpo + 4);
            }
        }
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int S = HALF * 4 + sl;
            const uint8_t* aq_ptr0 = aq_st + v2_sw_a(warp_m * (MT * 16) + a_row, sl * 32 + a_col);
            uint32_t af[4];
            ldsm4(af, aq_ptr0);
            uint32_t b0[NR], b1[NR];
            float bd0[NR], bd1[NR], bm0[NR], bm1[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const uint32_t q4 = v2_load_u32<AlignMode>(b_st, bp_off[r] + 8 + 16 * S + (tig << 2));
                table16(q4, kv, b0[r], b1[r]);
                if constexpr (PredecodeScales) {
                    const float2 bdv = *reinterpret_cast<const float2*>(warp_sbd + sl * kWarpRows + r * 8 + 2 * tig);
                    bd0[r] = bdv.x; bd1[r] = bdv.y;
                } else {
                    const uint32_t ls = ((sl_val[r] >> (4 * S)) & 15u) | (((sh_val[r] >> (2 * S)) & 3u) << 4);
                    const float bd_self = d_val[r] * (float) ((int) ls - 32);
                    bd0[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c0);
                    bd1[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c1);
                }
                bm0[r] = 0.0f; bm1[r] = 0.0f;
            }
            v2_mma_step<WT, MT, NR>(aq_ptr0, am_st, sl, warp_rows, warp_m, group, af, b0, b1, bd0, bd1, bm0, bm1, acc);
        }
    } else if constexpr (WT == T_IQ3_S) {
        // Hoisted d, qh[HALF*4..HALF*4+3], and scales[HALF*2..HALF*2+1] once per half; SMEM iq3s_grid[512] lookup.
        float d_val[NR];
        uint32_t qh_val[NR], sc_val[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int bpo = bp_off[r];
            d_val[r] = half_at(*reinterpret_cast<const uint16_t*>(b_st + bpo));
            const int qh_off = bpo + 66 + HALF * 4;
            qh_val[r] = (uint32_t) (*reinterpret_cast<const uint16_t*>(b_st + qh_off)) |
                        ((uint32_t) (*reinterpret_cast<const uint16_t*>(b_st + qh_off + 2)) << 16);
            const int sc_off = bpo + 106 + HALF * 2;
            sc_val[r] = (uint32_t) (*reinterpret_cast<const uint16_t*>(b_st + sc_off));
        }
        const int sg_byte_off = tig >> 1;
        const int sg_nib_sh = (tig & 1) << 2;
#pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int S = HALF * 4 + sl;
            const uint8_t* aq_ptr0 = aq_st + v2_sw_a(warp_m * (MT * 16) + a_row, sl * 32 + a_col);
            uint32_t af[4];
            ldsm4(af, aq_ptr0);
            uint32_t b0[NR], b1[NR];
            float bd0[NR], bd1[NR], bm0[NR], bm1[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int bpo = bp_off[r];
                const uint32_t qh_s = (qh_val[r] >> (sl << 3)) & 0xFFu;
                const uint32_t idx0 = (uint32_t) b_st[bpo + 2 + (S << 3) + tig] | (((qh_s >> tig) & 1u) << 8);
                const uint32_t idx1 = (uint32_t) b_st[bpo + 6 + (S << 3) + tig] | (((qh_s >> (4 + tig)) & 1u) << 8);
                const uint32_t g0 = s_grid[idx0];
                const uint32_t g1 = s_grid[idx1];
                const uint32_t s_lo = ((uint32_t) b_st[bpo + 74 + (S << 2) + sg_byte_off] >> sg_nib_sh) & 0xFu;
                const uint32_t s_hi = ((uint32_t) b_st[bpo + 76 + (S << 2) + sg_byte_off] >> sg_nib_sh) & 0xFu;
                const uint32_t s_pair = (s_lo | (s_hi << 4)) * 0x01010101u;
                signed8(g0, g1, s_pair, b0[r], b1[r]);
                const uint32_t ls = (sc_val[r] >> (sl << 2)) & 0xFu;
                const float bd_self = d_val[r] * (float) (1u + (ls << 1));
                bd0[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c0);
                bd1[r] = __shfl_sync(0xffffffffu, bd_self, shfl_c1);
                bm0[r] = 0.0f; bm1[r] = 0.0f;
            }
            v2_mma_step<WT, MT, NR>(aq_ptr0, am_st, sl, warp_rows, warp_m, group, af, b0, b1, bd0, bd1, bm0, bm1, acc);
        }
    } else {
        if constexpr (WT == T_Q8_0 && PredecodeScales) {
            if (lane < kWarpRows) {
#pragma unroll
                for (int sl = 0; sl < 4; ++sl) {
                    warp_sbd[sl * kWarpRows + lane] = half_at(*reinterpret_cast<const uint16_t*>(b_st + lane_bpo + sl * 34));
                }
            }
            __syncwarp();
        }
        v2_sub_step<WT, HALF, 0, MT, NR, AlignMode, PredecodeScales>(aq_st, am_st, b_st, bp_off, kv, warp_sbd, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        v2_sub_step<WT, HALF, 1, MT, NR, AlignMode, PredecodeScales>(aq_st, am_st, b_st, bp_off, kv, warp_sbd, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        v2_sub_step<WT, HALF, 2, MT, NR, AlignMode, PredecodeScales>(aq_st, am_st, b_st, bp_off, kv, warp_sbd, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        v2_sub_step<WT, HALF, 3, MT, NR, AlignMode, PredecodeScales>(aq_st, am_st, b_st, bp_off, kv, warp_sbd, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
    }
}

template <int WT, int HALF, int MT, int NR, bool PredecodeScales>
__device__ __forceinline__ void v2_dispatch_half(bool align4_ok, int kb_idx, int warp_rows,
                                                 const uint8_t* aq_p, const float* am_p, const uint8_t* b_p,
                                                 const int (&bp_off)[NR], int lane_bpo, float* warp_sbd,
                                                 const uint32_t (&kv)[4], const uint32_t* s_grid,
                                                 int warp_m, int group, int tig, int lane, int a_row, int a_col,
                                                 int shfl_c0, int shfl_c1, float (&acc)[MT][NR][4]) {
    if constexpr (WT == T_Q6_K) {
        if (align4_ok && ((kb_idx & 1) == 0)) {
            v2_compute_half<WT, HALF, MT, NR, 0, PredecodeScales>(aq_p, am_p, b_p, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        } else if (align4_ok) {
            v2_compute_half<WT, HALF, MT, NR, 1, PredecodeScales>(aq_p, am_p, b_p, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        } else {
            v2_compute_half<WT, HALF, MT, NR, 2, PredecodeScales>(aq_p, am_p, b_p, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        }
    } else if constexpr (WT == T_IQ3_S) {
        (void) align4_ok;
        (void) kb_idx;
        v2_compute_half<WT, HALF, MT, NR, 2, PredecodeScales>(aq_p, am_p, b_p, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
    } else {
        (void) kb_idx;
        if (align4_ok) {
            v2_compute_half<WT, HALF, MT, NR, 0, PredecodeScales>(aq_p, am_p, b_p, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        } else {
            v2_compute_half<WT, HALF, MT, NR, 2, PredecodeScales>(aq_p, am_p, b_p, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_rows, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
        }
    }
}
#endif

template <int WT, bool GU, int BT, int BN, int NT, int NST_A, int NST_B, int MIN_BLK, int N_EMBD, int N_FF, bool CompactB = false>
__global__ void __launch_bounds__(NT, MIN_BLK)
native_v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                 const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(V2Traits<WT>::kSupported, "v2 format must be supported");
    static_assert(BT == 64 || BT == 128, "BT is 64 or 128");
    static_assert(BN == 64 || BN == 128, "BN is 64 or 128");
    constexpr int WM = BT / 64;                           // 1 for BT=64, 2 for BT=128
    constexpr int WN = (NT / 32) / WM;                    // 4 for 64x128 (128T) and 128x128 (256T)
    constexpr int MT = 4;                                 // 4 * 16 = 64 tokens per warp
    constexpr int NR = (BN / WN) / 8;                     // 4 for BN=128, WN=4
    constexpr int K_DIM = GU ? N_EMBD : N_FF;
    constexpr int NFB = (GU ? 2 * N_FF : N_EMBD) / BN;
    constexpr int ACT_LD = (K_DIM / 64) * AB;
    constexpr int kBK_W = V2Traits<WT>::kBK_W;
    constexpr int kWBytes = V2Traits<WT>::kWBytes;
    constexpr int kChunks = v2_b_chunks<WT, CompactB>();
    constexpr int kStride = v2_b_stride<WT, CompactB>();
    constexpr bool kHasMin = V2Traits<WT>::kHasMin;
    constexpr int kMF = V2Traits<WT>::kMetaFloats;
    constexpr bool kPredecodeScales = v2_use_predecode_scales<WT, BT, BN, CompactB>();
    constexpr int kWarpRows = NR * 8;
    static_assert(K_DIM % kBK_W == 0, "K_DIM must be a multiple of weight super-block");
    static_assert((GU ? 2 * N_FF : N_EMBD) % BN == 0, "output dim must be a multiple of BN");

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int ntiles = t1 - t0;
    if (ntiles <= 0) return;

    constexpr size_t kAQStage = (size_t) BT * kV2BK;
    constexpr size_t kAMStage = (size_t) BT * kMF * 4;
    constexpr size_t kBStage = (size_t) BN * kStride;
    constexpr size_t kSrowBytes = ((size_t) BT * 4 + 15) / 16 * 16;
    constexpr size_t kGridBytes = (WT == T_IQ3_S) ? (512 * 4) : 0;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* am_base = reinterpret_cast<float*>(aq_base + NST_A * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(am_base) + NST_A * kAMStage;
    int* srow = reinterpret_cast<int*>(b_base + NST_B * kBStage);
    uint32_t* s_grid = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(srow) + kSrowBytes);
    float* s_scales = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_grid) + kGridBytes);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / WN;
    const int warp_n = warp % WN;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;
    float* warp_sbd = kPredecodeScales ? (s_scales + warp * (4 * kWarpRows * (kHasMin ? 2 : 1))) : nullptr;

    if constexpr (WT == T_IQ3_S) {
#pragma unroll
        for (int i = tid; i < 512; i += NT) s_grid[i] = iq3s_grid[i];
    }

    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }

    const int b_sub8 = tid & 7;
    const int b_row0 = tid >> 3;
    constexpr int kBRowStep = NT >> 3;  // 16 rows/iter for NT=128, 32 rows/iter for NT=256 (always even!)
    const size_t b_rp_step = GU ? (size_t) (kBRowStep >> 1) * geo.gu_row : (size_t) kBRowStep * geo.d_row;

    // Persistent CTA work loop: eliminates ~88% dead CTA launches and guarantees exact ±1 load balance for BT=128.
    int cur_ti = t0;
    int cur_valid = -1;
    int2 cur_tl = make_int2(0, 0);
    bool first_item = true;
    for (int item = (int) blockIdx.x; ; item += (int) gridDim.x) {
        const int want_vt = item / NFB;
        const int fb = item - want_vt * NFB;
        int2 tl;
        if constexpr (BT > kTileRows) {
            while (cur_valid < want_vt && cur_ti < t1) {
                const int2 cand = tb.tiles[cur_ti++];
                if ((cand.y - tb.off[cand.x]) % BT != 0) continue;
                ++cur_valid;
                cur_tl = cand;
            }
            if (cur_valid < want_vt) break;
            tl = cur_tl;
        } else {
            if (want_vt >= ntiles) break;
            tl = tb.tiles[t0 + want_vt];
        }
        const int e = tl.x, row0 = tl.y;
        const int nrows = min(BT, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;

        if (!first_item) __syncthreads();
        first_item = false;

        if (tid < BT) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        __syncthreads();

        int row_shift[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int rl = warp_n * kWarpRows + r * 8 + group;
            const uint8_t* rp = GU
                ? blob + ((rl & 1) ? geo.up_off : 0) + (size_t) (fb * (BN / 2) + (rl >> 1)) * geo.gu_row
                : blob + geo.down_off + (size_t) (fb * BN + rl) * geo.d_row;
            row_shift[r] = (int) ((uintptr_t) rp & 15u);
        }
        int lane_row_shift = 0;
        if constexpr (kPredecodeScales) {
            if (lane < kWarpRows) {
                const int rl = warp_n * kWarpRows + lane;
                const uint8_t* rp = GU
                    ? blob + ((rl & 1) ? geo.up_off : 0) + (size_t) (fb * (BN / 2) + (rl >> 1)) * geo.gu_row
                    : blob + geo.down_off + (size_t) (fb * BN + rl) * geo.d_row;
                lane_row_shift = (int) ((uintptr_t) rp & 15u);
            }
        }

        const bool align4_ok = (((uintptr_t) blob | (GU ? (geo.gu_row | geo.up_off) : (geo.d_row | geo.down_off))) & 3u) == 0u;

        auto load_a = [&](int ast, int kt) {
            uint8_t* aq_st = aq_base + (size_t) ast * kAQStage;
            uint8_t* am_st = reinterpret_cast<uint8_t*>(am_base) + (size_t) ast * kAMStage;
            const size_t k_off = (size_t) (2 * kt) * AB;
            constexpr int kCodeIters = (BT * 8) / NT;
#pragma unroll
            for (int i = 0; i < kCodeIters; ++i) {
                const int q = tid + i * NT;
                const int r = q >> 3, c8 = q & 7;
                if (r < nrows) {
                    const uint8_t* src_p = act + (size_t) srow[r] * ACT_LD + k_off + (size_t) (c8 >> 2) * AB + (c8 & 3) * 16;
                    cp16(aq_st + v2_sw_a(r, c8 * 16), src_p);
                }
            }
            if constexpr (BT * 2 == NT) {
                const int r = tid >> 1, h = tid & 1;
                if (r < nrows) {
                    const uint8_t* src_p = act + (size_t) srow[r] * ACT_LD + k_off + (size_t) h * AB + 64;
                    if constexpr (kHasMin) cp16(am_st + (r * 2 + h) * 16, src_p);
                    else cp8(am_st + (r * 2 + h) * 8, src_p);
                }
            } else if (tid < BT * 2) {
                const int r = tid >> 1, h = tid & 1;
                if (r < nrows) {
                    const uint8_t* src_p = act + (size_t) srow[r] * ACT_LD + k_off + (size_t) h * AB + 64;
                    if constexpr (kHasMin) cp16(am_st + (r * 2 + h) * 16, src_p);
                    else cp8(am_st + (r * 2 + h) * 8, src_p);
                }
            }
        };

        const uint8_t* b_rp0 = GU
            ? blob + ((b_row0 & 1) ? geo.up_off : 0) + (size_t) (fb * (BN / 2) + (b_row0 >> 1)) * geo.gu_row
            : blob + geo.down_off + (size_t) (fb * BN + b_row0) * geo.d_row;

        auto load_b = [&](int bst, int kb_idx) {
            uint8_t* dst_r = b_base + (size_t) bst * kBStage + (size_t) b_row0 * kStride;
            const uint8_t* src_p = b_rp0 + (size_t) kb_idx * kWBytes;
            constexpr int kBIters = BN / kBRowStep;
#pragma unroll 1
            for (int bi = 0; bi < kBIters; ++bi) {
                const uint8_t* base_p = (const uint8_t*) ((uintptr_t) src_p & ~(uintptr_t) 15);
                const uint8_t* end_p = src_p + kWBytes;
                if constexpr (kChunks <= 8) {
                    if (b_sub8 < kChunks) {
                        const uint8_t* cs = base_p + b_sub8 * 16;
                        if (cs < end_p) cp16(dst_r + b_sub8 * 16, cs);
                    }
                } else {
                    // First 8 chunks (128 B) are always in-bounds for kWBytes >= 136 -> branchless 128B-coalesced cp.async
                    cp16(dst_r + b_sub8 * 16, base_p + b_sub8 * 16);
                    if (b_sub8 < kChunks - 8) {
                        const uint8_t* cs = base_p + (b_sub8 + 8) * 16;
                        if (cs < end_p) cp16(dst_r + (b_sub8 + 8) * 16, cs);
                    }
                }
                src_p += b_rp_step;
                dst_r += (size_t) kBRowStep * kStride;
            }
        };

        float acc[MT][NR][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < NR; ++r)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mt][r][q] = 0.0f;

        const int warp_rows = nrows - warp_m * (MT * 16);
        const bool warp_active = warp_rows > 0;

        if constexpr (kBK_W == 256) {
            constexpr int nkb = K_DIM / 256;
            const uint8_t* aq0 = aq_base;
            const uint8_t* aq1 = (NST_A >= 2) ? (aq_base + kAQStage) : aq_base;
            const float* am0 = am_base;
            const float* am1 = (NST_A >= 2) ? reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(am_base) + kAMStage) : am_base;
            if constexpr (NST_A == 1 && NST_B >= 2) {
                load_a(0, 0);
                load_b(0, 0);
                cp_commit();
                for (int kb = 0; kb < nkb; ++kb) {
                    const int bst = kb & 1;
                    const bool has_next = (kb + 1 < nkb);
                    const uint8_t* b_cur = b_base + (size_t) bst * kBStage;
                    cp_wait<0>();
                    __syncthreads();

                    int bp_off[NR];
                    const int k_sh = (int) (((uint32_t) kb * (uint32_t) kWBytes) & 15u);
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const int rl = warp_n * kWarpRows + r * 8 + group;
                        bp_off[r] = rl * kStride + ((row_shift[r] + k_sh) & 15);
                    }
                    const int lane_bpo = (warp_n * kWarpRows + lane) * kStride + ((lane_row_shift + k_sh) & 15);
                    if (warp_active) v2_dispatch_half<WT, 0, MT, NR, kPredecodeScales>(align4_ok, kb, warp_rows, aq0, am0, b_cur, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
                    __syncthreads();

                    load_a(0, 2 * kb + 1);
                    cp_commit();
                    if (has_next) {
                        load_b(bst ^ 1, kb + 1);
                        cp_commit();
                        cp_wait<1>();
                    } else {
                        cp_wait<0>();
                    }
                    __syncthreads();

                    if (warp_active) v2_dispatch_half<WT, 1, MT, NR, kPredecodeScales>(align4_ok, kb, warp_rows, aq0, am0, b_cur, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
                    if (has_next) {
                        __syncthreads();
                        load_a(0, 2 * kb + 2);
                        cp_commit();
                    }
                }
            } else if constexpr (NST_B >= 2) {
                // 2-barrier full-overlap pipeline: A1 overlaps Half 0, B_{kb+1} overlaps BOTH Half 0 & Half 1, A0_{kb+1} overlaps Half 1.
                load_a(0, 0);
                load_b(0, 0);
                cp_commit();
                for (int kb = 0; kb < nkb; ++kb) {
                    const int bst = kb & 1;
                    const bool has_next = (kb + 1 < nkb);
                    const uint8_t* b_cur = b_base + (size_t) bst * kBStage;
                    cp_wait<0>();
                    __syncthreads();

                    load_a(1, 2 * kb + 1);
                    cp_commit();
                    if (has_next) {
                        load_b(bst ^ 1, kb + 1);
                        cp_commit();
                    }

                    int bp_off[NR];
                    const int k_sh = (int) (((uint32_t) kb * (uint32_t) kWBytes) & 15u);
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const int rl = warp_n * kWarpRows + r * 8 + group;
                        bp_off[r] = rl * kStride + ((row_shift[r] + k_sh) & 15);
                    }
                    const int lane_bpo = (warp_n * kWarpRows + lane) * kStride + ((lane_row_shift + k_sh) & 15);
                    if (warp_active) v2_dispatch_half<WT, 0, MT, NR, kPredecodeScales>(align4_ok, kb, warp_rows, aq0, am0, b_cur, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);

                    if (has_next) cp_wait<1>();
                    else cp_wait<0>();
                    __syncthreads();

                    if (has_next) {
                        load_a(0, 2 * kb + 2);
                        cp_commit();
                    }
                    if (warp_active) v2_dispatch_half<WT, 1, MT, NR, kPredecodeScales>(align4_ok, kb, warp_rows, aq1, am1, b_cur, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
                }
            } else {
                load_a(0, 0);
                load_b(0, 0);
                cp_commit();
                for (int kb = 0; kb < nkb; ++kb) {
                    const bool has_next = (kb + 1 < nkb);
                    load_a(1, 2 * kb + 1);
                    cp_commit();
                    cp_wait<1>();
                    __syncthreads();

                    int bp_off[NR];
                    const int k_sh = (int) (((uint32_t) kb * (uint32_t) kWBytes) & 15u);
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const int rl = warp_n * kWarpRows + r * 8 + group;
                        bp_off[r] = rl * kStride + ((row_shift[r] + k_sh) & 15);
                    }
                    const int lane_bpo = (warp_n * kWarpRows + lane) * kStride + ((lane_row_shift + k_sh) & 15);
                    if (warp_active) v2_dispatch_half<WT, 0, MT, NR, kPredecodeScales>(align4_ok, kb, warp_rows, aq0, am0, b_base, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);

                    cp_wait<0>();
                    __syncthreads();
                    if (has_next) {
                        load_a(0, 2 * kb + 2);
                        cp_commit();
                    }

                    if (warp_active) v2_dispatch_half<WT, 1, MT, NR, kPredecodeScales>(align4_ok, kb, warp_rows, aq1, am1, b_base, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);

                    if (has_next) {
                        __syncthreads();
                        load_b(0, kb + 1);
                        cp_commit();
                    }
                }
            }
        } else {
            // kBK_W == 128 (Q8_0, IQ4_NL)
            constexpr int nkt = K_DIM / 128;
            if constexpr (NST_A == 1 && NST_B >= 2) {
                load_a(0, 0);
                load_b(0, 0);
                cp_commit();
                for (int kt = 0; kt < nkt; ++kt) {
                    const int bst = kt & 1;
                    const bool has_next = (kt + 1 < nkt);
                    cp_wait<0>();
                    __syncthreads();

                    if (has_next) {
                        load_b(bst ^ 1, kt + 1);
                        cp_commit();
                    }
                    if (warp_active) {
                        int bp_off[NR];
                        const int k_sh = (int) (((uint32_t) kt * (uint32_t) kWBytes) & 15u);
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const int rl = warp_n * kWarpRows + r * 8 + group;
                            bp_off[r] = rl * kStride + ((row_shift[r] + k_sh) & 15);
                        }
                        const int lane_bpo = (warp_n * kWarpRows + lane) * kStride + ((lane_row_shift + k_sh) & 15);
                        const uint8_t* b_cur = b_base + (size_t) bst * kBStage;
                        v2_dispatch_half<WT, 0, MT, NR, kPredecodeScales>(align4_ok, kt, warp_rows, aq_base, am_base, b_cur, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
                    }
                    if (has_next) {
                        __syncthreads();
                        load_a(0, kt + 1);
                        cp_commit();
                    }
                }
            } else if constexpr (NST_B >= 2) {
                // 1-barrier full-overlap pipeline for kBK_W == 128 (A_{kt+1} + B_{kt+1} overlap compute of kt).
                load_a(0, 0);
                load_b(0, 0);
                cp_commit();
                for (int kt = 0; kt < nkt; ++kt) {
                    const int st = kt & 1;
                    const bool has_next = (kt + 1 < nkt);
                    cp_wait<0>();
                    __syncthreads();

                    if (has_next) {
                        load_a(st ^ 1, kt + 1);
                        load_b(st ^ 1, kt + 1);
                        cp_commit();
                    }
                    if (warp_active) {
                        int bp_off[NR];
                        const int k_sh = (int) (((uint32_t) kt * (uint32_t) kWBytes) & 15u);
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const int rl = warp_n * kWarpRows + r * 8 + group;
                            bp_off[r] = rl * kStride + ((row_shift[r] + k_sh) & 15);
                        }
                        const int lane_bpo = (warp_n * kWarpRows + lane) * kStride + ((lane_row_shift + k_sh) & 15);
                        const uint8_t* aq_cur = aq_base + (size_t) st * kAQStage;
                        const float* am_cur = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(am_base) + (size_t) st * kAMStage);
                        const uint8_t* b_cur = b_base + (size_t) st * kBStage;
                        v2_dispatch_half<WT, 0, MT, NR, kPredecodeScales>(align4_ok, kt, warp_rows, aq_cur, am_cur, b_cur, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
                    }
                }
            } else {
                load_a(0, 0);
                load_b(0, 0);
                cp_commit();
                for (int kt = 0; kt < nkt; ++kt) {
                    const int ast = kt & 1;
                    const bool has_next = (kt + 1 < nkt);
                    if (has_next) {
                        load_a(ast ^ 1, kt + 1);
                        cp_commit();
                        cp_wait<1>();
                    } else {
                        cp_wait<0>();
                    }
                    __syncthreads();

                    if (warp_active) {
                        int bp_off[NR];
                        const int k_sh = (int) (((uint32_t) kt * (uint32_t) kWBytes) & 15u);
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const int rl = warp_n * kWarpRows + r * 8 + group;
                            bp_off[r] = rl * kStride + ((row_shift[r] + k_sh) & 15);
                        }
                        const int lane_bpo = (warp_n * kWarpRows + lane) * kStride + ((lane_row_shift + k_sh) & 15);
                        const uint8_t* aq_cur = aq_base + (size_t) ast * kAQStage;
                        const float* am_cur = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(am_base) + (size_t) ast * kAMStage);
                        v2_dispatch_half<WT, 0, MT, NR, kPredecodeScales>(align4_ok, kt, warp_rows, aq_cur, am_cur, b_base, bp_off, lane_bpo, warp_sbd, kv, s_grid, warp_m, group, tig, lane, a_row, a_col, shfl_c0, shfl_c1, acc);
                    }
                    if (has_next) {
                        __syncthreads();
                        load_b(0, kt + 1);
                        cp_commit();
                    }
                }
            }
        }

        if constexpr (GU) {
            // Reuse smem as h_smem[BT][BN / 2]: SwiGLU in registers -> store -> quant32 per 8 lanes
            __syncthreads();
            float* h_smem = reinterpret_cast<float*>(smem);
            constexpr int kFeat = BN / 2;  // 32 for BN=64, 64 for BN=128
            if (warp_active) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ta = warp_m * (MT * 16) + mt * 16 + group;
                    const int tb = ta + 8;
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const int fl = warp_n * (NR * 4) + r * 4 + tig;
                        if (ta < nrows) {
                            const float gt = acc[mt][r][0], up = acc[mt][r][1];
                            const float hv = gt / (1.0f + __expf(-gt)) * up;
                            h_smem[ta * kFeat + fl] = isfinite(hv) ? hv : 0.0f;
                        }
                        if (tb < nrows) {
                            const float gt = acc[mt][r][2], up = acc[mt][r][3];
                            const float hv = gt / (1.0f + __expf(-gt)) * up;
                            h_smem[tb * kFeat + fl] = isfinite(hv) ? hv : 0.0f;
                        }
                    }
                }
            }
            __syncthreads();
            // 8 consecutive lanes quantize one 32-feature block (4 floats/lane) -> coalesced 32B stores
            const int sub = tid & 7;
            constexpr int kBlocksPerRow = kFeat / 32;  // 1 for BN=64, 2 for BN=128
            constexpr int kBlkStride = NT >> 3;        // 16 for NT=128, 32 for NT=256
            for (int blk = tid >> 3; blk < BT * kBlocksPerRow; blk += kBlkStride) {
                const int r = (kBlocksPerRow == 1) ? blk : (blk >> 1);
                const int hh_local = (kBlocksPerRow == 1) ? 0 : (blk & 1);
                const bool valid = (r < nrows);
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (valid) v = *reinterpret_cast<const float4*>(h_smem + r * kFeat + hh_local * 32 + sub * 4);
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                const float inv = (am > 0.0f && isfinite(am)) ? 127.0f / am : 0.0f;
                const int q0 = __float2int_rn(v.x * inv);
                const int q1 = __float2int_rn(v.y * inv);
                const int q2 = __float2int_rn(v.z * inv);
                const int q3 = __float2int_rn(v.w * inv);
                int cs = (q0 + q1) + (q2 + q3);
                cs += __shfl_xor_sync(0xffffffffu, cs, 4);
                cs += __shfl_xor_sync(0xffffffffu, cs, 2);
                cs += __shfl_xor_sync(0xffffffffu, cs, 1);
                if (valid) {
                    const int blk64 = (kBlocksPerRow == 1) ? (fb >> 1) : fb;
                    const int hh = (kBlocksPerRow == 1) ? (fb & 1) : hh_local;
                    uint8_t* o = out + (size_t) (row0 + r) * ((N_FF / 64) * AB) + (size_t) blk64 * AB;
                    const uint32_t packed = ((uint32_t) (uint8_t) (int8_t) q0) |
                                            ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                                            ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                                            ((uint32_t) (uint8_t) (int8_t) q3 << 24);
                    *reinterpret_cast<uint32_t*>(o + 32 * hh + 4 * sub) = packed;
                    if (sub == 0) {
                        *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                        if constexpr (kHasMin || (N_FF % 256 == 0)) {
                            *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) cs;
                        }
                    }
                }
            }
        } else if (warp_active) {
            const int rbase = fb * BN;
            if (b.scatter_acc != nullptr) {
                const int col0 = rbase + warp_n * kWarpRows + 2 * tig;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ta = warp_m * (MT * 16) + mt * 16 + group;
                    const int tb = ta + 8;
                    const bool va = (ta < nrows);
                    const bool vb = (tb < nrows);
                    const int32_t toka = va ? __ldg(b.scatter_tok + (row0 + ta)) : 0;
                    const float wa = va ? __ldg(b.scatter_w + (row0 + ta)) : 0.0f;
                    const int32_t tokb = vb ? __ldg(b.scatter_tok + (row0 + tb)) : 0;
                    const float wb = vb ? __ldg(b.scatter_w + (row0 + tb)) : 0.0f;
                    float* base_a = va ? (b.scatter_acc + (size_t) toka * N_EMBD + col0) : nullptr;
                    float* base_b = vb ? (b.scatter_acc + (size_t) tokb * N_EMBD + col0) : nullptr;
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        if (va) {
                            slender_red_add_f32(base_a + r * 8 + 0, acc[mt][r][0] * wa);
                            slender_red_add_f32(base_a + r * 8 + 1, acc[mt][r][1] * wa);
                        }
                        if (vb) {
                            slender_red_add_f32(base_b + r * 8 + 0, acc[mt][r][2] * wb);
                            slender_red_add_f32(base_b + r * 8 + 1, acc[mt][r][3] * wb);
                        }
                    }
                }
            } else {
                const bool aligned_dm = ((N_EMBD & 1) == 0) && (((uintptr_t) dm & 7u) == 0u);
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int col = rbase + warp_n * kWarpRows + r * 8 + 2 * tig;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int ta = warp_m * (MT * 16) + mt * 16 + group;
                        const int tb = ta + 8;
                        if (ta < nrows) {
                            float* dst = dm + (size_t) (row0 + ta) * N_EMBD + col;
                            if (aligned_dm) *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                            else { dst[0] = acc[mt][r][0]; dst[1] = acc[mt][r][1]; }
                        }
                        if (tb < nrows) {
                            float* dst = dm + (size_t) (row0 + tb) * N_EMBD + col;
                            if (aligned_dm) *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                            else { dst[0] = acc[mt][r][2]; dst[1] = acc[mt][r][3]; }
                        }
                    }
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}
#endif  // !defined(__HIPCC__)

#if !defined(__HIPCC__)
// SLENDER_PF_FUSED_WS=1 (sm_80+, opt-in; the F16 products of native_kernel's F16 path, so the same rounding as
// SLENDER_PF_FUSED_F16): warp-specialized.  16 warps at the defaults: warps 8-15 (the producers, SLENDER_WS_PROD threads)
// decode the weights to F16 and copy the activations into a ring of WS_SLOTS stages; warps 0-7 (the consumers, WS_CONS
// threads, native_kernel's NT = 256 tiling: 128 weight rows x 64 routed rows) run the products.  Named barriers per
// slot (full: producers arrive, consumers wait; empty: the reverse) replace the block-wide barrier per stage, and the
// ring runs on across work items, so the decode of the next stages and of the next item overlaps the products and the
// epilogue.
#ifndef SLENDER_WS_PROD
#define SLENDER_WS_PROD 256
#endif
#ifndef SLENDER_WS_SLOTS
#define SLENDER_WS_SLOTS 2
#endif
// SLENDER_WS_NB: n8 tiles a consumer warp (2: 8 consumer warps of 16 routed rows; 4: 4 warps of 32 rows, each weight
// fragment read from shared memory once for twice the products)
#ifndef SLENDER_WS_NB
#define SLENDER_WS_NB 2
#endif
constexpr int WS_NB = SLENDER_WS_NB;
constexpr int WS_CONS = 32 * 2 * (64 / (8 * WS_NB)), WS_PROD = SLENDER_WS_PROD, WS_THREADS = WS_CONS + WS_PROD, WS_SLOTS = SLENDER_WS_SLOTS;
// SLENDER_WS_KS: 64-value stages per ring slot (one handshake per slot: fewer barriers per product)
#ifndef SLENDER_WS_KS
#define SLENDER_WS_KS 2
#endif
constexpr int WS_KS = SLENDER_WS_KS;
// SLENDER_WS_HTAB (default 0, off; 1 or 2 on): IQ3_XXS / IQ3_S producers decode through one table of (codebook entry,
// 4 sign bits) -> the four signed values as F16 (32 / 64 KB of shared memory): one 8-byte load and two packed multiplies
// a quad instead of the codebook load, the sign masks, the int8 -> F16 conversion.  Exact small integers either way: the
// same bits.
#ifndef SLENDER_WS_HTAB
#define SLENDER_WS_HTAB 0
#endif
__host__ __device__ constexpr bool ws_htab(int t) { return SLENDER_WS_HTAB && (t == T_IQ3_XXS || t == T_IQ3_S); }
__host__ __device__ constexpr size_t ws_htab_bytes(int t) {
    return !ws_htab(t) ? 0 : SLENDER_WS_HTAB == 2 ? (size_t) (t == T_IQ3_S ? 512 : 256) * 8 + 16 * 8
                                                : (size_t) (t == T_IQ3_S ? 512 : 256) * 16 * 8;
}
__host__ __device__ constexpr size_t ws_smem_bytes(int t) {
    return (size_t) WS_SLOTS * WS_KS * (128 * WLDH + 64 * AB) + 2 * 64 * 4 + grid_bytes(t) + ws_htab_bytes(t);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
#endif
template <int WT, bool GU>
__global__ void __launch_bounds__(WS_THREADS, 1)
native_ws_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                 const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WS_UPT = 256 / WS_PROD;   // decode units (sub-blocks) a producer thread takes per stage
    constexpr int TR = 64, WR = 128, WW = 2;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? 1280 : 2560) / WR;
    constexpr int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr int WT_BYTES = WR * WLDH, ACT_STAGE = TR * AB;
    constexpr bool GU256 = GU && WT != T_Q2_0;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                         // [SLOTS][WR][WLDH] F16 weights
    uint8_t* stages = smem + WS_SLOTS * WS_KS * WT_BYTES;       // [SLOTS * KS][TR][AB] activations
    int* srow = (int*) (stages + WS_SLOTS * WS_KS * ACT_STAGE); // [2][TR] (producers only)
    static_assert(NS % WS_KS == 0, "whole slots");
    uint8_t* sgrid = (uint8_t*) (srow + 2 * TR);
    uint2* htab = (uint2*) (sgrid + grid_bytes(WT));            // ws_htab: [entry][4 sign bits] four F16
    const int tid = threadIdx.x;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += WS_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (ws_htab(WT) && SLENDER_WS_HTAB == 2) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        constexpr int NE = WT == T_IQ3_S ? 512 : 256;
        for (int i = tid; i < NE + 16; i += WS_THREADS) {
            if (i < NE) {   // the codebook entry's four values as F16 (exact small integers)
                const uint32_t gw = gs[i];
                const __half2 lo = __floats2half2_rn((float) (gw & 255), (float) ((gw >> 8) & 255)),
                              hi = __floats2half2_rn((float) ((gw >> 16) & 255), (float) (gw >> 24));
                htab[i] = make_uint2(*(const uint32_t*) &lo, *(const uint32_t*) &hi);
            } else {        // four sign bits as the F16 sign-bit masks of the two half2
                const uint32_t sg = (uint32_t) (i - NE);
                htab[i] = make_uint2(((sg & 1) << 15) | ((sg & 2) << 30), ((sg & 4) << 13) | ((sg & 8) << 28));
            }
        }
    } else if constexpr (ws_htab(WT)) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < (int) (ws_htab_bytes(WT) / 8); i += WS_THREADS) {
            const uint32_t gw = gs[i >> 4], sg = (uint32_t) i & 15;
            __half h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = (float) ((gw >> (8 * j)) & 255);
                h[j] = __float2half_rn((sg >> j) & 1 ? -v : v);
            }
            const __half2 lo = __halves2half2(h[0], h[1]), hi = __halves2half2(h[2], h[3]);
            htab[i] = make_uint2(*(const uint32_t*) &lo, *(const uint32_t*) &hi);
        }
    }
    __syncthreads();
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    const int nmine = (int) blockIdx.x < nwork ? (nwork - 1 - (int) blockIdx.x) / (int) gridDim.x + 1 : 0;
    const int qtotal = nmine * NS;
    auto item = [&](int k, int& e, int& row0, int& nrows, int& fb) {
        const int w = (int) blockIdx.x + k * (int) gridDim.x;
        const int2 tl = tb.tiles[t0 + w / NFB];
        fb = w % NFB; e = tl.x; row0 = tl.y;
        nrows = min(TR, tb.off[e + 1] - row0);
    };
    if (tid >= WS_CONS) {
        // ---- producers: weight row ur (both 32-value sub-blocks of a stage), and a share of the activation copies
        const int p = tid - WS_CONS, ur = WS_UPT == 2 ? p : p >> 1, uj0 = WS_UPT == 2 ? 0 : p & 1;
        uint32_t kv[4] = {0, 0, 0, 0};
        if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
            for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
        }
        int q = 0;
        for (int k = 0; k < nmine; ++k) {
            int e, row0, nrows, fb;
            item(k, e, row0, nrows, fb);
            const uint8_t* blob = b.blob[e - b.e0];
            if (blob == nullptr) continue;
            const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                           (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                     : blob + geo.down_off + (size_t) (fb * WR + ur) * geo.d_row;
            auto unit = [&](int s, int uj) -> const uint8_t* {
                if (GU256) return wrow + (s >> 2) * BS;
                return WT == T_IQ4_NL ? wrow + (2 * s + uj) * BS : wrow + s * BS;
            };
            auto sub = [&](int s, int uj) { return GU256 ? 2 * (s & 3) + uj : uj; };
            int* sr = srow + (k & 1) * TR;
            if (p < TR) sr[p] = p < nrows ? (GU ? src[row0 + p] : row0 + p) : -1;
            if (GU) {
                for (int sb = 0; sb < 2; ++sb) pf_l2(wrow + sb * BS + (uj0 ? BS - 1 : 0));
            } else {
                for (size_t o = 128 * (size_t) uj0; o < geo.d_row; o += 128 * (3 - WS_UPT)) pf_l2(wrow + o);
            }
            nbar_sync(1 + 2 * WS_SLOTS, WS_PROD);   // sr
            uint32_t raw[WS_UPT][5], pc[WS_UPT][NP];
            auto issue = [&](int s) {
#pragma unroll
                for (int u = 0; u < WS_UPT; ++u) { LdIssue l{pc[u], 0}; uint32_t w5[5]; load_unit_l<WT>(l, unit(s, uj0 + u), sub(s, uj0 + u), w5); }
            };
            auto take = [&](int s) {
#pragma unroll
                for (int u = 0; u < WS_UPT; ++u) { LdTake l{pc[u], 0}; load_unit_l<WT>(l, unit(s, uj0 + u), sub(s, uj0 + u), raw[u]); }
            };
#pragma unroll
            for (int u = 0; u < WS_UPT; ++u) load_unit<WT>(unit(0, uj0 + u), sub(0, uj0 + u), raw[u]);
            if (1 < NS) issue(1);
#pragma unroll WS_KS
            for (int s = 0; s < NS; ++s, ++q) {
                const int qs = q / WS_KS, slot = qs % WS_SLOTS, ks = q % WS_KS, buf = slot * WS_KS + ks;
                if (ks == 0 && qs >= WS_SLOTS) nbar_sync(1 + WS_SLOTS + slot, WS_THREADS);   // the consumers are done with the slot
                uint8_t* st = stages + buf * ACT_STAGE;
                for (int c = p; c < TR * 5; c += WS_PROD) {
                    const int r = c / 5, qq = c % 5;
                    if (r < nrows) cp16(st + r * AB + qq * 16, act + (size_t) sr[r] * ACT_LD + s * AB + qq * 16);
                }
                cp_commit();
                if (GU && (s & 3) == 0 && (s >> 2) + 2 < GU_ROWS_K / 256) pf_l2(wrow + ((s >> 2) + 2) * BS + (uj0 ? BS - 1 : 0));
#pragma unroll
                for (int u = 0; u < WS_UPT; ++u) {
                    if constexpr (ws_htab(WT)) {
                        const uint32_t* w = raw[u];
                        const float sf = WT == T_IQ3_XXS ? half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f
                                                         : half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
                        const __half2 sc = __float2half2_rn(sf);
                        uint32_t lo[8], hi[8];
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255, s8;
                            if constexpr (WT == T_IQ3_XXS) {
                                const uint32_t v = (w[2] >> (7 * l)) & 127;
                                s8 = v | ((__popc(v) & 1) << 7);
                            } else {
                                const uint32_t qh = (w[3] >> 16) & 255;
                                i0 |= (qh << (8 - 2 * l)) & 256;
                                i1 |= (qh << (7 - 2 * l)) & 256;
                                s8 = (w[2] >> (8 * l)) & 255;
                            }
                            uint2 e0, e1;
                            if constexpr (SLENDER_WS_HTAB == 2) {
                                constexpr int NE = WT == T_IQ3_S ? 512 : 256;
                                const uint2 g0 = htab[i0], g1 = htab[i1], m0 = htab[NE + (s8 & 15)], m1 = htab[NE + (s8 >> 4)];
                                e0 = make_uint2(g0.x ^ m0.x, g0.y ^ m0.y);
                                e1 = make_uint2(g1.x ^ m1.x, g1.y ^ m1.y);
                            } else {
                                e0 = htab[i0 * 16 + (s8 & 15)];
                                e1 = htab[i1 * 16 + (s8 >> 4)];
                            }
                            const __half2 a0 = __hmul2(*(const __half2*) &e0.x, sc), b0 = __hmul2(*(const __half2*) &e0.y, sc),
                                          a1 = __hmul2(*(const __half2*) &e1.x, sc), b1 = __hmul2(*(const __half2*) &e1.y, sc);
                            lo[2 * l] = *(const uint32_t*) &a0; hi[2 * l] = *(const uint32_t*) &b0;
                            lo[2 * l + 1] = *(const uint32_t*) &a1; hi[2 * l + 1] = *(const uint32_t*) &b1;
                        }
                        uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLDH + 64 * (uj0 + u));
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            d[2 * k] = make_uint4(lo[4 * k], lo[4 * k + 1], lo[4 * k + 2], lo[4 * k + 3]);
                            d[2 * k + 1] = make_uint4(hi[4 * k], hi[4 * k + 1], hi[4 * k + 2], hi[4 * k + 3]);
                        }
                        continue;
                    }
                    uint32_t qv[8];
                    float s0, s1;
                    convert<WT>(raw[u], sgrid, kv, qv, s0, s1);
                    uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLDH + 64 * (uj0 + u));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const __half2 sc = __float2half2_rn(h ? s1 : s0);
                        uint32_t lo[4], hi[4];
#pragma unroll
                        for (int w = 0; w < 4; ++w) i8x4_h2(qv[4 * h + w], sc, lo[w], hi[w]);
                        d[2 * h] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                        d[2 * h + 1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                    }
                }
                if (s + 1 < NS) {
                    take(s + 1);
                    if (s + 2 < NS) issue(s + 2);
                }
                if (ks == WS_KS - 1) {
                    cp_wait<0>();
                    nbar_arrive(1 + slot, WS_THREADS);   // the slot is full
                }
            }
        }
        return;
    }
    // ---- consumers: WS_NB n8 tiles (8 WS_NB routed rows) by 64 weight rows a warp, F16 products
    constexpr int NB = WS_NB;
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 8 * NB * (warp / WW);
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLDH + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    int q = 0;
    for (int k = 0; k < nmine; ++k) {
        int e, row0, nrows, fb;
        item(k, e, row0, nrows, fb);
        if (b.blob[e - b.e0] == nullptr) continue;
        const bool on0 = nb0 < nrows;
        float acc[4][NB][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < NB; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][n][c] = 0.0f;
        for (int s = 0; s < NS; ++s, ++q) {
            const int qs = q / WS_KS, slot = qs % WS_SLOTS, ks = q % WS_KS, buf = slot * WS_KS + ks;
            if (ks == 0) nbar_sync(1 + slot, WS_THREADS);   // the slot is full
            if (on0) {
                const uint8_t* W = wt + buf * WT_BYTES;
                const uint8_t* sa = stages + buf * ACT_STAGE;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t bh[NB][2][2];
#pragma unroll
                    for (int pr = 0; pr < NB / 2; ++pr) {
                        uint32_t bq[4];
                        ldsm4(bq, sa + b_off + 16 * pr * AB + 32 * h);
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            const int n = 2 * pr + nn;
                            const __half2 dxh = __float2half2_rn(*(const float*) (sa + (nb0 + 8 * n + g) * AB + 64 + 4 * h));
#pragma unroll
                            for (int kk = 0; kk < 2; ++kk) i8x4_h2(bq[2 * nn + kk], dxh, bh[n][kk][0], bh[n][kk][1]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk) {
                            uint32_t a[4];
                            ldsm4(a, W + a_off + 16 * i * WLDH + 64 * h + 32 * kk);
#pragma unroll
                            for (int n = 0; n < NB; ++n)
                                if (n == 0 || nb0 + 8 * n < nrows) mma16h(acc[i][n], a, bh[n][kk][0], bh[n][kk][1]);
                        }
                }
            }
            if (ks == WS_KS - 1 && (qs + WS_SLOTS) * WS_KS < qtotal) nbar_arrive(1 + WS_SLOTS + slot, WS_THREADS);   // the slot is free
        }
        if (!on0) continue;
        if (GU) {
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        h[i] = gt / (1.0f + __expf(-gt)) * up;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * (10 * AB) + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else if (b.scatter_acc != nullptr) {
            const int rbase = fb * WR;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + (c & 1);
                        if (r < nrows) {
                            const int32_t tok = __ldg(b.scatter_tok + (row0 + r));
                            const float w = __ldg(b.scatter_w + (row0 + r));
                            const int col = rbase + 64 * wf + 16 * i + 8 * (c >> 1) + g;
                            slender_red_add_f32(b.scatter_acc + (size_t) tok * 2560 + col, acc[i][n][c] * w);
                        }
                    }
                }
        } else {
            const int rbase = fb * WR;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + (c & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * 2560 + rbase + 64 * wf + 16 * i + 8 * (c >> 1) + g] = acc[i][n][c];
                    }
                }
        }
    }
#endif
}
#endif  // !__HIPCC__

#if defined(__HIPCC__)
// ---- Aurora (S23): the native packs' fused experts on gfx11 (RDNA3 / RDNA3.5) matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
// gfx12 (RDNA4: gfx1200 / gfx1201, wave32) has the same instruction with another layout (checked on gfx1201, R9700):
// A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7: 8 int8, two VGPRs, no
// replication), C/D lane l holds D[8 (l / 16) + i][l % 16].  A WMMA still contracts 16 k; lane half hi supplies k
// 8 hi .. 8 hi + 7 of them, so a 16-value k-step is still one WMMA (the K16 scales stay per WMMA).  NW_DROW is the
// D row of a lane's element i; on gfx12 a lane's 8 rows are consecutive, so a feature's gate (even local row) and up
// (odd) sit in one lane (elements 2j, 2j + 1) and the SwiGLU needs no cross-lane exchange.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define SLENDER_NAT_W11 1
#else
#define SLENDER_NAT_W11 0
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define SLENDER_NAT_W12 1
#else
#define SLENDER_NAT_W12 0
#endif
#define SLENDER_NAT_WMMA (SLENDER_NAT_W11 || SLENDER_NAT_W12)
#if SLENDER_NAT_W12
#define NW_DROW(i, hi) (8 * (hi) + (i))
#else
#define NW_DROW(i, hi) (2 * (i) + (hi))
#endif
// The VGPR cap of the occupancy variant (amdgpu_waves_per_eu).  8 was measured against a clang before 22; clang 22
// (ROCm 7.10) computes wrong results with it (#1180: gfx1100, every run), so from clang 22 the cap is off - except for
// gfx1151 on clang 23, where the capped kernels give the same bits and take less time (measured with ROCm 7.14.1's
// clang 23, hip_prefill_fused_iq, one layer, 2048-8192 tokens: gate/up IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS with down
// Q2_0 / IQ4_NL 8-15%; IQ2_S / Q2_0 2-4%, from its Q2_0 down: IQ2_S's LDS leaves room for 3 blocks per WGP, so the
// compiler keeps its 238 VGPRs).  Two formats stay uncapped there: IQ2_XS gate/up spills 104 VGPRs under the cap and
// takes 61-66% more time, and Q8_0 down (18 spilled) took -1.9% to +1.9% time.  The test is the clang major version:
// other clang 23 builds are not measured, and clang 24 and newer keep the clang 22 rule.  NW_LB is the variant's
// template argument, the same in the host and every device pass (the launch names that instance); whether its cap
// applies is decided per architecture and format in the device pass (nw_capped).  -DSLENDER_W_LB=N sets the cap on
// every architecture and format.
#if defined(SLENDER_W_LB)
constexpr int NW_LB = SLENDER_W_LB;
#else
constexpr int NW_LB = 8;
#endif
constexpr bool nw_capped(int wt) {
#if defined(SLENDER_W_LB) || !defined(__clang_major__) || __clang_major__ < 22
    (void) wt;
    return true;
#elif defined(__gfx1151__) && (__clang_major__ == 23 || (__clang_major__ >= 24 && !defined(SLENDER_W_NOCAP24)))
    return wt != T_IQ2_XS && wt != T_Q8_0;
#else
    (void) wt;
    return false;
#endif
}
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
constexpr int NW_ROWS = 128;
constexpr int NW_THREADS = 256;

// one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
#if SLENDER_NAT_W12
typedef uint2 nw_frag;
typedef nw_i2 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint2 v) { return nw_ab{(int) v.x, (int) v.y}; }
#else
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
#endif
// Workgroup barrier with the LDS wait written out (idea and wording of libstrix's barrier(), asf0/libstrix, MIT): in WGP mode
// the compiler may drop the s_waitcnt before __syncthreads()'s s_barrier (llvm/llvm-project#220357), so a read after the
// barrier can overtake another wave's LDS store.  Release/acquire fences keep LDS accesses from moving across it.
__device__ __forceinline__ void nw_barrier() {
#if SLENDER_NAT_W11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // gfx11 simm16: expcnt [2:0], lgkmcnt [9:4], vmcnt [15:10]: lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ nw_i8 nw_wmma(nw_ab a, nw_ab b, nw_i8 c) {
#if SLENDER_NAT_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif SLENDER_NAT_W12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap)
// where nw_capped(WT) says the cap applies.
// Disable both with -DSLENDER_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).
template <int WT, bool GU, bool ALIAS = false, int LB = 0>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(LB > 0 && nw_capped(WT) ? LB : 1)))
native_w11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if SLENDER_NAT_WMMA
    const int NS = (GU ? geo.n_embd : geo.n_ff) / 64;     // 64-value stages along K
    const int NFB = (GU ? 2 * geo.n_ff : geo.n_embd) / NW_ROWS; // work items per tile
    const int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(16) uint8_t wtbuf[2 * NW_ROWS * WLD];
    uint8_t(*wt)[NW_ROWS][WLD] = reinterpret_cast<uint8_t(*)[NW_ROWS][WLD]>(wtbuf);
    __shared__ __align__(16) float ws[2][NW_ROWS][4];           // their scales per 16 values
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];                   // the signs of a sign byte, as byte masks
    __shared__ int srow[kTileRows];
    __shared__ float hs_sep[(GU && !ALIAS) ? kTileRows : 1][65];
    static_assert(!ALIAS || (size_t) kTileRows * 65 * 4 <= (size_t) 2 * NW_ROWS * WLD, "H tile must fit the weight buffers");
    float(*hs)[65] = ALIAS ? reinterpret_cast<float(*)[65]>(wtbuf) : hs_sep;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU && WT != T_Q2_0) return wrow + (s >> 2) * BS;   // (Q2_0 gate/up: 64-value blocks, one a stage, like its down)
            return (WT == T_IQ4_NL || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU && WT != T_Q2_0 ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            uint4* d = (uint4*) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const uint8_t* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        nw_frag bq[2][4];        // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk .. (gfx12: this lane's 8 of them)
        float2 bx[2], bsum[2];   // the activation scales, and (the formats with a minimum) the codes' sums per 32 values
        auto fetch_b = [&](int s, nw_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#if SLENDER_NAT_W12
                const uint2* p = reinterpret_cast<const uint2*>(brow[nt] + s * AB + 8 * hi);   // k 16 j + 8 hi .. + 7
                q[nt][0] = p[0]; q[nt][1] = p[2]; q[nt][2] = p[4]; q[nt][3] = p[6];
#else
                const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + s * AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
#endif
                x[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 64);
                if constexpr (has_min(WT)) sm[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 72);
                else sm[nt] = make_float2(0.0f, 0.0f);
            }
        };
        if (on) fetch_b(0, bq, bx, bsum);
        for (int s = 0; s < NS; ++s) {
#ifndef SLENDER_Q_TWOBAR
            nw_barrier();                                         // stage s's weights are in buffer s & 1
#else
            __syncthreads();                                      // stage s's weights are in buffer s & 1
#endif
            nw_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on && s + 1 < NS) fetch_b(s + 1, nbq, nbx, nbsum);
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rb = 32 * wm + 16 * mt;
#if SLENDER_NAT_W12
                        // k 32 h + 8 hi .. + 7 (A0) and 32 h + 16 + 8 hi .. + 7 (A1) of row rb + l16
                        const uint2* ap = reinterpret_cast<const uint2*>(&wt[bf][rb + l16][32 * h + 8 * hi]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[2]);
#else
                        const uint4* ap = reinterpret_cast<const uint4*>(&wt[bf][rb + l16][32 * h]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[1]);
#endif
                        float w0[8], w1[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sw = *reinterpret_cast<const float2*>(&ws[bf][rb + NW_DROW(i, hi)][2 * h]);
                            w0[i] = sw.x; w1[i] = sw.y;
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            const nw_ab B0 = nw_v(bq[nt][2 * h]), B1 = nw_v(bq[nt][2 * h + 1]);
                            const nw_i8 m = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
                            if constexpr (K16) {
                                const nw_i8 d0 = nw_wmma(A0, B0, m), d1 = nw_wmma(A1, B1, m);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float v = fmaf(w1[i], dotf(d1[i]), w0[i] * dotf(d0[i]));
                                    acc[mt][nt][i] = fmaf(dx, v, acc[mt][nt][i]);
                                }
                            } else {
                                const nw_i8 d = nw_wmma(A1, B1, nw_wmma(A0, B0, m));
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[mt][nt][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][nt][i]);
                                    if constexpr (has_min(WT)) acc[mt][nt][i] = fmaf(w1[i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
#ifndef SLENDER_Q_TWOBAR
                // (the next stage's first barrier orders these writes: nw_barrier waits for them explicitly)
#else
                __syncthreads();                                      // the writes of every thread are in LDS before the next stage reads them (#1180)
#endif
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if constexpr (ALIAS) __syncthreads();                 // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#if SLENDER_NAT_W12
                        // lane l: local rows rb + 8 hi + i = features 16 wm + 8 mt + 4 hi + j, gate (i = 2j) and up (2j + 1)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                            hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + 4 * hi + j] = gt / (1.0f + __expf(-gt)) * up;
                        }
#else
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = gt / (1.0f + __expf(-gt)) * up;
                        }
#endif
                    }
            }
            __syncthreads();
            // H block fb (features 64 fb ..) to int8 per 32, natural order: a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * ((size_t) (geo.n_ff / 64) * AB) + (size_t) fb * AB;
                    uint32_t wd[8] = {};
                    int csum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                        csum += c;
                        wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                    *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;   // (the formats with a minimum)
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            if (b.scatter_acc != nullptr) {
                                const int32_t tok = b.scatter_tok[row0 + r];
                                const float w = b.scatter_w[row0 + r];
#if SLENDER_NAT_W12
                                float* d = b.scatter_acc + (size_t) tok * geo.n_embd + rbase + 32 * wm + 16 * mt + 8 * hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) slender_red_add_f32(d + i, acc[mt][nt][i] * w);
#else
                                float* d = b.scatter_acc + (size_t) tok * geo.n_embd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) slender_red_add_f32(d + 2 * i, acc[mt][nt][i] * w);
#endif
                            } else {
#if SLENDER_NAT_W12
                                // columns rbase + 32 wm + 16 mt + 8 hi .. + 7: contiguous, 32-byte aligned (dm: 16, checked in experts_native)
                                float4* d = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * geo.n_embd + rbase + 32 * wm + 16 * mt + 8 * hi);
                                d[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                                d[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
#else
                                float* d = dm + (size_t) (row0 + r) * geo.n_embd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
#endif
                            }
                        }
                    }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// SLENDER_PF_F16=1 (gfx11): the other native formats on the F16 matrix cores - moe_f16_common.cuh's work item,
// staged activations and epilogues.  load_unit / convert decode each sub-block once into the weight tile in LDS (int8
// codes, the scales as half2), and each wave turns its own 16 rows into F16 before its products.  Gate/up rows 0..63
// are the item's gate rows, 64..127 its up rows; down rows are output rows.  The output differs from
// native_w11_kernel's (F16 products instead of int8 dots with float scales).
// gfx1151, IQ3_S / IQ4_NL, 16384 tokens x top 10 over 512 experts, one 128-expert launch (ms, native_w11_kernel ->
// this): gate/up 11.65 -> 9.87, down 6.11 -> 4.71; weights decoded to F16 in LDS (18 KB a block) were 9.83 and 5.71.
// Q8_0 gate/up (Qwen4-35B-A3B's 2048 x 512 experts, gfx1151): N_EMBD / N_FF give K, the work items and the row
// strides; a stage is two 32-value blocks of the row, as in the Q8_0 down.
template <int WT, bool GU, int BN, int N_EMBD = 2560, int N_FF = 640>
__global__ void __launch_bounds__(f16::THREADS)
native_f16_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if SLENDER_F16_DEVICE
    // (moe_fused_iq.cu has its own THREADS and AB: the f16 names are qualified where they collide)
    using namespace f16;
    constexpr int NS = (GU ? N_EMBD : N_FF) / 64;         // 64-value stages along K
    constexpr int NFB = GU ? N_FF / 64 : N_EMBD / ROWS;
    constexpr int ACT_LD = NS * f16::AB, HLD = N_FF / 64 * f16::AB;   // bytes per input row and per H row
    constexpr int RW = raw_words(WT);
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    constexpr int WLD8 = 80;   // bytes per weight row: 64 int8 codes + 16 (rows 80 bytes apart spread a fragment read)
    constexpr int W_BYTES = ROWS * WLD8 + 2 * ROWS * 4;   // the codes, then the (s0, s1) half2 per row and sub-block
    constexpr int STAGE_BYTES = W_BYTES + ActStage<BN>::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES && D_EPI_BYTES <= STAGE_BYTES, "the epilogues fit the stage");
    __shared__ __align__(16) uint8_t lds[STAGE_BYTES];
    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[BN];
    uint8_t* s_w = lds;
    auto* s_sc = reinterpret_cast<uint32_t*>(lds + ROWS * WLD8);
    auto* s_act = reinterpret_cast<uint4*>(lds + W_BYTES);
    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;

    int fb, e, row0, nrows;
    if (!work_item<BN, NFB>(b, tb.ts, tb.tiles, tb.off, blockIdx.x, fb, e, row0, nrows)) return;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += f16::THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += f16::THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (blob == nullptr) return;
    if (tid < BN) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;   // tokens; H by routed row
    __syncthreads();

    const int ur = tid >> 1, uj = tid & 1;   // this thread's decode unit: weight-tile row ur, sub-block uj of a stage
    const uint8_t* wrow = GU ? blob + (ur >= 64 ? geo.up_off : 0) + (size_t) (fb * 64 + (ur & 63)) * geo.gu_row
                             : blob + geo.down_off + (size_t) (fb * ROWS + ur) * geo.d_row;
    const auto unit = [&](int s) -> const uint8_t* {
        if (WT == T_Q8_0) return wrow + (2 * s + uj) * BS;   // 32-value blocks, gate/up and down alike
        if (GU) return wrow + (s >> 2) * BS;
        return WT == T_IQ4_NL ? wrow + (2 * s + uj) * BS : wrow + s * BS;
    };
    const auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
    uint32_t raw[RW];
    ActStage<BN> as;
    as.init(act, ACT_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        load_unit<WT>(unit(s), sub(s), raw);
        as.fetch(s);
    };
    // the sub-block as int8 codes and its scales into the weight tile
    const auto commit_stage = [&]() {
        uint32_t q[8];
        float s0, s1;
        convert<WT, RW>(raw, sgrid, kv, q, s0, s1, ssign);
        uint4* d = reinterpret_cast<uint4*>(s_w + ur * WLD8 + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        s_sc[uj * ROWS + ur] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s0, K16 ? s1 : s0));
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // int8 codes to F16 per wave (gufo's Q8_0 decode): the sign bit flipped carries q + 128, a byte permute makes it
    // the mantissa of 1024 (exact), minus 1152 is q, then one packed multiply by the sub-block's scale
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f), zero2 = __floats2half2_rn(0.0f, 0.0f);
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4* wp = reinterpret_cast<const uint4*>(s_w + row * WLD8);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const uint4 c0 = wp[2 * kb], c1 = wp[2 * kb + 1];
            const __half2 sc = __builtin_bit_cast(__half2, s_sc[kb * ROWS + row]);
            const __half2 sc0 = __low2half2(sc), sc1 = __high2half2(sc);
            const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            uint32_t hw[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // values 4i .. 4i + 3 (s0: values 0-15, s1: 16-31)
                const uint32_t c = words[i] ^ 0x80808080u;
                const uint32_t p0 = __builtin_amdgcn_perm(c, 0x64646464u, 0x01050004u);
                const uint32_t p1 = __builtin_amdgcn_perm(c, 0x64646464u, 0x03070206u);
                const __half2 s2 = i < 4 ? sc0 : sc1;
                hw[2 * i] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), s2, zero2));
                hw[2 * i + 1] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), s2, zero2));
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hw[0], 32);
            __builtin_memcpy(&a_hi, &hw[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    if constexpr (GU) gu_epilogue<BN, HLD>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
    else down_epilogue<BN, N_EMBD>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

constexpr uint64_t type_bit(int t) { return (t >= 0 && t < 64) ? (1ULL << t) : 0ULL; }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool g1151 = false; // gfx1151 (Strix Halo): Q8_0 down layers on the F16 kernel by default (q8d_f16_default)
    bool w12 = false;   // gfx12 (RDNA4): the native kernels only - the Q2_0 pack's (moe_fused.cu) are not ported there
    bool t75 = false;   // Turing (SLENDER_PF_FUSED_SM75): the Q2_0 / Q2_0 layers only (what was set up and checked there)
    bool q2n = false;   // sm_80+ with SLENDER_PF_FUSED_Q2N=1: the native Q2_0 pack's Q2_0 gate/up is set up as well (opt-in)
    uint64_t ok_2048_gu = 0;         // sm_80+: per-format (2048, 512) gate/up availability (NT = 512)
    uint64_t ok_2048_d = 0;          // sm_80+: per-format (2048, 512) down availability (NT = 512)
    uint8_t occ_2048_gu[64] = {};    // per-format occupancy of (2048, 512) gate/up (NT = 512)
    uint8_t occ_2048_d[64] = {};     // per-format occupancy of (2048, 512) down (NT = 512)
    uint64_t ok_nt_2048_gu = 0;      // sm_80+: per-format (2048, 512) gate/up WideBatch availability (NT = 256)
    uint64_t ok_nt_2048_d = 0;       // sm_80+: per-format (2048, 512) down WideBatch availability (NT = 256)
    uint8_t occ_nt_2048_gu[64] = {}; // per-format occupancy of (2048, 512) gate/up WideBatch (NT = 256)
    uint8_t occ_nt_2048_d[64] = {};  // per-format occupancy of (2048, 512) down WideBatch (NT = 256)
    bool s86 = false;   // sm_86 rule class (8.0 / 8.6 / 8.9; SLENDER_PF_FUSED_SM86=0 off)
    bool s89 = false;   // compute capability 8.9 (Ada: RTX 4070 Ti / 4080 / 4090)
    bool s120 = false;  // compute capability 12.0 (sm120_series.hpp): the default for the formats measured there
    bool s121 = false;  // GB10 (sm_121, DGX Spark): 128-row tiles win from 65,536 routed rows a launch up (pick_ww)
    int s120_mid_all_env = -1;       // SLENDER_PF_S120_MID_ALL (-1 unset, 0 off, 1 on)
    int kqd_env = -1;                // SLENDER_PF_FUSED_KQD (-1 unset, 0 off, 1 on)
    bool kqd_on = false;             // SLENDER_PF_FUSED_KQD effective state (default ON for sm_120, sm_89, sm_86)
    int sms = 0, occ = 1;
    int occ_nt = 0;     // blocks per multiprocessor of the NT = 256 kernels (0: not set up)
    bool ws = false;    // SLENDER_PF_FUSED_WS: the warp-specialized kernels are set up
#if !defined(__HIPCC__)
    bool q50 = false;   // (2560, 640) SLENDER_PF_FUSED_Q50=1: Q5_0 down kernels set up
    int occ_q50 = 1;
    bool kq = false;    // (2560, 640) Q4_K / Q5_K GU + Q5_1 down (default via fused_tile::kq_takes, SLENDER_PF_FUSED_KQ=0|1)
    int occ_kq = 1;
    bool kq8 = false;   // (2560, 640) Q8_0 down behind K-quant GU
    int occ_kq8 = 1;
    bool q8d = false;   // (2560, 640) SLENDER_PF_FUSED_Q8D=1: Q8_0 down behind i-quant GU
    bool q8gu = false;  // (2560, 640) Q8_0 GU + Q8_0 down
    int occ_q8gu = 1;
    bool q6k = false;   // (2560, 640) Q6_K GU + Q8_0 down
    int occ_q6k = 1;
    // Phase 2 (v2) direct-register-unpack INT8 TC kernels (sm_80+):
    //   - 64x128x128 (128T, 2 CTAs/SM; CompactB uses NST_B=2 for Q4_K/IQ4_XS/Q8_0)
    //   - 128x128x128 (256T, 1 CTA/SM, NST_A=2 NST_B=2, <= 96.5 KiB SMEM; SLENDER_PF_IQ_V2_BT128=0 disables)
    uint64_t ok_v2_64_2048_gu = 0, ok_v2_64_2048_d = 0;
    uint8_t occ_v2_64_2048_gu[64] = {}, occ_v2_64_2048_d[64] = {};
    uint64_t ok_v2_db_2048_gu = 0, ok_v2_db_2048_d = 0;
    uint8_t occ_v2_db_2048_gu[64] = {}, occ_v2_db_2048_d[64] = {};
    uint64_t ok_v2_64_2560_gu = 0, ok_v2_64_2560_d = 0;
    uint8_t occ_v2_64_2560_gu[64] = {}, occ_v2_64_2560_d[64] = {};
    uint64_t ok_v2_db_2560_gu = 0, ok_v2_db_2560_d = 0;
    uint8_t occ_v2_db_2560_gu[64] = {}, occ_v2_db_2560_d[64] = {};
    uint64_t ok_v2_128_2048_gu = 0, ok_v2_128_2048_d = 0;
    uint8_t occ_v2_128_2048_gu[64] = {}, occ_v2_128_2048_d[64] = {};
    uint64_t ok_v2_128_db_2048_gu = 0, ok_v2_128_db_2048_d = 0;
    uint8_t occ_v2_128_db_2048_gu[64] = {}, occ_v2_128_db_2048_d[64] = {};
    uint64_t ok_v2_128_2560_gu = 0, ok_v2_128_2560_d = 0;
    uint8_t occ_v2_128_2560_gu[64] = {}, occ_v2_128_2560_d[64] = {};
    uint64_t ok_v2_128_db_2560_gu = 0, ok_v2_128_db_2560_d = 0;
    uint8_t occ_v2_128_db_2560_gu[64] = {}, occ_v2_128_db_2560_d[64] = {};
#endif
};
std::mutex g_mu;
DevInfo g_dev[32];

// nvcc before 12.1 caps kernel parameters at 4096 bytes; WideBatch kernels take > 4096 bytes
#if !defined(__HIPCC__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ < 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 1))
#define SLENDER_PF_WIDE_PARAMS 0
#else
#define SLENDER_PF_WIDE_PARAMS 1
#endif

#if !defined(__HIPCC__)
// the activation stages of native_kernel on the current device: its ASTAGES_DEV (2 below sm_80)
int host_astages() {
    static int per[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return ASTAGES; }
    if (!per[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        per[dev] = slender::cc_major_of(major) < 8 ? 2 : ASTAGES;
    }
    return per[dev];
}
bool q50_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_Q50"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool q8d_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_Q8D"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool q8gu_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_Q8GU"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool q6k_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_Q6K"); return v != nullptr && v[0] == '1'; }();
    return on;
}
template <int T, bool GU, int WW, int NT = THREADS, bool F16 = false, int N_EMBD = 2560, int N_FF = 640>
bool setup_ww(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW, NT, F16, N_EMBD, N_FF>) != cudaSuccess || fa.ptxVersion < 75) {
        cudaGetLastError();
        return false;
    }
    const size_t sm = smem_bytes(T, WW, host_astages(), NT, F16, GU, N_FF);
    {   // check against opt-in SMEM limit on this card (accounting for emulated CC and any static SMEM)
        int dev = 0, optin = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            sm + fa.sharedSizeBytes > (size_t) slender::smem_optin_of(optin)) {
            return false;
        }
    }
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW, NT, F16, N_EMBD, N_FF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW, NT, F16, N_EMBD, N_FF>, NT, sm) != cudaSuccess || o < 1) {
        cudaGetLastError();
        return false;
    }
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU, int N_EMBD = 2560, int N_FF = 640>
bool setup_one(int& occ) {
    return setup_ww<T, GU, 4, THREADS, false, N_EMBD, N_FF>(occ) &&
           setup_ww<T, GU, 2, THREADS, false, N_EMBD, N_FF>(occ);
}
template <int T, bool GU>
void try_setup_2048(uint64_t& mask, uint8_t (&occ_tab)[64]) {
    static_assert(T >= 0 && T < 64, "ggml type fits 64-bit mask");
    int o = 1 << 20;
    if (setup_one<T, GU, 2048, 512>(o)) {
        mask |= type_bit(T);
        occ_tab[T] = (uint8_t) std::min(o, 255);
    }
}
template <int T, bool GU>
void try_setup_nt_2048(uint64_t& mask, uint8_t (&occ_tab)[64]) {
#if !SLENDER_PF_WIDE_PARAMS
    (void) mask; (void) occ_tab;
#else
    static_assert(T >= 0 && T < 64, "ggml type fits 64-bit mask");
    int o = 1 << 20;
    if (setup_ww<T, GU, 2, 256, false, 2048, 512>(o)) {
        mask |= type_bit(T);
        occ_tab[T] = (uint8_t) std::min(o, 255);
    }
#endif
}
// SLENDER_PF_FUSED_NT=256 (sm_80+, opt-in): the 256-thread kernels (native_kernel's NT)
// SLENDER_PF_FUSED_F16=1 (sm_80+, opt-in, changes the output at rounding level): the NT = 256 kernels' F16 products
bool f16c_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_F16"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool nt256_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_NT"); return v != nullptr && std::atoi(v) == 256; }();
    return on || f16c_requested();
}
bool wide_batch_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_BATCH"); return v != nullptr && std::atoi(v) > kMaxBatch; }();
    return on;
}
bool ws_requested() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_PF_FUSED_WS"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool v2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED_V2");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
int v2_bt128_mode() {
    static const int mode = [] {
        const char* v = std::getenv("SLENDER_PF_IQ_V2_BT128");
        if (v == nullptr || v[0] == '\0') return -1;  // auto
        return std::atoi(v) != 0 ? 1 : 0;             // 1 force, 0 off
    }();
    return mode;
}
template <int T, bool GU, int BT, int BN, int NT, int NST_A, int NST_B, int MIN_BLK, int N_EMBD, int N_FF, bool CompactB = false>
void try_setup_v2(uint64_t& mask, uint8_t (&occ_tab)[64]) {
    static_assert(T >= 0 && T < 64, "ggml type fits 64-bit mask");
    auto fn = native_v2_kernel<T, GU, BT, BN, NT, NST_A, NST_B, MIN_BLK, N_EMBD, N_FF, CompactB>;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess || fa.ptxVersion < 80) {
        cudaGetLastError();
        return;
    }
    const size_t sm = v2_smem_bytes<T, GU, BT, BN, NT, NST_A, NST_B, CompactB>();
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        sm + fa.sharedSizeBytes > (size_t) slender::smem_optin_of(optin)) {
        return;
    }
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, fn, NT, sm) != cudaSuccess || o < 1) {
        cudaGetLastError();
        return;
    }
    mask |= type_bit(T);
    occ_tab[T] = (uint8_t) (std::min)(o, 255);
}
template <int T, bool GU> bool setup_ws() {
#if !SLENDER_PF_WIDE_PARAMS
    return false;
#else
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_ws_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(native_ws_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ws_smem_bytes(T)) !=
        cudaSuccess) return false;
    int o = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_ws_kernel<T, GU>, WS_THREADS, ws_smem_bytes(T)) == cudaSuccess && o >= 1;
#endif
}
template <int T, bool GU> bool setup_nt(int& occ) {
#if !SLENDER_PF_WIDE_PARAMS
    (void) occ;
    return false;
#else
    return f16c_requested() ? setup_ww<T, GU, 2, 256, true>(occ) : setup_ww<T, GU, 2, 256>(occ);
#endif
}
#endif

#if defined(__HIPCC__)
// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  SLENDER_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// The occupancy variants' (W, X1) blocks per WGP: as many as are resident at once, so the persistent grid has no second
// wave.  gfx12 (a WGP: 128 KB of LDS, 1536 VGPRs per SIMD; the compiler's occupancy, -Rpass-analysis=kernel-resource-usage,
// clang 23): gate/up IQ2_S (37,120 B of LDS) and IQ2_XS (203 VGPRs) 3, every other one 4.  R9700, IQ2_S / IQ4_NL, one
// layer, 4 runs each: 4K 8.80-8.93 ms at 4, 8.18-8.33 at 3; 16K -3%; IQ3_S / IQ4_NL 2-3% slower at 3.  gfx11 keeps 4
// (measured on gfx1151).  Not from the occupancy API: it counts 64 KB of LDS per multiprocessor (37,120 B -> 1 block).
// SLENDER_PF_OCC_W=N sets it for every occupancy variant (an experiment knob).
static int occ_blocks(bool w12, int type, bool gu) {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    // gfx11 too (gfx1151, IQ2_S gate/up: 235 VGPRs and 37,120 B of LDS leave room for 3 blocks of 8 waves per WGP; a grid of 4 per WGP
    // ran a second, lopsided wave: 16K tokens, one layer, IQ2_S / IQ4_NL 81.7 -> 76.5 ms)
    return gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}
#endif
const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
#if defined(SLENDER_HIP_GFX906)
    // gfx906 reports compute capability 9.0 through HIP, but the mma.sync bodies above are CUDA sm_80+ only and
    // empty in a hipcc build: never available here (the prompt path keeps its own expert GEMMs)
    return d;
#elif defined(__HIPCC__)
    {   // gfx11 / gfx12 with this build's code: the WMMA kernels (one occupancy for all: the same shape and LDS budget)
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceProp prop;
        hipFuncAttributes fa{};
        const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        d.w12 = props && slender::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        d.g1151 = props && slender::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
        // the arch lists of SLENDER_NAT_W11 / SLENDER_NAT_W12 (gfx_arch.hpp: never a prefix - another gfx11 / gfx12 part
        // has the trapping body, which hipFuncGetAttributes and the occupancy query still accept).  And the body this
        // build loaded for the device is the real one: the __builtin_trap() stub (a gfx11-generic / gfx12-generic or
        // SPIR-V build on a listed card) declares no LDS, the real kernel at least its weight buffers.
        if (!props || !(slender::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) || d.w12) ||
            hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
            fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
            cudaGetLastError();
            return d;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
            o = 0;
        d.ok = o >= 1;
        d.occ = d.ok ? o : 1;
        cudaGetLastError();
        return d;
    }
#else
    int raw_major = 0, raw_minor = 0;
    cudaDeviceGetAttribute(&raw_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&raw_minor, cudaDevAttrComputeCapabilityMinor, dev);
    d.s120 = slender::sm120_default(raw_major, raw_minor);   // (takes the raw attributes, as is_sm120 does)
    d.s121 = raw_major == 12 && raw_minor == 1;             // GB10 (DGX Spark): its own tile threshold, see pick_ww
    // sm_86 rule class (compute capability 8.0, 8.6, 8.9): SLENDER_PF_FUSED_SM86=0 disables the default class
    static const bool sm86_off = [] { const char* v = std::getenv("SLENDER_PF_FUSED_SM86"); return v != nullptr && v[0] == '0'; }();
    d.s86 = slender::prefill::fused_tile::s86_class(raw_major, raw_minor, sm86_off);
    // SLENDER_PF_S120_MID_ALL: -1 unset (true for n_ff % 256 == 0, else kS120MidAllDefault), 0 off, 1 on
    static const int mid_all_env = slender::prefill::fused_tile::pf_env(std::getenv("SLENDER_PF_S120_MID_ALL"));
    d.s120_mid_all_env = mid_all_env;
    // SLENDER_PF_FUSED_KQD: Qwen4 n_ff=512 K-quant / Q6_K / Q8_0 / IQ4_XS->Q4_K pairs.
    // Default ON for sm_120, sm_89, sm_86 (unset); SLENDER_PF_FUSED_KQD=0 disables; =1 forces on any sm_80+.
    static const int kqd_env = slender::prefill::fused_tile::pf_env(std::getenv("SLENDER_PF_FUSED_KQD"));
    d.kqd_env = kqd_env;
    d.kqd_on = kqd_env < 0 ? (d.s120 || (d.s86 && (raw_minor == 6 || raw_minor == 9))) : (kqd_env > 0);
    const int major = slender::cc_major_of(raw_major);   // SLENDER_EMULATE_CC counts (tests)
    const int minor = slender::cc_minor_of(raw_minor);
    d.s89 = (major == 8 && minor == 9);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    // Turing (sm_75): the same kernels with plain copies and m8n8k16 MMAs, opt-in (SLENDER_PF_FUSED_SM75=1)
    static const bool sm75 = [] { const char* v = std::getenv("SLENDER_PF_FUSED_SM75"); return v != nullptr && v[0] == '1'; }();
    if (major < 8 && !(major == 7 && minor == 5 && sm75)) return d;
    int occ = 1 << 20;
    if (major < 8) {   // Turing: the canonical Q2_0 pack's kernels (the codebook formats' do not fit 64 KB at 4 warps a row)
        d.t75 = true;
        d.ok = setup_one<T_Q2_0, true>(occ) && setup_one<T_Q2_0, false>(occ);
        d.occ = d.ok ? occ : 1;
        cudaGetLastError();
        return d;
    }
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);   // (Q2_0 gate/up: the Turing opt-in's, or below)
    // SLENDER_PF_FUSED_Q2N=1: the native Q2_0 pack's Q2_0 gate/up on these kernels here too.
    static const bool q2n = [] { const char* v = std::getenv("SLENDER_PF_FUSED_Q2N"); return v != nullptr && v[0] == '1'; }();
    if (int o2 = occ; q2n && d.ok && setup_one<T_Q2_0, true>(o2)) { d.q2n = true; occ = o2; }
    d.occ = d.ok ? occ : 1;
    // (2560, 640) Q5_0 down (opt-in SLENDER_PF_FUSED_Q50=1), with its own occupancy
    if (int o3 = 1 << 20; d.ok && q50_cuda_requested() && setup_one<T_Q5_0, false>(o3)) { d.q50 = true; d.occ_q50 = o3; }
    // (2560, 640) K-quant experts (Q4_K / Q5_K GU, Q5_1 / Q8_0 down): default via fused_tile::kq_takes, SLENDER_PF_FUSED_KQ=0|1
    static const int kq_env = slender::prefill::fused_tile::pf_env(std::getenv("SLENDER_PF_FUSED_KQ"));
    static const int kq_sm40_env = slender::prefill::fused_tile::sm40_env_of(std::getenv("SLENDER_PF_FUSED_SM40"));
    const bool kq_want = slender::prefill::fused_tile::kq_takes(kq_env, {d.s120, d.s121, d.sms, d.s86}, kq_sm40_env);
    if (int o4 = 1 << 20; d.ok && kq_want && setup_one<T_Q4_K, true>(o4) && setup_one<T_Q5_K, true>(o4) && setup_one<T_Q5_1, false>(o4)) {
        d.kq = true;
        d.occ_kq = o4;
        if (int o5 = 1 << 20; setup_one<T_Q8_0, false>(o5)) { d.kq8 = true; d.occ_kq8 = o5; }
    }
    if (int o6 = 1 << 20; d.ok && q8d_cuda_requested() && setup_one<T_Q8_0, false>(o6)) { d.q8d = true; d.occ_kq8 = o6; }
    if (int o7 = 1 << 20, o8 = 1 << 20; d.ok && (q8gu_cuda_requested() || d.kq) && setup_one<T_Q8_0, true>(o7) && setup_one<T_Q8_0, false>(o8)) {
        d.q8gu = true;
        d.occ_q8gu = o7;
        d.occ_kq8 = o8;
    }
    if (int o9 = 1 << 20, o10 = 1 << 20; d.ok && (q6k_cuda_requested() || d.kq) && setup_one<T_Q6_K, true>(o9) && setup_one<T_Q8_0, false>(o10)) {
        d.q6k = true;
        d.occ_q6k = o9;
        d.occ_kq8 = o10;
    }
    // Per-format (2048, 512) setup (NT = 512): a single SMEM-heavy format failing never disables other formats.
    try_setup_2048<T_Q8_0,    true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_Q4_K,    true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_Q5_K,    true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_Q6_K,    true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_IQ2_XXS, true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_IQ2_XS,  true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_IQ2_S,   true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_IQ3_XXS, true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_IQ3_S,   true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_IQ4_XS,  true>(d.ok_2048_gu, d.occ_2048_gu);
    try_setup_2048<T_Q2_0,    true>(d.ok_2048_gu, d.occ_2048_gu);

    try_setup_2048<T_Q8_0,    false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_Q4_K,    false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_Q5_K,    false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_Q6_K,    false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_Q2_0,    false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ4_NL,  false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ4_XS,  false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ2_XXS, false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ2_XS,  false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ2_S,   false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ3_XXS, false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_IQ3_S,   false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_Q5_0,    false>(d.ok_2048_d, d.occ_2048_d);
    try_setup_2048<T_Q5_1,    false>(d.ok_2048_d, d.occ_2048_d);

    // Per-format (2048, 512) WideBatch setup (NT = 256, WW = 2)
    try_setup_nt_2048<T_Q8_0,    true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_Q4_K,    true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_Q5_K,    true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_Q6_K,    true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_IQ2_XXS, true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_IQ2_XS,  true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_IQ2_S,   true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_IQ3_XXS, true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_IQ3_S,   true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_IQ4_XS,  true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);
    try_setup_nt_2048<T_Q2_0,    true>(d.ok_nt_2048_gu, d.occ_nt_2048_gu);

    try_setup_nt_2048<T_Q8_0,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_Q4_K,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_Q5_K,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_Q6_K,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_Q2_0,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ4_NL,  false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ4_XS,  false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ2_XXS, false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ2_XS,  false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ2_S,   false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ3_XXS, false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_IQ3_S,   false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_Q5_0,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);
    try_setup_nt_2048<T_Q5_1,    false>(d.ok_nt_2048_d, d.occ_nt_2048_d);

    // Phase 2 (v2) direct-register-unpack INT8 TC setup (sm_80+):
    // 64x128x128 (128 threads = 4 warps = 1M x 4N, MT=4 NR=4, 2 CTAs/SM, 255 regs/thread, 0 spills, <= 48.25 KB SMEM!)
    // Standard (2-byte blob safe): NST_A=2, NST_B=1 (IQ4_NL: NST_B=2)
    // CompactB double-buffered B (8B/16B aligned blobs, kStride=144 -> 0 bank conflicts, 45.25–46.25 KB SMEM): NST_A=1, NST_B=2
    try_setup_v2<T_Q4_K,   true,  64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_gu, d.occ_v2_64_2048_gu);
    try_setup_v2<T_Q5_K,   true,  64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_gu, d.occ_v2_64_2048_gu);
    try_setup_v2<T_Q6_K,   true,  64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_gu, d.occ_v2_64_2048_gu);
    try_setup_v2<T_Q8_0,   true,  64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_gu, d.occ_v2_64_2048_gu);
    try_setup_v2<T_IQ4_XS, true,  64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_gu, d.occ_v2_64_2048_gu);
    try_setup_v2<T_IQ3_S,  true,  64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_gu, d.occ_v2_64_2048_gu);

    try_setup_v2<T_Q4_K,   false, 64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);
    try_setup_v2<T_Q5_K,   false, 64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);
    try_setup_v2<T_Q6_K,   false, 64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);
    try_setup_v2<T_Q8_0,   false, 64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);
    try_setup_v2<T_IQ4_XS, false, 64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);
    try_setup_v2<T_IQ3_S,  false, 64, 128, 128, 2, 1, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);
    try_setup_v2<T_IQ4_NL, false, 64, 128, 128, 2, 2, 2, 2048, 512>(d.ok_v2_64_2048_d,  d.occ_v2_64_2048_d);

    // CompactB BT=64, BN=128 (2 CTAs/SM <= 49.5 KiB, MT=4 NR=4 = 16 MMAs/ldsm4, NST_B=2):
    // - Q4_K (kBK_W=256, 16B aligned): NST_A=1, NST_B=2, kStride=144 (46.25 KiB -> 2 CTAs/SM)
    // - Q8_0 (kBK_W=128, 8B aligned):  NST_A=1, NST_B=2, kStride=144 + s_scales (47.25 KiB -> 2 CTAs/SM)
    // - IQ4_XS (kBK_W=256, 8B aligned): NST_A=1, NST_B=2, kStride=144 + s_scales (47.25 KiB -> 2 CTAs/SM)
    try_setup_v2<T_Q4_K,   true,  64, 128, 128, 1, 2, 2, 2048, 512, true>(d.ok_v2_db_2048_gu, d.occ_v2_db_2048_gu);
    try_setup_v2<T_Q8_0,   true,  64, 128, 128, 1, 2, 2, 2048, 512, true>(d.ok_v2_db_2048_gu, d.occ_v2_db_2048_gu);
    try_setup_v2<T_IQ4_XS, true,  64, 128, 128, 1, 2, 2, 2048, 512, true>(d.ok_v2_db_2048_gu, d.occ_v2_db_2048_gu);

    try_setup_v2<T_Q4_K,   false, 64, 128, 128, 1, 2, 2, 2048, 512, true>(d.ok_v2_db_2048_d,  d.occ_v2_db_2048_d);
    try_setup_v2<T_Q8_0,   false, 64, 128, 128, 1, 2, 2, 2048, 512, true>(d.ok_v2_db_2048_d,  d.occ_v2_db_2048_d);
    try_setup_v2<T_IQ4_XS, false, 64, 128, 128, 1, 2, 2, 2048, 512, true>(d.ok_v2_db_2048_d,  d.occ_v2_db_2048_d);

    // BT=128, BN=128, NT=256 (8 warps = 2M x 4N), NST_A=2, NST_B=2, MIN_BLK=1 (<= 96.5 KiB opt-in SMEM):
    // Halves global weight traffic at large prefill chunks (avg_rows >= 80) with full A+B double-buffering.
    try_setup_v2<T_Q4_K,   true,  128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_gu, d.occ_v2_128_db_2048_gu);
    try_setup_v2<T_Q5_K,   true,  128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_gu, d.occ_v2_128_db_2048_gu);
    try_setup_v2<T_Q8_0,   true,  128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_gu, d.occ_v2_128_db_2048_gu);
    try_setup_v2<T_IQ4_XS, true,  128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_gu, d.occ_v2_128_db_2048_gu);

    try_setup_v2<T_Q4_K,   false, 128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_d,  d.occ_v2_128_db_2048_d);
    try_setup_v2<T_Q5_K,   false, 128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_d,  d.occ_v2_128_db_2048_d);
    try_setup_v2<T_Q8_0,   false, 128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_d,  d.occ_v2_128_db_2048_d);
    try_setup_v2<T_IQ4_XS, false, 128, 128, 256, 2, 2, 1, 2048, 512, true>(d.ok_v2_128_db_2048_d,  d.occ_v2_128_db_2048_d);

    try_setup_v2<T_Q4_K,   true,  128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_gu, d.occ_v2_128_2048_gu);
    try_setup_v2<T_Q5_K,   true,  128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_gu, d.occ_v2_128_2048_gu);
    try_setup_v2<T_Q6_K,   true,  128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_gu, d.occ_v2_128_2048_gu);
    try_setup_v2<T_Q8_0,   true,  128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_gu, d.occ_v2_128_2048_gu);
    try_setup_v2<T_IQ4_XS, true,  128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_gu, d.occ_v2_128_2048_gu);
    try_setup_v2<T_IQ3_S,  true,  128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_gu, d.occ_v2_128_2048_gu);

    try_setup_v2<T_Q4_K,   false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);
    try_setup_v2<T_Q5_K,   false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);
    try_setup_v2<T_Q6_K,   false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);
    try_setup_v2<T_Q8_0,   false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);
    try_setup_v2<T_IQ4_XS, false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);
    try_setup_v2<T_IQ3_S,  false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);
    try_setup_v2<T_IQ4_NL, false, 128, 128, 256, 2, 2, 1, 2048, 512>(d.ok_v2_128_2048_d,  d.occ_v2_128_2048_d);

    try_setup_v2<T_Q4_K,   true,  64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_gu, d.occ_v2_64_2560_gu);
    try_setup_v2<T_Q5_K,   true,  64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_gu, d.occ_v2_64_2560_gu);
    try_setup_v2<T_Q6_K,   true,  64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_gu, d.occ_v2_64_2560_gu);
    try_setup_v2<T_Q8_0,   true,  64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_gu, d.occ_v2_64_2560_gu);
    try_setup_v2<T_IQ4_XS, true,  64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_gu, d.occ_v2_64_2560_gu);
    try_setup_v2<T_IQ3_S,  true,  64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_gu, d.occ_v2_64_2560_gu);

    try_setup_v2<T_Q8_0,   false, 64, 128, 128, 2, 1, 2, 2560, 640>(d.ok_v2_64_2560_d,  d.occ_v2_64_2560_d);
    try_setup_v2<T_IQ4_NL, false, 64, 128, 128, 2, 2, 2, 2560, 640>(d.ok_v2_64_2560_d,  d.occ_v2_64_2560_d);

    try_setup_v2<T_Q4_K,   true,  64, 128, 128, 1, 2, 2, 2560, 640, true>(d.ok_v2_db_2560_gu, d.occ_v2_db_2560_gu);
    try_setup_v2<T_Q8_0,   true,  64, 128, 128, 1, 2, 2, 2560, 640, true>(d.ok_v2_db_2560_gu, d.occ_v2_db_2560_gu);
    try_setup_v2<T_IQ4_XS, true,  64, 128, 128, 1, 2, 2, 2560, 640, true>(d.ok_v2_db_2560_gu, d.occ_v2_db_2560_gu);
    try_setup_v2<T_Q8_0,   false, 64, 128, 128, 1, 2, 2, 2560, 640, true>(d.ok_v2_db_2560_d,  d.occ_v2_db_2560_d);

    try_setup_v2<T_Q4_K,   true,  128, 128, 256, 2, 2, 1, 2560, 640, true>(d.ok_v2_128_db_2560_gu, d.occ_v2_128_db_2560_gu);
    try_setup_v2<T_Q5_K,   true,  128, 128, 256, 2, 2, 1, 2560, 640, true>(d.ok_v2_128_db_2560_gu, d.occ_v2_128_db_2560_gu);
    try_setup_v2<T_Q8_0,   true,  128, 128, 256, 2, 2, 1, 2560, 640, true>(d.ok_v2_128_db_2560_gu, d.occ_v2_128_db_2560_gu);
    try_setup_v2<T_IQ4_XS, true,  128, 128, 256, 2, 2, 1, 2560, 640, true>(d.ok_v2_128_db_2560_gu, d.occ_v2_128_db_2560_gu);
    try_setup_v2<T_Q8_0,   false, 128, 128, 256, 2, 2, 1, 2560, 640, true>(d.ok_v2_128_db_2560_d,  d.occ_v2_128_db_2560_d);

    try_setup_v2<T_Q4_K,   true,  128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_gu, d.occ_v2_128_2560_gu);
    try_setup_v2<T_Q5_K,   true,  128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_gu, d.occ_v2_128_2560_gu);
    try_setup_v2<T_Q6_K,   true,  128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_gu, d.occ_v2_128_2560_gu);
    try_setup_v2<T_Q8_0,   true,  128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_gu, d.occ_v2_128_2560_gu);
    try_setup_v2<T_IQ4_XS, true,  128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_gu, d.occ_v2_128_2560_gu);
    try_setup_v2<T_IQ3_S,  true,  128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_gu, d.occ_v2_128_2560_gu);
    try_setup_v2<T_Q8_0,   false, 128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_d,  d.occ_v2_128_2560_d);
    try_setup_v2<T_IQ4_NL, false, 128, 128, 256, 2, 2, 1, 2560, 640>(d.ok_v2_128_2560_d,  d.occ_v2_128_2560_d);
    if (d.ok && nt256_requested()) {
        int o2 = 1 << 20;
        const bool ok2 = setup_nt<T_IQ2_XXS, true>(o2) && setup_nt<T_IQ2_XS, true>(o2) && setup_nt<T_IQ2_S, true>(o2) &&
                         setup_nt<T_IQ3_XXS, true>(o2) && setup_nt<T_IQ3_S, true>(o2) && setup_nt<T_IQ4_XS, true>(o2) &&
                         setup_nt<T_Q2_0, false>(o2) && setup_nt<T_IQ4_NL, false>(o2) &&
                         (!d.q2n || setup_nt<T_Q2_0, true>(o2));   // (the Q2_0 gate/up of SLENDER_PF_FUSED_Q2N=1 too)
        d.occ_nt = ok2 ? o2 : 0;
        if (!ok2) std::fprintf(stderr, "prefill fused experts (native): SLENDER_PF_FUSED_NT=256 is not available here\n");
    }
    if (d.ok && ws_requested()) {
        d.ws = setup_ws<T_IQ2_XXS, true>() && setup_ws<T_IQ2_XS, true>() && setup_ws<T_IQ2_S, true>() &&
               setup_ws<T_IQ3_XXS, true>() && setup_ws<T_IQ3_S, true>() && setup_ws<T_IQ4_XS, true>() &&
               setup_ws<T_Q2_0, false>() && setup_ws<T_IQ4_NL, false>() &&
               (!d.q2n || setup_ws<T_Q2_0, true>());   // (the Q2_0 gate/up of SLENDER_PF_FUSED_Q2N=1 too)
        if (!d.ws) std::fprintf(stderr, "prefill fused experts (native): SLENDER_PF_FUSED_WS=1 is not available here\n");
    }
    cudaGetLastError();
#endif
    return d;
}

#if defined(__HIPCC__)
// opt-in on top of SLENDER_PF_FUSED=1: SLENDER_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// SLENDER_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0; }
#endif
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && (dev_info().t75 || dev_info().q2n))   // Q2_0 gate/up: the Turing opt-in, or SLENDER_PF_FUSED_Q2N=1 on sm_80+
#endif
#if defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().w12)   // gfx12: the native Q2_0 pack's gate/up on native_w11_kernel (64-value blocks)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
#endif
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0) && kq_on())
#endif
        ;
}
#if defined(__HIPCC__)
// d_covered on this device: SLENDER_PF_F16=1 also takes Q8_0 down on gfx11 without SLENDER_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
// gfx1151: a Q8_0 down (UD-IQ4_XS and UD-Q4_K_XL keep five layers of it) takes the F16 matrix-core kernel without SLENDER_PF_F16,
// whose output differs from the int8 kernels' only for that layer; every other format keeps the bits it has.  Without it those
// layers leave the fused path for MMQ: UD-IQ4_XS 4K / 8K prompts 1,057 / 1,128 against 1,192 / 1,257 tok/s with it (Windows
// gfx1151, eng034 with SLENDER_PF_F16=1, which also covers these layers; A/B in phaseA-tests/strix-u).  SLENDER_PF_Q8D_F16=0 turns it off.
bool q8d_f16_default(const DevInfo& d) {
    if (d.w12 || !d.g1151) return false;
    static const bool off = [] { const char* v = std::getenv("SLENDER_PF_Q8D_F16"); return v != nullptr && v[0] == '0'; }();
    return !off;
}
#endif
bool d_covered_on(int t, const DevInfo& d) {
#if defined(__HIPCC__)
    if (t == T_Q8_0 && !d.w12 && (f16::requested() || q8d_f16_default(d))) return true;
#endif
    (void) d;
    return d_covered(t);
}
bool geom_ok(int n_embd, int n_ff) {
    return (n_embd == 2560 && n_ff == 640) || (n_embd == 2048 && n_ff == 512);
}
#if defined(__HIPCC__)
// SLENDER_PF_F16=1 on gfx1151 (the one gfx11 part this was run on): Qwen4-35B-A3B's Q8_0 / Q8_0 experts on native_f16_kernel
bool q8_f16_2048(int n_embd, int n_ff, const DevInfo& d) {
    return d.ok && d.g1151 && n_embd == 2048 && n_ff == 512 && f16::requested();
}
#endif
bool is_kq_or_q8(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_Q8_0 || t == T_Q5_0 || t == T_Q5_1; }
#if !defined(__HIPCC__)
bool is_kqd_2048_pair(int gu_type, int d_type) {
    // Qwen4 n_ff=512 (D_ROWS_K % 256 == 0) expert pairs gated by SLENDER_PF_FUSED_KQD:
    // (Q4_K|Q5_K -> Q5_K|Q6_K|Q4_K|Q5_1|Q8_0), (Q6_K -> Q6_K|Q8_0), (Q8_0 -> Q8_0), (IQ4_XS -> Q4_K), and K-quant downs.
    if ((gu_type == T_Q4_K || gu_type == T_Q5_K) &&
        (d_type == T_Q4_K || d_type == T_Q5_K || d_type == T_Q6_K || d_type == T_Q5_1 || d_type == T_Q8_0)) return true;
    if (gu_type == T_Q6_K && (d_type == T_Q6_K || d_type == T_Q8_0)) return true;
    if (gu_type == T_Q8_0 && d_type == T_Q8_0) return true;
    if (gu_type == T_IQ4_XS && d_type == T_Q4_K) return true;
    return d_type == T_Q4_K || d_type == T_Q5_K || d_type == T_Q6_K;
}
#endif
bool wide_fast_path(const NativeGeom& g, const DevInfo& d) {
    if (g.n_embd == 2048 && g.n_ff == 512) {
        return (d.ok_nt_2048_gu & type_bit(g.gu_type)) != 0 && (d.ok_nt_2048_d & type_bit(g.d_type)) != 0;
    }
    return g.n_embd == 2560 && g.n_ff == 640 && !is_kq_or_q8(g.gu_type) && !is_kq_or_q8(g.d_type) &&
           (d.occ_nt > 0 || d.ws);
}
bool gu_covered_on(int t, int n_embd, int n_ff, const DevInfo& d) {
    if (!geom_ok(n_embd, n_ff)) return false;
#if defined(__HIPCC__)
#if !defined(SLENDER_HIP_GFX906)
    if (slender::kernels::hip_moe_prefill_kq_gu_supported(t, n_embd, n_ff)) return true;
#endif
    if (t == T_Q8_0) return q8_f16_2048(n_embd, n_ff, d);
    return d.ok && gu_covered(t);
#else
    if (n_embd == 2048 && n_ff == 512) {
        return (d.ok_2048_gu & type_bit(t)) != 0;
    }
    if (!d.ok) return false;
    if (d.t75) return t == T_Q2_0;
    if (t == T_Q4_K || t == T_Q5_K) return d.kq;
    if (t == T_Q8_0) return d.q8gu;
    if (t == T_Q6_K) return d.q6k;
    return gu_covered(t);
#endif
}
bool d_covered_geom(int t, int n_embd, int n_ff, const DevInfo& d) {
    if (!geom_ok(n_embd, n_ff)) return false;
#if defined(__HIPCC__)
#if !defined(SLENDER_HIP_GFX906)
    if (slender::kernels::hip_moe_prefill_kq_d_supported(t, n_embd, n_ff)) return true;
#endif
    return d.ok && d_covered_on(t, d);
#else
    if (n_embd == 2048 && n_ff == 512) {
        return (d.ok_2048_d & type_bit(t)) != 0;
    }
    if (!d.ok) return false;
    if (d.t75) return t == T_Q2_0;
    if (t == T_Q5_0) return d.q50;
    if (t == T_Q5_1) return d.kq;
    if (t == T_Q8_0) return d.kq8 || d.q8d || d.q8gu || d.q6k;
    return d_covered_on(t, d);
#endif
}

#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
#else
template <int T, bool GU, int N_EMBD = 2560, int N_FF = 640>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4)
        native_kernel<T, GU, 4, THREADS, false, N_EMBD, N_FF><<<grid, THREADS, smem_bytes(T, 4, host_astages(), THREADS, false, GU, N_FF), s>>>(
            b, g, tb, a, src, o, dm);
    else
        native_kernel<T, GU, 2, THREADS, false, N_EMBD, N_FF><<<grid, THREADS, smem_bytes(T, 2, host_astages(), THREADS, false, GU, N_FF), s>>>(
            b, g, tb, a, src, o, dm);
}
template <int T, bool GU, int BT, int BN, int NT, int NST_A, int NST_B, int MIN_BLK, int N_EMBD, int N_FF, bool CompactB = false>
void launch_v2_one(unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
                   const int32_t* src, void* out, float* dm, cudaStream_t s) {
    constexpr size_t sm = v2_smem_bytes<T, GU, BT, BN, NT, NST_A, NST_B, CompactB>();
    native_v2_kernel<T, GU, BT, BN, NT, NST_A, NST_B, MIN_BLK, N_EMBD, N_FF, CompactB><<<grid, NT, sm, s>>>(
        b, g, tb, (const uint8_t*) act, src, (uint8_t*) out, dm);
}
bool v2_compact_b_ok(const Batch& b, const NativeGeom& g, bool gu, int wt) {
    static const bool compact_kq = [] {
        const char* v = std::getenv("SLENDER_PF_V2_COMPACT_KQ");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    uintptr_t align_mask = 0u;
    if (wt == T_Q8_0) {
        align_mask = 7u;
    } else if (wt == T_IQ4_XS) {
        if (!compact_kq) return false;
        align_mask = 7u;
    } else if (wt == T_Q4_K || wt == T_Q5_K) {
        if (!compact_kq) return false;
        align_mask = 15u;
    } else {
        return false;
    }
    const uintptr_t geom_bits = gu ? ((uintptr_t) g.gu_row | (uintptr_t) g.up_off)
                                   : ((uintptr_t) g.d_row | (uintptr_t) g.down_off);
    if ((geom_bits & align_mask) != 0u) return false;
    for (int e = b.e0; e < b.e1; ++e) {
        if (b.blob[e - b.e0] == nullptr) continue;
        if ((reinterpret_cast<uintptr_t>(b.blob[e - b.e0]) & align_mask) != 0u) return false;
    }
    return true;
}
template <int N_EMBD, int N_FF>
bool launch_v2_gu(bool use_db, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* xa,
                  const int32_t* src, void* ha, cudaStream_t s) {
    if (use_db) {
        switch (g.gu_type) {
            case T_Q4_K:   launch_v2_one<T_Q4_K,   true, 64, 128, 128, 1, 2, 2, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            case T_Q8_0:   launch_v2_one<T_Q8_0,   true, 64, 128, 128, 1, 2, 2, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            case T_IQ4_XS: launch_v2_one<T_IQ4_XS, true, 64, 128, 128, 1, 2, 2, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            default: break;
        }
    }
    switch (g.gu_type) {
        case T_Q4_K:   launch_v2_one<T_Q4_K,   true, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_Q5_K:   launch_v2_one<T_Q5_K,   true, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_Q6_K:   launch_v2_one<T_Q6_K,   true, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_Q8_0:   launch_v2_one<T_Q8_0,   true, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_IQ4_XS: launch_v2_one<T_IQ4_XS, true, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_IQ3_S:  launch_v2_one<T_IQ3_S,  true, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        default: return false;
    }
}
template <int N_EMBD, int N_FF>
bool launch_v2_128_gu(bool use_db, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* xa,
                      const int32_t* src, void* ha, cudaStream_t s) {
    if (use_db) {
        switch (g.gu_type) {
            case T_Q4_K:   launch_v2_one<T_Q4_K,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            case T_Q5_K:   launch_v2_one<T_Q5_K,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            case T_Q8_0:   launch_v2_one<T_Q8_0,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            case T_IQ4_XS: launch_v2_one<T_IQ4_XS, true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
            default: break;
        }
    }
    switch (g.gu_type) {
        case T_Q4_K:   launch_v2_one<T_Q4_K,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_Q5_K:   launch_v2_one<T_Q5_K,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_Q6_K:   launch_v2_one<T_Q6_K,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_Q8_0:   launch_v2_one<T_Q8_0,   true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_IQ4_XS: launch_v2_one<T_IQ4_XS, true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        case T_IQ3_S:  launch_v2_one<T_IQ3_S,  true, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, xa, src, ha, nullptr, s); return true;
        default: return false;
    }
}
template <int N_EMBD, int N_FF>
bool launch_v2_d(bool use_db, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* ha,
                 const int32_t* src, float* dm, cudaStream_t s) {
    if (use_db) {
        if (g.d_type == T_Q8_0) {
            launch_v2_one<T_Q8_0, false, 64, 128, 128, 1, 2, 2, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s);
            return true;
        }
        if constexpr (N_FF % 256 == 0) {
            switch (g.d_type) {
                case T_Q4_K:   launch_v2_one<T_Q4_K,   false, 64, 128, 128, 1, 2, 2, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
                case T_IQ4_XS: launch_v2_one<T_IQ4_XS, false, 64, 128, 128, 1, 2, 2, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
                default: break;
            }
        }
    }
    if constexpr (N_FF % 256 == 0) {
        switch (g.d_type) {
            case T_Q4_K:   launch_v2_one<T_Q4_K,   false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_Q5_K:   launch_v2_one<T_Q5_K,   false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_Q6_K:   launch_v2_one<T_Q6_K,   false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_Q8_0:   launch_v2_one<T_Q8_0,   false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ4_XS: launch_v2_one<T_IQ4_XS, false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ3_S:  launch_v2_one<T_IQ3_S,  false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ4_NL: launch_v2_one<T_IQ4_NL, false, 64, 128, 128, 2, 2, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            default: return false;
        }
    } else {
        switch (g.d_type) {
            case T_Q8_0:   launch_v2_one<T_Q8_0,   false, 64, 128, 128, 2, 1, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ4_NL: launch_v2_one<T_IQ4_NL, false, 64, 128, 128, 2, 2, 2, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            default: return false;
        }
    }
}
template <int N_EMBD, int N_FF>
bool launch_v2_128_d(bool use_db, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* ha,
                     const int32_t* src, float* dm, cudaStream_t s) {
    if (use_db) {
        if (g.d_type == T_Q8_0) {
            launch_v2_one<T_Q8_0, false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s);
            return true;
        }
        if constexpr (N_FF % 256 == 0) {
            switch (g.d_type) {
                case T_Q4_K:   launch_v2_one<T_Q4_K,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
                case T_Q5_K:   launch_v2_one<T_Q5_K,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
                case T_IQ4_XS: launch_v2_one<T_IQ4_XS, false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF, true>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
                default: break;
            }
        }
    }
    if constexpr (N_FF % 256 == 0) {
        switch (g.d_type) {
            case T_Q4_K:   launch_v2_one<T_Q4_K,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_Q5_K:   launch_v2_one<T_Q5_K,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_Q6_K:   launch_v2_one<T_Q6_K,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_Q8_0:   launch_v2_one<T_Q8_0,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ4_XS: launch_v2_one<T_IQ4_XS, false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ3_S:  launch_v2_one<T_IQ3_S,  false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ4_NL: launch_v2_one<T_IQ4_NL, false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            default: return false;
        }
    } else {
        switch (g.d_type) {
            case T_Q8_0:   launch_v2_one<T_Q8_0,   false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            case T_IQ4_NL: launch_v2_one<T_IQ4_NL, false, 128, 128, 256, 2, 2, 1, N_EMBD, N_FF>(grid, b, g, tb, ha, src, nullptr, dm, s); return true;
            default: return false;
        }
    }
}
template <int N_EMBD, int N_FF>
void launch_v1_gu(int ww, unsigned g_gu, const Batch& b, const NativeGeom& g, const Tables& tb,
                  const void* xa, const int32_t* src, void* ha, cudaStream_t s) {
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS:  launch<T_IQ2_XS,  true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S:   launch<T_IQ2_S,   true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S:   launch<T_IQ3_S,   true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ4_XS:  launch<T_IQ4_XS,  true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0:    launch<T_Q2_0,    true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q8_0:    launch<T_Q8_0,    true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q4_K:    launch<T_Q4_K,    true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q5_K:    launch<T_Q5_K,    true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q6_K:    launch<T_Q6_K,    true, N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default:
            std::fprintf(stderr, "prefill fused experts (native): unsupported gu_type %d\n", g.gu_type);
            std::exit(1);
    }
}
template <int N_EMBD, int N_FF>
void launch_v1_d(int ww, unsigned g_d, const Batch& b, const NativeGeom& g, const Tables& tb,
                 const void* ha, const int32_t* src, float* dm, cudaStream_t s) {
    if constexpr (N_FF % 256 == 0) {
        switch (g.d_type) {
            case T_Q2_0:    launch<T_Q2_0,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ4_NL:  launch<T_IQ4_NL,  false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q8_0:    launch<T_Q8_0,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q4_K:    launch<T_Q4_K,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q5_K:    launch<T_Q5_K,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q6_K:    launch<T_Q6_K,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ4_XS:  launch<T_IQ4_XS,  false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ2_XXS: launch<T_IQ2_XXS, false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ2_XS:  launch<T_IQ2_XS,  false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ2_S:   launch<T_IQ2_S,   false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ3_XXS: launch<T_IQ3_XXS, false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ3_S:   launch<T_IQ3_S,   false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q5_0:    launch<T_Q5_0,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q5_1:    launch<T_Q5_1,    false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            default:
                std::fprintf(stderr, "prefill fused experts (native): unsupported d_type %d\n", g.d_type);
                std::exit(1);
        }
    } else {
        switch (g.d_type) {
            case T_Q2_0:   launch<T_Q2_0,   false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_IQ4_NL: launch<T_IQ4_NL, false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q5_0:   launch<T_Q5_0,   false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q5_1:   launch<T_Q5_1,   false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            case T_Q8_0:   launch<T_Q8_0,   false, N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s); break;
            default:
                std::fprintf(stderr, "prefill fused experts (native): unsupported d_type %d for N_FF=%d\n", g.d_type, N_FF);
                std::exit(1);
        }
    }
}
template <int N_EMBD, int N_FF>
void launch_geom(int ww, unsigned g_gu, unsigned g_d, const Batch& b, const NativeGeom& g, const Tables& tb,
                 const void* xa, const int32_t* src, void* ha, float* dm, cudaStream_t s) {
    launch_v1_gu<N_EMBD, N_FF>(ww, g_gu, b, g, tb, xa, src, ha, s);
    launch_v1_d<N_EMBD, N_FF>(ww, g_d, b, g, tb, ha, src, dm, s);
}
template <int T, bool GU>
void launch_nt_2048(unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
                    const int32_t* src, void* out, float* dm, cudaStream_t s) {
#if SLENDER_PF_WIDE_PARAMS
    native_kernel<T, GU, 2, 256, false, 2048, 512><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, GU, 512), s>>>(
        b, g, tb, (const uint8_t*) act, src, (uint8_t*) out, dm);
#else
    (void) grid; (void) b; (void) g; (void) tb; (void) act; (void) src; (void) out; (void) dm; (void) s;
#endif
}
void launch_wide_2048(unsigned g_gu, unsigned g_d, const WideBatch& b, const NativeGeom& g, const Tables& tb,
                      const void* xa, const int32_t* src, void* ha, float* dm, cudaStream_t s) {
    switch (g.gu_type) {
        case T_IQ2_XXS: launch_nt_2048<T_IQ2_XXS, true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS:  launch_nt_2048<T_IQ2_XS,  true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S:   launch_nt_2048<T_IQ2_S,   true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch_nt_2048<T_IQ3_XXS, true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S:   launch_nt_2048<T_IQ3_S,   true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ4_XS:  launch_nt_2048<T_IQ4_XS,  true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0:    launch_nt_2048<T_Q2_0,    true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q8_0:    launch_nt_2048<T_Q8_0,    true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q4_K:    launch_nt_2048<T_Q4_K,    true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q5_K:    launch_nt_2048<T_Q5_K,    true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q6_K:    launch_nt_2048<T_Q6_K,    true>(g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default:
            std::fprintf(stderr, "prefill fused experts (native, NT = 256, 2048x512): unsupported gu_type %d\n", g.gu_type);
            std::exit(1);
    }
    switch (g.d_type) {
        case T_Q2_0:    launch_nt_2048<T_Q2_0,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ4_NL:  launch_nt_2048<T_IQ4_NL,  false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_Q8_0:    launch_nt_2048<T_Q8_0,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_Q4_K:    launch_nt_2048<T_Q4_K,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_Q5_K:    launch_nt_2048<T_Q5_K,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_Q6_K:    launch_nt_2048<T_Q6_K,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ4_XS:  launch_nt_2048<T_IQ4_XS,  false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ2_XXS: launch_nt_2048<T_IQ2_XXS, false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ2_XS:  launch_nt_2048<T_IQ2_XS,  false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ2_S:   launch_nt_2048<T_IQ2_S,   false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ3_XXS: launch_nt_2048<T_IQ3_XXS, false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_IQ3_S:   launch_nt_2048<T_IQ3_S,   false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_Q5_0:    launch_nt_2048<T_Q5_0,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        case T_Q5_1:    launch_nt_2048<T_Q5_1,    false>(g_d, b, g, tb, ha, src, nullptr, dm, s); break;
        default:
            std::fprintf(stderr, "prefill fused experts (native, NT = 256, 2048x512): unsupported d_type %d\n", g.d_type);
            std::exit(1);
    }
}
#endif
// the NT = 256 kernels (WW 2), their F16 form (SLENDER_PF_FUSED_F16) or the warp-specialized kernel (ws:
// SLENDER_PF_FUSED_WS)
template <int T, bool GU>
void launch(bool ws, unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
#if SLENDER_PF_WIDE_PARAMS
#if !defined(__HIPCC__)   // (native_ws_kernel and the F16 path are CUDA only; d.ws is never set on HIP)
    if (ws)
        native_ws_kernel<T, GU><<<grid, WS_THREADS, ws_smem_bytes(T), s>>>(b, g, tb, a, src, o, dm);
    else if (f16c_requested())
        native_kernel<T, GU, 2, 256, true><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, true, GU, 640), s>>>(b, g, tb, a, src, o, dm);
    else
#else
    (void) ws;
#endif
    native_kernel<T, GU, 2, 256><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, GU, 640), s>>>(b, g, tb, a, src, o, dm);
#else
    (void) ws; (void) grid; (void) b; (void) g; (void) tb; (void) a; (void) src; (void) o; (void) dm; (void) s;
#endif
}

#if !defined(__HIPCC__)
// Weight-staging guard (fused_tile::StagedGuard): verifies device/managed memory and 2-byte alignment of expert blobs
// and row/offset geometry on the first 256 launches; falls back cleanly to unstaged WW=4 (identical bits) on mismatch.
std::mutex g_staged_mu;
slender::prefill::fused_tile::StagedGuard g_staged_guard;
int g_staged_fallbacks = 0;

bool staged_blobs_ok(const Batch& b, const NativeGeom& g) {
    namespace ft = slender::prefill::fused_tile;
    {
        std::lock_guard<std::mutex> lk(g_staged_mu);
        const ft::StagedGuard::Step st = g_staged_guard.next();
        if (st == ft::StagedGuard::Step::kTrust) return true;
        if (st == ft::StagedGuard::Step::kUnstaged) { ++g_staged_fallbacks; return false; }
    }
    char why[256];
    why[0] = 0;
    bool ok = ft::staged_geometry_ok(g.gu_row, g.d_row, g.up_off, g.down_off);
    if (!ok) {
        std::snprintf(why, sizeof why, "rows and offsets must be 2-byte aligned (gu_row %zu d_row %zu up_off %zu down_off %zu)",
                      g.gu_row, g.d_row, g.up_off, g.down_off);
    } else {
        for (int e = b.e0; e < b.e1; ++e) {
            const uint8_t* p = b.blob[e - b.e0];
            if (p == nullptr) continue;
            cudaPointerAttributes pa{};
            ft::BlobMem m = ft::BlobMem::kUnknown;
            if (cudaPointerGetAttributes(&pa, p) != cudaSuccess) cudaGetLastError();
            else m = pa.type == cudaMemoryTypeDevice ? ft::BlobMem::kDevice
                   : pa.type == cudaMemoryTypeManaged ? ft::BlobMem::kManaged
                   : pa.type == cudaMemoryTypeHost ? ft::BlobMem::kHost : ft::BlobMem::kUnregistered;
            if (!ft::staged_blob_ok(m, reinterpret_cast<uintptr_t>(p))) {
                std::snprintf(why, sizeof why, "expert blobs must be in device memory at 2-byte aligned addresses (expert %d: %p, memory type %d)",
                              e, (const void*) p, (int) pa.type);
                ok = false;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_staged_mu);
    if (g_staged_guard.report(ok))
        std::fprintf(stderr, "prefill fused experts (native): %s; this launch and every later one in this process take the unstaged kernel (same results, slower)\n", why);
    if (!ok) ++g_staged_fallbacks;
    return ok;
}

int forced_ww() {
    static const int forced = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    return forced;
}
int pick_ww(int64_t n, int n_expert, bool staged, bool wide, int kq, bool kqd_geo) {
    const int forced = forced_ww();
    if (forced) return forced;
    const DevInfo& d = dev_info();
    const bool mid_all = d.s120_mid_all_env < 0 ? (kqd_geo || slender::prefill::fused_tile::kS120MidAllDefault)
                                                : (d.s120_mid_all_env != 0);
    const slender::prefill::fused_tile::Pick pk =
        slender::prefill::fused_tile::pick({d.s120, d.s121, d.sms, d.s86, mid_all}, n, n_expert, staged, wide, kq);
    using slender::prefill::fused_tile::Why;
    if (pk.why != Why::kBand) {
        static const bool dbg = [] { const char* v = std::getenv("SLENDER_PF_TILE_DEBUG"); return v != nullptr && v[0] == '1'; }();
        if (dbg) {
            const double avg = (double) n / std::max(n_expert, 1);
            const char* cls = pk.why == Why::kS121 ? "s121" : pk.why == Why::kS120Small ? "s120 small"
                            : pk.why == Why::kStaged ? "staged" : pk.why == Why::kS86Wide ? "s86 wide"
                            : pk.why == Why::kS86Kq ? "s86 kq" : pk.why == Why::kS120Kq ? "s120 kq" : "s120";
            std::fprintf(stderr, "slenderengine: fused tile: rows %lld experts %d avg %.1f %s yes -> ww %d\n",
                         (long long) n, n_expert, avg, cls, pk.ww);
        }
    }
    return pk.ww;
}
int launch_ww(const Batch& b, const NativeGeom& g, int64_t n, int n_expert, bool staged, bool wide, int kq = 0) {
    const DevInfo& dv = dev_info();
    if (dv.t75) {
        const int f = forced_ww();
        return f != 0 ? f : slender::prefill::fused_tile::t75_pick(n, n_expert, g.gu_type == T_Q2_0);
    }
    if ((staged || sw_on(g.d_type, false, g.n_ff)) && !staged_blobs_ok(b, g))
        return slender::prefill::fused_tile::kUnstagedWw;
    return pick_ww(n, n_expert, staged, wide, kq, g.n_ff % 256 == 0);
}
#endif

}  // namespace

bool gfx12_iq2s_default() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED_IQ2S");
        const char* all = std::getenv("SLENDER_PF_FUSED");
        // ON by default on gfx12 (owner decision 11-01, amd-q RESULTS.md section 12; the quick quality suite lost 2 of 19 tasks with it on, the full suite
        // decided).  SLENDER_PF_FUSED_IQ2S=0 turns it off, as does SLENDER_PF_FUSED=0.
        return slender::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}

bool native_supported(int gu_type, int d_type, int n_embd, int n_ff) {
    static const bool off = [] {   // SLENDER_PF_FUSED_NATIVE=0: the native packs keep MMQ under SLENDER_PF_FUSED=1 (A/B)
        const char* v = std::getenv("SLENDER_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (SLENDER_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S, IQ3_XXS and (148-amd) Q2_0 gate/up (R9700: prompt +13..+20%, first-token KL against the FP16
    // prompt path equal to MMQ's within noise, 96 prompts each; Q2_0: prompt 4K +16.7%, 20K +19.0%, teacher-forced KL 0.0004 / 0.0016,
    // tasks equal to MMQ's); SLENDER_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    static const int env = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (off || env == 0 || !geom_ok(n_embd, n_ff)) return false;
    if (slender::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;   // the small-card prompt path (pf_fused_override.hpp)
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (slender::kernels::hip_moe_prefill_kq_supported(gu_type, d_type, n_embd, n_ff)) return true;
#endif
    const DevInfo& d = dev_info();
    if (!gu_covered_on(gu_type, n_embd, n_ff, d) || !d_covered_geom(d_type, n_embd, n_ff, d)) return false;
#if !defined(__HIPCC__)
    if (n_embd == 2048 && n_ff == 512) {
        // Qwen4-35B-A3B (2048, 512; D_ROWS_K % 256 == 0):
        // KQD pairs (Q4_K/Q5_K -> Q5_K/Q6_K/Q4_K, Q6_K -> Q6_K, Q8_0 -> Q8_0, IQ4_XS -> Q4_K, etc.) are controlled by
        // SLENDER_PF_FUSED_KQD (default ON on sm_120, sm_89, sm_86; SLENDER_PF_FUSED_KQD=0 disables; =1 enables on sm_80+).
        if (is_kqd_2048_pair(gu_type, d_type)) {
            if (d.kqd_env == 0) return false;
            if (env < 0) return d.kqd_on && d.sms >= 32 && !d.t75;
            return requested();
        }
        if (env < 0) return (d.s120 || d.s86) && d.sms >= 32 && !d.t75;
        return requested();
    }
    if (n_embd != 2560 || n_ff != 640) return false;
    // (2560, 640) Flash-Next / Qwen3.5 pairs:
    if (gu_type == T_Q8_0) {
        return d_type == T_Q8_0 && d.ok && d.q8gu && d.occ_nt <= 0 && !d.ws && (q8gu_cuda_requested() || env > 0);
    }
    if (gu_type == T_Q6_K) {
        return d_type == T_Q8_0 && d.ok && d.q6k && d.occ_nt <= 0 && !d.ws && (q6k_cuda_requested() || env > 0);
    }
    if (d_type == T_Q8_0 && gu_type != T_Q4_K && gu_type != T_Q5_K) {
        return gu_type != T_Q2_0 && d.ok && d.q8d && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    if (gu_type == T_Q4_K || gu_type == T_Q5_K || d_type == T_Q5_1 || d_type == T_Q8_0) {
        return (gu_type == T_Q4_K || gu_type == T_Q5_K) && (d_type == T_Q5_1 || (d_type == T_Q8_0 && d.kq8)) &&
               d.ok && d.kq && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    if (d_type == T_Q5_0) {
        return d.ok && d.q50 && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    if (env < 0) {
        // the native Q2_0 pack's Q2_0 / Q2_0 layers: only with SLENDER_PF_FUSED_Q2N=1 (d.q2n), on any sm_80+ card
        if (gu_type == T_Q2_0) return d.ok && d.q2n && d_type == T_Q2_0;
        if (!slender::prefill::fused_tile::default_gate_format(gu_type)) return false;
        if (d_type != T_Q2_0 && d_type != T_IQ4_NL) return false;
        static const int sm40_env = slender::prefill::fused_tile::sm40_env_of(std::getenv("SLENDER_PF_FUSED_SM40"));
        const bool staged_gu = sw_on(gu_type, true, 640);
        return d.ok && !d.t75 &&
               (slender::prefill::fused_tile::default_takes_env(env, {d.s120, d.s121, d.sms, d.s86}, sm40_env, staged_gu, true, gu_type) ||
                ((d.s120 || d.s89) && d.sms >= 32 && d.sms < 40 && staged_gu));
    }
    if (gu_type == T_Q2_0 && d_type != T_Q2_0) return false;   // the opt-in takes the Q2_0 / Q2_0 pair only for (2560, 640)
    return requested();
#else
#if !defined(SLENDER_HIP_GFX906)
    if (slender::kernels::hip_moe_prefill_kq_supported(gu_type, d_type, n_embd, n_ff)) return true;
#endif
    if (gu_type == T_Q8_0) return d_type == T_Q8_0 && requested();   // (gu_covered_on: SLENDER_PF_F16=1, 2048 x 512)
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS && !(gu_type == T_Q2_0 && slender::core::kGfx12PromptDefaultsOn) &&
        !(gfx12_iq2s_default() && (gu_type == T_IQ2_S || gu_type == T_IQ4_XS))) return false;
    if (env < 0) return d.w12;
    return requested() || d.w12;
#endif
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (slender::kernels::hip_native_prefill_moe_enabled()) {
        slender::kernels::hip_moe_prefill_f32_to_f16(x, rows, cols, xa, stream);
        ck(cudaGetLastError(), "quantize_act_native (hip f16)");
        return;
    }
#endif
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

void scatter_row_weights(const int32_t* slot, const float* w_in, float* row_w, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    scatter_row_weights_kernel<<<blocks(n_rows, 256), 256, 0, (cudaStream_t) stream>>>(slot, w_in, row_w, n_rows);
    ck(cudaGetLastError(), "scatter_row_weights");
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (b.scatter_acc == nullptr && slender::kernels::hip_moe_prefill_kq(b, g, n_expert, n, scratch, xa, src, ha, dm, s)) {
        ck(cudaGetLastError(), "experts_native (hip_prefill_kq)");
        return;
    }
#endif
    const DevInfo& d = dev_info();
    if (!gu_covered_on(g.gu_type, g.n_embd, g.n_ff, d) || !d_covered_geom(g.d_type, g.n_embd, g.n_ff, d)) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d (%dx%d) are not covered here\n",
                     g.gu_type, g.d_type, g.n_embd, g.n_ff);
        std::exit(1);
    }
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
#ifdef SLENDER_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS || g.gu_type == T_Q2_0;
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL;
#endif
        if (d.w12 && b.scatter_acc == nullptr && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
            std::exit(1);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * ((2 * g.n_ff) / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (g.n_embd / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define SLENDER_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // SLENDER_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d (gfx12's WMMA layout differs, so it keeps the int8 kernels; 2560x640 only)
        const bool f16 = !d.w12 && g.n_embd == 2560 && g.n_ff == 640 && f16::requested();
        const bool f16_q8d = !f16 && g.n_embd == 2560 && g.n_ff == 640 && g.d_type == T_Q8_0 && q8d_f16_default(d);   // (the Q8_0 down only)
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
#define SLENDER_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (g.gu_type == T_Q8_0) {   // Q8_0 / Q8_0 at 2048 x 512 only (native_supported)
            if (g.n_embd != 2048 || g.n_ff != 512 || g.d_type != T_Q8_0) {
                std::fprintf(stderr, "prefill fused experts (native): Q8_0 gate/up takes the 2048x512 Q8_0 / Q8_0 pair only\n");
                std::exit(1);
            }
            const unsigned g8_gu = (unsigned) std::max<int64_t>(1, tiles * (512 / 64));
            const unsigned g8_d = (unsigned) std::max<int64_t>(1, tiles * (2048 / f16::ROWS));
            if (f16_wide) {
                native_f16_kernel<T_Q8_0, true, 2 * kTileRows, 2048, 512><<<g8_gu, f16::THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr);
                native_f16_kernel<T_Q8_0, false, 2 * kTileRows, 2048, 512><<<g8_d, f16::THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            } else {
                native_f16_kernel<T_Q8_0, true, kTileRows, 2048, 512><<<g8_gu, f16::THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr);
                native_f16_kernel<T_Q8_0, false, kTileRows, 2048, 512><<<g8_d, f16::THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            }
            ck(cudaGetLastError(), "experts_native (Q8_0, 2048x512)");
            return;
        }
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define SLENDER_F16_GU(T) SLENDER_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: SLENDER_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: SLENDER_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: SLENDER_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: SLENDER_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: SLENDER_F16_GU(T_IQ3_S); break;
                default: SLENDER_F16_GU(T_IQ4_XS); break;
            }
#undef SLENDER_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: SLENDER_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: SLENDER_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: SLENDER_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: SLENDER_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: SLENDER_NW_GU(T_IQ3_S); break;
            case T_Q2_0: SLENDER_NW_GU(T_Q2_0); break;
            case T_Q4_K: SLENDER_NW_GU(T_Q4_K); break;
            case T_Q5_K: SLENDER_NW_GU(T_Q5_K); break;
            default: SLENDER_NW_GU(T_IQ4_XS); break;
        }
#undef SLENDER_NW_GU
#define SLENDER_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (b.scatter_acc == nullptr && f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s);
        else if (b.scatter_acc == nullptr && ((f16 && f16_d(g.d_type)) || f16_q8d)) {
            if (g.d_type == T_Q2_0) SLENDER_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) SLENDER_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else SLENDER_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) SLENDER_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_1) SLENDER_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) SLENDER_NW_D(T_Q8_0);
        else SLENDER_NW_D(T_IQ4_NL);
#undef SLENDER_NW_D
#undef SLENDER_F16_LAUNCH
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#else
    if ((nt256_requested() || d.ws) && wide_fast_path(g, d)) {   // SLENDER_PF_FUSED_NT=256 / _F16 / _WS: the kernels that take a WideBatch
        WideBatch w;
        w.e0 = b.e0;
        w.e1 = b.e1;
        w.scatter_acc = b.scatter_acc;
        w.scatter_tok = b.scatter_tok;
        w.scatter_w = b.scatter_w;
        std::copy(b.blob, b.blob + (b.e1 - b.e0), w.blob);
        experts_native(w, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        return;
    }
    const bool kqd_geo = (g.n_ff % 256 == 0);
    const bool staged = sw_on(g.gu_type, true, g.n_ff) ||
                        (kqd_geo && sw_on(g.d_type, false, g.n_ff) && slender::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));
    const bool wide = g.gu_type == T_Q6_K || g.gu_type == T_Q8_0 ||
                      (kqd_geo && slender::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));
    const int kq_kind = kqd_geo ? 0 : slender::prefill::fused_tile::kq_flash_kind(g.gu_type, g.d_type);
    const int ww = launch_ww(b, g, n, n_expert, staged, wide, kq_kind);
    auto occ_2560_gu = [&](int t) {
        if (t == T_Q4_K || t == T_Q5_K) return d.occ_kq;
        if (t == T_Q8_0) return d.occ_q8gu;
        if (t == T_Q6_K) return d.occ_q6k;
        return d.occ;
    };
    auto occ_2560_d = [&](int t) {
        if (t == T_Q5_1) return d.occ_kq;
        if (t == T_Q8_0) return d.occ_kq8;
        if (t == T_Q5_0) return d.occ_q50;
        return d.occ;
    };
    const int occ_gu = (g.n_embd == 2048 && g.n_ff == 512) ? (int) d.occ_2048_gu[g.gu_type] : occ_2560_gu(g.gu_type);
    const int occ_d = (g.n_embd == 2048 && g.n_ff == 512) ? (int) d.occ_2048_d[g.d_type] : occ_2560_d(g.d_type);
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const bool is_2048 = (g.n_embd == 2048 && g.n_ff == 512);
    const bool try_v2 = v2_enabled() && !d.t75 && staged_blobs_ok(b, g);
    const int bt128_mode = v2_bt128_mode();
    const double avg_rows = (double) n / (double) (std::max)(n_expert, 1);
    const int64_t batch_e = (int64_t) (b.e1 - b.e0);
    const int64_t est_tiles128 = (std::max<int64_t>)(batch_e, (int64_t) ((batch_e * avg_rows + 127.0) / 128.0));

    bool ran_gu = false;
    if (try_v2) {
        const int64_t nfb_gu = (int64_t) ((2 * g.n_ff) / 128);
        const bool compact_ok_gu = v2_compact_b_ok(b, g, true, g.gu_type);
        // Unlock BT=128 BN=128 NST_A=2 NST_B=2 (2-barrier full overlap, persistent grid, pre-decoded SMEM scales) on all sm_80+
        // whenever avg_rows >= 112 and >= 2 waves exist on 1-CTA/SM occupancy (avoids wave quantization on tiny sub-batches).
        const bool want_128_gu = (bt128_mode == 1) || (bt128_mode < 0 && avg_rows >= 112.0 && est_tiles128 * nfb_gu >= 2 * d.sms);
        if (want_128_gu) {
            const uint64_t mask_128_db = is_2048 ? d.ok_v2_128_db_2048_gu : d.ok_v2_128_db_2560_gu;
            const uint64_t mask_128 = is_2048 ? d.ok_v2_128_2048_gu : d.ok_v2_128_2560_gu;
            const bool use_db_128 = ((mask_128_db & type_bit(g.gu_type)) != 0) && compact_ok_gu;
            if (use_db_128 || (mask_128 & type_bit(g.gu_type)) != 0) {
                const int occ = (int) (use_db_128 ? (is_2048 ? d.occ_v2_128_db_2048_gu[g.gu_type] : d.occ_v2_128_db_2560_gu[g.gu_type])
                                                  : (is_2048 ? d.occ_v2_128_2048_gu[g.gu_type]    : d.occ_v2_128_2560_gu[g.gu_type]));
                const unsigned g_v2 = (unsigned) (std::max<int64_t>)(1, (std::min<int64_t>)(tiles * nfb_gu, (int64_t) d.sms * (std::max)(occ, 1)));
                ran_gu = is_2048 ? launch_v2_128_gu<2048, 512>(use_db_128, g_v2, b, g, tb, xa, src, ha, s)
                                 : launch_v2_128_gu<2560, 640>(use_db_128, g_v2, b, g, tb, xa, src, ha, s);
            }
        }
        if (!ran_gu) {
            const uint64_t mask_gu_db = is_2048 ? d.ok_v2_db_2048_gu : d.ok_v2_db_2560_gu;
            const uint64_t mask_gu_64 = is_2048 ? d.ok_v2_64_2048_gu : d.ok_v2_64_2560_gu;
            const bool use_db = ((mask_gu_db & type_bit(g.gu_type)) != 0) && compact_ok_gu;
            if (use_db || (mask_gu_64 & type_bit(g.gu_type)) != 0) {
                const int occ = (int) (use_db ? (is_2048 ? d.occ_v2_db_2048_gu[g.gu_type] : d.occ_v2_db_2560_gu[g.gu_type])
                                              : (is_2048 ? d.occ_v2_64_2048_gu[g.gu_type] : d.occ_v2_64_2560_gu[g.gu_type]));
                const unsigned g_v2 = (unsigned) (std::max<int64_t>)(1, (std::min<int64_t>)(tiles * nfb_gu, (int64_t) d.sms * (std::max)(occ, 1)));
                ran_gu = is_2048 ? launch_v2_gu<2048, 512>(use_db, g_v2, b, g, tb, xa, src, ha, s)
                                 : launch_v2_gu<2560, 640>(use_db, g_v2, b, g, tb, xa, src, ha, s);
            }
        }
    }
    if (!ran_gu) {
        const unsigned g_gu = (unsigned) (std::min)(tiles * (int64_t) ((2 * g.n_ff) / weight_rows(ww)), (int64_t) d.sms * (int64_t) occ_gu);
        if (is_2048) launch_v1_gu<2048, 512>(ww, g_gu, b, g, tb, xa, src, ha, s);
        else launch_v1_gu<2560, 640>(ww, g_gu, b, g, tb, xa, src, ha, s);
    }

    bool ran_d = false;
    if (try_v2) {
        const int64_t nfb_d = (int64_t) (g.n_embd / 128);
        const bool compact_ok_d = v2_compact_b_ok(b, g, false, g.d_type);
        const bool want_128_d = (bt128_mode == 1) || (bt128_mode < 0 && avg_rows >= 112.0 && est_tiles128 * nfb_d >= 2 * d.sms);
        if (want_128_d) {
            const uint64_t mask_128_db = is_2048 ? d.ok_v2_128_db_2048_d : d.ok_v2_128_db_2560_d;
            const uint64_t mask_128 = is_2048 ? d.ok_v2_128_2048_d : d.ok_v2_128_2560_d;
            const bool use_db_128 = ((mask_128_db & type_bit(g.d_type)) != 0) && compact_ok_d;
            if (use_db_128 || (mask_128 & type_bit(g.d_type)) != 0) {
                const int occ = (int) (use_db_128 ? (is_2048 ? d.occ_v2_128_db_2048_d[g.d_type] : d.occ_v2_128_db_2560_d[g.d_type])
                                                  : (is_2048 ? d.occ_v2_128_2048_d[g.d_type]    : d.occ_v2_128_2560_d[g.d_type]));
                const unsigned g_v2 = (unsigned) (std::max<int64_t>)(1, (std::min<int64_t>)(tiles * nfb_d, (int64_t) d.sms * (std::max)(occ, 1)));
                ran_d = is_2048 ? launch_v2_128_d<2048, 512>(use_db_128, g_v2, b, g, tb, ha, src, dm, s)
                                : launch_v2_128_d<2560, 640>(use_db_128, g_v2, b, g, tb, ha, src, dm, s);
            }
        }
        if (!ran_d) {
            const uint64_t mask_d_db = is_2048 ? d.ok_v2_db_2048_d : d.ok_v2_db_2560_d;
            const uint64_t mask_d_64 = is_2048 ? d.ok_v2_64_2048_d : d.ok_v2_64_2560_d;
            const bool use_db = ((mask_d_db & type_bit(g.d_type)) != 0) && compact_ok_d;
            if (use_db || (mask_d_64 & type_bit(g.d_type)) != 0) {
                const int occ = (int) (use_db ? (is_2048 ? d.occ_v2_db_2048_d[g.d_type] : d.occ_v2_db_2560_d[g.d_type])
                                              : (is_2048 ? d.occ_v2_64_2048_d[g.d_type] : d.occ_v2_64_2560_d[g.d_type]));
                const unsigned g_v2 = (unsigned) (std::max<int64_t>)(1, (std::min<int64_t>)(tiles * nfb_d, (int64_t) d.sms * (std::max)(occ, 1)));
                ran_d = is_2048 ? launch_v2_d<2048, 512>(use_db, g_v2, b, g, tb, ha, src, dm, s)
                                : launch_v2_d<2560, 640>(use_db, g_v2, b, g, tb, ha, src, dm, s);
            }
        }
    }
    if (!ran_d) {
        const unsigned g_d = (unsigned) (std::min)(tiles * (int64_t) (g.n_embd / weight_rows(ww)), (int64_t) d.sms * (int64_t) occ_d);
        if (is_2048) launch_v1_d<2048, 512>(ww, g_d, b, g, tb, ha, src, dm, s);
        else launch_v1_d<2560, 640>(ww, g_d, b, g, tb, ha, src, dm, s);
    }
    ck(cudaGetLastError(), "experts_native");
#endif
}

bool native_wide() {
    const DevInfo& d = dev_info();
#if !defined(__HIPCC__)
    if (d.occ_nt > 0 || d.ws) return true;
    return (nt256_requested() || wide_batch_requested()) && d.ok_nt_2048_gu != 0 && d.ok_nt_2048_d != 0;
#else
    return d.occ_nt > 0 || d.ws;
#endif
}

void experts_native(const WideBatch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!gu_covered_on(g.gu_type, g.n_embd, g.n_ff, d) || !d_covered_geom(g.d_type, g.n_embd, g.n_ff, d)) {
        std::fprintf(stderr, "prefill fused experts (native, NT = 256): types %d / %d (%dx%d) are not covered here\n",
                     g.gu_type, g.d_type, g.n_embd, g.n_ff);
        std::exit(1);
    }
    const bool v2_wide_split =
#if !defined(__HIPCC__)
        v2_enabled() && !nt256_requested() && !d.ws && !d.t75 &&
        (((g.n_embd == 2048 && g.n_ff == 512)
              ? (((d.ok_v2_64_2048_gu & type_bit(g.gu_type)) != 0) || ((d.ok_v2_64_2048_d & type_bit(g.d_type)) != 0))
              : (((d.ok_v2_64_2560_gu & type_bit(g.gu_type)) != 0) || ((d.ok_v2_64_2560_d & type_bit(g.d_type)) != 0))));
#else
        false;
#endif
    if (!wide_fast_path(g, d) || v2_wide_split) {
        for (int e0 = b.e0; e0 < b.e1; e0 += kMaxBatch) {
            Batch sub_b;
            sub_b.e0 = e0;
            sub_b.e1 = (std::min)(b.e1, e0 + kMaxBatch);
            sub_b.scatter_acc = b.scatter_acc;
            sub_b.scatter_tok = b.scatter_tok;
            sub_b.scatter_w = b.scatter_w;
            std::copy(b.blob + (sub_b.e0 - b.e0), b.blob + (sub_b.e1 - b.e0), sub_b.blob);
            experts_native(sub_b, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        }
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    // WW 2 (128 x 64 items), as many blocks as are resident (the WS kernel: one a multiprocessor); the tiles as in
    // experts_native(const Batch&)
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
#if !defined(__HIPCC__)
    if (g.n_embd == 2048 && g.n_ff == 512) {
        const int occ_gu = (int) d.occ_nt_2048_gu[g.gu_type];
        const int occ_d = (int) d.occ_nt_2048_d[g.d_type];
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * ((2 * g.n_ff) / weight_rows(2)), (int64_t) d.sms * occ_gu);
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (g.n_embd / weight_rows(2)), (int64_t) d.sms * occ_d);
        launch_wide_2048(g_gu, g_d, b, g, tb, xa, src, ha, dm, s);
        ck(cudaGetLastError(), "experts_native (NT = 256, 2048x512)");
        return;
    }
#endif
    if (d.occ_nt <= 0 && !d.ws) {
        std::fprintf(stderr, "prefill fused experts (native, NT = 256): types %d / %d are not covered here\n", g.gu_type,
                     g.d_type);
        std::exit(1);
    }
    const bool ws = d.ws;
    const int occ = ws ? 1 : d.occ_nt;
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (1280 / weight_rows(2)), (int64_t) d.sms * occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (2560 / weight_rows(2)), (int64_t) d.sms * occ);
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native (NT = 256)");
}

}  // namespace slender::prefill::fused

// ========================================================================================================
// F04: Universal sm_80+ 16-Bit-Exact 2-Pass INT8 IMMA All-UD MoE Engine + Folded Gate/Up LoRA Fast Path
// ========================================================================================================
namespace slender::prefill::imma2 {

#if defined(__HIPCC__)

bool moe_enabled() { return false; }
bool moe_force_all() { return false; }
bool moe_supported(int, int, int, int) { return false; }
void quantize_act_f32(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const fused::Batch&, const fused::NativeGeom&, int, int64_t, const void*, const void*,
                    const int32_t*, void*, float*, void*, const void*) {}
void experts_native(const fused::WideBatch&, const fused::NativeGeom&, int, int64_t, const void*, const void*,
                    const int32_t*, void*, float*, void*, const void*) {}

#else

namespace {

constexpr int kImmaThreads = 256;     // 8 warps = 2M x 4N
constexpr int kImmaBM = 64;           // 64 routed rows per tile (matches fused::kTileRows)
constexpr int kImmaBN = 64;           // 32 gate + 32 up (GU) or 64 output rows (Down)
constexpr int kImmaGuOut = 32;
constexpr int kImmaBK = 64;
constexpr int kImmaMT = 2;            // 2 warps in M -> 2 x 16 = 32 rows/warp
constexpr int kImmaAsStride = 12;     // 48B/row, 16B aligned, 0 LDS.128 conflicts
constexpr float kImmaInv256 = 1.0f / 256.0f;

constexpr uint32_t kImmaIq4nlW0 = 0xBFAD9881u;
constexpr uint32_t kImmaIq4nlW1 = 0xF6EADDCFu;
constexpr uint32_t kImmaIq4nlW2 = 0x26190D01u;
constexpr uint32_t kImmaIq4nlW3 = 0x71594535u;

constexpr uint32_t kImmaMxfp4W0 = 0x03020100u;
constexpr uint32_t kImmaMxfp4W1 = 0x0C080604u;
constexpr uint32_t kImmaMxfp4W2 = 0xFDFEFF00u;
constexpr uint32_t kImmaMxfp4W3 = 0xF4F8FAFCu;

constexpr int T_Q2_K  = GGML_TYPE_Q2_K;
constexpr int T_Q3_K  = GGML_TYPE_Q3_K;
constexpr int T_Q4_K  = GGML_TYPE_Q4_K;
constexpr int T_Q5_K  = GGML_TYPE_Q5_K;
constexpr int T_Q6_K  = GGML_TYPE_Q6_K;
constexpr int T_Q8_0  = GGML_TYPE_Q8_0;
constexpr int T_Q4_0  = GGML_TYPE_Q4_0;
constexpr int T_Q4_1  = GGML_TYPE_Q4_1;
constexpr int T_Q5_0  = GGML_TYPE_Q5_0;
constexpr int T_Q5_1  = GGML_TYPE_Q5_1;
constexpr int T_Q2_0  = GGML_TYPE_Q2_0;
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS;
constexpr int T_IQ2_XS  = GGML_TYPE_IQ2_XS;
constexpr int T_IQ2_S   = GGML_TYPE_IQ2_S;
constexpr int T_IQ3_XXS = GGML_TYPE_IQ3_XXS;
constexpr int T_IQ3_S   = GGML_TYPE_IQ3_S;
constexpr int T_IQ4_XS  = GGML_TYPE_IQ4_XS;
constexpr int T_IQ4_NL  = GGML_TYPE_IQ4_NL;
constexpr int T_MXFP4   = GGML_TYPE_MXFP4;

struct ImmaTables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};

inline ImmaTables get_imma_tables(const void* scratch, int n_expert) {
    int32_t* p = static_cast<int32_t*>(const_cast<void*>(scratch));
    const size_t t_off = ((static_cast<size_t>(4 * n_expert + 2) * 4u + 15u) / 16u) * 16u;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            reinterpret_cast<int2*>(reinterpret_cast<uint8_t*>(p) + t_off)};
}

struct ImmaGuLoraParams {
    const __half* b_t_gate = nullptr;
    const float* t_gate = nullptr;
    int r_gate = 0;
    const __half* b_t_up = nullptr;
    const float* t_up = nullptr;
    int r_up = 0;
    const int32_t* expert_ids = nullptr;   // nullptr -> global expert id == local e
    int n_expert_lora = 0;
};

__device__ __forceinline__ uint32_t i2_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int i2_sw64(int row, int byte) {
    return (row << 6) + (byte ^ ((row & 6) << 3));
}

__device__ __forceinline__ void i2_cp16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(i2_smem(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void i2_cp8_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(i2_smem(dst)), "l"(src));
#else
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
#endif
}

__device__ __forceinline__ void i2_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void i2_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void i2_ldm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    r0 = r1 = 0; (void) addr;
#endif
}

__device__ __forceinline__ void i2_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0; (void) addr;
#endif
}

__device__ __forceinline__ void i2_mma_k32(int& d0, int& d1, int& d2, int& d3,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void i2_mma_k16(int& d0, int& d1, int& d2, int& d3,
                                           uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0; (void) a0; (void) a1; (void) b0;
#endif
}

__device__ __forceinline__ uint32_t i2_ld16(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ uint32_t i2_ld32_b2(const uint8_t* p) {
    return i2_ld16(p) | (i2_ld16(p + 2) << 16);
}

__device__ __forceinline__ uint32_t i2_ld32_b1(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ float i2_half_at(uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(w)));
}

__device__ __forceinline__ float i2_e8m0_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint2 i2_lut8(uint32_t q4_bytes, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(w0, w1, q4_bytes);
    const uint32_t hi0 = __byte_perm(w2, w3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(w0, w1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(w2, w3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

__device__ __forceinline__ uint32_t i2_unpack_ksigns(uint32_t v) {
    v &= 0xFFu;
    const uint32_t p = static_cast<uint32_t>(__popc(v)) & 1u;
    return (v ^ (p << 7)) * 0x01010101u;
}

__device__ __forceinline__ void i2_signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0u);
    const uint32_t m1 = __vcmpne4(s & 0x80402010u, 0u);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}

__device__ __forceinline__ void i2_scale_min_k4(int sb, uint4 hd, int& sc, int& mn) {
    const uint32_t s0 = hd.y, s1 = hd.z, s2 = hd.w;
    if (sb < 4) {
        const int sh = sb * 8;
        sc = static_cast<int>((s0 >> sh) & 63u);
        mn = static_cast<int>((s1 >> sh) & 63u);
    } else {
        const int sh = (sb - 4) * 8;
        sc = static_cast<int>(((s2 >> sh) & 0xFu) | (((s0 >> (sh + 6)) & 3u) << 4));
        mn = static_cast<int>(((s2 >> (sh + 4)) & 0xFu) | (((s1 >> (sh + 6)) & 3u) << 4));
    }
}

__device__ __forceinline__ void i2_quant_elem(float v, float s, float inv_s, float inv_s_lo, int& qh_i, int& ql_i) {
    int qh = __float2int_rn(v * inv_s);
    qh = max(-126, min(126, qh));
    const float rem = fmaf(static_cast<float>(-qh), s, v);
    int ql = __float2int_rn(rem * inv_s_lo);
    if (ql >= 128) {
        qh += 1;
        ql = -128;
    } else if (ql < -128) {
        ql = -128;
    }
    qh_i = qh;
    ql_i = ql;
}

__device__ __forceinline__ float i2_silu(float x) {
    return x / (1.0f + __expf(-x));
}

// Row-contiguous 2-pass FP32 -> (a_hi, a_lo, a_d[nb32], a_s[nb32]) quantizer (144 B per 64 elems).
// Uses per-256 amax scale s_256 (replicated into a_d[8*g..8*g+7]) so GU SB-256 kernels use pure-int32 IMAD
// AND uniform readers (LoRA, block-32) can index a_d[col >> 5] identically on both xa and ha!
__global__ void __launch_bounds__(256)
k_imma2_quant_act_f32(const float* __restrict__ x, int64_t rows, int cols, uint8_t* __restrict__ xa) {
    const int nb256 = (cols + 255) >> 8;
    const int nb32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>((cols / 64) * 144);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    int64_t t;
    int g;
    if (nb256 == 1) {
        t = static_cast<int64_t>(blockIdx.x) * 8 + warp;
        g = 0;
    } else if (nb256 == 2) {
        t = static_cast<int64_t>(blockIdx.x) * 4 + (warp >> 1);
        g = warp & 1;
    } else if (nb256 <= 4) {
        t = static_cast<int64_t>(blockIdx.x) * 2 + (warp >> 2);
        g = warp & 3;
    } else {
        t = static_cast<int64_t>(blockIdx.x);
        g = static_cast<int>(blockIdx.y) * 8 + warp;
    }
    if (t >= rows || g >= nb256) return;

    const int col0 = (g << 8) + (lane << 2);
    const int col1 = col0 + 128;
    const bool act0 = (col0 < cols);
    const bool act1 = (col1 < cols);

    const float* xrow = x + t * cols;
    float4 fv0 = act0 ? *reinterpret_cast<const float4*>(xrow + col0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 fv1 = act1 ? *reinterpret_cast<const float4*>(xrow + col1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!isfinite(fv0.x)) fv0.x = 0.0f;
    if (!isfinite(fv0.y)) fv0.y = 0.0f;
    if (!isfinite(fv0.z)) fv0.z = 0.0f;
    if (!isfinite(fv0.w)) fv0.w = 0.0f;
    if (!isfinite(fv1.x)) fv1.x = 0.0f;
    if (!isfinite(fv1.y)) fv1.y = 0.0f;
    if (!isfinite(fv1.z)) fv1.z = 0.0f;
    if (!isfinite(fv1.w)) fv1.w = 0.0f;

    float amax = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv0.z), fabsf(fv0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv1.x), fabsf(fv1.y)), fmaxf(fabsf(fv1.z), fabsf(fv1.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float s = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 126.0f)) : 0.0f;
    const float inv_s = (amax > 0.0f && isfinite(amax)) ? (126.0f / amax) : 0.0f;
    const float inv_s_lo = (amax > 0.0f && isfinite(amax)) ? (126.0f * 256.0f / amax) : 0.0f;

    uint8_t* rp = xa + static_cast<size_t>(t) * row_stride;
    int8_t* a_hi = reinterpret_cast<int8_t*>(rp);
    int8_t* a_lo = reinterpret_cast<int8_t*>(rp + cols);
    float* a_d = reinterpret_cast<float*>(rp + 2 * cols);
    int32_t* a_s = reinterpret_cast<int32_t*>(rp + 2 * cols + nb32 * 4);

    auto pack_store = [&](const float4& fv, int col, int sb_idx, bool active) {
        int s32 = 0;
        if (active) {
            int h0, l0, h1, l1, h2, l2, h3, l3;
            i2_quant_elem(fv.x, s, inv_s, inv_s_lo, h0, l0);
            i2_quant_elem(fv.y, s, inv_s, inv_s_lo, h1, l1);
            i2_quant_elem(fv.z, s, inv_s, inv_s_lo, h2, l2);
            i2_quant_elem(fv.w, s, inv_s, inv_s_lo, h3, l3);
            *reinterpret_cast<uint32_t*>(a_hi + col) =
                static_cast<uint32_t>(static_cast<uint8_t>(h0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(h1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(h2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(h3)) << 24);
            *reinterpret_cast<uint32_t*>(a_lo + col) =
                static_cast<uint32_t>(static_cast<uint8_t>(l0)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(l1)) << 8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(l2)) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(l3)) << 24);
            s32 = ((h0 + h1 + h2 + h3) << 8) + (l0 + l1 + l2 + l3);
        }
        s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, 4);
        s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, 2);
        s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, 1);
        if ((lane & 7) == 0 && active) {
            a_d[sb_idx] = s;
            a_s[sb_idx] = s32;
        }
    };
    pack_store(fv0, col0, g * 8 + (lane >> 3), act0);
    pack_store(fv1, col1, g * 8 + 4 + (lane >> 3), act1);
}

// Stage-A LoRA pre-pass for folded Gate/Up LoRA: computes t_gate[row, r_g] and t_up[row, r_u] ONCE per routed row
// from 16-bit-exact 2-pass `xa` before GU launches! Zero overhead when no Gate/Up LoRA is present.
__global__ void __launch_bounds__(256)
k_imma2_lora_gu_stage_a(fused::Batch b, ImmaTables tb, const uint8_t* __restrict__ xa,
                        const int32_t* __restrict__ src, int n_embd,
                        const __half* __restrict__ a_gate, const float* __restrict__ sc_gate, int r_gate,
                        float* __restrict__ t_gate,
                        const __half* __restrict__ a_up, const float* __restrict__ sc_up, int r_up,
                        float* __restrict__ t_up,
                        const int32_t* __restrict__ expert_ids, int n_expert_lora) {
    const int t0_idx = tb.ts[b.e0];
    const int t1_idx = tb.ts[b.e1];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t x_row_stride = static_cast<size_t>((n_embd / 64) * 144);
    __shared__ int sh_tok[64];

    for (int ti = t0_idx + static_cast<int>(blockIdx.x); ti < t1_idx; ti += static_cast<int>(gridDim.x)) {
        const int2 tile = tb.tiles[ti];
        const int e = tile.x;
        if (b.blob[e - b.e0] == nullptr) continue;
        const int ge = (expert_ids != nullptr) ? expert_ids[e] : e;
        if (ge < 0 || ge >= n_expert_lora) continue;
        const int r0 = tile.y;
        const int r1 = min(r0 + kImmaBM, tb.off[e + 1]);
        const int n = r1 - r0;
        if (n <= 0) continue;

        if (tid < n) sh_tok[tid] = src[r0 + tid];
        __syncthreads();

        auto run_mat = [&](const __half* A_all, const float* scales, int rank, float* t_out) {
            if (!A_all || rank <= 0) return;
            const __half* A_e = A_all + static_cast<size_t>(ge) * static_cast<size_t>(rank) * static_cast<size_t>(n_embd);
            const int m_chunks = (n + 3) >> 2;
            const int n_tasks = m_chunks * rank;
            for (int task = warp; task < n_tasks; task += 8) {
                const int kl = task % rank;
                const int mb = (task / rank) * 4;
                const int mc = (n - mb < 4) ? (n - mb) : 4;
                const __half* ak = A_e + static_cast<size_t>(kl) * static_cast<size_t>(n_embd);
                const float sc = scales[kl];
                const uint8_t* xp0 = xa + static_cast<size_t>(sh_tok[mb + 0]) * x_row_stride;
                const uint8_t* xp1 = (mc > 1) ? (xa + static_cast<size_t>(sh_tok[mb + 1]) * x_row_stride) : xp0;
                const uint8_t* xp2 = (mc > 2) ? (xa + static_cast<size_t>(sh_tok[mb + 2]) * x_row_stride) : xp0;
                const uint8_t* xp3 = (mc > 3) ? (xa + static_cast<size_t>(sh_tok[mb + 3]) * x_row_stride) : xp0;
                const float* d0 = reinterpret_cast<const float*>(xp0 + 2 * n_embd);
                const float* d1 = reinterpret_cast<const float*>(xp1 + 2 * n_embd);
                const float* d2 = reinterpret_cast<const float*>(xp2 + 2 * n_embd);
                const float* d3 = reinterpret_cast<const float*>(xp3 + 2 * n_embd);
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int col = lane; col < n_embd; col += 32) {
                    const float av = __half2float(__ldg(ak + col));
                    const int sb = col >> 5;
                    {
                        const float xv = (d0[sb] * kImmaInv256) *
                            static_cast<float>((static_cast<int>(static_cast<int8_t>(xp0[col])) << 8) +
                                               static_cast<int>(static_cast<int8_t>(xp0[n_embd + col])));
                        s0 = fmaf(xv, av, s0);
                    }
                    if (mc > 1) {
                        const float xv = (d1[sb] * kImmaInv256) *
                            static_cast<float>((static_cast<int>(static_cast<int8_t>(xp1[col])) << 8) +
                                               static_cast<int>(static_cast<int8_t>(xp1[n_embd + col])));
                        s1 = fmaf(xv, av, s1);
                    }
                    if (mc > 2) {
                        const float xv = (d2[sb] * kImmaInv256) *
                            static_cast<float>((static_cast<int>(static_cast<int8_t>(xp2[col])) << 8) +
                                               static_cast<int>(static_cast<int8_t>(xp2[n_embd + col])));
                        s2 = fmaf(xv, av, s2);
                    }
                    if (mc > 3) {
                        const float xv = (d3[sb] * kImmaInv256) *
                            static_cast<float>((static_cast<int>(static_cast<int8_t>(xp3[col])) << 8) +
                                               static_cast<int>(static_cast<int8_t>(xp3[n_embd + col])));
                        s3 = fmaf(xv, av, s3);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, off);
                    if (mc > 1) s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
                    if (mc > 2) s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, off);
                    if (mc > 3) s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, off);
                }
                if (lane == 0) {
                    t_out[static_cast<size_t>(r0 + mb + 0) * rank + kl] = s0 * sc;
                    if (mc > 1) t_out[static_cast<size_t>(r0 + mb + 1) * rank + kl] = s1 * sc;
                    if (mc > 2) t_out[static_cast<size_t>(r0 + mb + 2) * rank + kl] = s2 * sc;
                    if (mc > 3) t_out[static_cast<size_t>(r0 + mb + 3) * rank + kl] = s3 * sc;
                }
            }
        };
        run_mat(a_gate, sc_gate, r_gate, t_gate);
        run_mat(a_up, sc_up, r_up, t_up);
        __syncthreads();
    }
}

// Shared epilogue for ALL 2-pass IMMA MoE GU kernels:
//   - Optional split_k reduction (wm=0 + wm=1)
//   - Optional folded Gate/Up LoRA (+= t_gate @ B_T_gate, += t_up @ B_T_up) BEFORE SwiGLU!
//   - Direct SwiGLU + per-32 2-pass quantization into ha (144 B per 64 elems) -> ZERO FP32 H buffer!
template <bool HAS_LORA>
__device__ __forceinline__ void imma2_gu_epilogue(float (&acc)[kImmaMT][2][4], uint8_t* smem_base,
                                                  bool split_k, int n, int r0, int row0, int ffs, int e,
                                                  uint8_t* ha_bytes, const ImmaGuLoraParams& lora_p) {
    __syncthreads();
    constexpr int kOSt = kImmaBN + 4;
    float* s_o = reinterpret_cast<float*>(smem_base);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int tok_base = split_k ? 0 : (wm * (kImmaMT * 16));
    const int dst_row_off = split_k ? (wm * 32) : 0;
    const int c0 = wn * 8 + 2 * tig;

#pragma unroll
    for (int mt = 0; mt < kImmaMT; ++mt) {
        const int ta = tok_base + mt * 16 + group;
        const int tb = ta + 8;
        if (ta < n) {
            s_o[(dst_row_off + ta) * kOSt + c0]                 = acc[mt][0][0];
            s_o[(dst_row_off + ta) * kOSt + c0 + 1]             = acc[mt][0][1];
            s_o[(dst_row_off + ta) * kOSt + kImmaGuOut + c0]    = acc[mt][1][0];
            s_o[(dst_row_off + ta) * kOSt + kImmaGuOut + c0 + 1] = acc[mt][1][1];
        }
        if (tb < n) {
            s_o[(dst_row_off + tb) * kOSt + c0]                 = acc[mt][0][2];
            s_o[(dst_row_off + tb) * kOSt + c0 + 1]             = acc[mt][0][3];
            s_o[(dst_row_off + tb) * kOSt + kImmaGuOut + c0]    = acc[mt][1][2];
            s_o[(dst_row_off + tb) * kOSt + kImmaGuOut + c0 + 1] = acc[mt][1][3];
        }
    }
    __syncthreads();

    const size_t h_row_stride = static_cast<size_t>((ffs / 64) * 144);
    const int nb32_h = ffs >> 5;
    const int blk32 = row0 >> 5;
    int ge = 0;
    if constexpr (HAS_LORA) {
        ge = (lora_p.expert_ids != nullptr) ? lora_p.expert_ids[e] : e;
    }

    for (int j = warp; j < n; j += (kImmaThreads / 32)) {
        float g = split_k ? (s_o[j * kOSt + lane] + s_o[(32 + j) * kOSt + lane]) : s_o[j * kOSt + lane];
        float u = split_k ? (s_o[j * kOSt + kImmaGuOut + lane] + s_o[(32 + j) * kOSt + kImmaGuOut + lane])
                          : s_o[j * kOSt + kImmaGuOut + lane];
        if constexpr (HAS_LORA) {
            if (ge >= 0 && ge < lora_p.n_expert_lora) {
                const int row_out = r0 + j;
                if (lora_p.b_t_gate != nullptr && lora_p.r_gate > 0) {
                    const __half* bg = lora_p.b_t_gate + static_cast<size_t>(ge) * lora_p.r_gate * ffs + row0 + lane;
                    const float* tg = lora_p.t_gate + static_cast<size_t>(row_out) * lora_p.r_gate;
                    for (int k = 0; k < lora_p.r_gate; ++k) {
                        g = fmaf(__ldg(tg + k), __half2float(__ldg(bg + static_cast<size_t>(k) * ffs)), g);
                    }
                }
                if (lora_p.b_t_up != nullptr && lora_p.r_up > 0) {
                    const __half* bu = lora_p.b_t_up + static_cast<size_t>(ge) * lora_p.r_up * ffs + row0 + lane;
                    const float* tu = lora_p.t_up + static_cast<size_t>(row_out) * lora_p.r_up;
                    for (int k = 0; k < lora_p.r_up; ++k) {
                        u = fmaf(__ldg(tu + k), __half2float(__ldg(bu + static_cast<size_t>(k) * ffs)), u);
                    }
                }
            }
        }
        const float hv = i2_silu(g) * u;
        float amax = fabsf(hv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
        const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 126.0f)) : 0.0f;
        const float inv_s = (amax > 0.0f && isfinite(amax)) ? (126.0f / amax) : 0.0f;
        const float inv_s_lo = (amax > 0.0f && isfinite(amax)) ? (126.0f * 256.0f / amax) : 0.0f;
        int qh, ql;
        i2_quant_elem(hv, sc, inv_s, inv_s_lo, qh, ql);
        int s32 = (qh << 8) + ql;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, o);

        uint8_t* hrow = ha_bytes + static_cast<size_t>(r0 + j) * h_row_stride;
        hrow[row0 + lane] = static_cast<uint8_t>(static_cast<int8_t>(qh));
        hrow[ffs + row0 + lane] = static_cast<uint8_t>(static_cast<int8_t>(ql));
        if (lane == 0) {
            reinterpret_cast<float*>(hrow + 2 * ffs)[blk32] = sc;
            reinterpret_cast<int32_t*>(hrow + 2 * ffs + nb32_h * 4)[blk32] = s32;
        }
    }
}

__device__ __forceinline__ void imma2_red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

// Shared epilogue for ALL 2-pass IMMA MoE Down kernels: writes dm[(r0 + j) * n_embd + row0 + col]
// or direct-scatter-adds weighted rows into scatter_acc[tok * n_embd + col] (F01 + F04 unified!).
__device__ __forceinline__ void imma2_down_epilogue(float (&acc)[kImmaMT][2][4], uint8_t* smem_base,
                                                    bool split_k, int n, int r0, int row0, int n_embd,
                                                    float* dm, float* scatter_acc,
                                                    const int32_t* scatter_tok, const float* scatter_w) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    if (split_k) {
        __syncthreads();
        constexpr int kOSt = kImmaBN + 4;
        float* s_o = reinterpret_cast<float*>(smem_base);
        const int dst_row_off = wm * 32;
#pragma unroll
        for (int mt = 0; mt < kImmaMT; ++mt) {
            const int ta = mt * 16 + group;
            const int tb = ta + 8;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int c0 = wn * 16 + r * 8 + 2 * tig;
                if (ta < n) {
                    s_o[(dst_row_off + ta) * kOSt + c0]     = acc[mt][r][0];
                    s_o[(dst_row_off + ta) * kOSt + c0 + 1] = acc[mt][r][1];
                }
                if (tb < n) {
                    s_o[(dst_row_off + tb) * kOSt + c0]     = acc[mt][r][2];
                    s_o[(dst_row_off + tb) * kOSt + c0 + 1] = acc[mt][r][3];
                }
            }
        }
        __syncthreads();
        for (int j = warp; j < n; j += (kImmaThreads / 32)) {
            const float* src0 = s_o + j * kOSt;
            const float* src1 = s_o + (32 + j) * kOSt;
            if (scatter_acc != nullptr) {
                const int32_t tok = __ldg(scatter_tok + (r0 + j));
                const float w = __ldg(scatter_w + (r0 + j));
                float* dst = scatter_acc + static_cast<size_t>(tok) * n_embd + row0;
#pragma unroll
                for (int off = 0; off < kImmaBN; off += 32) {
                    if (row0 + off + lane < n_embd) {
                        imma2_red_add_f32(dst + off + lane, (src0[off + lane] + src1[off + lane]) * w);
                    }
                }
            } else {
                float* dst = dm + static_cast<size_t>(r0 + j) * n_embd + row0;
#pragma unroll
                for (int off = 0; off < kImmaBN; off += 32) {
                    if (row0 + off + lane < n_embd) {
                        dst[off + lane] = src0[off + lane] + src1[off + lane];
                    }
                }
            }
        }
    } else {
        const int tok_base = wm * (kImmaMT * 16);
#pragma unroll
        for (int mt = 0; mt < kImmaMT; ++mt) {
            const int ta = tok_base + mt * 16 + group;
            const int tb = ta + 8;
            if (scatter_acc != nullptr) {
                const int32_t tok_a = (ta < n) ? __ldg(scatter_tok + (r0 + ta)) : 0;
                const float w_a = (ta < n) ? __ldg(scatter_w + (r0 + ta)) : 0.0f;
                const int32_t tok_b = (tb < n) ? __ldg(scatter_tok + (r0 + tb)) : 0;
                const float w_b = (tb < n) ? __ldg(scatter_w + (r0 + tb)) : 0.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = row0 + wn * 16 + r * 8 + 2 * tig;
                    if (col < n_embd) {
                        if (ta < n) {
                            float* da = scatter_acc + static_cast<size_t>(tok_a) * n_embd + col;
                            imma2_red_add_f32(da + 0, acc[mt][r][0] * w_a);
                            imma2_red_add_f32(da + 1, acc[mt][r][1] * w_a);
                        }
                        if (tb < n) {
                            float* db = scatter_acc + static_cast<size_t>(tok_b) * n_embd + col;
                            imma2_red_add_f32(db + 0, acc[mt][r][2] * w_b);
                            imma2_red_add_f32(db + 1, acc[mt][r][3] * w_b);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = row0 + wn * 16 + r * 8 + 2 * tig;
                    if (col < n_embd) {
                        if (ta < n) {
                            *reinterpret_cast<float2*>(dm + static_cast<size_t>(r0 + ta) * n_embd + col) =
                                make_float2(acc[mt][r][0], acc[mt][r][1]);
                        }
                        if (tb < n) {
                            *reinterpret_cast<float2*>(dm + static_cast<size_t>(r0 + tb) * n_embd + col) =
                                make_float2(acc[mt][r][2], acc[mt][r][3]);
                        }
                    }
                }
            }
        }
    }
}

// ========================================================================================================
// Universal All-UD 2-Pass IMMA MoE Kernel (Covers ALL 19 GGML / UD Quant Types with STACK:0 LOCAL:0!)
// ========================================================================================================
// Decodes 64 weight rows x 64 K-cols (2 sub-blocks of 32) directly into swizzled int8 SMEM `s_bq` + `s_ds` + `s_ms`
// (for block-32/decoded types) or uses direct superblock-256 pure-int32 IMAD for Q4_K / Q5_K / IQ4_XS GU!
//
// SMEM layout (<= 38 KiB -> 2-3 CTAs/SM on sm_80/86/89/120, ZERO opt-in SMEM needed!):
//   - s_ahi[2][64][64] (8 KiB) + s_alo[2][64][64] (8 KiB) = 16 KiB
//   - s_bq[2][64][64]  (8 KiB) [swizzled with i2_sw64 for bank-conflict-free ldmatrix.x4 / ldmatrix.x2!]
//   - s_ds[2][4][64]   (2 KiB) [scale per 16 or per 32]
//   - s_ms[2][4][64]   (2 KiB) [min scale for Q4_K, Q5_K, Q2_K, Q4_1, Q5_1]
//   - s_ad[2][64][2]   (1 KiB) [activation scale per 32]
//   - s_as[2][64][2]   (1 KiB) [activation int32 sum per 32]
//   - optional codebook grid (<= 8 KiB for IQ2_S)
//   Total: 28 KiB (no codebook) .. 36 KiB (IQ2_S), and epilogue s_o[64][68] = 17.4 KiB reuses SMEM!

template <int TYPE>
__host__ __device__ constexpr bool i2_per16() {
    return TYPE == T_Q6_K || TYPE == T_Q3_K || TYPE == T_Q2_K || TYPE == T_IQ2_XS || TYPE == T_IQ2_S;
}

template <int TYPE>
__host__ __device__ constexpr bool i2_has_min() {
    return TYPE == T_Q4_K || TYPE == T_Q5_K || TYPE == T_Q2_K || TYPE == T_Q4_1 || TYPE == T_Q5_1;
}

template <int TYPE>
__host__ __device__ constexpr bool i2_has_min16() {
    return TYPE == T_Q2_K;
}

template <int TYPE>
__host__ __device__ constexpr bool i2_is_sb256_type() {
    return TYPE == T_Q2_K || TYPE == T_Q3_K || TYPE == T_Q4_K || TYPE == T_Q5_K || TYPE == T_Q6_K ||
           TYPE == T_IQ2_XXS || TYPE == T_IQ2_XS || TYPE == T_IQ2_S ||
           TYPE == T_IQ3_XXS || TYPE == T_IQ3_S || TYPE == T_IQ4_XS;
}

template <int TYPE>
__host__ __device__ constexpr size_t i2_grid_bytes() {
    return (TYPE == T_IQ2_XXS) ? (256u * 8u) :
           (TYPE == T_IQ2_XS)  ? (512u * 8u) :
           (TYPE == T_IQ2_S)   ? (1024u * 8u) :
           (TYPE == T_IQ3_XXS) ? (256u * 4u) :
           (TYPE == T_IQ3_S)   ? (512u * 4u) : 0u;
}

template <int TYPE>
__device__ __forceinline__ const void* i2_grid_ptr() {
    if constexpr (TYPE == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (TYPE == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (TYPE == T_IQ2_S) return iq2s_grid;
    else if constexpr (TYPE == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (TYPE == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}

template <int TYPE>
__host__ __device__ constexpr size_t i2_gen_smem_bytes() {
    constexpr size_t kA = 2u * static_cast<size_t>(kImmaBM) * kImmaBK * 2u;    // 16 KiB
    constexpr size_t kB = 2u * static_cast<size_t>(kImmaBN) * kImmaBK;         // 8 KiB
    constexpr size_t kDs = 2u * 4u * static_cast<size_t>(kImmaBN) * sizeof(float);  // 2 KiB
    constexpr size_t kMs = i2_has_min<TYPE>() ? (2u * 4u * static_cast<size_t>(kImmaBN) * sizeof(float)) : 0u;
    constexpr size_t kAd = 2u * static_cast<size_t>(kImmaBM) * 2u * sizeof(float);  // 1 KiB
    constexpr size_t kAs = (i2_has_min<TYPE>() && !i2_has_min16<TYPE>())
                               ? (2u * static_cast<size_t>(kImmaBM) * 2u * sizeof(int32_t))
                               : 0u;
    constexpr size_t kGrid = i2_grid_bytes<TYPE>();
    constexpr size_t kLoop = kA + kB + kDs + kMs + kAd + kAs + kGrid;
    constexpr size_t kEpi = static_cast<size_t>(kImmaBM) * static_cast<size_t>(kImmaBN + 4) * sizeof(float);
    return (kLoop > kEpi) ? kLoop : kEpi;
}

// Decode 32 weights of row `row_ptr` at column `k0 + s * 32` into 8 uint32 words `q[0..7]` (32 int8s) + scales (s0,s1) + mins (m0,m1).
template <int TYPE>
__device__ __forceinline__ void i2_decode_w32(const uint8_t* row_ptr, int k_col, const uint8_t* grid,
                                              uint32_t (&q)[8], float& s0, float& s1, float& m0, float& m1) {
    m0 = 0.0f;
    m1 = 0.0f;
    if constexpr (TYPE == T_Q8_0) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 34u;
        s0 = s1 = i2_half_at(i2_ld16(bp));
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = i2_ld32_b2(bp + 2 + 4 * k);
    } else if constexpr (TYPE == T_Q4_0) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 18u;
        s0 = s1 = i2_half_at(i2_ld16(bp));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = i2_ld32_b2(bp + 2 + 4 * k);
            q[k] = __vsub4(w & 0x0F0F0F0Fu, 0x08080808u);
            q[4 + k] = __vsub4((w >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        }
    } else if constexpr (TYPE == T_Q4_1) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 20u;
        s0 = s1 = i2_half_at(i2_ld16(bp));
        m0 = m1 = i2_half_at(i2_ld16(bp + 2));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = i2_ld32_b2(bp + 4 + 4 * k);
            q[k] = w & 0x0F0F0F0Fu;
            q[4 + k] = (w >> 4) & 0x0F0F0F0Fu;
        }
    } else if constexpr (TYPE == T_Q5_0) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 22u;
        s0 = s1 = i2_half_at(i2_ld16(bp));
        const uint32_t qh = i2_ld32_b2(bp + 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = i2_ld32_b2(bp + 6 + 4 * k);
            const uint32_t lo = ((qh >> (4 * k)) & 0xFu) * 0x00204081u;
            const uint32_t hi = ((qh >> (16 + 4 * k)) & 0xFu) * 0x00204081u;
            q[k] = __vsub4((w & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4), 0x10101010u);
            q[4 + k] = __vsub4(((w >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4), 0x10101010u);
        }
    } else if constexpr (TYPE == T_Q5_1) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 24u;
        s0 = s1 = i2_half_at(i2_ld16(bp));
        m0 = m1 = i2_half_at(i2_ld16(bp + 2));
        const uint32_t qh = i2_ld32_b2(bp + 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = i2_ld32_b2(bp + 8 + 4 * k);
            const uint32_t lo = ((qh >> (4 * k)) & 0xFu) * 0x00204081u;
            const uint32_t hi = ((qh >> (16 + 4 * k)) & 0xFu) * 0x00204081u;
            q[k] = (w & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
    } else if constexpr (TYPE == T_Q2_0) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 6) * 18u;
        const int ib = (k_col >> 5) & 1;
        s0 = s1 = i2_half_at(i2_ld16(bp));
        const uint32_t w0 = i2_ld32_b2(bp + 2 + 8 * ib);
        const uint32_t w1 = i2_ld32_b2(bp + 6 + 8 * ib);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = ((h < 2 ? w0 : w1) >> (16 * (h & 1))) & 0xFFFFu;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777u);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777u);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
    } else if constexpr (TYPE == T_IQ4_NL) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 18u;
        s0 = s1 = i2_half_at(i2_ld16(bp));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 lu = i2_lut8(i2_ld32_b2(bp + 2 + 4 * k), kImmaIq4nlW0, kImmaIq4nlW1, kImmaIq4nlW2, kImmaIq4nlW3);
            q[k] = lu.x;
            q[4 + k] = lu.y;
        }
    } else if constexpr (TYPE == T_MXFP4) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 5) * 17u;
        s0 = s1 = i2_e8m0_half(__ldg(bp));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 lu = i2_lut8(i2_ld32_b1(bp + 1 + 4 * k), kImmaMxfp4W0, kImmaMxfp4W1, kImmaMxfp4W2, kImmaMxfp4W3);
            q[k] = lu.x;
            q[4 + k] = lu.y;
        }
    } else if constexpr (TYPE == T_Q4_K || TYPE == T_Q5_K) {
        constexpr size_t kSb = (TYPE == T_Q4_K) ? 144u : 176u;
        constexpr int kQs = (TYPE == T_Q4_K) ? 16 : 48;
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * kSb;
        const int ib = (k_col >> 5) & 7;
        const uint4 hd = make_uint4(i2_ld32_b2(bp), i2_ld32_b2(bp + 4), i2_ld32_b2(bp + 8), i2_ld32_b2(bp + 12));
        int sc, mn;
        i2_scale_min_k4(ib, hd, sc, mn);
        s0 = s1 = i2_half_at(hd.x) * static_cast<float>(sc);
        m0 = m1 = -i2_half_at(hd.x >> 16) * static_cast<float>(mn);
        const uint8_t* qp = bp + kQs + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (i2_ld32_b2(qp + 4 * k) >> sh) & 0x0F0F0F0Fu;
            if constexpr (TYPE == T_Q5_K) {
                v |= ((i2_ld32_b2(bp + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            }
            q[k] = v;
        }
    } else if constexpr (TYPE == T_Q6_K) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 210u;
        const int ib = (k_col >> 5) & 7;
        const int n = ib >> 2, r = ib & 3;
        const int sl = 4 * (r >> 1), sh = 2 * r;
        const uint8_t* qlp = bp + 64 * n + 32 * (r & 1);
        const uint8_t* qhp = bp + 128 + 32 * n;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = ((i2_ld32_b2(qlp + 4 * k) >> sl) & 0x0F0F0F0Fu) |
                               (((i2_ld32_b2(qhp + 4 * k) >> sh) & 0x03030303u) << 4);
            q[k] = __vsub4(a, 0x20202020u);
        }
        const float d = i2_half_at(i2_ld16(bp + 208));
        const uint32_t sc01 = i2_ld16(bp + 192 + 2 * ib);
        s0 = d * static_cast<float>(static_cast<int8_t>(sc01 & 0xFFu));
        s1 = d * static_cast<float>(static_cast<int8_t>(sc01 >> 8));
    } else if constexpr (TYPE == T_Q3_K) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 110u;
        const int ib = (k_col >> 5) & 7;
        const int n = ib >> 2, j = ib & 3;
        const int shift = 2 * j;
        const uint32_t m_bit = (1u << (4 * n + j)) * 0x01010101u;
        const uint8_t* qp = bp + 32 + 32 * n;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q2 = (i2_ld32_b2(qp + 4 * k) >> shift) & 0x03030303u;
            const uint32_t hw = i2_ld32_b2(bp + 4 * k);
            const uint32_t has_h = __vcmpne4(hw & m_bit, 0u);
            const uint32_t sub4 = (~has_h) & 0x04040404u;
            q[k] = __vsub4(q2, sub4);
        }
        auto get_sc = [&](int is) -> int {
            const uint8_t* sc = bp + 96;
            const int us = (is < 4)  ? ((__ldg(sc + is) & 0xF) | (((__ldg(sc + is + 8) >> 0) & 3) << 4))
                         : (is < 8)  ? ((__ldg(sc + is) & 0xF) | (((__ldg(sc + is + 4) >> 2) & 3) << 4))
                         : (is < 12) ? ((__ldg(sc + is - 8) >> 4) | (((__ldg(sc + is) >> 4) & 3) << 4))
                                     : ((__ldg(sc + is - 8) >> 4) | (((__ldg(sc + is - 4) >> 6) & 3) << 4));
            return us - 32;
        };
        const float d = i2_half_at(i2_ld16(bp + 108));
        s0 = d * static_cast<float>(get_sc(2 * ib));
        s1 = d * static_cast<float>(get_sc(2 * ib + 1));
    } else if constexpr (TYPE == T_Q2_K) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 84u;
        const int ib = (k_col >> 5) & 7;
        const int n = ib >> 2, j = ib & 3;
        const int shift = 2 * j;
        const uint8_t* qp = bp + 16 + 32 * n;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (i2_ld32_b2(qp + 4 * k) >> shift) & 0x03030303u;
        }
        const float d = i2_half_at(i2_ld16(bp + 80));
        const float dmin = -i2_half_at(i2_ld16(bp + 82));
        const uint8_t sc0 = __ldg(bp + 2 * ib);
        const uint8_t sc1 = __ldg(bp + 2 * ib + 1);
        s0 = d * static_cast<float>(sc0 & 0xFu);
        s1 = d * static_cast<float>(sc1 & 0xFu);
        m0 = dmin * static_cast<float>(sc0 >> 4);
        m1 = dmin * static_cast<float>(sc1 >> 4);
    } else if constexpr (TYPE == T_IQ4_XS) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 136u;
        const int ib = (k_col >> 5) & 7;
        const uint32_t ls = ((__ldg(bp + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15u) |
                            (((i2_ld16(bp + 2) >> (2 * ib)) & 3u) << 4);
        s0 = s1 = i2_half_at(i2_ld16(bp)) * static_cast<float>(static_cast<int>(ls) - 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 lu = i2_lut8(i2_ld32_b2(bp + 8 + 16 * ib + 4 * k), kImmaIq4nlW0, kImmaIq4nlW1, kImmaIq4nlW2, kImmaIq4nlW3);
            q[k] = lu.x;
            q[4 + k] = lu.y;
        }
    } else if constexpr (TYPE == T_IQ2_XXS) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 66u;
        const int ib = (k_col >> 5) & 7;
        const uint32_t w0 = i2_ld32_b2(bp + 2 + 8 * ib);
        const uint32_t w1 = i2_ld32_b2(bp + 6 + 8 * ib);
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w0 >> (8 * l)) & 255u];
            i2_signed8(e.x, e.y, i2_unpack_ksigns(w1 >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = i2_half_at(i2_ld16(bp)) * static_cast<float>((w1 >> 27) | 1u) * 0.125f;
    } else if constexpr (TYPE == T_IQ2_XS) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 74u;
        const int ib = (k_col >> 5) & 7;
        const uint32_t w0 = i2_ld32_b2(bp + 2 + 8 * ib);
        const uint32_t w1 = i2_ld32_b2(bp + 6 + 8 * ib);
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = ((l < 2 ? w0 : w1) >> (16 * (l & 1))) & 0xFFFFu;
            const uint2 e = g[c & 511u];
            i2_signed8(e.x, e.y, i2_unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
        }
        const float d = i2_half_at(i2_ld16(bp));
        const uint32_t sc = __ldg(bp + 66 + ib);
        s0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        s1 = d * static_cast<float>(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
    } else if constexpr (TYPE == T_IQ2_S) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 82u;
        const int ib = (k_col >> 5) & 7;
        const uint32_t w0 = i2_ld32_b2(bp + 2 + 4 * ib);
        const uint32_t w1 = i2_ld32_b2(bp + 34 + 4 * ib);
        const uint32_t qh = __ldg(bp + 66 + ib);
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w0 >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u)];
            i2_signed8(e.x, e.y, ((w1 >> (8 * l)) & 255u) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        const float d = i2_half_at(i2_ld16(bp));
        const uint32_t sc = __ldg(bp + 74 + ib);
        s0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        s1 = d * static_cast<float>(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 98u;
        const int ib = (k_col >> 5) & 7;
        const uint32_t w0 = i2_ld32_b2(bp + 2 + 8 * ib);
        const uint32_t w1 = i2_ld32_b2(bp + 6 + 8 * ib);
        const uint32_t w2 = i2_ld32_b2(bp + 66 + 4 * ib);
        const uint32_t* g = reinterpret_cast<const uint32_t*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t ww = (l < 2) ? w0 : w1;
            const uint32_t i0 = (ww >> (16 * (l & 1))) & 255u;
            const uint32_t i1 = (ww >> (16 * (l & 1) + 8)) & 255u;
            i2_signed8(g[i0], g[i1], i2_unpack_ksigns(w2 >> (7 * l)), q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = i2_half_at(i2_ld16(bp)) * static_cast<float>(2u * (w2 >> 28) + 1u) * 0.25f;
    } else if constexpr (TYPE == T_IQ3_S) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(k_col >> 8) * 110u;
        const int ib = (k_col >> 5) & 7;
        const uint32_t w0 = i2_ld32_b2(bp + 2 + 8 * ib);
        const uint32_t w1 = i2_ld32_b2(bp + 6 + 8 * ib);
        const uint32_t w2 = i2_ld32_b2(bp + 74 + 4 * ib);
        const uint32_t qh = __ldg(bp + 66 + ib);
        const uint32_t sc = (__ldg(bp + 106 + (ib >> 1)) >> (4 * (ib & 1))) & 15u;
        const uint32_t* g = reinterpret_cast<const uint32_t*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t ww = (l < 2) ? w0 : w1;
            const uint32_t i0 = (ww >> (16 * (l & 1))) & 255u;
            const uint32_t i1 = (ww >> (16 * (l & 1) + 8)) & 255u;
            i2_signed8(g[i0 | ((qh << (8 - 2 * l)) & 256u)],
                       g[i1 | ((qh << (7 - 2 * l)) & 256u)],
                       ((w2 >> (8 * l)) & 255u) * 0x01010101u, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = i2_half_at(i2_ld16(bp)) * static_cast<float>(1u + 2u * sc);
    }
}

// Universal All-UD 2-Pass IMMA MoE Kernel (19 quant types, 256 threads, 2-3 CTAs/SM, 2-way K-split for n <= 32,
// optional folded Gate/Up LoRA epilogue before SwiGLU, STACK:0 LOCAL:0 on sm_80/86/89/120).
template <int TYPE, bool IS_GU, bool HAS_LORA>
__global__ void __launch_bounds__(kImmaThreads, 2)
k_moe_imma_gen(fused::Batch b, fused::NativeGeom geom, ImmaTables tb,
               const uint8_t* __restrict__ act_rows, const int32_t* __restrict__ src,
               uint8_t* __restrict__ ha_bytes, float* __restrict__ dm,
               ImmaGuLoraParams lora_p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kPer16 = i2_per16<TYPE>();
    constexpr bool kHasMin = i2_has_min<TYPE>();
    constexpr bool kHasMin16 = i2_has_min16<TYPE>();
    constexpr size_t kGridB = i2_grid_bytes<TYPE>();
    constexpr size_t kAStage = static_cast<size_t>(kImmaBM) * kImmaBK;
    constexpr size_t kBStage = static_cast<size_t>(kImmaBN) * kImmaBK;

    extern __shared__ __align__(128) uint8_t smem_base[];
    __shared__ int sh_tok[kImmaBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;    // 0..1
    const int wn = warp & 3;     // 0..3
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3);
    const int b_col = ((lane >> 3) & 1) * 16;

    uint8_t* s_ahi = smem_base;
    uint8_t* s_alo = s_ahi + 2u * kAStage;
    uint8_t* s_bq = s_alo + 2u * kAStage;
    uint8_t* p_cur = s_bq + 2u * kBStage;
    float* s_ds = reinterpret_cast<float*>(p_cur);
    p_cur += 2u * 4u * static_cast<size_t>(kImmaBN) * sizeof(float);
    float* s_ms = kHasMin ? reinterpret_cast<float*>(p_cur) : nullptr;
    if constexpr (kHasMin) p_cur += 2u * 4u * static_cast<size_t>(kImmaBN) * sizeof(float);
    float* s_ad = reinterpret_cast<float*>(p_cur);
    p_cur += 2u * static_cast<size_t>(kImmaBM) * 2u * sizeof(float);
    int32_t* s_as = (kHasMin && !kHasMin16) ? reinterpret_cast<int32_t*>(p_cur) : nullptr;
    if constexpr (kHasMin && !kHasMin16) p_cur += 2u * static_cast<size_t>(kImmaBM) * 2u * sizeof(int32_t);
    uint8_t* s_grid = (kGridB > 0u) ? p_cur : nullptr;

    // Load codebook grid into SMEM ONCE per CTA (reused across all tiles in gridDim.y loop!)
    if constexpr (kGridB > 0u) {
        const uint32_t* gsrc = reinterpret_cast<const uint32_t*>(i2_grid_ptr<TYPE>());
        uint32_t* gdst = reinterpret_cast<uint32_t*>(s_grid);
        for (int i = tid; i < static_cast<int>(kGridB / 4u); i += kImmaThreads) {
            gdst[i] = __ldg(gsrc + i);
        }
        __syncthreads();
    }

    const int K = IS_GU ? geom.n_embd : geom.n_ff;
    const int nb32 = K >> 5;
    const int nkt = K >> 6;
    const size_t act_row_stride = static_cast<size_t>((K / 64) * 144);
    const size_t w_row_stride = IS_GU ? geom.gu_row : geom.d_row;
    const int row0 = static_cast<int>(blockIdx.x) * (IS_GU ? kImmaGuOut : kImmaBN);
    const int nrows = IS_GU ? (2 * geom.n_ff) : geom.n_embd;

    const int t0_idx = tb.ts[b.e0];
    const int t1_idx = tb.ts[b.e1];

    for (int ti = t0_idx + static_cast<int>(blockIdx.y); ti < t1_idx; ti += static_cast<int>(gridDim.y)) {
        const int2 tile = tb.tiles[ti];
        const int e = tile.x;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;
        const int r0 = tile.y;
        const int r1 = min(r0 + kImmaBM, tb.off[e + 1]);
        const int n = r1 - r0;
        if (n <= 0) continue;

        if constexpr (IS_GU) {
            if (tid < n) sh_tok[tid] = src[r0 + tid];
            __syncthreads();
        }
        const uint8_t* w_base = IS_GU ? blob : (blob + geom.down_off);
        const bool split_k = (n <= 32) && ((K & 127) == 0);

        auto load_stage = [&](int st, int kt) {
            const int k0 = kt * kImmaBK;
            const int sb0 = kt * 2;
            uint8_t* ahi_st = s_ahi + st * kAStage;
            uint8_t* alo_st = s_alo + st * kAStage;
            uint8_t* bq_st = s_bq + st * kBStage;
            float* ds_st = s_ds + st * (4 * kImmaBN);
            float* ms_st = kHasMin ? (s_ms + st * (4 * kImmaBN)) : nullptr;
            float* ad_st = s_ad + st * (kImmaBM * 2);
            int32_t* as_st = (kHasMin && !kHasMin16) ? (s_as + st * (kImmaBM * 2)) : nullptr;

            // Load A (ahi + alo): 64 rows x 4 chunks of 16B = 256 chunks -> 1 chunk/thread!
            {
                const int r = tid >> 2;
                const int c16 = tid & 3;
                if (r < n) {
                    const int arow_idx = IS_GU ? sh_tok[r] : (r0 + r);
                    const uint8_t* ap = act_rows + static_cast<size_t>(arow_idx) * act_row_stride;
                    const int soff = i2_sw64(r, c16 * 16);
                    i2_cp16_cg(ahi_st + soff, ap + k0 + c16 * 16);
                    i2_cp16_cg(alo_st + soff, ap + K + k0 + c16 * 16);
                    if (c16 == 0) {
                        const float* adp = reinterpret_cast<const float*>(ap + 2 * K) + sb0;
                        ad_st[r * 2 + 0] = __ldg(adp + 0);
                        ad_st[r * 2 + 1] = __ldg(adp + 1);
                        if constexpr (kHasMin && !kHasMin16) {
                            const int32_t* asp = reinterpret_cast<const int32_t*>(ap + 2 * K + nb32 * 4) + sb0;
                            as_st[r * 2 + 0] = __ldg(asp + 0);
                            as_st[r * 2 + 1] = __ldg(asp + 1);
                        }
                    }
                } else if (c16 == 0) {
                    ad_st[r * 2 + 0] = 0.0f;
                    ad_st[r * 2 + 1] = 0.0f;
                    if constexpr (kHasMin && !kHasMin16) {
                        as_st[r * 2 + 0] = 0;
                        as_st[r * 2 + 1] = 0;
                    }
                }
            }

            // Decode W: 64 rows x 2 sub-blocks of 32 = 128 threads (tid < 128)
            if (tid < 128) {
                const int r = tid >> 1;
                const int s = tid & 1;
                const uint8_t* wrow_ptr;
                if constexpr (IS_GU) {
                    const int ch = (r < kImmaGuOut) ? (row0 + r) : (row0 + (r - kImmaGuOut));
                    const int ch_c = (ch < geom.n_ff) ? ch : (geom.n_ff - 1);
                    wrow_ptr = (r < kImmaGuOut)
                                   ? (w_base + static_cast<size_t>(ch_c) * w_row_stride)
                                   : (w_base + geom.up_off + static_cast<size_t>(ch_c) * w_row_stride);
                } else {
                    const int gr = (row0 + r < nrows) ? (row0 + r) : (nrows - 1);
                    wrow_ptr = w_base + static_cast<size_t>(gr) * w_row_stride;
                }
                uint32_t q[8];
                float sc0, sc1, mn0, mn1;
                i2_decode_w32<TYPE>(wrow_ptr, k0 + s * 32, s_grid, q, sc0, sc1, mn0, mn1);
                // Store 32 int8 into swizzled s_bq (two 16B chunks: s*32+0 and s*32+16)
                uint32_t* dst0 = reinterpret_cast<uint32_t*>(bq_st + i2_sw64(r, s * 32));
                uint32_t* dst1 = reinterpret_cast<uint32_t*>(bq_st + i2_sw64(r, s * 32 + 16));
                dst0[0] = q[0]; dst0[1] = q[1]; dst0[2] = q[2]; dst0[3] = q[3];
                dst1[0] = q[4]; dst1[1] = q[5]; dst1[2] = q[6]; dst1[3] = q[7];
                if constexpr (kPer16) {
                    ds_st[(2 * s + 0) * kImmaBN + r] = sc0;
                    ds_st[(2 * s + 1) * kImmaBN + r] = sc1;
                    if constexpr (kHasMin16) {
                        ms_st[(2 * s + 0) * kImmaBN + r] = mn0;
                        ms_st[(2 * s + 1) * kImmaBN + r] = mn1;
                    }
                } else {
                    ds_st[s * kImmaBN + r] = sc0;
                    if constexpr (kHasMin) ms_st[s * kImmaBN + r] = mn0;
                }
            }
        };

        auto compute_stage = [&](int st, int eff_wm, float (&acc)[kImmaMT][2][4]) {
            const int tok_base = eff_wm * (kImmaMT * 16);
            if (tok_base >= n) return;
            const uint32_t ahi_addr = i2_smem(s_ahi + st * kAStage);
            const uint32_t alo_addr = i2_smem(s_alo + st * kAStage);
            const uint32_t bq_addr = i2_smem(s_bq + st * kBStage);
            const float* ds_st = s_ds + st * (4 * kImmaBN);
            const float* ms_st = kHasMin ? (s_ms + st * (4 * kImmaBN)) : nullptr;
            const float* ad_st = s_ad + st * (kImmaBM * 2);
            const int32_t* as_st = (kHasMin && !kHasMin16) ? (s_as + st * (kImmaBM * 2)) : nullptr;

#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                if constexpr (kPer16) {
#pragma unroll 1
                    for (int h16 = 0; h16 < 2; ++h16) {
                        const int s16 = 2 * s + h16;
                        const float* ds_row = ds_st + s16 * kImmaBN;
                        const float* ms_row = kHasMin16 ? (ms_st + s16 * kImmaBN) : nullptr;
                        uint32_t b0[2];
                        float ds_x[2], ds_y[2], ms_x[2], ms_y[2];
                        {
                            const int br_half = (lane >> 3) & 1;
                            const int br = IS_GU ? (br_half * kImmaGuOut + wn * 8 + (lane & 7))
                                                 : (wn * 16 + br_half * 8 + (lane & 7));
                            i2_ldm_x2(b0[0], b0[1], bq_addr + static_cast<uint32_t>(i2_sw64(br, s * 32 + h16 * 16)));
                        }
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int wrow_base = IS_GU ? (r * kImmaGuOut + wn * 8) : (wn * 16 + r * 8);
                            const float2 d2 = *reinterpret_cast<const float2*>(ds_row + wrow_base + 2 * tig);
                            ds_x[r] = d2.x; ds_y[r] = d2.y;
                            if constexpr (kHasMin16) {
                                const float2 m2 = *reinterpret_cast<const float2*>(ms_row + wrow_base + 2 * tig);
                                ms_x[r] = m2.x; ms_y[r] = m2.y;
                            }
                        }
#pragma unroll
                        for (int mt = 0; mt < kImmaMT; ++mt) {
                            const int mt_tok = tok_base + mt * 16;
                            if (mt_tok >= n) break;
                            const uint32_t off_a = static_cast<uint32_t>(i2_sw64(mt_tok + a_row, s * 32 + h16 * 16));
                            uint32_t ah0, ah1, al0, al1;
                            i2_ldm_x2(ah0, ah1, ahi_addr + off_a);
                            i2_ldm_x2(al0, al1, alo_addr + off_a);
                            const float ad0 = ad_st[(mt_tok + group) * 2 + s] * kImmaInv256;
                            const float ad1 = ad_st[(mt_tok + group + 8) * 2 + s] * kImmaInv256;
                            float sum0 = 0.0f, sum1 = 0.0f;
                            if constexpr (kHasMin16) {
                                int sh0, sh1, sh2, sh3, sl0, sl1, sl2, sl3;
                                i2_mma_k16(sh0, sh1, sh2, sh3, ah0, ah1, 0x01010101u);
                                i2_mma_k16(sl0, sl1, sl2, sl3, al0, al1, 0x01010101u);
                                sum0 = __int2float_rn((sh0 << 8) + sl0);
                                sum1 = __int2float_rn((sh2 << 8) + sl2);
                            }
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                int ih0, ih1, ih2, ih3, il0, il1, il2, il3;
                                i2_mma_k16(ih0, ih1, ih2, ih3, ah0, ah1, b0[r]);
                                i2_mma_k16(il0, il1, il2, il3, al0, al1, b0[r]);
                                float v0 = ds_x[r] * __int2float_rn((ih0 << 8) + il0);
                                float v1 = ds_y[r] * __int2float_rn((ih1 << 8) + il1);
                                float v2 = ds_x[r] * __int2float_rn((ih2 << 8) + il2);
                                float v3 = ds_y[r] * __int2float_rn((ih3 << 8) + il3);
                                if constexpr (kHasMin16) {
                                    v0 = fmaf(ms_x[r], sum0, v0);
                                    v1 = fmaf(ms_y[r], sum0, v1);
                                    v2 = fmaf(ms_x[r], sum1, v2);
                                    v3 = fmaf(ms_y[r], sum1, v3);
                                }
                                acc[mt][r][0] = fmaf(ad0, v0, acc[mt][r][0]);
                                acc[mt][r][1] = fmaf(ad0, v1, acc[mt][r][1]);
                                acc[mt][r][2] = fmaf(ad1, v2, acc[mt][r][2]);
                                acc[mt][r][3] = fmaf(ad1, v3, acc[mt][r][3]);
                            }
                        }
                    }
                } else {
                    const float* ds_row = ds_st + s * kImmaBN;
                    const float* ms_row = kHasMin ? (ms_st + s * kImmaBN) : nullptr;
                    uint32_t b0[2], b1[2];
                    float ds_x[2], ds_y[2], ms_x[2], ms_y[2];
                    if constexpr (IS_GU) {
                        const int br = (lane >> 4) * kImmaGuOut + wn * 8 + (lane & 7);
                        i2_ldm_x4(b0[0], b1[0], b0[1], b1[1], bq_addr + static_cast<uint32_t>(i2_sw64(br, s * 32 + b_col)));
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int wrow_base = r * kImmaGuOut + wn * 8;
                            const float2 d2 = *reinterpret_cast<const float2*>(ds_row + wrow_base + 2 * tig);
                            ds_x[r] = d2.x; ds_y[r] = d2.y;
                            if constexpr (kHasMin) {
                                const float2 m2 = *reinterpret_cast<const float2*>(ms_row + wrow_base + 2 * tig);
                                ms_x[r] = m2.x; ms_y[r] = m2.y;
                            }
                        }
                    } else {
                        const int wrow_base = wn * 16;
                        i2_ldm_x4(b0[0], b1[0], b0[1], b1[1], bq_addr + static_cast<uint32_t>(i2_sw64(wrow_base + b_row, s * 32 + b_col)));
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const float2 d2 = *reinterpret_cast<const float2*>(ds_row + wrow_base + r * 8 + 2 * tig);
                            ds_x[r] = d2.x; ds_y[r] = d2.y;
                            if constexpr (kHasMin) {
                                const float2 m2 = *reinterpret_cast<const float2*>(ms_row + wrow_base + r * 8 + 2 * tig);
                                ms_x[r] = m2.x; ms_y[r] = m2.y;
                            }
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < kImmaMT; ++mt) {
                        const int mt_tok = tok_base + mt * 16;
                        if (mt_tok >= n) break;
                        const uint32_t off_a = static_cast<uint32_t>(i2_sw64(mt_tok + a_row, s * 32 + a_col));
                        uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                        i2_ldm_x4(ah0, ah1, ah2, ah3, ahi_addr + off_a);
                        i2_ldm_x4(al0, al1, al2, al3, alo_addr + off_a);
                        const float ad0 = ad_st[(mt_tok + group) * 2 + s] * kImmaInv256;
                        const float ad1 = ad_st[(mt_tok + group + 8) * 2 + s] * kImmaInv256;
                        float as0 = 0.0f, as1 = 0.0f;
                        if constexpr (kHasMin) {
                            as0 = __int2float_rn(as_st[(mt_tok + group) * 2 + s]);
                            as1 = __int2float_rn(as_st[(mt_tok + group + 8) * 2 + s]);
                        }
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            int ih0, ih1, ih2, ih3, il0, il1, il2, il3;
                            i2_mma_k32(ih0, ih1, ih2, ih3, ah0, ah1, ah2, ah3, b0[r], b1[r]);
                            i2_mma_k32(il0, il1, il2, il3, al0, al1, al2, al3, b0[r], b1[r]);
                            float v0 = ds_x[r] * __int2float_rn((ih0 << 8) + il0);
                            float v1 = ds_y[r] * __int2float_rn((ih1 << 8) + il1);
                            float v2 = ds_x[r] * __int2float_rn((ih2 << 8) + il2);
                            float v3 = ds_y[r] * __int2float_rn((ih3 << 8) + il3);
                            if constexpr (kHasMin) {
                                v0 = fmaf(ms_x[r], as0, v0);
                                v1 = fmaf(ms_y[r], as0, v1);
                                v2 = fmaf(ms_x[r], as1, v2);
                                v3 = fmaf(ms_y[r], as1, v3);
                            }
                            acc[mt][r][0] = fmaf(ad0, v0, acc[mt][r][0]);
                            acc[mt][r][1] = fmaf(ad0, v1, acc[mt][r][1]);
                            acc[mt][r][2] = fmaf(ad1, v2, acc[mt][r][2]);
                            acc[mt][r][3] = fmaf(ad1, v3, acc[mt][r][3]);
                        }
                    }
                }
            }
        };

        float acc[kImmaMT][2][4];
#pragma unroll
        for (int mt = 0; mt < kImmaMT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r)
                acc[mt][r][0] = acc[mt][r][1] = acc[mt][r][2] = acc[mt][r][3] = 0.0f;

        if (split_k) {
            for (int kt = 0; kt < nkt; kt += 2) {
                load_stage(0, kt);
                load_stage(1, kt + 1);
                i2_cp_commit();
                i2_cp_wait<0>();
                __syncthreads();
                compute_stage(wm, 0, acc);
                if (kt + 2 < nkt) __syncthreads();
            }
        } else {
            load_stage(0, 0);
            i2_cp_commit();
            i2_cp_wait<0>();
            __syncthreads();
            for (int kt = 0; kt < nkt; ++kt) {
                const int st = kt & 1;
                const bool has_next = (kt + 1 < nkt);
                if (has_next) {
                    load_stage(st ^ 1, kt + 1);
                    i2_cp_commit();
                }
                compute_stage(st, wm, acc);
                if (has_next) {
                    i2_cp_wait<0>();
                    __syncthreads();
                }
            }
        }

        if constexpr (IS_GU) {
            imma2_gu_epilogue<HAS_LORA>(acc, smem_base, split_k, n, r0, row0, geom.n_ff, e, ha_bytes, lora_p);
        } else {
            imma2_down_epilogue(acc, smem_base, split_k, n, r0, row0, geom.n_embd, dm,
                                b.scatter_acc, b.scatter_tok, b.scatter_w);
        }
        if (ti + static_cast<int>(gridDim.y) < t1_idx) __syncthreads();
    }
#else
    (void) b; (void) geom; (void) tb; (void) act_rows; (void) src; (void) ha_bytes; (void) dm; (void) lora_p;
#endif
}

// Fast Tier-1 Direct-Unpack SB-256 Pure-Int32 IMMA Kernel for Q4_K (12), Q5_K (13), IQ4_XS (23) GU:
// Eliminates SMEM weight decode completely (100% async cp.async.cg on packed qs, pure-int32 IMAD across all 8 sub-blocks,
// 1 FP32 flush per 256 cols + exact a_s min cancellation + 2-way K-split for n <= 32 + optional folded Gate/Up LoRA!).
template <int TYPE>
__host__ __device__ constexpr size_t i2_sb256_smem_bytes() {
    constexpr size_t kA = 2u * static_cast<size_t>(kImmaBM) * kImmaBK * 2u;   // 16 KiB
    constexpr size_t kW = 2u * static_cast<size_t>(kImmaBN) * 48u;            // 6 KiB
    constexpr size_t kQh = (TYPE == T_Q5_K) ? (static_cast<size_t>(kImmaBN) * 48u) : 0u;
    constexpr size_t kAd = static_cast<size_t>(kImmaBM) * sizeof(float);
    constexpr size_t kAs = (TYPE == T_Q4_K || TYPE == T_Q5_K)
                               ? (static_cast<size_t>(kImmaBM) * static_cast<size_t>(kImmaAsStride) * sizeof(int32_t))
                               : 0u;
    constexpr size_t kHdr = static_cast<size_t>(kImmaBN) * (sizeof(float) * ((TYPE == T_Q4_K || TYPE == T_Q5_K) ? 2u : 1u) +
                            ((TYPE == T_Q4_K || TYPE == T_Q5_K) ? sizeof(uint2) : 0u) + 8u);
    constexpr size_t kLoop = kA + kW + kQh + kAd + kAs + kHdr;
    constexpr size_t kEpi = static_cast<size_t>(kImmaBM) * static_cast<size_t>(kImmaBN + 4) * sizeof(float);
    return (kLoop > kEpi) ? kLoop : kEpi;
}

template <int TYPE, bool HAS_LORA>
__global__ void __launch_bounds__(kImmaThreads, 2)
k_moe_gu_imma_sb256_fast(fused::Batch b, fused::NativeGeom geom, ImmaTables tb,
                         const uint8_t* __restrict__ xa, const int32_t* __restrict__ src,
                         uint8_t* __restrict__ ha_bytes, ImmaGuLoraParams lora_p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kHasMin = (TYPE == T_Q4_K || TYPE == T_Q5_K);
    constexpr size_t kSbBytes = (TYPE == T_Q4_K) ? 144u : (TYPE == T_Q5_K) ? 176u : 136u;
    constexpr size_t kAStage = static_cast<size_t>(kImmaBM) * kImmaBK;
    constexpr size_t kWStage = static_cast<size_t>(kImmaBN) * 48u;

    extern __shared__ __align__(128) uint8_t smem_base[];
    __shared__ int sh_tok[kImmaBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    uint8_t* s_ahi = smem_base;
    uint8_t* s_alo = s_ahi + 2u * kAStage;
    uint8_t* s_w = s_alo + 2u * kAStage;
    uint8_t* p_cur = s_w + 2u * kWStage;
    uint8_t* s_qh = (TYPE == T_Q5_K) ? p_cur : nullptr;
    if constexpr (TYPE == T_Q5_K) p_cur += static_cast<size_t>(kImmaBN) * 48u;
    float* s_ad = reinterpret_cast<float*>(p_cur);
    p_cur += static_cast<size_t>(kImmaBM) * sizeof(float);
    int32_t* s_as256 = kHasMin ? reinterpret_cast<int32_t*>(p_cur) : nullptr;
    if constexpr (kHasMin) p_cur += static_cast<size_t>(kImmaBM) * static_cast<size_t>(kImmaAsStride) * sizeof(int32_t);
    float* s_dw = reinterpret_cast<float*>(p_cur);
    p_cur += static_cast<size_t>(kImmaBN) * sizeof(float);
    float* s_dmw = kHasMin ? reinterpret_cast<float*>(p_cur) : nullptr;
    if constexpr (kHasMin) p_cur += static_cast<size_t>(kImmaBN) * sizeof(float);
    uint2* s_m_u2 = kHasMin ? reinterpret_cast<uint2*>(p_cur) : nullptr;
    if constexpr (kHasMin) p_cur += static_cast<size_t>(kImmaBN) * sizeof(uint2);
    int8_t* s_sc = reinterpret_cast<int8_t*>(p_cur);

    const int K = geom.n_embd;
    const int nb32 = K >> 5;
    const size_t x_row_stride = static_cast<size_t>((K / 64) * 144);
    const int row0 = static_cast<int>(blockIdx.x) * kImmaGuOut;
    const int t0_idx = tb.ts[b.e0];
    const int t1_idx = tb.ts[b.e1];

    for (int ti = t0_idx + static_cast<int>(blockIdx.y); ti < t1_idx; ti += static_cast<int>(gridDim.y)) {
        const int2 tile = tb.tiles[ti];
        const int e = tile.x;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;
        const int r0 = tile.y;
        const int r1 = min(r0 + kImmaBM, tb.off[e + 1]);
        const int n = r1 - r0;
        if (n <= 0) continue;

        if (tid < n) sh_tok[tid] = src[r0 + tid];
        __syncthreads();

        const bool split_k = (n <= 32) && ((K & 127) == 0);
        const int eff_wm = split_k ? 0 : wm;

        auto wrow_ptr_of = [&](int r) -> const uint8_t* {
            const int ch = (r < kImmaGuOut) ? (row0 + r) : (row0 + (r - kImmaGuOut));
            const int ch_c = (ch < geom.n_ff) ? ch : (geom.n_ff - 1);
            return (r < kImmaGuOut) ? (blob + static_cast<size_t>(ch_c) * geom.gu_row)
                                    : (blob + geom.up_off + static_cast<size_t>(ch_c) * geom.gu_row);
        };

        auto load_a = [&](int st, int k0) {
            uint8_t* ahi_st = s_ahi + st * kAStage;
            uint8_t* alo_st = s_alo + st * kAStage;
            const int r = tid >> 2;
            const int c16 = tid & 3;
            if (r < n) {
                const uint8_t* ap = xa + static_cast<size_t>(sh_tok[r]) * x_row_stride;
                const int soff = i2_sw64(r, c16 * 16);
                i2_cp16_cg(ahi_st + soff, ap + k0 + c16 * 16);
                i2_cp16_cg(alo_st + soff, ap + K + k0 + c16 * 16);
            }
        };

        auto load_qs = [&](int st, int k_sb, int j) {
            uint8_t* qs_st = s_w + st * kWStage;
            if constexpr (TYPE == T_Q4_K || TYPE == T_Q5_K) {
                constexpr int kQsOff = (TYPE == T_Q4_K) ? 16 : 48;
                const size_t sb_off = static_cast<size_t>(k_sb >> 8) * kSbBytes + static_cast<size_t>(kQsOff + 32 * j);
                if (tid < 128) {
                    const int r = tid >> 1;
                    const int c = tid & 1;
                    const uint8_t* p = wrow_ptr_of(r) + sb_off + c * 16;
                    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                        i2_cp16_cg(qs_st + r * 48 + c * 16, p);
                    } else {
                        uint32_t* dst = reinterpret_cast<uint32_t*>(qs_st + r * 48 + c * 16);
                        dst[0] = i2_ld32_b2(p + 0); dst[1] = i2_ld32_b2(p + 4);
                        dst[2] = i2_ld32_b2(p + 8); dst[3] = i2_ld32_b2(p + 12);
                    }
                }
            } else {
                // IQ4_XS (136 B, 2B/8B aligned)
                const size_t sb_off = static_cast<size_t>(k_sb >> 8) * 136u + static_cast<size_t>(8 + 32 * j);
                const int r = tid >> 2;
                const int c = tid & 3;
                const uint8_t* p = wrow_ptr_of(r) + sb_off + c * 8;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
                    i2_cp8_ca(qs_st + r * 48 + c * 8, p);
                } else {
                    uint32_t* dst = reinterpret_cast<uint32_t*>(qs_st + r * 48 + c * 8);
                    dst[0] = i2_ld32_b2(p + 0); dst[1] = i2_ld32_b2(p + 4);
                }
            }
        };

        auto sub_step = [&](int s, uint32_t ahi_addr, uint32_t alo_addr, const uint8_t* w_st,
                            const int8_t* sc_row, int sb_in_256, int wm_use,
                            int (&acc_hi)[kImmaMT][2][4], int (&acc_lo)[kImmaMT][2][4]) {
            const int tok_base = wm_use * (kImmaMT * 16);
            if (tok_base >= n) return;
            uint32_t b0[2], b1[2];
            int sc_x[2], sc_y[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int wrow_base = r * kImmaGuOut + wn * 8;
                const uint8_t* blk = w_st + (wrow_base + group) * 48;
                if constexpr (TYPE == T_Q4_K) {
                    const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + 4 * tig);
                    const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * tig);
                    const int sh = s * 4;
                    b0[r] = (raw0 >> sh) & 0x0F0F0F0Fu;
                    b1[r] = (raw1 >> sh) & 0x0F0F0F0Fu;
                } else if constexpr (TYPE == T_Q5_K) {
                    const uint8_t* qhp = s_qh + (wrow_base + group) * 48;
                    const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(qhp + 4 * tig);
                    const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(qhp + 16 + 4 * tig);
                    const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + 4 * tig);
                    const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * tig);
                    const int sh = s * 4;
                    b0[r] = ((raw0 >> sh) & 0x0F0F0F0Fu) | (((qh0 >> sb_in_256) & 0x01010101u) << 4);
                    b1[r] = ((raw1 >> sh) & 0x0F0F0F0Fu) | (((qh1 >> sb_in_256) & 0x01010101u) << 4);
                } else {
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
                    const uint2 lu = i2_lut8(raw, kImmaIq4nlW0, kImmaIq4nlW1, kImmaIq4nlW2, kImmaIq4nlW3);
                    b0[r] = lu.x; b1[r] = lu.y;
                }
                const uint16_t pair = *reinterpret_cast<const uint16_t*>(sc_row + wrow_base + 2 * tig);
                sc_x[r] = static_cast<int>(static_cast<int8_t>(pair & 0xFFu));
                sc_y[r] = static_cast<int>(static_cast<int8_t>(pair >> 8));
            }
#pragma unroll
            for (int mt = 0; mt < kImmaMT; ++mt) {
                const int mt_tok = tok_base + mt * 16;
                if (mt_tok >= n) break;
                const uint32_t off_a = static_cast<uint32_t>(i2_sw64(mt_tok + a_row, s * 32 + a_col));
                uint32_t a0, a1, a2, a3;
                i2_ldm_x4(a0, a1, a2, a3, ahi_addr + off_a);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int ih0, ih1, ih2, ih3;
                    i2_mma_k32(ih0, ih1, ih2, ih3, a0, a1, a2, a3, b0[r], b1[r]);
                    acc_hi[mt][r][0] += sc_x[r] * ih0;
                    acc_hi[mt][r][1] += sc_y[r] * ih1;
                    acc_hi[mt][r][2] += sc_x[r] * ih2;
                    acc_hi[mt][r][3] += sc_y[r] * ih3;
                }
                i2_ldm_x4(a0, a1, a2, a3, alo_addr + off_a);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int il0, il1, il2, il3;
                    i2_mma_k32(il0, il1, il2, il3, a0, a1, a2, a3, b0[r], b1[r]);
                    acc_lo[mt][r][0] += sc_x[r] * il0;
                    acc_lo[mt][r][1] += sc_y[r] * il1;
                    acc_lo[mt][r][2] += sc_x[r] * il2;
                    acc_lo[mt][r][3] += sc_y[r] * il3;
                }
            }
        };

        float acc[kImmaMT][2][4];
#pragma unroll
        for (int mt = 0; mt < kImmaMT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r)
                acc[mt][r][0] = acc[mt][r][1] = acc[mt][r][2] = acc[mt][r][3] = 0.0f;

        for (int k_sb = 0; k_sb < K; k_sb += 256) {
            const int sb_idx = k_sb >> 8;
            const size_t sb_off = static_cast<size_t>(sb_idx) * kSbBytes;

            if (tid >= 64 && tid < 128) {
                const int r = tid - 64;
                if (r < n) {
                    const uint8_t* ap = xa + static_cast<size_t>(sh_tok[r]) * x_row_stride;
                    s_ad[r] = __ldg(reinterpret_cast<const float*>(ap + 2 * K) + sb_idx * 8);
                } else {
                    s_ad[r] = 0.0f;
                }
            }
            if constexpr (kHasMin) {
                if (tid >= 128 && tid < 256) {
                    const int idx = tid - 128;
                    const int r = idx >> 1;
                    const int c = idx & 1;
                    if (r < n) {
                        const uint8_t* ap = xa + static_cast<size_t>(sh_tok[r]) * x_row_stride;
                        const int32_t* asp = reinterpret_cast<const int32_t*>(ap + 2 * K + nb32 * 4) + sb_idx * 8 + c * 4;
                        i2_cp16_cg(s_as256 + r * kImmaAsStride + c * 4, asp);
                    } else {
                        *reinterpret_cast<uint4*>(s_as256 + r * kImmaAsStride + c * 4) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            if constexpr (TYPE == T_Q4_K || TYPE == T_Q5_K) {
                if (tid < kImmaBN) {
                    const uint8_t* bp = wrow_ptr_of(tid) + sb_off;
                    const uint4 hd = make_uint4(i2_ld32_b2(bp), i2_ld32_b2(bp + 4), i2_ld32_b2(bp + 8), i2_ld32_b2(bp + 12));
                    s_dw[tid] = i2_half_at(hd.x);
                    s_dmw[tid] = -i2_half_at(hd.x >> 16);
                    uint32_t m_lo = 0u, m_hi = 0u;
#pragma unroll
                    for (int sb = 0; sb < 8; ++sb) {
                        int sc, mn;
                        i2_scale_min_k4(sb, hd, sc, mn);
                        s_sc[sb * kImmaBN + tid] = static_cast<int8_t>(sc);
                        if (sb < 4) m_lo |= static_cast<uint32_t>(mn & 0xFF) << (sb * 8);
                        else m_hi |= static_cast<uint32_t>(mn & 0xFF) << ((sb - 4) * 8);
                    }
                    s_m_u2[tid] = make_uint2(m_lo, m_hi);
                }
                if constexpr (TYPE == T_Q5_K) {
                    if (tid >= 128) {
                        const int idx = tid - 128;
                        const int r = idx >> 1;
                        const int c = idx & 1;
                        const uint8_t* p = wrow_ptr_of(r) + sb_off + 16 + c * 16;
                        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                            i2_cp16_cg(s_qh + r * 48 + c * 16, p);
                        } else {
                            uint32_t* dst = reinterpret_cast<uint32_t*>(s_qh + r * 48 + c * 16);
                            dst[0] = i2_ld32_b2(p + 0); dst[1] = i2_ld32_b2(p + 4);
                            dst[2] = i2_ld32_b2(p + 8); dst[3] = i2_ld32_b2(p + 12);
                        }
                    }
                }
            } else {
                if (tid < kImmaBN) {
                    const uint8_t* bp = wrow_ptr_of(tid) + sb_off;
                    const uint32_t hd0 = i2_ld32_b2(bp);
                    const uint32_t hd1 = i2_ld32_b2(bp + 4);
                    s_dw[tid] = i2_half_at(hd0);
                    const uint32_t sh = hd0 >> 16;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t sl = (hd1 >> (8 * (ib >> 1))) & 0xFFu;
                        const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
                        s_sc[ib * kImmaBN + tid] = static_cast<int8_t>(ls - 32);
                    }
                }
            }

            int acc_hi[kImmaMT][2][4];
            int acc_lo[kImmaMT][2][4];
#pragma unroll
            for (int mt = 0; mt < kImmaMT; ++mt)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    acc_hi[mt][r][0] = acc_hi[mt][r][1] = acc_hi[mt][r][2] = acc_hi[mt][r][3] = 0;
                    acc_lo[mt][r][0] = acc_lo[mt][r][1] = acc_lo[mt][r][2] = acc_lo[mt][r][3] = 0;
                }

            if (split_k) {
                for (int pair = 0; pair < 2; ++pair) {
                    const int j0 = pair * 2;
                    load_a(0, k_sb + j0 * 64);
                    load_a(1, k_sb + (j0 + 1) * 64);
                    load_qs(0, k_sb, j0);
                    load_qs(1, k_sb, j0 + 1);
                    i2_cp_commit();
                    i2_cp_wait<0>();
                    __syncthreads();
                    const int j_my = j0 + wm;
                    const uint32_t ahi_addr = i2_smem(s_ahi + wm * kAStage);
                    const uint32_t alo_addr = i2_smem(s_alo + wm * kAStage);
                    const uint8_t* w_st = s_w + wm * kWStage;
#pragma unroll 1
                    for (int s = 0; s < 2; ++s) {
                        const int sb_in = 2 * j_my + s;
                        sub_step(s, ahi_addr, alo_addr, w_st, s_sc + sb_in * kImmaBN, sb_in, 0, acc_hi, acc_lo);
                    }
                    if (pair == 0) __syncthreads();
                }
            } else {
                load_a(0, k_sb);
                load_qs(0, k_sb, 0);
                i2_cp_commit();
                i2_cp_wait<0>();
                __syncthreads();
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const int st = j & 1;
                    if (j + 1 < 4) {
                        load_a(st ^ 1, k_sb + (j + 1) * 64);
                        load_qs(st ^ 1, k_sb, j + 1);
                        i2_cp_commit();
                    }
                    const uint32_t ahi_addr = i2_smem(s_ahi + st * kAStage);
                    const uint32_t alo_addr = i2_smem(s_alo + st * kAStage);
                    const uint8_t* w_st = s_w + st * kWStage;
#pragma unroll 1
                    for (int s = 0; s < 2; ++s) {
                        const int sb_in = 2 * j + s;
                        sub_step(s, ahi_addr, alo_addr, w_st, s_sc + sb_in * kImmaBN, sb_in, wm, acc_hi, acc_lo);
                    }
                    if (j + 1 < 4) {
                        i2_cp_wait<0>();
                        __syncthreads();
                    }
                }
            }

            const int tok_base = eff_wm * (kImmaMT * 16);
            if (tok_base < n) {
                float d_x[2], d_y[2], dm_x[2], dm_y[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int wrow_base = r * kImmaGuOut + wn * 8;
                    const float2 d2 = *reinterpret_cast<const float2*>(s_dw + wrow_base + 2 * tig);
                    d_x[r] = d2.x; d_y[r] = d2.y;
                    if constexpr (kHasMin) {
                        const float2 dm2 = *reinterpret_cast<const float2*>(s_dmw + wrow_base + 2 * tig);
                        dm_x[r] = dm2.x * kImmaInv256; dm_y[r] = dm2.y * kImmaInv256;
                    }
                }
#pragma unroll
                for (int mt = 0; mt < kImmaMT; ++mt) {
                    const int mt_tok = tok_base + mt * 16;
                    if (mt_tok >= n) break;
                    const float ad0 = s_ad[mt_tok + group];
                    const float ad1 = s_ad[mt_tok + group + 8];
                    int4 s0a{}, s0b{}, s1a{}, s1b{};
                    if constexpr (kHasMin) {
                        const int32_t* as0p = s_as256 + (mt_tok + group) * kImmaAsStride;
                        const int32_t* as1p = s_as256 + (mt_tok + group + 8) * kImmaAsStride;
                        s0a = *reinterpret_cast<const int4*>(as0p);
                        s0b = *reinterpret_cast<const int4*>(as0p + 4);
                        s1a = *reinterpret_cast<const int4*>(as1p);
                        s1b = *reinterpret_cast<const int4*>(as1p + 4);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float m0f = 0.0f, m1f = 0.0f, m2f = 0.0f, m3f = 0.0f;
                        if constexpr (kHasMin) {
                            const int col_m = r * kImmaGuOut + wn * 8 + 2 * tig;
                            const uint2 mx = s_m_u2[col_m];
                            const uint2 my = s_m_u2[col_m + 1];
                            auto dot_m = [&](uint2 mv, int4 a, int4 b) -> int {
                                if (!split_k) {
                                    return static_cast<int>(mv.x & 0xFFu) * a.x +
                                           static_cast<int>((mv.x >> 8) & 0xFFu) * a.y +
                                           static_cast<int>((mv.x >> 16) & 0xFFu) * a.z +
                                           static_cast<int>(mv.x >> 24) * a.w +
                                           static_cast<int>(mv.y & 0xFFu) * b.x +
                                           static_cast<int>((mv.y >> 8) & 0xFFu) * b.y +
                                           static_cast<int>((mv.y >> 16) & 0xFFu) * b.z +
                                           static_cast<int>(mv.y >> 24) * b.w;
                                } else if (wm == 0) {
                                    return static_cast<int>(mv.x & 0xFFu) * a.x +
                                           static_cast<int>((mv.x >> 8) & 0xFFu) * a.y +
                                           static_cast<int>(mv.y & 0xFFu) * b.x +
                                           static_cast<int>((mv.y >> 8) & 0xFFu) * b.y;
                                } else {
                                    return static_cast<int>((mv.x >> 16) & 0xFFu) * a.z +
                                           static_cast<int>(mv.x >> 24) * a.w +
                                           static_cast<int>((mv.y >> 16) & 0xFFu) * b.z +
                                           static_cast<int>(mv.y >> 24) * b.w;
                                }
                            };
                            m0f = dm_x[r] * __int2float_rn(dot_m(mx, s0a, s0b));
                            m1f = dm_y[r] * __int2float_rn(dot_m(my, s0a, s0b));
                            m2f = dm_x[r] * __int2float_rn(dot_m(mx, s1a, s1b));
                            m3f = dm_y[r] * __int2float_rn(dot_m(my, s1a, s1b));
                        }
                        const float v0 = fmaf(d_x[r], fmaf(kImmaInv256, __int2float_rn(acc_lo[mt][r][0]), __int2float_rn(acc_hi[mt][r][0])), m0f);
                        const float v1 = fmaf(d_y[r], fmaf(kImmaInv256, __int2float_rn(acc_lo[mt][r][1]), __int2float_rn(acc_hi[mt][r][1])), m1f);
                        const float v2 = fmaf(d_x[r], fmaf(kImmaInv256, __int2float_rn(acc_lo[mt][r][2]), __int2float_rn(acc_hi[mt][r][2])), m2f);
                        const float v3 = fmaf(d_y[r], fmaf(kImmaInv256, __int2float_rn(acc_lo[mt][r][3]), __int2float_rn(acc_hi[mt][r][3])), m3f);
                        acc[mt][r][0] = fmaf(ad0, v0, acc[mt][r][0]);
                        acc[mt][r][1] = fmaf(ad0, v1, acc[mt][r][1]);
                        acc[mt][r][2] = fmaf(ad1, v2, acc[mt][r][2]);
                        acc[mt][r][3] = fmaf(ad1, v3, acc[mt][r][3]);
                    }
                }
            }
            if (k_sb + 256 < K) __syncthreads();
        }

        imma2_gu_epilogue<HAS_LORA>(acc, smem_base, split_k, n, r0, row0, geom.n_ff, e, ha_bytes, lora_p);
        if (ti + static_cast<int>(gridDim.y) < t1_idx) __syncthreads();
    }
#else
    (void) b; (void) geom; (void) tb; (void) xa; (void) src; (void) ha_bytes; (void) lora_p;
#endif
}

// Per-device lazily-resized scratch for Gate/Up LoRA `t = X @ A` (allocated ONLY when MoE GU LoRA is active!).
struct LoraTScratch {
    float* ptr = nullptr;
    size_t cap_floats = 0;
};
std::mutex g_lora_t_mu;
LoraTScratch g_lora_t[32];

float* ensure_lora_t(int dev, size_t need_floats) {
    std::lock_guard<std::mutex> lk(g_lora_t_mu);
    LoraTScratch& sc = g_lora_t[dev & 31];
    if (sc.cap_floats >= need_floats) return sc.ptr;
    if (sc.ptr) { cudaFree(sc.ptr); sc.ptr = nullptr; sc.cap_floats = 0; }
    const size_t alloc_floats = (std::max)(need_floats, size_t(65536));
    if (cudaMalloc(&sc.ptr, alloc_floats * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    sc.cap_floats = alloc_floats;
    return sc.ptr;
}

bool imma2_device_ok() {
    static int cache[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { cudaGetLastError(); return false; }
    if (cache[dev] != 0) return cache[dev] == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError(); cache[dev] = 1; return false;
    }
    cudaFuncAttributes fa{};
    const bool ok = (slender::cc_major_of(major) >= 8) &&
                    (cudaFuncGetAttributes(&fa, k_moe_gu_imma_sb256_fast<T_Q4_K, false>) == cudaSuccess) &&
                    (fa.ptxVersion >= 75);
    if (!ok) cudaGetLastError();
    cache[dev] = ok ? 2 : 1;
    return ok;
}

bool imma2_type_covered(int t, int k_dim) {
    switch (t) {
        case T_Q8_0: case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1:
        case T_Q2_0: case T_IQ4_NL: case T_MXFP4:
            return (k_dim >= 64) && ((k_dim & 63) == 0);
        case T_Q2_K: case T_Q3_K: case T_Q4_K: case T_Q5_K: case T_Q6_K:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ3_XXS: case T_IQ3_S: case T_IQ4_XS:
            return (k_dim >= 256) && ((k_dim & 255) == 0);
        default:
            return false;
    }
}

template <bool HAS_LORA>
void launch_gu_imma2(dim3 grid, const fused::Batch& b, const fused::NativeGeom& g, const ImmaTables& tb,
                     const uint8_t* xa, const int32_t* src, uint8_t* ha, const ImmaGuLoraParams& lp, cudaStream_t s) {
    switch (g.gu_type) {
        case T_Q4_K:
            k_moe_gu_imma_sb256_fast<T_Q4_K, HAS_LORA><<<grid, kImmaThreads, i2_sb256_smem_bytes<T_Q4_K>(), s>>>(b, g, tb, xa, src, ha, lp);
            return;
        case T_Q5_K:
            k_moe_gu_imma_sb256_fast<T_Q5_K, HAS_LORA><<<grid, kImmaThreads, i2_sb256_smem_bytes<T_Q5_K>(), s>>>(b, g, tb, xa, src, ha, lp);
            return;
        case T_IQ4_XS:
            k_moe_gu_imma_sb256_fast<T_IQ4_XS, HAS_LORA><<<grid, kImmaThreads, i2_sb256_smem_bytes<T_IQ4_XS>(), s>>>(b, g, tb, xa, src, ha, lp);
            return;
#define I2_GU_CASE(T) case T: k_moe_imma_gen<T, true, HAS_LORA><<<grid, kImmaThreads, i2_gen_smem_bytes<T>(), s>>>(b, g, tb, xa, src, ha, nullptr, lp); return;
        I2_GU_CASE(T_Q2_K) I2_GU_CASE(T_Q3_K) I2_GU_CASE(T_Q6_K)
        I2_GU_CASE(T_Q8_0) I2_GU_CASE(T_Q4_0) I2_GU_CASE(T_Q4_1) I2_GU_CASE(T_Q5_0) I2_GU_CASE(T_Q5_1)
        I2_GU_CASE(T_Q2_0) I2_GU_CASE(T_IQ4_NL) I2_GU_CASE(T_MXFP4)
        I2_GU_CASE(T_IQ2_XXS) I2_GU_CASE(T_IQ2_XS) I2_GU_CASE(T_IQ2_S)
        I2_GU_CASE(T_IQ3_XXS) I2_GU_CASE(T_IQ3_S)
#undef I2_GU_CASE
        default:
            std::fprintf(stderr, "prefill imma2 MoE GU: unsupported type %d\n", g.gu_type);
            std::exit(1);
    }
}

void launch_down_imma2(dim3 grid, const fused::Batch& b, const fused::NativeGeom& g, const ImmaTables& tb,
                       const uint8_t* ha, const int32_t* src, float* dm, cudaStream_t s) {
    ImmaGuLoraParams empty_lp{};
    switch (g.d_type) {
#define I2_D_CASE(T) case T: k_moe_imma_gen<T, false, false><<<grid, kImmaThreads, i2_gen_smem_bytes<T>(), s>>>(b, g, tb, ha, src, nullptr, dm, empty_lp); return;
        I2_D_CASE(T_Q2_K) I2_D_CASE(T_Q3_K) I2_D_CASE(T_Q4_K) I2_D_CASE(T_Q5_K) I2_D_CASE(T_Q6_K)
        I2_D_CASE(T_Q8_0) I2_D_CASE(T_Q4_0) I2_D_CASE(T_Q4_1) I2_D_CASE(T_Q5_0) I2_D_CASE(T_Q5_1)
        I2_D_CASE(T_Q2_0) I2_D_CASE(T_IQ4_XS) I2_D_CASE(T_IQ4_NL) I2_D_CASE(T_MXFP4)
        I2_D_CASE(T_IQ2_XXS) I2_D_CASE(T_IQ2_XS) I2_D_CASE(T_IQ2_S)
        I2_D_CASE(T_IQ3_XXS) I2_D_CASE(T_IQ3_S)
#undef I2_D_CASE
        default:
            std::fprintf(stderr, "prefill imma2 MoE Down: unsupported type %d\n", g.d_type);
            std::exit(1);
    }
}

}  // namespace

bool moe_enabled() {
    if (slender::prefill::pf_imma_2pass_env_mode() <= 0) return false;
    static const bool fused_off = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED");
        return v != nullptr && v[0] == '0';
    }();
    static const bool native_off = [] {
        const char* v = std::getenv("SLENDER_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    if (fused_off || native_off) return false;
    if (slender::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;
    return imma2_device_ok();
}

bool moe_force_all() {
    return moe_enabled() && slender::prefill::pf_imma_2pass_env_mode() >= 2;
}

bool moe_supported(int gu_type, int d_type, int n_embd, int n_ff) {
    if (!moe_enabled()) return false;
    if (n_embd < 64 || (n_embd & 63) != 0 || n_ff < 64 || (n_ff & 63) != 0) return false;
    return imma2_type_covered(gu_type, n_embd) && imma2_type_covered(d_type, n_ff);
}

void quantize_act_f32(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int nb256 = static_cast<int>((cols + 255) >> 8);
    const int rows_per_blk = (nb256 == 1) ? 8 : (nb256 == 2) ? 4 : (nb256 <= 4) ? 2 : 1;
    const dim3 grid(static_cast<unsigned>((rows + rows_per_blk - 1) / rows_per_blk),
                    static_cast<unsigned>((nb256 > 4) ? ((nb256 + 7) / 8) : 1));
    k_imma2_quant_act_f32<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, rows, static_cast<int>(cols), static_cast<uint8_t*>(xa));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill imma2 quantize_act_f32: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void experts_native(const fused::Batch& b, const fused::NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                    const void* xa, const int32_t* src, void* ha, float* dm, void* stream, const void* lora_opaque) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const ImmaTables tb = get_imma_tables(scratch, n_expert);
    const int64_t max_tiles = (n + kImmaBM - 1) / kImmaBM + (b.e1 - b.e0);
    const unsigned gy = static_cast<unsigned>((std::min<int64_t>)(max_tiles, 65535));
    const dim3 grid_gu(static_cast<unsigned>((g.n_ff + kImmaGuOut - 1) / kImmaGuOut), gy);
    const dim3 grid_d(static_cast<unsigned>((g.n_embd + kImmaBN - 1) / kImmaBN), gy);

    const auto* lora = static_cast<const slender::core::MoePrefillLora*>(lora_opaque);
    const bool has_gu_lora = (lora != nullptr && lora->has_gu());

    ImmaGuLoraParams lp{};
    if (has_gu_lora) {
        int dev = 0;
        cudaGetDevice(&dev);
        const int r_g = (lora->gate != nullptr) ? lora->gate->rank : 0;
        const int r_u = (lora->up != nullptr) ? lora->up->rank : 0;
        const size_t need_f = static_cast<size_t>(n) * static_cast<size_t>(r_g + r_u);
        float* t_buf = ensure_lora_t(dev, need_f);
        if (!t_buf) {
            std::fprintf(stderr, "prefill imma2 MoE: failed to allocate %zu B LoRA intermediate buffer\n",
                         need_f * sizeof(float));
            std::exit(1);
        }
        float* t_gate_rw = (r_g > 0) ? t_buf : nullptr;
        float* t_up_rw = (r_u > 0) ? (t_buf + static_cast<size_t>(n) * static_cast<size_t>(r_g)) : nullptr;
        lp.r_gate = r_g;
        lp.r_up = r_u;
        lp.t_gate = t_gate_rw;
        lp.t_up = t_up_rw;
        lp.b_t_gate = (lora->gate != nullptr) ? static_cast<const __half*>(lora->gate->d_b_t) : nullptr;
        lp.b_t_up = (lora->up != nullptr) ? static_cast<const __half*>(lora->up->d_b_t) : nullptr;
        lp.expert_ids = lora->expert_ids;
        lp.n_expert_lora = (lora->gate != nullptr) ? lora->gate->n_expert
                         : (lora->up != nullptr)   ? lora->up->n_expert : 0;

        k_imma2_lora_gu_stage_a<<<gy, 256, 0, s>>>(
            b, tb, static_cast<const uint8_t*>(xa), src, g.n_embd,
            (lora->gate != nullptr) ? static_cast<const __half*>(lora->gate->d_a) : nullptr,
            (lora->gate != nullptr) ? lora->gate->d_scales : nullptr, r_g, t_gate_rw,
            (lora->up != nullptr) ? static_cast<const __half*>(lora->up->d_a) : nullptr,
            (lora->up != nullptr) ? lora->up->d_scales : nullptr, r_u, t_up_rw,
            lp.expert_ids, lp.n_expert_lora);
        launch_gu_imma2<true>(grid_gu, b, g, tb, static_cast<const uint8_t*>(xa), src,
                              static_cast<uint8_t*>(ha), lp, s);
    } else {
        launch_gu_imma2<false>(grid_gu, b, g, tb, static_cast<const uint8_t*>(xa), src,
                               static_cast<uint8_t*>(ha), lp, s);
    }

    launch_down_imma2(grid_d, b, g, tb, static_cast<const uint8_t*>(ha), src, dm, s);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill imma2 experts_native: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void experts_native(const fused::WideBatch& b, const fused::NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                    const void* xa, const int32_t* src, void* ha, float* dm, void* stream, const void* lora_opaque) {
    for (int e0 = b.e0; e0 < b.e1; e0 += fused::kMaxBatch) {
        fused::Batch sub_b;
        sub_b.e0 = e0;
        sub_b.e1 = (std::min)(b.e1, e0 + fused::kMaxBatch);
        sub_b.scatter_acc = b.scatter_acc;
        sub_b.scatter_tok = b.scatter_tok;
        sub_b.scatter_w = b.scatter_w;
        std::copy(b.blob + (sub_b.e0 - b.e0), b.blob + (sub_b.e1 - b.e0), sub_b.blob);
        experts_native(sub_b, g, n_expert, n, scratch, xa, src, ha, dm, stream, lora_opaque);
    }
}

#endif  // !defined(__HIPCC__)

}  // namespace slender::prefill::imma2
