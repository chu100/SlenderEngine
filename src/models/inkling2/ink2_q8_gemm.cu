// Stage 2 Prefill: Direct INT8 Tensor-Core GEMM for GGML Q8_0 weights (`mma.sync.aligned.m16n8k32.s8`, sm_80+ portable).
//
// Two tile shapes, both 0 stack/spills on Blackwell sm_120 and Ada sm_89:
//   - 64x64x128   (4 warps = 1M x 4N, MT=4 NR=2, 36 KiB static SMEM, 2 CTAs/SM): medium projections (`b.k`, `b.v`, small `T`).
//   - 128x128x128 (8 warps = 2M x 4N, MT=4 NR=4, 72 KiB dynamic SMEM): large projections (`b.proj`, `b.out`),
//     halving A and B HBM/L2 traffic and maximizing MMA density per barrier.
// Both use aligned LDS.32 + __funnelshift_r + w0 scale-reuse on even Q8_0 sub-blocks, zero-conflict kBRowStride=144,
// and 16B cp.async.cg for all A_q, A_d, and B_raw loads. Zero BF16 dequantization, zero extra VRAM.

#include "ink2_q8_gemm.hpp"
#include "ink2_kernels.hpp"
#include "slender/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace slender::ink2gpu::q8pf {
namespace {

// 64x64x128 tile constants (small/medium projections: 36 KiB static SMEM -> 2 CTAs/SM on sm_89 & sm_120)
constexpr int kBT = 64;
constexpr int kBN = 64;
constexpr int kBK = 128;          // 4 Q8_0 blocks of 32 elements
constexpr int kST = 2;
constexpr int kThreads = 128;     // 4 warps (1M x 4N -> MT=4, NR=2 -> 4x B-unpack reuse, 32 acc regs)

constexpr int kBRowBytes = (kBK / 32) * 34;  // 136 bytes per 128-element K-tile
constexpr int kBRowChunks = 9;               // 9 * 16B = 144B covers shift=0 (136B) and shift=8 (144B), zero overread
constexpr int kBRowStride = 144;             // 36 uint32 words (36 mod 32 = 4) -> all 32 banks distinct (zero bank conflicts)

constexpr int kAQStage = kBT * kBK;          // 8,192 B
constexpr int kADStage = kBT * 4 * 4;        // 1,024 B (float)
constexpr int kBStage  = kBN * kBRowStride;  // 9,216 B
constexpr int kSmemBytes = kST * (kAQStage + kADStage + kBStage);  // 36,864 B (36 KiB)

// 128x128x128 tile constants (large projections: 72 KiB dynamic SMEM, minimum A/B traffic & barriers)
constexpr int kBT128 = 128;
constexpr int kBN128 = 128;
constexpr int kThreads128 = 256;             // 8 warps (2 token halves x 4 row quarters -> MT=4, NR=4)

constexpr int kAQStage128 = kBT128 * kBK;          // 16,384 B
constexpr int kADStage128 = kBT128 * 4 * 4;        // 2,048 B (float)
constexpr int kBStage128  = kBN128 * kBRowStride;  // 18,432 B
constexpr int kSmemBytes128 = kST * (kAQStage128 + kADStage128 + kBStage128);  // 73,728 B (72 KiB)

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

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0; (void) addr;
#endif
}

__device__ __forceinline__ void mma_s8_k32(int& d0, int& d1, int& d2, int& d3,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "r"(z), "r"(z), "r"(z), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// Bank-conflict-free XOR swizzle for A_q (`ldmatrix.x4` reads 8 rows x 16B = 32 words per phase).
// BK=128 (32 banks/row): rows 0..7 XOR with ((row & 7) << 4) -> 8 distinct 4-bank groups (0 bank conflicts).
__device__ __forceinline__ int sw_a(int row, int byte) {
    return row * kBK + (byte ^ ((row & 7) << 4));
}

// Read an aligned or 2-mod-4 uint32_t from shared memory (compile-time selected by sub-block parity).
// For 2-mod-4 addresses inside a padded SMEM row, two aligned LDS.32 + __funnelshift_r replaces 2x LDS.U16 + shift/OR.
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
// Kernel 1: Vectorized block-32 Q8 activation quantizer (`float[T][K]` -> `int8_t[T][K]` + `float[T][K/32]`)
// ---------------------------------------------------------------------------------------------------------------
// 8 consecutive lanes = one 32-element block (each lane loads 1 float4 -> packs 4 int8 into 1 uint32_t).
__global__ void __launch_bounds__(256)
quantize_q8_act_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                       float* __restrict__ scales, int T, int K) {
    const int nb = K >> 5;
    const int t = (int) blockIdx.y;
    const int blk = (int) blockIdx.x * 32 + ((int) threadIdx.x >> 3);
    const int sub = (int) threadIdx.x & 7;
    if (t >= T || blk >= nb) return;

    const int col = (blk << 5) + (sub << 2);
    const float4 v = *reinterpret_cast<const float4*>(x + (size_t) t * K + col);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.x * inv_d);
    const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.y * inv_d);
    const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.z * inv_d);
    const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.w * inv_d);
    *reinterpret_cast<uint32_t*>(codes + (size_t) t * K + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) scales[(size_t) t * nb + blk] = d;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1b: Fused RMSNorm + block-32 Q8 activation quantizer (1 CTA of 256 threads per token)
// ---------------------------------------------------------------------------------------------------------------
// For K <= 4096 (e.g. NE=2304, 3072, 4096), keeps x in registers across the RMS reduction -> single HBM read of x!
// Every warp executes __shfl_xor_sync uniformly across all 32 lanes (safe for any K % 32 == 0).
__global__ void __launch_bounds__(256)
rmsnorm_quantize_q8_act_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps,
                               int8_t* __restrict__ codes, float* __restrict__ scales,
                               int ncols, int K) {
    const int t = (int) blockIdx.x;
    if (t >= ncols) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid >> 3;   // 0..31 (32 blocks of 32 floats per iteration across CTA)
    const int sub = tid & 7;    // 0..7  (8 lanes per 32-float block, 4 floats/lane)
    const int nb = K >> 5;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * K);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint32_t* c_u32 = reinterpret_cast<uint32_t*>(codes + (size_t) t * K);
    float* s_row = scales + (size_t) t * nb;

    __shared__ float sh_red[8];

    if (nb <= 128) {
        float4 vx[4];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 32 + grp;
            if (blk < nb) {
                const float4 v = x4[it * 256 + tid];
                vx[it] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float bss = (lane < 8) ? sh_red[lane] : 0.0f;
            bss += __shfl_xor_sync(0xFFFFFFFFu, bss, 4);
            bss += __shfl_xor_sync(0xFFFFFFFFu, bss, 2);
            bss += __shfl_xor_sync(0xFFFFFFFFu, bss, 1);
            if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / (float) K + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int blk = it * 32 + grp;
            const bool active = (blk < nb);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                v = vx[it];
                if (w != nullptr) {
                    const float4 wv = w4[it * 256 + tid];
                    v.x = (v.x * inv) * wv.x;
                    v.y = (v.y * inv) * wv.y;
                    v.z = (v.z * inv) * wv.z;
                    v.w = (v.w * inv) * wv.w;
                } else {
                    v.x *= inv;
                    v.y *= inv;
                    v.z *= inv;
                    v.w *= inv;
                }
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            if (active) {
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.x * inv_d);
                const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.y * inv_d);
                const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.z * inv_d);
                const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.w * inv_d);
                c_u32[it * 256 + tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (sub == 0) s_row[blk] = d;
            }
        }
    } else {
        const int n_iters = (nb + 31) >> 5;
        float ss = 0.0f;
        for (int it = 0; it < n_iters; ++it) {
            const int blk = it * 32 + grp;
            if (blk < nb) {
                const float4 v = x4[it * 256 + tid];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float bss = (lane < 8) ? sh_red[lane] : 0.0f;
            bss += __shfl_xor_sync(0xFFFFFFFFu, bss, 4);
            bss += __shfl_xor_sync(0xFFFFFFFFu, bss, 2);
            bss += __shfl_xor_sync(0xFFFFFFFFu, bss, 1);
            if (lane == 0) sh_red[0] = 1.0f / sqrtf(bss / (float) K + eps);
        }
        __syncthreads();
        const float inv = sh_red[0];

        for (int it = 0; it < n_iters; ++it) {
            const int blk = it * 32 + grp;
            const bool active = (blk < nb);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                v = x4[it * 256 + tid];
                if (w != nullptr) {
                    const float4 wv = w4[it * 256 + tid];
                    v.x = (v.x * inv) * wv.x;
                    v.y = (v.y * inv) * wv.y;
                    v.z = (v.z * inv) * wv.z;
                    v.w = (v.w * inv) * wv.w;
                } else {
                    v.x *= inv;
                    v.y *= inv;
                    v.z *= inv;
                    v.w *= inv;
                }
            }
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            if (active) {
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.x * inv_d);
                const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.y * inv_d);
                const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.z * inv_d);
                const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.w * inv_d);
                c_u32[it * 256 + tid] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (sub == 0) s_row[blk] = d;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Shared GEMM arguments & 32-element Q8_0 sub-block MMA helper
// ---------------------------------------------------------------------------------------------------------------
struct GemmQ8Args {
    const uint8_t* w_q8;
    const int8_t* act_q;
    const float* act_d;
    int T, N, K;
    int n_segs;
    OutSeg seg[kMaxSegs];
};

// Helper for one 32-element Q8_0 sub-block:
// - Compile-time parity S uses aligned LDS.32 + __funnelshift_r on even S (reusing w0 at tig==0 for fp16 scale
//   to eliminate 1 LDS.U16 per row) and single aligned LDS.32 on odd S.
// - Parameterized by MT (m16 tiles/warp) and NR (n8 tiles/warp): 64x64 uses MT=4, NR=2; 128x128 uses MT=4, NR=4.
template <int S, int MT, int NR>
__device__ __forceinline__ void q8_sub_step(uint32_t aq_st_addr, const float* ad_st, const uint8_t* b_st,
                                            int shift, int warp_m, int warp_n, int group, int tig,
                                            int a_row, int a_col, int shfl_c0, int shfl_c1,
                                            float (&acc)[MT][NR][4]) {
    constexpr bool kAligned = ((S & 1) == 1);
    const uint8_t* b_row0 = b_st + (warp_n * (NR * 8) + group) * kBRowStride + shift + S * 34;

    uint32_t b0[NR], b1[NR];
    float bd0[NR], bd1[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const uint8_t* bp = b_row0 + r * (8 * kBRowStride);
        float bd_self;
        if constexpr (kAligned) {
            bd_self = __half2float(*reinterpret_cast<const __half*>(bp));
            b0[r] = load_u32_smem<true>(bp + 2 + 4 * tig);
            b1[r] = load_u32_smem<true>(bp + 18 + 4 * tig);
        } else {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(bp + 4 * tig);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(bp + 4 + 4 * tig);
            bd_self = __half2float(__ushort_as_half((uint16_t) w0));
            b0[r] = __funnelshift_r(w0, w1, 16);
            b1[r] = load_u32_smem<false>(bp + 18 + 4 * tig);
        }
        bd0[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c0);
        bd1[r] = __shfl_sync(0xFFFFFFFFu, bd_self, shfl_c1);
    }
    // Single swizzled base address for mt=0; mt*16 rows add constant immediate `mt * 16 * kBK` (2048 B).
    const uint32_t aq_addr0 = aq_st_addr + (uint32_t) sw_a(warp_m * (MT * 16) + a_row, S * 32 + a_col);
    const float* ad_row0 = ad_st + (warp_m * (MT * 16) + group) * 4 + S;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t af0, af1, af2, af3;
        ldmatrix_x4(af0, af1, af2, af3, aq_addr0 + (uint32_t) (mt * 16 * kBK));
        const float ad0 = ad_row0[mt * 64];
        const float ad1 = ad_row0[mt * 64 + 32];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int id0, id1, id2, id3;
            mma_s8_k32(id0, id1, id2, id3, af0, af1, af2, af3, b0[r], b1[r]);
            acc[mt][r][0] = fmaf((float) id0, ad0 * bd0[r], acc[mt][r][0]);
            acc[mt][r][1] = fmaf((float) id1, ad0 * bd1[r], acc[mt][r][1]);
            acc[mt][r][2] = fmaf((float) id2, ad1 * bd0[r], acc[mt][r][2]);
            acc[mt][r][3] = fmaf((float) id3, ad1 * bd1[r], acc[mt][r][3]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: Direct Q8_0 x Q8_act INT8 TC GEMM (`64x64x128`, 4 warps = 1M x 4N, 36 KiB static SMEM, 2 CTAs/SM)
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads, 2)
void q8_0_gemm_tc_kernel(const GemmQ8Args p) {
    __shared__ __align__(128) uint8_t smem[kSmemBytes];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT * 4);

    // 2D swizzled tile scheduling (groups of 8 N-tiles share A in L2!)
    const int n_tiles = (p.N + kBN - 1) / kBN;
    const int t_tiles = (p.T + kBT - 1) / kBT;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    const int n0 = nt * kBN;
    const int t0 = tt * kBT;
    const int nb = p.K >> 5;
    const int nkt = p.K / kBK;
    const uint32_t row_bytes = (uint32_t) nb * 34u;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = 0;          // all 4 warps cover 64 tokens (MT=4 -> 4x B-unpack reuse!)
    const int warp_n = warp;       // 0..3 (16 rows each = NR=2)
    const int group = lane >> 2;   // 0..7
    const int tig = lane & 3;      // 0..3
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage;
        float* ad_st = ad_base + st * (kBT * 4);
        uint8_t* b_st = b_base + st * kBStage;
        const int k0 = kt * kBK;
        // 1. Load A_q (64x128 bytes = 512 chunks of 16B -> 4 per thread) with XOR swizzle
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        // 2. Load A_d (64 x 4 floats = 64 float4s -> threads 0..63 via 16B cp.async.cg)
        if (tid < kBT) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        }
        // 3. Load B_raw (64 rows x 9 chunks of 16B = 576 chunks -> coalesced 128B HBM lines!)
        const int shift = (kt & 1) * 8;
#pragma unroll
        for (int i = tid; i < kBN * kBRowChunks; i += kThreads) {
            const int r = i / kBRowChunks;
            const int c = i - r * kBRowChunks;
            const int gr = (n0 + r < p.N) ? (n0 + r) : (p.N - 1);
            const uint8_t* src = p.w_q8 + (size_t) gr * row_bytes + (size_t) kt * kBRowBytes - shift + c * 16;
            cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
        }
        cp_commit();
    };

    float acc[4][2][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage);
        const float* ad_st = ad_base + st * (kBT * 4);
        const uint8_t* b_st = b_base + st * kBStage;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 2>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<1, 4, 2>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<2, 4, 2>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<3, 4, 2>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);

        if (has_next) __syncthreads();
    }

    // Epilogue: scatter coalesced float2 directly into each output segment's buffer!
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int col = n0 + warp_n * 16 + r * 8 + 2 * tig;
        if (col >= p.N) continue;
        float* seg_dst = p.seg[0].dst;
        int seg_row0 = p.seg[0].row0;
        int seg_rows = p.seg[0].rows;
        if (p.n_segs > 1) {
#pragma unroll
            for (int si = 1; si < kMaxSegs; ++si) {
                if (si < p.n_segs && col >= p.seg[si].row0) {
                    seg_dst = p.seg[si].dst;
                    seg_row0 = p.seg[si].row0;
                    seg_rows = p.seg[si].rows;
                }
            }
        }
        const int lc = col - seg_row0;
        if (lc + 1 >= seg_rows) continue;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = t0 + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < p.T) {
                *reinterpret_cast<float2*>(seg_dst + (size_t) ta * seg_rows + lc) =
                    make_float2(acc[mt][r][0], acc[mt][r][1]);
            }
            if (tb < p.T) {
                *reinterpret_cast<float2*>(seg_dst + (size_t) tb * seg_rows + lc) =
                    make_float2(acc[mt][r][2], acc[mt][r][3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Large-tile 128x128x128 (8 warps = 2M x 4N, MT=4 NR=4, 72 KiB dynamic SMEM, 0 stack/spills)
// ---------------------------------------------------------------------------------------------------------------
// Keeps full 128x128x128 tile (minimum A & B HBM/L2 traffic and fewest barriers on large projections `b.proj`, `b.out`),
// upgraded with zero-conflict kBRowStride=144 (72 KiB vs 80 KiB), 16B cp.async.cg for A_d, and aligned LDS.32 +
// __funnelshift_r + w0 scale-reuse on even sub-blocks S=0,2.
__global__ __launch_bounds__(kThreads128, 1)
void q8_0_gemm_128x128_kernel(const GemmQ8Args p) {
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage128);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT128 * 4);

    const int n_tiles = (p.N + kBN128 - 1) / kBN128;
    const int t_tiles = (p.T + kBT128 - 1) / kBT128;
    constexpr int kG = 8;
    const int gsz = kG * t_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * kG <= n_tiles ? kG : (n_tiles - grp * kG);
    const int nt = grp * kG + rem % rg;
    const int tt = rem / rg;

    const int n0 = nt * kBN128;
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
    const int shfl_c0 = (2 * tig) * 4;
    const int shfl_c1 = (2 * tig + 1) * 4;

    auto load_stage = [&](int st, int kt) {
        uint8_t* aq_st = aq_base + st * kAQStage128;
        float* ad_st = ad_base + st * (kBT128 * 4);
        uint8_t* b_st = b_base + st * kBStage128;
        const int k0 = kt * kBK;
        // 1. Load A_q (128x128 bytes = 1024 chunks of 16B -> 4 per thread)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * kThreads128;
            const int r = q >> 3, c16 = q & 7;
            const int tr = (t0 + r < p.T) ? (t0 + r) : (p.T - 1);
            cp_async16_cg(aq_st + sw_a(r, c16 * 16), p.act_q + (size_t) tr * p.K + k0 + c16 * 16);
        }
        // 2. Load A_d (128 x 4 floats = 128 float4s -> threads 0..127 via 16B cp.async.cg)
        if (tid < kBT128) {
            const int tr = (t0 + tid < p.T) ? (t0 + tid) : (p.T - 1);
            cp_async16_cg(ad_st + tid * 4, p.act_d + (size_t) tr * nb + kt * 4);
        }
        // 3. Load B_raw (128 rows x 9 chunks of 16B = 1152 chunks -> 4.5 per thread)
        const int shift = (kt & 1) * 8;
#pragma unroll
        for (int i = tid; i < kBN128 * kBRowChunks; i += kThreads128) {
            const int r = i / kBRowChunks;
            const int c = i - r * kBRowChunks;
            const int gr = (n0 + r < p.N) ? (n0 + r) : (p.N - 1);
            const uint8_t* src = p.w_q8 + (size_t) gr * row_bytes + (size_t) kt * kBRowBytes - shift + c * 16;
            cp_async16_cg(b_st + r * kBRowStride + c * 16, src);
        }
        cp_commit();
    };

    float acc[4][4][4] = {};
    load_stage(0, 0);
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint32_t aq_st_addr = smem_addr(aq_base + st * kAQStage128);
        const float* ad_st = ad_base + st * (kBT128 * 4);
        const uint8_t* b_st = b_base + st * kBStage128;
        const int shift = (kt & 1) * 8;

        q8_sub_step<0, 4, 4>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<1, 4, 4>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<2, 4, 4>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);
        q8_sub_step<3, 4, 4>(aq_st_addr, ad_st, b_st, shift, warp_m, warp_n, group, tig, a_row, a_col, shfl_c0, shfl_c1, acc);

        if (has_next) __syncthreads();
    }

    // Epilogue: scatter coalesced float2 directly into each output segment's buffer!
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = n0 + warp_n * 32 + r * 8 + 2 * tig;
        if (col >= p.N) continue;
        float* seg_dst = p.seg[0].dst;
        int seg_row0 = p.seg[0].row0;
        int seg_rows = p.seg[0].rows;
        if (p.n_segs > 1) {
#pragma unroll
            for (int si = 1; si < kMaxSegs; ++si) {
                if (si < p.n_segs && col >= p.seg[si].row0) {
                    seg_dst = p.seg[si].dst;
                    seg_row0 = p.seg[si].row0;
                    seg_rows = p.seg[si].rows;
                }
            }
        }
        const int lc = col - seg_row0;
        if (lc + 1 >= seg_rows) continue;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = t0 + warp_m * 64 + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < p.T) {
                *reinterpret_cast<float2*>(seg_dst + (size_t) ta * seg_rows + lc) =
                    make_float2(acc[mt][r][0], acc[mt][r][1]);
            }
            if (tb < p.T) {
                *reinterpret_cast<float2*>(seg_dst + (size_t) tb * seg_rows + lc) =
                    make_float2(acc[mt][r][2], acc[mt][r][3]);
            }
        }
    }
}

void launch_128x128(const GemmQ8Args& p, int grid, cudaStream_t s) {
    static std::atomic<bool> cfg[64];
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !cfg[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(q8_0_gemm_128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128);
        cfg[dev].store(true, std::memory_order_release);
    }
    q8_0_gemm_128x128_kernel<<<(unsigned) grid, kThreads128, kSmemBytes128, s>>>(p);
}

size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

}  // namespace

void warmup() {
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, quantize_q8_act_kernel);
    (void) cudaFuncGetAttributes(&attr, rmsnorm_quantize_q8_act_kernel);
#if !defined(SLENDER_USE_HIP)
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        slender::cc_major_of(major) >= 8) {
        (void) cudaFuncGetAttributes(&attr, q8_0_gemm_tc_kernel);
        (void) cudaFuncSetAttribute(q8_0_gemm_128x128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128);
    }
#endif
    (void) cudaGetLastError();
}

size_t act_bytes(int T, int K) {
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales;
}

void quantize_act(const float* x, void* act_buf, int T, int K, void* stream) {
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    const int nb = K >> 5;
    const dim3 grid((unsigned) ((nb + 31) / 32), (unsigned) T);
    ink2_launch();
    quantize_q8_act_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, T, K);
}

void rmsnorm_quantize_q8_act(const float* x, const float* w, float eps, void* q8_out, int ncols, int K, void* stream) {
    if (ncols <= 0 || K <= 0) return;
    const size_t codes_bytes = align256((size_t) ncols * (size_t) K);
    int8_t* codes = static_cast<int8_t*>(q8_out);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(q8_out) + codes_bytes);
    ink2_launch();
    rmsnorm_quantize_q8_act_kernel<<<(unsigned) ncols, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, codes, scales, ncols, K);
}

void gemm_q8_0_multi(const void* w_q8, const void* act_buf, int T, int N, int K,
                     const OutSeg* segs, int n_segs, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0 || n_segs <= 0 || n_segs > kMaxSegs) return;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    GemmQ8Args p{};
    p.w_q8   = static_cast<const uint8_t*>(w_q8);
    p.act_q  = static_cast<const int8_t*>(act_buf);
    p.act_d  = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.T      = T;
    p.N      = N;
    p.K      = K;
    p.n_segs = n_segs;
    for (int i = 0; i < n_segs; ++i) p.seg[i] = segs[i];

    ink2_launch();
    if (T >= 128 && N >= 2048) {
        const int n_tiles = (N + kBN128 - 1) / kBN128;
        const int t_tiles = (T + kBT128 - 1) / kBT128;
        launch_128x128(p, n_tiles * t_tiles, (cudaStream_t) stream);
    } else {
        const int n_tiles = (N + kBN - 1) / kBN;
        const int t_tiles = (T + kBT - 1) / kBT;
        q8_0_gemm_tc_kernel<<<(unsigned) (n_tiles * t_tiles), kThreads, 0, (cudaStream_t) stream>>>(p);
    }
}

}  // namespace slender::ink2gpu::q8pf
