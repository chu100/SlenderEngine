// Portable sm_80+ Direct INT8 Tensor-Core GEMM for GGML Q8_0 weights (`mma.sync.aligned.m16n8k32.s8`).
//
// Two tile shapes, both 0 stack/spills on Ada sm_89 and Blackwell sm_120 (zero sm_100-only instructions):
//   - 64x64x128   (4 warps = 1M x 4N, MT=4 NR=2, 36 KiB static SMEM, 2 CTAs/SM): small/medium shapes.
//   - 128x128x128 (8 warps = 2M x 4N, MT=4 NR=4, 72 KiB dynamic SMEM): large shapes (`T >= 128 && N >= 2048`).
// Both use aligned LDS.32 + __funnelshift_r + w0 scale-reuse on even Q8_0 sub-blocks, zero-conflict kBRowStride=144,
// and 16B cp.async.cg for all A_q, A_d, and B_raw loads. Zero FP16 dequantization, zero extra VRAM.

#include "strata/kernels/q8_tc_gemm.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)

namespace strata::kernels::q8tc {
namespace {
inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }
}  // namespace

size_t act_bytes(int T, int K) {
    if (T <= 0 || K <= 0) return 0;
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales;
}

bool available(int) { return false; }

void quantize_act_f16(const uint16_t*, void*, int, int, void*) {}

void gemm_q8_0(const void*, const void*, float*, int, int, int, int, void*) {}

}  // namespace strata::kernels::q8tc

#else

#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>

namespace strata::kernels::q8tc {
namespace {

// 64x64x128 tile constants (36 KiB static SMEM -> 2 CTAs/SM on sm_89 & sm_120)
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

// 128x128x128 tile constants (72 KiB dynamic SMEM, minimum A/B traffic & barriers)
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
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0;
    (void) addr;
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
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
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
// 8 consecutive lanes = one 32-element block (each lane loads uint2 = 4 FP16 -> 2x __half22float2 -> packs 4 int8).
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
// Shared GEMM arguments & 32-element Q8_0 sub-block MMA helper
// ---------------------------------------------------------------------------------------------------------------
struct GemmQ8Args {
    const uint8_t* w_q8;
    const int8_t* act_q;
    const float* act_d;
    float* Y;
    int T, N, K, ldy;
};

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) uint8_t smem[kSmemBytes];
    uint8_t* aq_base = smem;
    float* ad_base = reinterpret_cast<float*>(aq_base + kST * kAQStage);
    uint8_t* b_base = reinterpret_cast<uint8_t*>(ad_base + kST * kBT * 4);

    // 2D swizzled tile scheduling (groups of 8 N-tiles share A in L2)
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
    const int warp_m = 0;          // all 4 warps cover 64 tokens (MT=4 -> 4x B-unpack reuse)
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
        // 3. Load B_raw (64 rows x 9 chunks of 16B = 576 chunks -> coalesced 128B HBM lines)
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

    // Epilogue: coalesced float2 stores when aligned, scalar fallback for odd N or unaligned ldy/Y.
    const bool aligned_row = ((p.ldy & 1) == 0) && (((uintptr_t) p.Y & 7u) == 0u);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int col = n0 + warp_n * 16 + r * 8 + 2 * tig;
        if (col >= p.N) continue;
        const bool has_next_col = (col + 1 < p.N);
        const bool use_f2 = aligned_row && has_next_col;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = t0 + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < p.T) {
                float* dst = p.Y + (size_t) ta * p.ldy + col;
                if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                } else {
                    dst[0] = acc[mt][r][0];
                    if (has_next_col) dst[1] = acc[mt][r][1];
                }
            }
            if (tb < p.T) {
                float* dst = p.Y + (size_t) tb * p.ldy + col;
                if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                } else {
                    dst[0] = acc[mt][r][2];
                    if (has_next_col) dst[1] = acc[mt][r][3];
                }
            }
        }
    }
#else
    (void) p;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Large-tile 128x128x128 (8 warps = 2M x 4N, MT=4 NR=4, 72 KiB dynamic SMEM, 0 stack/spills)
// ---------------------------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads128, 1)
void q8_0_gemm_128x128_kernel(const GemmQ8Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

    // Epilogue: coalesced float2 stores when aligned, scalar fallback for odd N or unaligned ldy/Y.
    const bool aligned_row = ((p.ldy & 1) == 0) && (((uintptr_t) p.Y & 7u) == 0u);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int col = n0 + warp_n * 32 + r * 8 + 2 * tig;
        if (col >= p.N) continue;
        const bool has_next_col = (col + 1 < p.N);
        const bool use_f2 = aligned_row && has_next_col;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ta = t0 + warp_m * 64 + mt * 16 + group;
            const int tb = ta + 8;
            if (ta < p.T) {
                float* dst = p.Y + (size_t) ta * p.ldy + col;
                if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                } else {
                    dst[0] = acc[mt][r][0];
                    if (has_next_col) dst[1] = acc[mt][r][1];
                }
            }
            if (tb < p.T) {
                float* dst = p.Y + (size_t) tb * p.ldy + col;
                if (use_f2) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                } else {
                    dst[0] = acc[mt][r][2];
                    if (has_next_col) dst[1] = acc[mt][r][3];
                }
            }
        }
    }
#else
    (void) p;
#endif
}

std::atomic<int> g_avail[64];   // 0 unknown, 1 no, 2 yes
std::atomic<int> g_cfg128[64];  // 0 unknown, 1 no (fallback 64x64), 2 yes (72 KiB opt-in set)
std::mutex g_mu;

bool configure_128x128_current(int dev) {
    int st = g_cfg128[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    std::lock_guard<std::mutex> lk(g_mu);
    st = g_cfg128[dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
    cudaFuncAttributes attr{};
    const bool ok = cudaFuncGetAttributes(&attr, q8_0_gemm_128x128_kernel) == cudaSuccess &&
                    attr.ptxVersion >= 80 &&
                    cudaFuncSetAttribute(q8_0_gemm_128x128_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kSmemBytes128) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    g_cfg128[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

}  // namespace

size_t act_bytes(int T, int K) {
    if (T <= 0 || K <= 0) return 0;
    const size_t codes = align256((size_t) T * (size_t) K);
    const size_t scales = align256((size_t) T * (size_t) (K / 32) * sizeof(float));
    return codes + scales;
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
        if (st == 2 && dev == cur_dev && g_cfg128[dev].load(std::memory_order_acquire) == 0) {
            (void) configure_128x128_current(dev);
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
                               cudaFuncGetAttributes(&attr, q8_0_gemm_tc_kernel) == cudaSuccess &&
                               attr.ptxVersion >= 80;
            if (!fn_ok) (void) cudaGetLastError();
            st = fn_ok ? 2 : 1;
            g_avail[dev].store(st, std::memory_order_release);
        }
        ok = (st == 2);
    }
    if (ok && dev == cur_dev) {
        (void) configure_128x128_current(dev);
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

void gemm_q8_0(const void* W_q8_0, const void* act_buf, float* Y, int T, int N, int K, int ldy, void* stream) {
    if (T <= 0 || N <= 0 || K < 256 || (K % 256) != 0) return;
    if (ldy <= 0) ldy = N;
    const size_t codes_bytes = align256((size_t) T * (size_t) K);
    GemmQ8Args p{};
    p.w_q8  = static_cast<const uint8_t*>(W_q8_0);
    p.act_q = static_cast<const int8_t*>(act_buf);
    p.act_d = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_buf) + codes_bytes);
    p.Y     = Y;
    p.T     = T;
    p.N     = N;
    p.K     = K;
    p.ldy   = ldy;

    if (T >= 128 && N >= 2048) {
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && configure_128x128_current(dev)) {
            const int n_tiles = (N + kBN128 - 1) / kBN128;
            const int t_tiles = (T + kBT128 - 1) / kBT128;
            q8_0_gemm_128x128_kernel<<<(unsigned) (n_tiles * t_tiles), kThreads128, kSmemBytes128,
                                       (cudaStream_t) stream>>>(p);
            return;
        }
    }
    const int n_tiles = (N + kBN - 1) / kBN;
    const int t_tiles = (T + kBT - 1) / kBT;
    q8_0_gemm_tc_kernel<<<(unsigned) (n_tiles * t_tiles), kThreads, 0, (cudaStream_t) stream>>>(p);
}

}  // namespace strata::kernels::q8tc

#endif  // defined(__HIPCC__)
