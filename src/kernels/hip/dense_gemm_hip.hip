// src/kernels/hip/dense_gemm_hip.hip - Native AMD RDNA wave32 FP16/BF16 -> FP32 dense prefill GEMM.
//
// Targets:
//   - RDNA 2 (gfx103x):
//     * FP16 -> FP32: 128x128x16 (8x8/thread) & 64x64x16 (4x4/thread) double-buffered 0-bank-conflict LDS
//       micro-kernels using native v_dot2_f32_f16 (__builtin_amdgcn_fdot2) at 2x FP32 throughput.
//     * BF16 -> FP32: 128x128x16 & 64x64x16 double-buffered micro-kernels with exact BF16->FP32 unpack
//       (<< 16) + v_fma_f32 (full BF16 exponent range, ~3x faster than untuned rocBLAS).
//     * Skinny N=1..8 (HC inject N=4, K=8192): wave32 coalesced uint4 + 1-cycle DPP reduction kernel.
//   - RDNA 3/3.5/4 (gfx11xx/gfx120x):
//     * Compile-guarded native __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32(_gfx12).

#include "slender/kernels/hip_dense_gemm.hpp"
#include "slender/kernels/gfx_arch.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::kernels {
namespace {

constexpr int kThreads = 256;

// Host pass: clang defines __gfxNNNN__ for the device pass only, so a guard on those macros alone compiles the WMMA launch
// out of the host code and the RDNA2 kernels run on RDNA3 (the trap src/prefill/wmma_gemm.cu documents).  SLENDER_WMMA_GFX11
// comes from the build (cmake/hip_backend.cmake) and is the same in both passes; __amdgcn_processor__ exists in the device
// pass only, so device code is unchanged, also in a multi-architecture build.
#if ((defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)) || \
    (!defined(__amdgcn_processor__) && defined(SLENDER_WMMA_GFX11))
#define SLENDER_HIP_DG_W11 1
#else
#define SLENDER_HIP_DG_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
#define SLENDER_HIP_DG_W12 1
#else
#define SLENDER_HIP_DG_W12 0
#endif

#define SLENDER_HIP_DG_WMMA (SLENDER_HIP_DG_W11 || SLENDER_HIP_DG_W12)

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float hip_fdot2_u32(uint32_t a_bits, uint32_t b_bits, float c) {
    f16x2_t a, b;
    __builtin_memcpy(&a, &a_bits, sizeof(a));
    __builtin_memcpy(&b, &b_bits, sizeof(b));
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

__device__ __forceinline__ float bf16_dot2_u32(uint32_t a_bits, uint32_t b_bits, float c) {
    const float a0 = __uint_as_float(a_bits << 16);
    const float a1 = __uint_as_float(a_bits & 0xFFFF0000u);
    const float b0 = __uint_as_float(b_bits << 16);
    const float b1 = __uint_as_float(b_bits & 0xFFFF0000u);
    return fmaf(a1, b1, fmaf(a0, b0, c));
}

template <bool IS_BF16>
__device__ __forceinline__ float dot2_elem(uint32_t a_bits, uint32_t b_bits, float c) {
    if constexpr (IS_BF16) {
        return bf16_dot2_u32(a_bits, b_bits, c);
    } else {
        return hip_fdot2_u32(a_bits, b_bits, c);
    }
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

__device__ __forceinline__ float wave32_sum(float v) {
    v += dpp_xor_f32<1>(v);
    v += dpp_xor_f32<2>(v);
    v += dpp_xor_f32<4>(v);
    v += dpp_xor_f32<8>(v);
    v += dpp_xor_f32<16>(v);
    asm volatile("" : "+v"(v));
    return v;
}

// =================================================================================================
// Skinny N=1..8 kernel: eliminates 418 ms untuned rocBLAS stall on HC inject (N=4, K=8192, T=2048).
// Each wave32 computes all N outputs for 1 token row (8 tokens per 256-thread block).
// Coalesced uint4 loads (8 elements/lane = 256 elements/wave/step) + 1-cycle DPP wave32 sum.
// =================================================================================================
template <bool IS_BF16, int MAX_N>
__global__ void __launch_bounds__(kThreads, 2)
hip_dense_skinny_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                        float* __restrict__ Y, int T, int N, int K, int64_t ldx, int64_t ldy, float beta) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = static_cast<int>(blockIdx.x) * 8 + warp;
    if (tok >= T) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(tok) * ldx);
    const int k8 = K >> 3;  // number of uint4 (8-element) vectors per row

    float acc[MAX_N];
#pragma unroll
    for (int n = 0; n < MAX_N; ++n) acc[n] = 0.0f;

    for (int j = lane; j < k8; j += 32) {
        const uint4 xv = __ldg(x4 + j);
#pragma unroll
        for (int n = 0; n < MAX_N; ++n) {
            if (n < N) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) + j);
                float a = acc[n];
                a = dot2_elem<IS_BF16>(xv.x, wv.x, a);
                a = dot2_elem<IS_BF16>(xv.y, wv.y, a);
                a = dot2_elem<IS_BF16>(xv.z, wv.z, a);
                a = dot2_elem<IS_BF16>(xv.w, wv.w, a);
                acc[n] = a;
            }
        }
    }

#pragma unroll
    for (int n = 0; n < MAX_N; ++n) {
        if (n < N) {
            const float s = wave32_sum(acc[n]);
            if (lane == 0) {
                float* dst = Y + static_cast<size_t>(tok) * ldy + n;
                *dst = (beta == 0.0f) ? s : fmaf(beta, *dst, s);
            }
        }
    }
}

// =================================================================================================
// RDNA 2 (and portable wave32) 128x128x16 double-buffered register-tiled GEMM (8x8 outputs/thread).
// 256 threads = 8 wave32s (2 along M x 4 along N).
// Within each wave32: 8 lanes along M (lm = lane >> 2) x 4 lanes along N (ln = lane & 3).
// Each thread computes 8 M rows (2 blocks of 4: m0..m3, m4..m7) x 8 N cols (2 blocks of 4: n0..n3, n4..n7).
// LDS layout: sA[2][8][132] uint32_t + sB[2][8][132] uint32_t = 16,896 B total -> 2 blocks/CU!
// Every inner K-pair step executes 4 ds_read_b128 -> 64 fdot2 (128 FLOPs) -> 0 bank conflicts!
// =================================================================================================
template <bool IS_BF16>
__global__ void __launch_bounds__(kThreads, 2)
hip_dense_gemm_128x128_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                              float* __restrict__ Y, int T, int N, int K,
                              int64_t ldx, int64_t ldy, float beta) {
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 16;       // 8 K-pairs of 2 elements (uint32_t)
    constexpr int kBK2 = kBK / 2; // 8
    constexpr int kPad = 132;     // 128 + 4 uint32_t padding -> 16-byte aligned rows, 0 bank conflicts

    __shared__ __align__(16) uint32_t sA[2][kBK2][kPad];
    __shared__ __align__(16) uint32_t sB[2][kBK2][kPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Swizzle block order slightly for L2 reuse along N/M
    const int bm = static_cast<int>(blockIdx.y) * kBM;
    const int bn = static_cast<int>(blockIdx.x) * kBN;

    // Warp layout: 2 along M (64 rows/warp) x 4 along N (32 cols/warp)
    const int wm = warp >> 2;  // 0..1
    const int wn = warp & 3;   // 0..3
    const int lm = lane >> 2;  // 0..7
    const int ln = lane & 3;   // 0..3

    const int m_off0 = wm * 64 + lm * 4;
    const int m_off1 = m_off0 + 32;
    const int n_off0 = wn * 32 + ln * 4;
    const int n_off1 = n_off0 + 16;

    // Loader mapping: 256 threads load 128 rows x 2 uint4s (16 elements = 8 uint32_t per row).
    const int load_r = tid >> 1;          // 0..127
    const int load_k = (tid & 1) * 8;     // 0 or 8 (in uint16_t elements)
    const int load_k2 = (tid & 1) * 4;    // 0 or 4 (in uint32_t K-pairs)
    const int gx_row = bm + load_r;
    const int gw_row = bn + load_r;
    const bool valid_x = (gx_row < T);
    const bool valid_w = (gw_row < N);

    const uint16_t* x_ptr = valid_x ? (X + static_cast<size_t>(gx_row) * ldx + load_k) : nullptr;
    const uint16_t* w_ptr = valid_w ? (W + static_cast<size_t>(gw_row) * K + load_k) : nullptr;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    }

    auto load_tile = [&](int k0) -> std::pair<uint4, uint4> {
        const uint4 ax = (valid_x && (k0 + load_k < K))
                             ? __ldg(reinterpret_cast<const uint4*>(x_ptr + k0))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bw = (valid_w && (k0 + load_k < K))
                             ? __ldg(reinterpret_cast<const uint4*>(w_ptr + k0))
                             : make_uint4(0u, 0u, 0u, 0u);
        return {ax, bw};
    };

    auto store_lds = [&](int buf, uint4 ax, uint4 bw) {
        sA[buf][load_k2 + 0][load_r] = ax.x;
        sA[buf][load_k2 + 1][load_r] = ax.y;
        sA[buf][load_k2 + 2][load_r] = ax.z;
        sA[buf][load_k2 + 3][load_r] = ax.w;
        sB[buf][load_k2 + 0][load_r] = bw.x;
        sB[buf][load_k2 + 1][load_r] = bw.y;
        sB[buf][load_k2 + 2][load_r] = bw.z;
        sB[buf][load_k2 + 3][load_r] = bw.w;
    };

    // Stagger starting K-tile across workgroups to eliminate 8 KB stride DRAM/L2 channel camping (e.g. K=4096).
    const int n_ktiles = (K + kBK - 1) / kBK;
    const int k_start = (n_ktiles > 1)
                            ? (((static_cast<int>(blockIdx.x) * 3 + static_cast<int>(blockIdx.y) * 5) * 4) % n_ktiles)
                            : 0;
    auto k_at = [&](int step) -> int {
        int idx = k_start + step;
        if (idx >= n_ktiles) idx -= n_ktiles;
        return idx * kBK;
    };

    // Prologue: load first K-tile into LDS buf 0
    if (n_ktiles > 0) {
        auto [ax0, bw0] = load_tile(k_at(0));
        store_lds(0, ax0, bw0);
    }
    __syncthreads();

    int buf = 0;
    for (int kt = 0; kt < n_ktiles; ++kt) {
        uint4 next_ax = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_bw = make_uint4(0u, 0u, 0u, 0u);
        const bool has_next = (kt + 1 < n_ktiles);
        if (has_next) {
            auto [ax, bw] = load_tile(k_at(kt + 1));
            next_ax = ax;
            next_bw = bw;
        }

#pragma unroll 1
        for (int kk = 0; kk < kBK2; ++kk) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off0]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off1]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off0]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off1]);

            const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = dot2_elem<IS_BF16>(av[i], bv[j], acc[i][j]);
                }
            }
        }

        if (has_next) {
            buf ^= 1;
            store_lds(buf, next_ax, next_bw);
            __syncthreads();
        }
    }

    // Epilogue: coalesced float4 stores when aligned, scalar fallback at N boundary.
    const int m_base[2] = {bm + m_off0, bm + m_off1};
    const int n_base[2] = {bn + n_off0, bn + n_off1};
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int row = m_base[im] + ii;
            if (row >= T) continue;
            float* yrow = Y + static_cast<size_t>(row) * ldy;
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int col0 = n_base[in];
                if (col0 + 3 < N) {
                    const int i = im * 4 + ii;
                    const int j0 = in * 4;
                    if (beta == 0.0f) {
                        yrow[col0 + 0] = acc[i][j0 + 0];
                        yrow[col0 + 1] = acc[i][j0 + 1];
                        yrow[col0 + 2] = acc[i][j0 + 2];
                        yrow[col0 + 3] = acc[i][j0 + 3];
                    } else {
                        yrow[col0 + 0] = fmaf(beta, yrow[col0 + 0], acc[i][j0 + 0]);
                        yrow[col0 + 1] = fmaf(beta, yrow[col0 + 1], acc[i][j0 + 1]);
                        yrow[col0 + 2] = fmaf(beta, yrow[col0 + 2], acc[i][j0 + 2]);
                        yrow[col0 + 3] = fmaf(beta, yrow[col0 + 3], acc[i][j0 + 3]);
                    }
                } else {
                    const int i = im * 4 + ii;
                    const int j0 = in * 4;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int col = col0 + jj;
                        if (col < N) {
                            yrow[col] = (beta == 0.0f) ? acc[i][j0 + jj] : fmaf(beta, yrow[col], acc[i][j0 + jj]);
                        }
                    }
                }
            }
        }
    }
}

// =================================================================================================
// RDNA 2 (and portable wave32) 64x64x32 double-buffered GEMM (4x4 outputs/thread) for smaller T or N
// (e.g., HC down N=256, router N=256, short prompts T=32..128) to maximize CU utilization!
// =================================================================================================
template <bool IS_BF16>
__global__ void __launch_bounds__(kThreads, 2)
hip_dense_gemm_64x64_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                            float* __restrict__ Y, int T, int N, int K,
                            int64_t ldx, int64_t ldy, float beta) {
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kBK = 32;        // 16 K-pairs of 2 elements
    constexpr int kBK2 = kBK / 2;  // 16
    constexpr int kPad = 68;       // 64 + 4 uint32_t padding -> 16-byte aligned, 0 bank conflicts

    __shared__ __align__(16) uint32_t sA[2][kBK2][kPad];
    __shared__ __align__(16) uint32_t sB[2][kBK2][kPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int bm = static_cast<int>(blockIdx.y) * kBM;
    const int bn = static_cast<int>(blockIdx.x) * kBN;

    // 8 warps = 2 along M (32 rows/warp) x 4 along N (16 cols/warp)
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int lm = lane >> 2;  // 0..7 -> 4 rows each = 32 rows/warp
    const int ln = lane & 3;   // 0..3 -> 4 cols each = 16 cols/warp

    const int m_off = wm * 32 + lm * 4;
    const int n_off = wn * 16 + ln * 4;

    // 256 threads load 64 rows x 4 uint4s (32 elements = 16 uint32_t per row) -> 1 uint4/thread each!
    const int load_r = tid >> 2;           // 0..63
    const int load_k = (tid & 3) * 8;      // 0, 8, 16, 24
    const int load_k2 = (tid & 3) * 4;     // 0, 4, 8, 12
    const int gx_row = bm + load_r;
    const int gw_row = bn + load_r;
    const bool valid_x = (gx_row < T);
    const bool valid_w = (gw_row < N);

    const uint16_t* x_ptr = valid_x ? (X + static_cast<size_t>(gx_row) * ldx + load_k) : nullptr;
    const uint16_t* w_ptr = valid_w ? (W + static_cast<size_t>(gw_row) * K + load_k) : nullptr;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    auto load_tile = [&](int k0) -> std::pair<uint4, uint4> {
        const uint4 ax = (valid_x && (k0 + load_k < K))
                             ? __ldg(reinterpret_cast<const uint4*>(x_ptr + k0))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bw = (valid_w && (k0 + load_k < K))
                             ? __ldg(reinterpret_cast<const uint4*>(w_ptr + k0))
                             : make_uint4(0u, 0u, 0u, 0u);
        return {ax, bw};
    };

    auto store_lds = [&](int buf, uint4 ax, uint4 bw) {
        sA[buf][load_k2 + 0][load_r] = ax.x;
        sA[buf][load_k2 + 1][load_r] = ax.y;
        sA[buf][load_k2 + 2][load_r] = ax.z;
        sA[buf][load_k2 + 3][load_r] = ax.w;
        sB[buf][load_k2 + 0][load_r] = bw.x;
        sB[buf][load_k2 + 1][load_r] = bw.y;
        sB[buf][load_k2 + 2][load_r] = bw.z;
        sB[buf][load_k2 + 3][load_r] = bw.w;
    };

    if (K > 0) {
        auto [ax0, bw0] = load_tile(0);
        store_lds(0, ax0, bw0);
    }
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += kBK) {
        uint4 next_ax = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_bw = make_uint4(0u, 0u, 0u, 0u);
        const bool has_next = (k0 + kBK < K);
        if (has_next) {
            auto [ax, bw] = load_tile(k0 + kBK);
            next_ax = ax;
            next_bw = bw;
        }

#pragma unroll 1
        for (int kk = 0; kk < kBK2; ++kk) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off]);
            const uint32_t av[4] = {a0.x, a0.y, a0.z, a0.w};
            const uint32_t bv[4] = {b0.x, b0.y, b0.z, b0.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = dot2_elem<IS_BF16>(av[i], bv[j], acc[i][j]);
                }
            }
        }

        if (has_next) {
            buf ^= 1;
            store_lds(buf, next_ax, next_bw);
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = bm + m_off + i;
        if (row >= T) continue;
        float* yrow = Y + static_cast<size_t>(row) * ldy;
        const int col0 = bn + n_off;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + j;
            if (col < N) {
                yrow[col] = (beta == 0.0f) ? acc[i][j] : fmaf(beta, yrow[col], acc[i][j]);
            }
        }
    }
}

// =================================================================================================
// RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) Native WMMA FP16/BF16 -> FP32 GEMM (64x128x32)
// =================================================================================================
#if SLENDER_HIP_DG_WMMA
#if SLENDER_HIP_DG_W11
constexpr int kWmmaKL = 16;
#define DG_W_KOFF(hi) 0
#define DG_W_ROW(i, hi) (2 * (i) + (hi))
#else
constexpr int kWmmaKL = 8;
#define DG_W_KOFF(hi) ((hi) * 8)
#define DG_W_ROW(i, hi) ((hi) * 8 + (i))
#endif

typedef _Float16 wh_t __attribute__((ext_vector_type(kWmmaKL)));
typedef __bf16 wbf_t __attribute__((ext_vector_type(kWmmaKL)));
typedef float wf8_t __attribute__((ext_vector_type(8)));

template <bool IS_BF16>
__device__ __forceinline__ wf8_t hip_wmma_16(const uint16_t* a_ptr, const uint16_t* b_ptr, wf8_t c) {
    if constexpr (IS_BF16) {
        wbf_t af, bf;
        __builtin_memcpy(&af, a_ptr, sizeof(af));
        __builtin_memcpy(&bf, b_ptr, sizeof(bf));
#if SLENDER_HIP_DG_W11
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, c);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, c);
#endif
    } else {
        wh_t af, bf;
        __builtin_memcpy(&af, a_ptr, sizeof(af));
        __builtin_memcpy(&bf, b_ptr, sizeof(bf));
#if SLENDER_HIP_DG_W11
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
#endif
    }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(kThreads, 2)
hip_dense_gemm_wmma_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                           float* __restrict__ Y, int T, int N, int K,
                           int64_t ldx, int64_t ldy, float beta) {
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 32;
    constexpr int kStr = kBK + 8;  // 40 uint16_t -> 80 B, 0 bank conflicts

    __shared__ __align__(16) uint16_t sA[2][kBM][kStr];
    __shared__ __align__(16) uint16_t sB[2][kBN][kStr];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bm = static_cast<int>(blockIdx.y) * kBM;
    const int bn = static_cast<int>(blockIdx.x) * kBN;

    // 8 warps = 2 along M (32 rows/warp = 2x16) x 4 along N (32 cols/warp = 2x16)
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    wf8_t acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            acc[mt][nt] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto stage = [&](int buf, int k0) {
        // 256 threads load 64x32 A (1 uint4/thread) and 128x32 B (2 uint4/thread)
        const int ar = tid >> 2;
        const int ak = (tid & 3) * 8;
        uint4 av = (bm + ar < T && k0 + ak < K)
                       ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(bm + ar) * ldx + k0 + ak))
                       : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sA[buf][ar][ak]) = av;

        const int bk = (tid & 3) * 8;
        for (int p = 0; p < 2; ++p) {
            const int br = (tid >> 2) + p * 64;
            uint4 bv = (bn + br < N && k0 + bk < K)
                           ? __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(bn + br) * K + k0 + bk))
                           : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sB[buf][br][bk]) = bv;
        }
    };

    if (K > 0) stage(0, 0);
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += kBK) {
        const bool has_next = (k0 + kBK < K);
        if (has_next) stage(buf ^ 1, k0 + kBK);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16 + DG_W_KOFF(hi);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint16_t* ap = &sA[buf][wm * 32 + mt * 16 + l16][koff];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint16_t* bp = &sB[buf][wn * 32 + nt * 16 + l16][koff];
                    acc[mt][nt] = hip_wmma_16<IS_BF16>(ap, bp, acc[mt][nt]);
                }
            }
        }
        if (has_next) {
            buf ^= 1;
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = bn + wn * 32 + nt * 16 + l16;
            if (col >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * 32 + mt * 16 + DG_W_ROW(i, hi);
                if (row < T) {
                    float* dst = Y + static_cast<size_t>(row) * ldy + col;
                    *dst = (beta == 0.0f) ? acc[mt][nt][i] : fmaf(beta, *dst, acc[mt][nt][i]);
                }
            }
        }
    }
}
#endif

// Device capability cache: 0 unknown, 1 RDNA2 (fdot2/fma), 2 RDNA3/3.5/4 (WMMA), -1 unsupported
struct DevInfo {
    int mode = 0;
    int cus = 28;
};

static DevInfo device_gemm_info(int dev) {
    static std::atomic<int> mode_cache[64];
    static std::atomic<int> cu_cache[64];
    if (dev < 0 || dev >= 64) return {-1, 28};
    int m = mode_cache[dev].load(std::memory_order_relaxed);
    if (m != 0) return {m, cu_cache[dev].load(std::memory_order_relaxed)};
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return {-1, 28};
    }
    int mode = -1;
    if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
        mode = 1;
    } else if (gfx_arch_is_gfx11_wmma(prop.gcnArchName) || gfx_arch_is_gfx12(prop.gcnArchName)) {
#if SLENDER_HIP_DG_WMMA
        mode = 2;
#else
        mode = 1;
#endif
    }
    const int cus = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 28;
    cu_cache[dev].store(cus, std::memory_order_relaxed);
    mode_cache[dev].store(mode, std::memory_order_relaxed);
    return {mode, cus};
}

template <bool IS_BF16>
bool launch_dense_gemm(const uint16_t* X, const uint16_t* W, float* Y,
                       int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy,
                       float beta, void* stream) {
#if defined(SLENDER_HIP_GFX906)
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldx; (void) ldy; (void) beta; (void) stream;
    return false;
#else
    if (!hip_dense_gemm_enabled()) return false;
    if (T <= 0 || N <= 0 || K <= 0) return true;
    const int64_t ldx_eff = (ldx > 0) ? ldx : K;
    const int64_t ldy_eff = (ldy > 0) ? ldy : N;
    if ((K & 7) != 0 || (ldx_eff & 7) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0 || (reinterpret_cast<uintptr_t>(W) & 15u) != 0) return false;
    if (T > 0x7FFFFFFF || N > 0x7FFFFFFF || K > 0x7FFFFFFF) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const DevInfo info = device_gemm_info(dev);
    if (info.mode <= 0) return false;

    hipStream_t st = static_cast<hipStream_t>(stream);

    // Skinny N=1..8 path (e.g., HC inject N=4, K=8192): 20x faster than untuned rocBLAS!
    if (N <= 8) {
        const unsigned grid_x = static_cast<unsigned>((T + 7) / 8);
        if (N <= 4) {
            hip_dense_skinny_kernel<IS_BF16, 4><<<grid_x, kThreads, 0, st>>>(
                X, W, Y, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), ldx_eff, ldy_eff, beta);
        } else {
            hip_dense_skinny_kernel<IS_BF16, 8><<<grid_x, kThreads, 0, st>>>(
                X, W, Y, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), ldx_eff, ldy_eff, beta);
        }
        return hipGetLastError() == hipSuccess;
    }

#if SLENDER_HIP_DG_WMMA
    if (info.mode == 2 && T >= 16 && N >= 16) {
        const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((T + 63) / 64));
        hip_dense_gemm_wmma_kernel<IS_BF16><<<grid, kThreads, 0, st>>>(
            X, W, Y, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), ldx_eff, ldy_eff, beta);
        return hipGetLastError() == hipSuccess;
    }
#endif

    // RDNA 2 tile heuristic: use 128x128 when it launches >= 2 blocks per CU (e.g., >= 56 blocks on RX 6600);
    // otherwise use 64x64 to saturate all CUs on narrow N (HC down N=256, router N=256) or short T.
    const int64_t b128_n = (N + 127) / 128;
    const int64_t b128_m = (T + 127) / 128;
    if (b128_n * b128_m >= static_cast<int64_t>(info.cus) * 2 && T >= 96 && N >= 96) {
        const dim3 grid(static_cast<unsigned>(b128_n), static_cast<unsigned>(b128_m));
        hip_dense_gemm_128x128_kernel<IS_BF16><<<grid, kThreads, 0, st>>>(
            X, W, Y, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), ldx_eff, ldy_eff, beta);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((T + 63) / 64));
        hip_dense_gemm_64x64_kernel<IS_BF16><<<grid, kThreads, 0, st>>>(
            X, W, Y, static_cast<int>(T), static_cast<int>(N), static_cast<int>(K), ldx_eff, ldy_eff, beta);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_dense_gemm launch failed: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

}  // namespace

bool hip_dense_gemm_enabled() {
#if defined(SLENDER_HIP_GFX906)
    return false;
#else
    const char* e = std::getenv("SLENDER_HIP_NATIVE_GEMM");
    if (e != nullptr && e[0] == '0') return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return device_gemm_info(dev).mode > 0;
#endif
}

bool hip_dense_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                        int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy,
                        float beta, void* stream) {
    return launch_dense_gemm<false>(X, W, Y, T, N, K, ldx, ldy, beta, stream);
}

bool hip_dense_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy,
                         float beta, void* stream) {
    return launch_dense_gemm<true>(X, W, Y, T, N, K, ldx, ldy, beta, stream);
}

}  // namespace slender::kernels
