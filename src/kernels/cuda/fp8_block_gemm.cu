// Portable sm_89/sm_120 (Ada / Blackwell, and sm_75+ fallback) Block-wise FP8 (F8_E4M3 + FP32 weight_scale_inv)
// dequantization and direct 0-spill decode GEMV kernels.
//
// Zero DeepGEMM dependency, zero SM100-only tcgen05 instructions.

#include "slender/core/emulate.hpp"
#include "slender/kernels/fp8_block_gemm.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)

namespace slender::kernels::fp8blk {

bool available(int) { return false; }

void dequant_fp8_block_rows_to_f16(const uint8_t*, const float*, uint16_t*, int, int, int, int, int, int, void*) {}

void dequant_fp8_block_to_f16(const uint8_t*, const float*, uint16_t*, int, int, int, int, void*) {}

void gemv_fp8_block(const uint8_t*, const float*, const float*, float*, int, int, int, int, int, void*) {}

void gemv_fp8_block_f16(const uint8_t*, const float*, const uint16_t*, float*, int, int, int, int, float, int, int,
                        void*) {}

}  // namespace slender::kernels::fp8blk

#else

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>

namespace slender::kernels::fp8blk {
namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kGemvThreads = kWarpsPerBlock * 32;  // 128 threads = 4 output rows per CTA

inline int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((v >> s) > 1) ++s;
    return s;
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t w4, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
    const float2 p01 = __half22float2(__half2(h01));
    const float2 p23 = __half22float2(__half2(h23));
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
#else
    f0 = e4m3_to_f32(static_cast<uint8_t>(w4 & 0xFFu));
    f1 = e4m3_to_f32(static_cast<uint8_t>((w4 >> 8) & 0xFFu));
    f2 = e4m3_to_f32(static_cast<uint8_t>((w4 >> 16) & 0xFFu));
    f3 = e4m3_to_f32(static_cast<uint8_t>((w4 >> 24) & 0xFFu));
#endif
}

__device__ __forceinline__ float clamp_f16_finite(float f) {
    if (f > 65504.0f) return 65504.0f;
    if (f < -65504.0f) return -65504.0f;
    return f;
}

__device__ __forceinline__ uint32_t pack_h2_u32(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(clamp_f16_finite(a), clamp_f16_finite(b)));
    const __half2_raw r = h;
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

template <typename XType>
__device__ __forceinline__ void load_x4(const XType* p, float& x0, float& x1, float& x2, float& x3);

template <>
__device__ __forceinline__ void load_x4<float>(const float* p, float& x0, float& x1, float& x2, float& x3) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    x0 = v.x;
    x1 = v.y;
    x2 = v.z;
    x3 = v.w;
}

template <>
__device__ __forceinline__ void load_x4<uint16_t>(const uint16_t* p, float& x0, float& x1, float& x2, float& x3) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    __half2_raw r0, r1;
    r0.x = static_cast<unsigned short>(v.x & 0xFFFFu);
    r0.y = static_cast<unsigned short>(v.x >> 16);
    r1.x = static_cast<unsigned short>(v.y & 0xFFFFu);
    r1.y = static_cast<unsigned short>(v.y >> 16);
    const float2 p0 = __half22float2(__half2(r0));
    const float2 p1 = __half22float2(__half2(r1));
    x0 = p0.x;
    x1 = p0.y;
    x2 = p1.x;
    x3 = p1.y;
}

template <typename XType>
__device__ __forceinline__ float load_x1(const XType* p);

template <>
__device__ __forceinline__ float load_x1<float>(const float* p) {
    return *p;
}

template <>
__device__ __forceinline__ float load_x1<uint16_t>(const uint16_t* p) {
    return __half2float(__ushort_as_half(*p));
}

// Vectorized 16-weight coalesced dequant: uint4 (16 B FP8) -> 2x uint4 (32 B FP16).
// Requires K % 16 == 0, block_k % 16 == 0, W_fp8 16B aligned, W_f16 16B aligned.
__global__ void __launch_bounds__(256)
dequant_fp8_block_vec16_kernel(const uint8_t* __restrict__ W_fp8, const float* __restrict__ scale_inv,
                               uint16_t* __restrict__ W_f16, int row0, int rows, int K, int block_n, int block_k,
                               int block_n_shift, int block_k_shift, int num_k_blocks) {
    const int k_vecs = K >> 4;
    const int col16 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (col16 >= k_vecs) return;

    const int k_base = col16 << 4;
    const int k_blk = (block_k_shift >= 0) ? (k_base >> block_k_shift) : (k_base / block_k);

    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const int global_r = row0 + r;
        const int n_blk = (block_n_shift >= 0) ? (global_r >> block_n_shift) : (global_r / block_n);
        const float s = scale_inv[static_cast<size_t>(n_blk) * static_cast<size_t>(num_k_blocks) +
                                  static_cast<size_t>(k_blk)];

        const uint4 wv = reinterpret_cast<const uint4*>(
            W_fp8 + static_cast<size_t>(global_r) * static_cast<size_t>(K))[col16];

        float f0, f1, f2, f3;
        uint4 out0, out1;

        unpack_e4m3x4(wv.x, f0, f1, f2, f3);
        out0.x = pack_h2_u32(f0 * s, f1 * s);
        out0.y = pack_h2_u32(f2 * s, f3 * s);

        unpack_e4m3x4(wv.y, f0, f1, f2, f3);
        out0.z = pack_h2_u32(f0 * s, f1 * s);
        out0.w = pack_h2_u32(f2 * s, f3 * s);

        unpack_e4m3x4(wv.z, f0, f1, f2, f3);
        out1.x = pack_h2_u32(f0 * s, f1 * s);
        out1.y = pack_h2_u32(f2 * s, f3 * s);

        unpack_e4m3x4(wv.w, f0, f1, f2, f3);
        out1.z = pack_h2_u32(f0 * s, f1 * s);
        out1.w = pack_h2_u32(f2 * s, f3 * s);

        uint4* dst = reinterpret_cast<uint4*>(W_f16 + static_cast<size_t>(r) * static_cast<size_t>(K));
        dst[static_cast<size_t>(col16) * 2u] = out0;
        dst[static_cast<size_t>(col16) * 2u + 1u] = out1;
    }
}

// Generic scalar fallback dequant for unaligned pointers or non-multiple-of-16 K / block_k.
__global__ void __launch_bounds__(256)
dequant_fp8_block_scalar_kernel(const uint8_t* __restrict__ W_fp8, const float* __restrict__ scale_inv,
                                uint16_t* __restrict__ W_f16, int row0, int rows, int K, int block_n, int block_k,
                                int block_n_shift, int block_k_shift, int num_k_blocks) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (c >= K) return;
    const int k_blk = (block_k_shift >= 0) ? (c >> block_k_shift) : (c / block_k);
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const int global_r = row0 + r;
        const int n_blk = (block_n_shift >= 0) ? (global_r >> block_n_shift) : (global_r / block_n);
        const float s = scale_inv[static_cast<size_t>(n_blk) * static_cast<size_t>(num_k_blocks) +
                                  static_cast<size_t>(k_blk)];
        const float v = clamp_f16_finite(e4m3_to_f32(W_fp8[static_cast<size_t>(global_r) * static_cast<size_t>(K) +
                                                           static_cast<size_t>(c)]) *
                                         s);
        const __half h = __float2half_rn(v);
        W_f16[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(c)] = __half_as_ushort(h);
    }
}

template <typename XType>
__device__ __forceinline__ float dot4_e4m3(uint32_t w4, const XType* x_ptr) {
    float wf0, wf1, wf2, wf3;
    float xf0, xf1, xf2, xf3;
    unpack_e4m3x4(w4, wf0, wf1, wf2, wf3);
    load_x4<XType>(x_ptr, xf0, xf1, xf2, xf3);
    return fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, wf3 * xf3)));
}

template <typename XType, int T_UNROLL>
__device__ __forceinline__ void accum4_e4m3_multi(uint32_t w4, float s, const XType* X, int K, int k_col, int t_active,
                                                  float (&acc)[T_UNROLL]) {
    float wf0, wf1, wf2, wf3;
    unpack_e4m3x4(w4, wf0, wf1, wf2, wf3);
    wf0 *= s;
    wf1 *= s;
    wf2 *= s;
    wf3 *= s;
#pragma unroll
    for (int t = 0; t < T_UNROLL; ++t) {
        if (t < t_active) {
            float xf0, xf1, xf2, xf3;
            load_x4<XType>(X + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k_col),
                           xf0, xf1, xf2, xf3);
            acc[t] = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, acc[t]))));
        }
    }
}

// Direct 0-spill decode GEMV: 4 warps/CTA (1 warp per output row), uint4 16-byte coalesced FP8 loads,
// compile-time unrolled token accumulators (T_UNROLL in {1, 2, 4, 8, 16}), warp shuffle reduction, FP32 output.
template <typename XType, int T_UNROLL>
__global__ void __launch_bounds__(kGemvThreads)
gemv_fp8_block_vec16_kernel(const uint8_t* __restrict__ W_fp8, const float* __restrict__ scale_inv,
                            const XType* __restrict__ X, float* __restrict__ Y, int t_active, int N, int K, int ldy,
                            float beta, int block_n, int block_k, int block_n_shift, int block_k_shift,
                            int num_k_blocks) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (n >= N) return;

    const int n_blk = (block_n_shift >= 0) ? (n >> block_n_shift) : (n / block_n);
    const uint8_t* __restrict__ w_row = W_fp8 + static_cast<size_t>(n) * static_cast<size_t>(K);
    const float* __restrict__ s_row = scale_inv + static_cast<size_t>(n_blk) * static_cast<size_t>(num_k_blocks);

    float acc[T_UNROLL];
#pragma unroll
    for (int t = 0; t < T_UNROLL; ++t) {
        acc[t] = 0.0f;
    }

    for (int k = lane << 4; k < K; k += 512) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
        const int k_blk = (block_k_shift >= 0) ? (k >> block_k_shift) : (k / block_k);
        const float s = s_row[k_blk];

        if constexpr (T_UNROLL == 1) {
            float dot16 = dot4_e4m3<XType>(wv.x, X + k);
            dot16 += dot4_e4m3<XType>(wv.y, X + k + 4);
            dot16 += dot4_e4m3<XType>(wv.z, X + k + 8);
            dot16 += dot4_e4m3<XType>(wv.w, X + k + 12);
            acc[0] = fmaf(dot16, s, acc[0]);
        } else {
            accum4_e4m3_multi<XType, T_UNROLL>(wv.x, s, X, K, k + 0, t_active, acc);
            accum4_e4m3_multi<XType, T_UNROLL>(wv.y, s, X, K, k + 4, t_active, acc);
            accum4_e4m3_multi<XType, T_UNROLL>(wv.z, s, X, K, k + 8, t_active, acc);
            accum4_e4m3_multi<XType, T_UNROLL>(wv.w, s, X, K, k + 12, t_active, acc);
        }
    }

#pragma unroll
    for (int t = 0; t < T_UNROLL; ++t) {
        if (t < t_active) {
            float v = acc[t];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) {
                const size_t y_idx = static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(n);
                Y[y_idx] = (beta == 0.0f) ? v : fmaf(beta, Y[y_idx], v);
            }
        }
    }
}

// Generic warp-reduced fallback GEMV for unaligned pointers or non-multiple-of-16 K / block_k.
template <typename XType>
__global__ void __launch_bounds__(kGemvThreads)
gemv_fp8_block_scalar_kernel(const uint8_t* __restrict__ W_fp8, const float* __restrict__ scale_inv,
                             const XType* __restrict__ X, float* __restrict__ Y, int T, int N, int K, int ldy,
                             float beta, int block_n, int block_k, int block_n_shift, int block_k_shift,
                             int num_k_blocks) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (n >= N) return;

    const int n_blk = (block_n_shift >= 0) ? (n >> block_n_shift) : (n / block_n);
    const uint8_t* __restrict__ w_row = W_fp8 + static_cast<size_t>(n) * static_cast<size_t>(K);
    const float* __restrict__ s_row = scale_inv + static_cast<size_t>(n_blk) * static_cast<size_t>(num_k_blocks);

    for (int t = 0; t < T; ++t) {
        const XType* __restrict__ x_row = X + static_cast<size_t>(t) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32) {
            const int k_blk = (block_k_shift >= 0) ? (k >> block_k_shift) : (k / block_k);
            const float w = e4m3_to_f32(w_row[k]) * s_row[k_blk];
            acc = fmaf(w, load_x1<XType>(x_row + k), acc);
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        if (lane == 0) {
            const size_t y_idx = static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(n);
            Y[y_idx] = (beta == 0.0f) ? acc : fmaf(beta, Y[y_idx], acc);
        }
    }
}

template <typename XType>
void launch_gemv_fp8_block(const uint8_t* W_fp8, const float* scale_inv, const XType* X, float* Y, int T, int N, int K,
                           int ldy, float beta, int block_n, int block_k, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0 || block_n <= 0 || block_k <= 0) return;
    if (ldy <= 0) ldy = N;

    const int num_k_blocks = (K + block_k - 1) / block_k;
    const int bn_shift = pow2_shift(block_n);
    const int bk_shift = pow2_shift(block_k);
    const unsigned grid = static_cast<unsigned>((N + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    const size_t x_align_mask = sizeof(XType) * 4u - 1u;
    const bool vec16_ok = ((K & 15) == 0) && ((block_k & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W_fp8) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(X) & x_align_mask) == 0);

    if (!vec16_ok) {
        gemv_fp8_block_scalar_kernel<XType><<<grid, kGemvThreads, 0, st>>>(
            W_fp8, scale_inv, X, Y, T, N, K, ldy, beta, block_n, block_k, bn_shift, bk_shift, num_k_blocks);
        return;
    }

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = (T - t0 < 16) ? (T - t0) : 16;
        const XType* x_tile = X + static_cast<size_t>(t0) * static_cast<size_t>(K);
        float* y_tile = Y + static_cast<size_t>(t0) * static_cast<size_t>(ldy);
        if (tc == 1) {
            gemv_fp8_block_vec16_kernel<XType, 1><<<grid, kGemvThreads, 0, st>>>(
                W_fp8, scale_inv, x_tile, y_tile, tc, N, K, ldy, beta, block_n, block_k, bn_shift, bk_shift,
                num_k_blocks);
        } else if (tc == 2) {
            gemv_fp8_block_vec16_kernel<XType, 2><<<grid, kGemvThreads, 0, st>>>(
                W_fp8, scale_inv, x_tile, y_tile, tc, N, K, ldy, beta, block_n, block_k, bn_shift, bk_shift,
                num_k_blocks);
        } else if (tc <= 4) {
            gemv_fp8_block_vec16_kernel<XType, 4><<<grid, kGemvThreads, 0, st>>>(
                W_fp8, scale_inv, x_tile, y_tile, tc, N, K, ldy, beta, block_n, block_k, bn_shift, bk_shift,
                num_k_blocks);
        } else if (tc <= 8) {
            gemv_fp8_block_vec16_kernel<XType, 8><<<grid, kGemvThreads, 0, st>>>(
                W_fp8, scale_inv, x_tile, y_tile, tc, N, K, ldy, beta, block_n, block_k, bn_shift, bk_shift,
                num_k_blocks);
        } else {
            gemv_fp8_block_vec16_kernel<XType, 16><<<grid, kGemvThreads, 0, st>>>(
                W_fp8, scale_inv, x_tile, y_tile, tc, N, K, ldy, beta, block_n, block_k, bn_shift, bk_shift,
                num_k_blocks);
        }
    }
}

}  // namespace

bool available(int dev) {
    static std::atomic<int8_t> cached[64] = {};  // 0 = unknown, 1 = no, 2 = yes
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0) dev = cur;
    if (dev < 0 || dev >= 64) return false;
    const int8_t c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (10 * slender::cc_major_of(major) + slender::cc_minor_of(minor)) >= 75;
    cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

void dequant_fp8_block_rows_to_f16(const uint8_t* W_fp8, const float* scale_inv, uint16_t* W_f16, int row0, int rows,
                                   int N, int K, int block_n, int block_k, void* stream) {
    if (rows <= 0 || N <= 0 || K <= 0 || row0 < 0 || row0 >= N || block_n <= 0 || block_k <= 0) return;
    if (row0 + rows > N) rows = N - row0;

    const int num_k_blocks = (K + block_k - 1) / block_k;
    const int bn_shift = pow2_shift(block_n);
    const int bk_shift = pow2_shift(block_k);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned gy = static_cast<unsigned>(rows < 65535 ? rows : 65535);

    const bool vec16_ok = ((K & 15) == 0) && ((block_k & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W_fp8) & 15u) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W_f16) & 15u) == 0);
    if (vec16_ok) {
        const int k_vecs = K >> 4;
        const dim3 grid(static_cast<unsigned>((k_vecs + 255) / 256), gy);
        dequant_fp8_block_vec16_kernel<<<grid, 256, 0, st>>>(
            W_fp8, scale_inv, W_f16, row0, rows, K, block_n, block_k, bn_shift, bk_shift, num_k_blocks);
    } else {
        const dim3 grid(static_cast<unsigned>((K + 255) / 256), gy);
        dequant_fp8_block_scalar_kernel<<<grid, 256, 0, st>>>(
            W_fp8, scale_inv, W_f16, row0, rows, K, block_n, block_k, bn_shift, bk_shift, num_k_blocks);
    }
}

void dequant_fp8_block_to_f16(const uint8_t* W_fp8, const float* scale_inv, uint16_t* W_f16, int N, int K, int block_n,
                              int block_k, void* stream) {
    dequant_fp8_block_rows_to_f16(W_fp8, scale_inv, W_f16, 0, N, N, K, block_n, block_k, stream);
}

void gemv_fp8_block(const uint8_t* W_fp8, const float* scale_inv, const float* X, float* Y, int T, int N, int K,
                    int block_n, int block_k, void* stream) {
    launch_gemv_fp8_block<float>(W_fp8, scale_inv, X, Y, T, N, K, N, 0.0f, block_n, block_k, stream);
}

void gemv_fp8_block_f16(const uint8_t* W_fp8, const float* scale_inv, const uint16_t* X_f16, float* Y, int T, int N,
                        int K, int ldy, float beta, int block_n, int block_k, void* stream) {
    launch_gemv_fp8_block<uint16_t>(W_fp8, scale_inv, X_f16, Y, T, N, K, ldy, beta, block_n, block_k, stream);
}

}  // namespace slender::kernels::fp8blk

#endif  // defined(__HIPCC__)
