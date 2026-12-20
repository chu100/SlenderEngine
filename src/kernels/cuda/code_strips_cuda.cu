// src/kernels/cuda/code_strips_cuda.cu - Phase 2 CodeStrips CUDA kernels (Col4Interleaved 4-bit).
#include "slender/kernels/code_strips_cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace slender::kernels {
namespace {

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// Exact E8M0 -> float bit pattern: 0x00 maps to 0x00400000u (2^-127).
__device__ __forceinline__ float d_e8m0_to_f32(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
    return __uint_as_float(bits);
}

// Raw NVIDIA/IEEE E4M3FN (UE4M3) -> float WITHOUT folded 0.5f factor.
__device__ __forceinline__ float d_ue4m3_raw_to_f32(uint8_t x) {
    if (x == 0x00u || x == 0x7Fu || x == 0x80u || x == 0xFFu) return 0.0f;
    const unsigned e = (x >> 3) & 0xFu;
    const unsigned m = x & 0x7u;
    const float raw = (e == 0)
        ? static_cast<float>(m) * 1.953125e-3f
        : (1.0f + static_cast<float>(m) * 0.125f) * ldexpf(1.0f, static_cast<int>(e) - 7);
    return (x & 0x80u) ? -raw : raw;
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) {
    __half hv;
    *reinterpret_cast<uint16_t*>(&hv) = h;
    return __half2float(hv);
}

__device__ __forceinline__ float d_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float d_load_scale(const uint8_t* base, int type, int64_t idx) {
    switch (type) {
    case static_cast<int>(GroupScale::F16):
        return d_f16_to_f32(reinterpret_cast<const uint16_t*>(base)[idx]);
    case static_cast<int>(GroupScale::Bf16):
        return d_bf16_to_f32(reinterpret_cast<const uint16_t*>(base)[idx]);
    case static_cast<int>(GroupScale::F32):
        return reinterpret_cast<const float*>(base)[idx];
    case static_cast<int>(GroupScale::E4m3):
        return d_ue4m3_raw_to_f32(base[idx]);
    case static_cast<int>(GroupScale::E8m0):
        return d_e8m0_to_f32(base[idx]);
    default:
        return 0.0f;
    }
}

__device__ __forceinline__ int d_pack4_i8(int a, int b, int c, int d) {
    const uint32_t ua = static_cast<uint32_t>(a & 0xFF);
    const uint32_t ub = static_cast<uint32_t>(b & 0xFF);
    const uint32_t uc = static_cast<uint32_t>(c & 0xFF);
    const uint32_t ud = static_cast<uint32_t>(d & 0xFF);
    return static_cast<int>(ua | (ub << 8) | (uc << 16) | (ud << 24));
}

struct DeviceCodeTableI8 {
    int8_t v[16];
};

// Per-32-element symmetric INT8 activation quantizer.
__global__ void k_quantize_act_i8(const float* __restrict__ x, int8_t* __restrict__ x_q,
                                  float* __restrict__ x_scale, int64_t m, int64_t cols) {
    const int64_t nb = cols >> 5;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = m * nb;
    if (idx >= total) return;
    const int64_t mi = idx / nb;
    const int64_t b = idx % nb;
    const float* src = x + mi * cols + (b << 5);
    int8_t* dst = x_q + mi * cols + (b << 5);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    x_scale[idx] = sc;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(src[i] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = static_cast<int8_t>(q);
    }
}

// High-bandwidth 4-bit single-plane Col4Interleaved W4A16 kernel (Pass 2: 2-chunk/iter + templated scale + float LUT).
// Grid: one CTA per strip (16 output rows). Block: 256 threads = 16 rows x 8 tiles x 2 chunks in parallel.
// Every step issues TWO contiguous 256-byte reads (512 B total) with 4x unrolled MLP.
template <int M_BATCH, bool USE_TBL, int OFF_KIND, int SCALE_TYPE>
__global__ void __launch_bounds__(256)
k_cs_gemm_4bit_w4a16(const uint8_t* __restrict__ low_codes,
                     const uint8_t* __restrict__ scales,
                     const uint8_t* __restrict__ offsets,
                     const float* __restrict__ per_mat_scale,
                     const float* __restrict__ x,
                     float* __restrict__ y,
                     int64_t rows, int64_t cols, int64_t chunks, int64_t groups, int64_t group_elems,
                     int scale_type_dyn, int zero_add, float scale_mul,
                     DeviceCodeTableI8 tbl_arg) {
    __shared__ float smem_tbl_f[16];
    __shared__ float smem_acc[M_BATCH][16][16];
    if constexpr (USE_TBL) {
        if (threadIdx.x < 16) smem_tbl_f[threadIdx.x] = static_cast<float>(tbl_arg.v[threadIdx.x]);
        __syncthreads();
    }

    const int64_t s = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int ri = tid & 15;             // 0..15 row inside strip
    const int tile = (tid >> 4) & 7;     // 0..7 4-col tile inside 32-col chunk
    const int ch_lane = tid >> 7;        // 0..1 chunk parity
    const int64_t row = s * 16 + ri;
    const float global_mul = per_mat_scale ? (*per_mat_scale * scale_mul) : scale_mul;

    float acc[M_BATCH];
    #pragma unroll
    for (int mi = 0; mi < M_BATCH; ++mi) acc[mi] = 0.0f;

    const uint16_t* chunk_u16 = reinterpret_cast<const uint16_t*>(low_codes + s * chunks * 256);
    const int64_t scale_base = s * groups * 16 + ri;
    const int st_eff = (SCALE_TYPE >= 0) ? SCALE_TYPE : scale_type_dyn;

    // 4-way unrolled inner loop (each CTA step streams 2 KiB of contiguous codes).
    int64_t ch = ch_lane;
    for (; ch + 6 < chunks; ch += 8) {
        const uint16_t p0 = __ldg(chunk_u16 + (ch + 0) * 128 + (tid & 127));
        const uint16_t p1 = __ldg(chunk_u16 + (ch + 2) * 128 + (tid & 127));
        const uint16_t p2 = __ldg(chunk_u16 + (ch + 4) * 128 + (tid & 127));
        const uint16_t p3 = __ldg(chunk_u16 + (ch + 6) * 128 + (tid & 127));
        const uint16_t ps[4] = {p0, p1, p2, p3};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t cu = ch + 2 * u;
            const uint16_t packed = ps[u];
            const int c0 = static_cast<int>(cu * 32 + tile * 4);
            const uint32_t q0 = packed & 0x0Fu;
            const uint32_t q1 = (packed >> 4) & 0x0Fu;
            const uint32_t q2 = (packed >> 8) & 0x0Fu;
            const uint32_t q3 = (packed >> 12) & 0x0Fu;

            float v0, v1, v2, v3;
            if constexpr (USE_TBL) {
                v0 = smem_tbl_f[q0];
                v1 = smem_tbl_f[q1];
                v2 = smem_tbl_f[q2];
                v3 = smem_tbl_f[q3];
            } else {
                v0 = static_cast<float>(q0);
                v1 = static_cast<float>(q1);
                v2 = static_cast<float>(q2);
                v3 = static_cast<float>(q3);
            }

            const int64_t g = (SCALE_TYPE == static_cast<int>(GroupScale::E8m0) && group_elems == 32)
                ? cu : (c0 / group_elems);
            const int64_t midx = scale_base + g * 16;
            const float sc = d_load_scale(scales, st_eff, midx) * global_mul;

            float off = 0.0f;
            if constexpr (OFF_KIND == static_cast<int>(OffsetKind::PreScaleF16)) {
                off = d_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(offsets) + midx));
            } else if constexpr (OFF_KIND == static_cast<int>(OffsetKind::Zero)) {
                off = -static_cast<float>(zero_add);
            }

            #pragma unroll
            for (int mi = 0; mi < M_BATCH; ++mi) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + mi * cols + c0));
                if constexpr (OFF_KIND == static_cast<int>(OffsetKind::None)) {
                    acc[mi] += sc * (v0 * xv.x + v1 * xv.y + v2 * xv.z + v3 * xv.w);
                } else {
                    acc[mi] += sc * ((v0 + off) * xv.x + (v1 + off) * xv.y +
                                     (v2 + off) * xv.z + (v3 + off) * xv.w);
                }
            }
        }
    }
    for (; ch < chunks; ch += 2) {
        const uint16_t packed = __ldg(chunk_u16 + ch * 128 + (tid & 127));
        const int c0 = static_cast<int>(ch * 32 + tile * 4);
        const uint32_t q0 = packed & 0x0Fu;
        const uint32_t q1 = (packed >> 4) & 0x0Fu;
        const uint32_t q2 = (packed >> 8) & 0x0Fu;
        const uint32_t q3 = (packed >> 12) & 0x0Fu;
        float v0, v1, v2, v3;
        if constexpr (USE_TBL) {
            v0 = smem_tbl_f[q0];
            v1 = smem_tbl_f[q1];
            v2 = smem_tbl_f[q2];
            v3 = smem_tbl_f[q3];
        } else {
            v0 = static_cast<float>(q0);
            v1 = static_cast<float>(q1);
            v2 = static_cast<float>(q2);
            v3 = static_cast<float>(q3);
        }
        const int64_t g = c0 / group_elems;
        const int64_t midx = scale_base + g * 16;
        const float sc = d_load_scale(scales, st_eff, midx) * global_mul;
        float off = 0.0f;
        if constexpr (OFF_KIND == static_cast<int>(OffsetKind::PreScaleF16)) {
            off = d_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(offsets) + midx));
        } else if constexpr (OFF_KIND == static_cast<int>(OffsetKind::Zero)) {
            off = -static_cast<float>(zero_add);
        }
        #pragma unroll
        for (int mi = 0; mi < M_BATCH; ++mi) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + mi * cols + c0));
            if constexpr (OFF_KIND == static_cast<int>(OffsetKind::None)) {
                acc[mi] += sc * (v0 * xv.x + v1 * xv.y + v2 * xv.z + v3 * xv.w);
            } else {
                acc[mi] += sc * ((v0 + off) * xv.x + (v1 + off) * xv.y +
                                 (v2 + off) * xv.z + (v3 + off) * xv.w);
            }
        }
    }

    const int lane16 = ch_lane * 8 + tile;
    #pragma unroll
    for (int mi = 0; mi < M_BATCH; ++mi) {
        smem_acc[mi][lane16][ri] = acc[mi];
    }
    __syncthreads();

    if (lane16 == 0 && row < rows) {
        #pragma unroll
        for (int mi = 0; mi < M_BATCH; ++mi) {
            float sum = smem_acc[mi][0][ri];
            #pragma unroll
            for (int t = 1; t < 16; ++t) sum += smem_acc[mi][t][ri];
            y[mi * rows + row] = sum;
        }
    }
}

// High-bandwidth 4-bit single-plane Col4Interleaved INT8a (__dp4a) kernel (Pass 2: 2-chunk/iter + 4x unroll).
template <int M_BATCH, bool USE_TBL, int OFF_KIND, int SCALE_TYPE>
__global__ void __launch_bounds__(256)
k_cs_gemm_4bit_int8a(const uint8_t* __restrict__ low_codes,
                     const uint8_t* __restrict__ scales,
                     const uint8_t* __restrict__ offsets,
                     const float* __restrict__ per_mat_scale,
                     const int8_t* __restrict__ x_q,
                     const float* __restrict__ x_scale,
                     float* __restrict__ y,
                     int64_t rows, int64_t cols, int64_t chunks, int64_t groups, int64_t group_elems,
                     int scale_type_dyn, int zero_add, float scale_mul,
                     DeviceCodeTableI8 tbl_arg) {
    __shared__ int8_t smem_tbl[16];
    __shared__ float smem_acc[M_BATCH][16][16];
    if constexpr (USE_TBL) {
        if (threadIdx.x < 16) smem_tbl[threadIdx.x] = tbl_arg.v[threadIdx.x];
        __syncthreads();
    }

    const int64_t s = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int ri = tid & 15;
    const int tile = (tid >> 4) & 7;
    const int ch_lane = tid >> 7;
    const int64_t row = s * 16 + ri;
    const int64_t x_nb = cols >> 5;
    const float global_mul = per_mat_scale ? (*per_mat_scale * scale_mul) : scale_mul;

    float acc[M_BATCH];
    #pragma unroll
    for (int mi = 0; mi < M_BATCH; ++mi) acc[mi] = 0.0f;

    const uint16_t* chunk_u16 = reinterpret_cast<const uint16_t*>(low_codes + s * chunks * 256);
    const int64_t scale_base = s * groups * 16 + ri;
    const int st_eff = (SCALE_TYPE >= 0) ? SCALE_TYPE : scale_type_dyn;

    int64_t ch = ch_lane;
    for (; ch + 6 < chunks; ch += 8) {
        const uint16_t p0 = __ldg(chunk_u16 + (ch + 0) * 128 + (tid & 127));
        const uint16_t p1 = __ldg(chunk_u16 + (ch + 2) * 128 + (tid & 127));
        const uint16_t p2 = __ldg(chunk_u16 + (ch + 4) * 128 + (tid & 127));
        const uint16_t p3 = __ldg(chunk_u16 + (ch + 6) * 128 + (tid & 127));
        const uint16_t ps[4] = {p0, p1, p2, p3};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t cu = ch + 2 * u;
            const uint16_t packed = ps[u];
            const int c0 = static_cast<int>(cu * 32 + tile * 4);
            const uint32_t q0 = packed & 0x0Fu;
            const uint32_t q1 = (packed >> 4) & 0x0Fu;
            const uint32_t q2 = (packed >> 8) & 0x0Fu;
            const uint32_t q3 = (packed >> 12) & 0x0Fu;

            int w_i8x4;
            if constexpr (USE_TBL) {
                w_i8x4 = d_pack4_i8(smem_tbl[q0], smem_tbl[q1], smem_tbl[q2], smem_tbl[q3]);
            } else {
                w_i8x4 = d_pack4_i8(static_cast<int>(q0), static_cast<int>(q1),
                                    static_cast<int>(q2), static_cast<int>(q3));
            }

            const int64_t g = (SCALE_TYPE == static_cast<int>(GroupScale::E8m0) && group_elems == 32)
                ? cu : (c0 / group_elems);
            const int64_t midx = scale_base + g * 16;
            const float w_sc = d_load_scale(scales, st_eff, midx) * global_mul;

            float off = 0.0f;
            if constexpr (OFF_KIND == static_cast<int>(OffsetKind::PreScaleF16)) {
                off = d_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(offsets) + midx));
            } else if constexpr (OFF_KIND == static_cast<int>(OffsetKind::Zero)) {
                off = -static_cast<float>(zero_add);
            }

            #pragma unroll
            for (int mi = 0; mi < M_BATCH; ++mi) {
                const int x_i8x4 = __ldg(reinterpret_cast<const int*>(x_q + mi * cols + c0));
                const float xs = __ldg(x_scale + mi * x_nb + cu);
                const int dot = __dp4a(w_i8x4, x_i8x4, 0);
                if constexpr (OFF_KIND == static_cast<int>(OffsetKind::None)) {
                    acc[mi] += (w_sc * xs) * static_cast<float>(dot);
                } else {
                    const int sum_x = __dp4a(0x01010101, x_i8x4, 0);
                    acc[mi] += (w_sc * xs) * (static_cast<float>(dot) + off * static_cast<float>(sum_x));
                }
            }
        }
    }
    for (; ch < chunks; ch += 2) {
        const uint16_t packed = __ldg(chunk_u16 + ch * 128 + (tid & 127));
        const int c0 = static_cast<int>(ch * 32 + tile * 4);
        const uint32_t q0 = packed & 0x0Fu;
        const uint32_t q1 = (packed >> 4) & 0x0Fu;
        const uint32_t q2 = (packed >> 8) & 0x0Fu;
        const uint32_t q3 = (packed >> 12) & 0x0Fu;
        int w_i8x4;
        if constexpr (USE_TBL) {
            w_i8x4 = d_pack4_i8(smem_tbl[q0], smem_tbl[q1], smem_tbl[q2], smem_tbl[q3]);
        } else {
            w_i8x4 = d_pack4_i8(static_cast<int>(q0), static_cast<int>(q1),
                                static_cast<int>(q2), static_cast<int>(q3));
        }
        const int64_t g = c0 / group_elems;
        const int64_t midx = scale_base + g * 16;
        const float w_sc = d_load_scale(scales, st_eff, midx) * global_mul;
        float off = 0.0f;
        if constexpr (OFF_KIND == static_cast<int>(OffsetKind::PreScaleF16)) {
            off = d_f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(offsets) + midx));
        } else if constexpr (OFF_KIND == static_cast<int>(OffsetKind::Zero)) {
            off = -static_cast<float>(zero_add);
        }
        #pragma unroll
        for (int mi = 0; mi < M_BATCH; ++mi) {
            const int x_i8x4 = __ldg(reinterpret_cast<const int*>(x_q + mi * cols + c0));
            const float xs = __ldg(x_scale + mi * x_nb + ch);
            const int dot = __dp4a(w_i8x4, x_i8x4, 0);
            if constexpr (OFF_KIND == static_cast<int>(OffsetKind::None)) {
                acc[mi] += (w_sc * xs) * static_cast<float>(dot);
            } else {
                const int sum_x = __dp4a(0x01010101, x_i8x4, 0);
                acc[mi] += (w_sc * xs) * (static_cast<float>(dot) + off * static_cast<float>(sum_x));
            }
        }
    }

    const int lane16 = ch_lane * 8 + tile;
    #pragma unroll
    for (int mi = 0; mi < M_BATCH; ++mi) {
        smem_acc[mi][lane16][ri] = acc[mi];
    }
    __syncthreads();

    if (lane16 == 0 && row < rows) {
        #pragma unroll
        for (int mi = 0; mi < M_BATCH; ++mi) {
            float sum = smem_acc[mi][0][ri];
            #pragma unroll
            for (int t = 1; t < 16; ++t) sum += smem_acc[mi][t][ri];
            y[mi * rows + row] = sum;
        }
    }
}

template <bool USE_TBL, int OFF_KIND>
void launch_w4a16(int m, dim3 grid, cudaStream_t st,
                  const uint8_t* low, const uint8_t* sc, const uint8_t* off, const float* pm,
                  const float* x, float* y, int64_t rows, int64_t cols, int64_t chunks,
                  int64_t groups, int64_t group_elems, int scale_type, int zero_add,
                  float scale_mul, DeviceCodeTableI8 tbl) {
    #define CASE_M(N, ST) case N: k_cs_gemm_4bit_w4a16<N, USE_TBL, OFF_KIND, ST><<<grid, 256, 0, st>>>( \
        low, sc, off, pm, x, y, rows, cols, chunks, groups, group_elems, scale_type, zero_add, scale_mul, tbl); break;
    if (scale_type == static_cast<int>(GroupScale::E8m0)) {
        switch (m) {
            CASE_M(1, 8) CASE_M(2, 8) CASE_M(3, 8) CASE_M(4, 8)
            CASE_M(5, 8) CASE_M(6, 8) CASE_M(7, 8) CASE_M(8, 8)
            default: break;
        }
    } else {
        switch (m) {
            CASE_M(1, -1) CASE_M(2, -1) CASE_M(3, -1) CASE_M(4, -1)
            CASE_M(5, -1) CASE_M(6, -1) CASE_M(7, -1) CASE_M(8, -1)
            default: break;
        }
    }
    #undef CASE_M
}

template <bool USE_TBL, int OFF_KIND>
void launch_int8a(int m, dim3 grid, cudaStream_t st,
                  const uint8_t* low, const uint8_t* sc, const uint8_t* off, const float* pm,
                  const int8_t* xq, const float* xs, float* y, int64_t rows, int64_t cols, int64_t chunks,
                  int64_t groups, int64_t group_elems, int scale_type, int zero_add,
                  float scale_mul, DeviceCodeTableI8 tbl) {
    #define CASE_M(N, ST) case N: k_cs_gemm_4bit_int8a<N, USE_TBL, OFF_KIND, ST><<<grid, 256, 0, st>>>( \
        low, sc, off, pm, xq, xs, y, rows, cols, chunks, groups, group_elems, scale_type, zero_add, scale_mul, tbl); break;
    if (scale_type == static_cast<int>(GroupScale::E8m0)) {
        switch (m) {
            CASE_M(1, 8) CASE_M(2, 8) CASE_M(3, 8) CASE_M(4, 8)
            CASE_M(5, 8) CASE_M(6, 8) CASE_M(7, 8) CASE_M(8, 8)
            default: break;
        }
    } else {
        switch (m) {
            CASE_M(1, -1) CASE_M(2, -1) CASE_M(3, -1) CASE_M(4, -1)
            CASE_M(5, -1) CASE_M(6, -1) CASE_M(7, -1) CASE_M(8, -1)
            default: break;
        }
    }
    #undef CASE_M
}

bool check_common_4bit(const IntGroups& d, const StripLayout& l, int64_t m, std::string& err) {
    if (d.bits != 4 || d.order != CodeOrder::Col4Interleaved) {
        err = "CodeStrips CUDA requires 4-bit Col4Interleaved";
        return false;
    }
    if (m < 1 || m > 8) {
        err = "CodeStrips CUDA requires M in 1..8";
        return false;
    }
    if ((l.cols % 32) != 0) {
        err = "CodeStrips CUDA requires cols % 32 == 0";
        return false;
    }
    if (d.code_table.kind == CodeTableKind::F32) {
        err = "CodeStrips CUDA v1 does not support F32 code tables";
        return false;
    }
    if (d.large_scale.kind == LargeScaleKind::Per256) {
        err = "CodeStrips CUDA v1 does not support Per256 large_scale";
        return false;
    }
    if (d.offset.kind != OffsetKind::None &&
        d.offset.kind != OffsetKind::PreScaleF16 &&
        !(d.offset.kind == OffsetKind::Zero && d.offset.bits == 0)) {
        err = "CodeStrips CUDA v1 supports OffsetKind::{None, PreScaleF16, Zero(bits==0)}";
        return false;
    }
    return true;
}

}  // namespace

bool cs_cuda_quantize_act_i8(const float* x_fp32, int8_t* x_q, float* x_scale, int64_t m, int64_t cols,
                             void* stream, std::string& err) {
    if (!x_fp32 || !x_q || !x_scale || m <= 0 || cols <= 0 || (cols % 32) != 0) {
        err = "cs_cuda_quantize_act_i8: invalid args";
        return false;
    }
    const int64_t total = m * (cols >> 5);
    const int block = 128;
    const int grid = static_cast<int>((total + block - 1) / block);
    k_quantize_act_i8<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x_fp32, x_q, x_scale, m, cols);
    return check_launch("cs_cuda_quantize_act_i8", err);
}

bool cs_cuda_gemm_4bit_w4a16(const IntGroups& desc, const StripLayout& layout, const uint8_t* d_buf,
                             const float* d_x, int64_t m, float* d_y, void* stream, std::string& err) {
    if (!d_buf || !d_x || !d_y) {
        err = "cs_cuda_gemm_4bit_w4a16: null device pointer";
        return false;
    }
    if (!check_common_4bit(desc, layout, m, err)) return false;

    const uint8_t* low = d_buf + layout.low_codes_off;
    const uint8_t* sc = d_buf + layout.scales_off;
    const uint8_t* off = (layout.offsets_bytes > 0) ? (d_buf + layout.offsets_off) : nullptr;
    const float* pm = (desc.large_scale.kind == LargeScaleKind::PerMatrix)
        ? reinterpret_cast<const float*>(d_buf + layout.large_scales_off) : nullptr;
    DeviceCodeTableI8 tbl{};
    const bool use_tbl = (desc.code_table.kind == CodeTableKind::I8);
    if (use_tbl) {
        for (int i = 0; i < 16; ++i) tbl.v[i] = desc.code_table.i8[i];
    }

    const dim3 grid(static_cast<unsigned>(layout.strips));
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int okind = static_cast<int>(desc.offset.kind);
    const int stype = static_cast<int>(desc.scale_type);

    if (use_tbl) {
        if (okind == static_cast<int>(OffsetKind::None))
            launch_w4a16<true, 0>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x, d_y,
                                  layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                  stype, desc.offset.add, desc.scale_mul, tbl);
        else if (okind == static_cast<int>(OffsetKind::PreScaleF16))
            launch_w4a16<true, 4>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x, d_y,
                                  layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                  stype, desc.offset.add, desc.scale_mul, tbl);
        else
            launch_w4a16<true, 1>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x, d_y,
                                  layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                  stype, desc.offset.add, desc.scale_mul, tbl);
    } else {
        if (okind == static_cast<int>(OffsetKind::None))
            launch_w4a16<false, 0>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x, d_y,
                                   layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                   stype, desc.offset.add, desc.scale_mul, tbl);
        else if (okind == static_cast<int>(OffsetKind::PreScaleF16))
            launch_w4a16<false, 4>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x, d_y,
                                   layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                   stype, desc.offset.add, desc.scale_mul, tbl);
        else
            launch_w4a16<false, 1>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x, d_y,
                                   layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                   stype, desc.offset.add, desc.scale_mul, tbl);
    }
    return check_launch("cs_cuda_gemm_4bit_w4a16", err);
}

bool cs_cuda_gemm_4bit_int8a(const IntGroups& desc, const StripLayout& layout, const uint8_t* d_buf,
                             const int8_t* d_x_q, const float* d_x_scale, int64_t m, float* d_y,
                             void* stream, std::string& err) {
    if (!d_buf || !d_x_q || !d_x_scale || !d_y) {
        err = "cs_cuda_gemm_4bit_int8a: null device pointer";
        return false;
    }
    if (!check_common_4bit(desc, layout, m, err)) return false;

    const uint8_t* low = d_buf + layout.low_codes_off;
    const uint8_t* sc = d_buf + layout.scales_off;
    const uint8_t* off = (layout.offsets_bytes > 0) ? (d_buf + layout.offsets_off) : nullptr;
    const float* pm = (desc.large_scale.kind == LargeScaleKind::PerMatrix)
        ? reinterpret_cast<const float*>(d_buf + layout.large_scales_off) : nullptr;
    DeviceCodeTableI8 tbl{};
    const bool use_tbl = (desc.code_table.kind == CodeTableKind::I8);
    if (use_tbl) {
        for (int i = 0; i < 16; ++i) tbl.v[i] = desc.code_table.i8[i];
    }

    const dim3 grid(static_cast<unsigned>(layout.strips));
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int okind = static_cast<int>(desc.offset.kind);
    const int stype = static_cast<int>(desc.scale_type);

    if (use_tbl) {
        if (okind == static_cast<int>(OffsetKind::None))
            launch_int8a<true, 0>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x_q, d_x_scale, d_y,
                                  layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                  stype, desc.offset.add, desc.scale_mul, tbl);
        else if (okind == static_cast<int>(OffsetKind::PreScaleF16))
            launch_int8a<true, 4>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x_q, d_x_scale, d_y,
                                  layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                  stype, desc.offset.add, desc.scale_mul, tbl);
        else
            launch_int8a<true, 1>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x_q, d_x_scale, d_y,
                                  layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                  stype, desc.offset.add, desc.scale_mul, tbl);
    } else {
        if (okind == static_cast<int>(OffsetKind::None))
            launch_int8a<false, 0>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x_q, d_x_scale, d_y,
                                   layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                   stype, desc.offset.add, desc.scale_mul, tbl);
        else if (okind == static_cast<int>(OffsetKind::PreScaleF16))
            launch_int8a<false, 4>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x_q, d_x_scale, d_y,
                                   layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                   stype, desc.offset.add, desc.scale_mul, tbl);
        else
            launch_int8a<false, 1>(static_cast<int>(m), grid, st, low, sc, off, pm, d_x_q, d_x_scale, d_y,
                                   layout.rows, layout.cols, layout.chunks, layout.groups, desc.group,
                                   stype, desc.offset.add, desc.scale_mul, tbl);
    }
    return check_launch("cs_cuda_gemm_4bit_int8a", err);
}

// Tiled M >= 1 MXFP4 Col4Interleaved W4A16 kernel (16 rows per strip, TM=16 tokens per CTA).
// Block: 128 threads = 16 rows x 8 K-lanes. Each lane loads one uint16_t (4 interleaved 4-bit codes)
// and reuses the unpacked weights across all tokens in the tile.
__global__ void k_mxfp4_tiled_w4a16(
    const uint8_t* __restrict__ low,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t m, int64_t rows, int64_t cols, int64_t chunks, int64_t groups,
    float scale_mul, DeviceCodeTableI8 tbl) {

    __shared__ float smem_tbl[16];
    __shared__ float smem_red[8][16];
    const int tid = threadIdx.x;
    if (tid < 16) smem_tbl[tid] = static_cast<float>(tbl.v[tid]) * scale_mul;
    __syncthreads();

    const int64_t strip = blockIdx.x;
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * 16;
    const int m_take = static_cast<int>((m - m_base < 16) ? (m - m_base) : 16);
    const int r_local = tid & 15;
    const int lane_k = tid >> 4;  // 0..7 -> 8 groups of 4 cols = 32 cols per chunk
    const int64_t row = strip * 16 + r_local;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    if (row < rows) {
        const uint8_t* strip_low = low + strip * chunks * 256;
        const uint8_t* strip_sc = scales + strip * groups * 16;
        for (int64_t ch = 0; ch < chunks; ++ch) {
            const uint8_t* chunk_ptr = strip_low + ch * 256;
            const uint16_t packed = *reinterpret_cast<const uint16_t*>(chunk_ptr + lane_k * 32 + r_local * 2);
            const uint8_t e8 = strip_sc[ch * 16 + r_local];
            const float ws = (e8 == 0u) ? __uint_as_float(0x00400000u)
                                        : __uint_as_float(static_cast<uint32_t>(e8) << 23);

            const float w0 = smem_tbl[packed & 0xFu] * ws;
            const float w1 = smem_tbl[(packed >> 4) & 0xFu] * ws;
            const float w2 = smem_tbl[(packed >> 8) & 0xFu] * ws;
            const float w3 = smem_tbl[(packed >> 12) & 0xFu] * ws;

            const int64_t col_base = ch * 32 + lane_k * 4;
            for (int t = 0; t < m_take; ++t) {
                const float* xr = x + (m_base + t) * cols + col_base;
                acc[t] += w0 * xr[0] + w1 * xr[1] + w2 * xr[2] + w3 * xr[3];
            }
        }
    }

    for (int t = 0; t < m_take; ++t) {
        smem_red[lane_k][r_local] = acc[t];
        __syncthreads();
        if (lane_k == 0 && row < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int lk = 0; lk < 8; ++lk) sum += smem_red[lk][r_local];
            y[(m_base + t) * rows + row] = sum;
        }
        __syncthreads();
    }
}

bool cs_cuda_gemm_mxfp4_tiled_w4a16(const IntGroups& desc, const StripLayout& layout, const uint8_t* d_buf,
                                    const float* d_x, int64_t m, float* d_y, void* stream, std::string& err) {
    if (!d_buf || !d_x || !d_y) {
        err = "cs_cuda_gemm_mxfp4_tiled_w4a16: null device pointer";
        return false;
    }
    if (m <= 0) return true;
    if (desc.bits != 4 || desc.order != CodeOrder::Col4Interleaved ||
        desc.scale_type != GroupScale::E8m0 || desc.group != 32 ||
        desc.offset.kind != OffsetKind::None || desc.code_table.kind != CodeTableKind::I8) {
        err = "cs_cuda_gemm_mxfp4_tiled_w4a16: requires MXFP4 Col4Interleaved g32 E8M0 descriptor";
        return false;
    }
    if (m <= 8) {
        return cs_cuda_gemm_4bit_w4a16(desc, layout, d_buf, d_x, m, d_y, stream, err);
    }
    DeviceCodeTableI8 tbl{};
    for (int i = 0; i < 16; ++i) tbl.v[i] = desc.code_table.i8[i];
    const dim3 grid(static_cast<unsigned>(layout.strips), static_cast<unsigned>((m + 15) / 16));
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    k_mxfp4_tiled_w4a16<<<grid, 128, 0, st>>>(
        d_buf + layout.low_codes_off, d_buf + layout.scales_off, d_x, d_y,
        m, layout.rows, layout.cols, layout.chunks, layout.groups, desc.scale_mul, tbl);
    return check_launch("cs_cuda_gemm_mxfp4_tiled_w4a16", err);
}

}  // namespace slender::kernels
