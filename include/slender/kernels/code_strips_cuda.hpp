// include/slender/kernels/code_strips_cuda.hpp - CUDA-free host declarations for CodeStrips GPU kernels.
//
// Explicit stream passed as `void*` (cudaStream_t) to keep this header free of <cuda_runtime.h>.
// No wrapper calls cudaDeviceSynchronize().
#pragma once

#include <cstdint>
#include <string>

#include "slender/kernels/int_groups.hpp"

namespace slender::kernels {

// Quantizes FP32 activation X [M, cols] to per-32-element INT8 blocks:
//   x_scale[m, b] = max(|X[m, b*32..b*32+31]|) / 127.0f
//   x_q[m, c] = round(X[m, c] / x_scale[m, c/32])
// All pointers are device pointers; launches on `stream` without synchronizing.
bool cs_cuda_quantize_act_i8(const float* x_fp32, int8_t* x_q, float* x_scale, int64_t m, int64_t cols,
                             void* stream, std::string& err);

// Batched W4A16 (FP32 activation) GEMV/GEMM on 4-bit single-plane Col4Interleaved CodeStrips buffer.
// Supports M = 1..8, OffsetKind::{None, PreScaleF16, Zero(bits==0)}, GroupScale::{F16, Bf16, F32, E4m3, E8m0},
// LargeScale::{None, PerMatrix(F32)}, and CodeTableKind::{None, I8} (staged in shared memory).
// `d_buf` points to the start of the StripLayout buffer on device.
bool cs_cuda_gemm_4bit_w4a16(const IntGroups& desc, const StripLayout& layout, const uint8_t* d_buf,
                             const float* d_x, int64_t m, float* d_y, void* stream, std::string& err);

// Batched INT8a (__dp4a) GEMV/GEMM on 4-bit single-plane Col4Interleaved CodeStrips buffer.
// `d_x_q` is [M, cols] int8_t; `d_x_scale` is [M, cols/32] float (per-32-element activation scale).
bool cs_cuda_gemm_4bit_int8a(const IntGroups& desc, const StripLayout& layout, const uint8_t* d_buf,
                             const int8_t* d_x_q, const float* d_x_scale, int64_t m, float* d_y,
                             void* stream, std::string& err);

// Tiled M >= 1 W4A16 GEMM for MXFP4 Col4Interleaved (g32, E8M0, E2M1 table in shared memory).
// Reuses each loaded weight chunk across TM=16 tokens per CTA for high prefill efficiency.
bool cs_cuda_gemm_mxfp4_tiled_w4a16(const IntGroups& desc, const StripLayout& layout, const uint8_t* d_buf,
                                    const float* d_x, int64_t m, float* d_y, void* stream, std::string& err);

}  // namespace slender::kernels
