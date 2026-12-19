// include/slender/kernels/dense_i8_tc.hpp - Clean-room MIT INT8 Tensor Core dense decode GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Slender / SlenderEngine contributors
//
// Direct quantized INT8 Tensor Core GEMM (mma.sync.aligned.m16n8k32 / m16n8k16 .s32.s8.s8.s32) for GGUF dense
// decode / speculative verify projections (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, IQ4_XS=23):
//   - Consumes `block_q8_1` activations directly for T = 1..64 tokens in a single Tensor Core pass using coalesced
//     128-bit double-buffered cp.async.cg staging (Q8_0 & Q6_K) and warp-level INT8 MMA accumulation.
//   - Supports fused 1..3-segment Q8_0 multi-output launches (`dense_i8_tc_q8_multi`) for GDN QKV+Z, QSA Q+K+V / K+V,
//     and shared-expert gate+up projections sharing one quantized activation slab in L2.
//   - Clean inline false/no-op stubs on HIP and Metal so non-CUDA builds have zero CUDA TC leakage.
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::kernels {

/// One output segment for a fused multi-output Q8_0 INT8 TC decode launch.
struct DenseQ8Seg {
    const void* weights;  ///< Device Q8_0 weight matrix [n_out, n_in]
    float* y;             ///< Device FP32 output buffer [T, n_out]
    int n_out;            ///< Number of output rows for this segment (> 0)
};

inline constexpr int kDenseQ8MaxSegs = 3;

#if defined(__HIPCC__) || defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)

inline bool dense_i8_tc_supported() noexcept { return false; }
inline bool dense_i8_tc_type_ok(int) noexcept { return false; }
inline bool dense_i8_tc_decode_enabled() noexcept { return false; }
inline int dense_i8_tc_min_t() noexcept { return 9999; }
inline bool dense_i8_tc_fuse_enabled() noexcept { return false; }
inline bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
inline bool dense_i8_tc_q8_multi(const DenseQ8Seg*, int, const void*, int, int, void*) { return false; }

#else

/// True when the current CUDA device supports sm_80+ INT8 Tensor Core dense decode GEMM (Ampere/Ada/Hopper/Blackwell).
bool dense_i8_tc_supported();

/// True when `ggml_type` is supported by exact INT8 TC decode (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
/// IQ4_NL=20, IQ4_XS=23; restricted to Q8_0 when SLENDER_DENSE_I8_TC_Q8_ONLY=1).
bool dense_i8_tc_type_ok(int ggml_type) noexcept;

/// True when SLENDER_DENSE_I8_TC / SLENDER_DENSE_I8_TC is enabled (default ON on sm_80+ CUDA; =0 disables).
bool dense_i8_tc_decode_enabled();

/// Minimum token count T to dispatch dense_i8_tc from native_mmvq / verify (default 3; SLENDER_DENSE_I8_TC_MIN_T overrides).
int dense_i8_tc_min_t();

/// True when fused multi-output Q8_0 INT8 TC launches are enabled (default ON; SLENDER_DENSE_I8_TC_FUSE=0 disables).
bool dense_i8_tc_fuse_enabled();

/// Decode / verify multi-token INT8 TC GEMM: Y[T, n_out] = X_q8_1[T, n_in/32] * W[n_out, n_in]^T.
/// `T` in [1..64], `n_in` multiple of 32 (Q8_0 / IQ4_NL) or 256 (K-quants / IQ4_XS).
/// Returns true if launched; false if caller should fall back to `native_mmvq`.
bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream);

/// Fused 1..3-segment Q8_0 INT8 TC decode GEMM sharing `x_q8_1[T, n_in/32]`.
/// `n_segs` in [1..3], `T` in [1..64], `n_in > 0` multiple of 256, all segment weight pointers 16-byte aligned.
/// 0-ULP bitwise identical to launching `dense_i8_tc_mmvq(8, seg.weights, ...)` per segment.
/// Returns true if launched; false if caller should fall back to individual projections.
bool dense_i8_tc_q8_multi(const DenseQ8Seg* segs, int n_segs, const void* x_q8_1,
                          int n_in, int T, void* stream);

#endif

}  // namespace slender::kernels
