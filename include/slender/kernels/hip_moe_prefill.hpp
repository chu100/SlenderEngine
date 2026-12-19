// include/slender/kernels/hip_moe_prefill.hpp - Native AMD RDNA wave32 fused grouped prefill MoE kernels
// for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), and IQ4_XS (23) experts (2048x512 Qwen4 geometry).
// Compiled only when SLENDER_ENABLE_HIP=ON.
#pragma once

#include "slender/prefill/moe_fused_iq.hpp"

#include <cstdint>

namespace slender::kernels {

#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)

/// Runtime switch: enabled by default on wave32 HIP builds; set SLENDER_HIP_NATIVE_PREFILL_MOE=0 to disable for A/B.
bool hip_native_prefill_moe_enabled() noexcept;
/// Override the runtime switch in tests (-1 = env default, 0 = off, 1 = on).
void hip_native_prefill_moe_set_enabled(int mode) noexcept;

/// True when the native HIP fused prefill MoE kernel is enabled and covers this gate/up type & geometry.
bool hip_moe_prefill_kq_gu_supported(int gu_type, int n_embd, int n_ff) noexcept;
/// True when the native HIP fused prefill MoE kernel is enabled and covers this down type & geometry.
bool hip_moe_prefill_kq_d_supported(int d_type, int n_embd, int n_ff) noexcept;
/// True when the native HIP fused prefill MoE kernel is enabled and covers the full (gu_type, d_type, n_embd, n_ff) layer.
bool hip_moe_prefill_kq_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept;

/// Native RDNA wave32 100% lossless FP16 fdot2 fused grouped prefill MoE:
/// - hip_moe_prefill_f32_to_f16 converts FP32 activations [rows][cols] -> exact FP16 [rows][cols] (zero INT8 loss!).
/// - hip_moe_prefill_kq runs single-pass Gate+Up+SwiGLU -> exact FP16 `ha`, then Down -> FP32 `dm` via v_dot2_f32_f16.
/// Returns true if launched, false if not enabled or not covered (caller falls back).
void hip_moe_prefill_f32_to_f16(const float* x, int64_t rows, int64_t cols, void* xa_f16, void* stream);
bool hip_moe_prefill_kq(const slender::prefill::fused::Batch& b, const slender::prefill::fused::NativeGeom& g,
                        int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src,
                        void* ha, float* dm, void* stream);

#endif  // defined(__HIPCC__) || defined(SLENDER_USE_HIP)

}  // namespace slender::kernels
