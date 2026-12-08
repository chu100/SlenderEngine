// include/strata/kernels/hip_moe_prefill.hpp - Native AMD RDNA wave32 fused grouped prefill MoE kernels
// for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), and IQ4_XS (23) experts (2048x512 Qwen4 geometry).
// Compiled only when STRATA_ENABLE_HIP=ON.
#pragma once

#include "strata/prefill/moe_fused_iq.hpp"

#include <cstdint>

namespace strata::kernels {

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)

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

/// Native RDNA wave32 fused grouped prefill MoE (single-pass Gate+Up+SwiGLU+int8 -> ha, then Down -> dm).
/// Uses register-tiled sdot4 + 64 KiB LDS double-buffering on RDNA2 (gfx103x) and native WMMA i32_16x16x16_iu8
/// on RDNA3/3.5/4 (gfx11xx/gfx120x). Zero host syncs.
/// Returns true if launched, false if not enabled or not covered (caller falls back).
bool hip_moe_prefill_kq(const strata::prefill::fused::Batch& b, const strata::prefill::fused::NativeGeom& g,
                        int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src,
                        void* ha, float* dm, void* stream);

#endif  // defined(__HIPCC__) || defined(STRATA_USE_HIP)

}  // namespace strata::kernels
