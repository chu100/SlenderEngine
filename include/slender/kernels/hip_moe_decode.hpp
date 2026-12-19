// include/slender/kernels/hip_moe_decode.hpp - Native AMD RDNA wave32 grouped decode MoE kernels
// for K-quant (Q4_K, Q5_K, Q6_K), IQ4_XS, and Q8_0 experts. Compiled only when SLENDER_ENABLE_HIP=ON.
#pragma once

#include "slender/kernels/iq_kernels.hpp"

#include <cstdint>

namespace slender::kernels {

#if defined(SLENDER_USE_HIP)

/// Runtime switch: enabled by default on HIP wave32 builds; set SLENDER_HIP_NATIVE_MOE=0 to disable for A/B testing.
bool hip_native_moe_enabled() noexcept;
/// Override the runtime switch in tests (-1 = env default, 0 = off, 1 = on).
void hip_native_moe_set_enabled(int mode) noexcept;

/// Native RDNA wave32 fused gate + up + SwiGLU + q8_1 kernel for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), IQ4_XS (23).
/// Stages up to 8 tokens of q8_1 activations in LDS, decodes each expert weight once across all tokens in the chunk,
/// uses native AMD sdot4/sudot4, 6-op perm table16 (IQ4_XS), and 1-cycle DPP transposed reductions, and writes quantized hq directly.
/// Returns true if launched, false if the layout/dimensions are not covered (caller falls back).
bool hip_moe_gu_swiglu_kq(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                          int64_t grid_groups, const void* x_q8_1, void* hq, void* stream);

/// Native RDNA wave32 grouped down projection kernel for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), IQ4_XS (23).
/// Stages up to 8 tokens of q8_1 hidden activations in LDS, decodes each down weight once across all tokens,
/// uses native AMD sdot4/sudot4 and 1-cycle DPP transposed reductions, and writes FP32 output rows.
/// Returns true if launched, false if the layout/dimensions are not covered (caller falls back).
bool hip_moe_down_kq(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, int64_t cap_groups, int64_t cap_entries,
                     int64_t grid_groups, const void* hq, float* out, void* stream);

#endif  // defined(SLENDER_USE_HIP)

}  // namespace slender::kernels
