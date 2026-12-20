// include/slender/kernels/vhead_bitplane.hpp - Clean-room MIT exact 2-stage bit-plane LM head (Q4_K, Q5_K, Q6_K, Q8_0).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Slender contributors
//
// Accelerates large-vocabulary (e.g., 248,320 x 2,048/2,560) greedy argmax projection for T = 1..16 tokens on sm_80+
// (Ampere RTX 3090 / A4000, Ada sm_89, Blackwell sm_120):
//   - Load-time lossless 4-bit nibble-packed projection view + per-group FP16 residual L2 norms (rho_sb).
//   - Stage 1: streams ONLY the compact 4-bit hi_tiled plane + scales using INT8 Tensor Cores (mma.sync.aligned.m16n8k32)
//     across all T tokens in one pass, computing exact 8-group Cauchy-Schwarz per-tile upper bounds and seeding the
//     monotone lower bound d_max_lo[t].
//   - Seed pass: evaluates the exact dot product of the top-1 approximate row per token to tighten d_max_lo[t].
//   - Stage 2: evaluates the exact dot product ONLY on surviving 16-row tiles, returning 0-ULP exact greedy argmax
//     token ids (lowest row index wins exact ties, matching native_mmvq + argmax_rows).
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::kernels {

struct BitplaneHeadHandle;

inline constexpr int kVheadBpMaxT = 16;

#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)

inline bool vhead_bitplane_supported() noexcept { return false; }
inline bool vhead_bitplane_enabled() noexcept { return false; }
inline std::size_t vhead_bitplane_estimate_bytes(int, int, int) noexcept { return 0; }
inline BitplaneHeadHandle* vhead_bitplane_create(int, const void*, int, int) { return nullptr; }
inline void vhead_bitplane_destroy(BitplaneHeadHandle*) {}
inline std::size_t vhead_bitplane_bytes(const BitplaneHeadHandle*) noexcept { return 0; }
inline bool vhead_bitplane_argmax(BitplaneHeadHandle*, const void*, int, int32_t*, void*,
                                  uint32_t* = nullptr, int = 0, float* = nullptr) {
    return false;
}

#else

/// True when the current CUDA device supports the exact bit-plane LM head (sm_80+, non-HIP).
bool vhead_bitplane_supported();

/// True when SLENDER_VHEAD_BITPLANE is enabled (default ON on sm_80+ when supported; =0 disables).
bool vhead_bitplane_enabled();

/// Estimated VRAM bytes required by vhead_bitplane_create(ggml_type, ..., n_in, n_out), or 0 if unsupported.
std::size_t vhead_bitplane_estimate_bytes(int ggml_type, int n_in, int n_out) noexcept;

/// Build a lossless bit-plane view from a device Q4_K (12), Q5_K (13), Q6_K (14), or Q8_0 (8) output.weight
/// matrix of shape [n_out, n_in] (n_in must be a multiple of 256). Returns nullptr if unsupported or OOM.
BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out);

/// Free all device buffers owned by `h`. Safe on nullptr.
void vhead_bitplane_destroy(BitplaneHeadHandle* h);

/// Approximate VRAM bytes held by `h` (for diagnostics / accounting).
std::size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h) noexcept;

/// Exact greedy argmax over all `n_out` vocabulary rows for `T` tokens (`1 <= T <= 16`).
/// `x_q8_1` holds `T` contiguous rows of `n_in / 32` `block_q8_1` structs (matching `native_quantize_q8_1`).
/// Writes exact argmax token ids to `out_tokens[0..T-1]` (lowest index wins exact ties, matching `argmax_rows`).
/// When `out_nonfinite != nullptr` (`nonfinite_stride > 0`), populates `out_nonfinite[t * nonfinite_stride + 0..stride-1]`
/// with non-zero if token `t` produced a non-finite norm or winning logit (0 otherwise), matching `logits_nonfinite_rows`.
/// When `out_logits != nullptr`, writes the exact winning logit for each token to `out_logits[0..T-1]`.
/// Returns true if launched cleanly; false if fallback to full `native_mmvq` + `argmax_rows` is needed.
bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream,
                           uint32_t* out_nonfinite = nullptr, int nonfinite_stride = 0, float* out_logits = nullptr);

#endif

}  // namespace slender::kernels
