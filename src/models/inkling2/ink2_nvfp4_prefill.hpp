#pragma once
// MR-7c P8 Step 3: 2-term NVFP4 grouped MoE prefill (Blackwell sm_120a mxf4nvf4 Tensor Cores + Ada sm_89 mma.f16 fallback).
//
// Two FP4 terms per activation row (primary E2M1 + residual E2M1, each with its own per-row global scale and
// per-16 UE4M3 block scales) yield ~8 effective bits of activation precision while reading 4-bit weights directly
// once from global memory into shared memory and executing both terms on Tensor Cores.

#include <cstddef>
#include <cstdint>

namespace slender::ink2gpu::fp4pf {

/// Returns true if the compiled Blackwell `sm_120a` mxf4nvf4 FP4 Tensor Core kernel is active on this device.
bool fp4_tc_available();

/// Pre-load CUDA module and configure dynamic SMEM attributes at model open (avoids cold lazy-load stall on first prefill).
void warmup();

/// Scratch byte requirement for `moe_2term_grouped` given max `n_jobs = max_ncols * TOPK`.
/// Note: output `D_f32` reuses `work.parts` (already `n_jobs * NE * 4` B), so this only covers
/// `Q0/Q1` (`2 * n_jobs * 1296` B) + `gs0/gs1` (`2 * n_jobs * 4` B) + `H_f32` (`n_jobs * NFF * 4` B) + plan metadata.
size_t scratch_bytes(int max_ncols);

/// Device-side grouped 2-term NVFP4 MoE for prefill (`ncols >= 16`, zero host syncs when resident / ptr-table driven):
///   1. Plans expert buckets (`counts`, `bounds`, `tok_idx`, `tok_w`, `by_tok`, tile worklist) on device.
///   2. Gathers `x[ncols][NE]` and quantizes to 2-term NVFP4 (`Q0, gs0`, `Q1, gs1`).
///   3. Runs grouped 2-term NVFP4 Gate/Up + fused Situ -> `H_f32[n_jobs][NFF]`.
///   4. Quantizes `H_f32` to 2-term NVFP4 (`HQ0, Hgs0`, `HQ1, Hgs1`).
///   5. Runs grouped 2-term NVFP4 Down -> `parts[n_jobs][NE]`.
///   6. Combines each token's `TOPK` rows in deterministic router-rank order (`0..TOPK-1`) -> `out[ncols][NE]`.
///
/// If `gu_ptrs != nullptr`, expert `e`'s gate/up weights are read from `gu_ptrs[e]` (else `gu_w + e * gu_stride`);
/// likewise for `dn_ptrs` / `dn_w`.
/// `force_f16_fallback`: test/diagnostic switch to run the portable `sm_89` `mma.f16` path even on `sm_120a`.
void moe_2term_grouped(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                       const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                       const float* s_gu, const float* s_dn,
                       const int32_t* ids, const float* weights,
                       const float* x, float* out,
                       float* parts_buf, void* scratch, size_t scratch_sz,
                       int ncols, void* stream, bool force_f16_fallback = false,
                       int ids_stride = 0);

/// Lower-level entry points exposed for unit tests (`nvfp4_prefill_parity`).
void quantize_2term_f32(const float* x, const int32_t* gather_tok, int n_rows, int K,
                        void* q0_out, float* gs0_out, void* q1_out, float* gs1_out, void* stream);

}  // namespace slender::ink2gpu::fp4pf
