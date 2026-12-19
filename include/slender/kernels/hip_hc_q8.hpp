// include/slender/kernels/hip_hc_q8.hpp - Native AMD RDNA wave32 Q8_0 Hyper-Connections read.
//
// Targets RDNA 2/3/3.5/4 wave32:
//   - Coalesced 128-byte Q8_0 weight loads (zero unaligned ld16 scatter)
//   - Dynamic per-32-block int8 activation quantization in LDS + native sdot4/sudot4 + 1-cycle DPP reductions
//   - Zero-atomic in-register fused q8_1 output quantization (32 columns per block = 1 block_q8_1)
//   - Zero extra persistent VRAM (operates directly on the existing Q8_0 HC weights from SLENDER_HC_Q8=1)
//
// Opt-out: SLENDER_HIP_NATIVE_HC=0.
#pragma once

#include "slender/kernels/fused_gr.hpp"

#include <cstdint>

namespace slender::kernels {

/// Returns true if the native HIP Q8_0 hyper-connections kernel is enabled on the current device
/// (false off HIP, on gfx906, or when SLENDER_HIP_NATIVE_HC=0).
bool hip_hc_q8_enabled();

/// Launch native HIP Q8_0 hyper-connections read for n_tok in [1..8], geometry (2048, 256) or (2560, 320).
/// Returns false if unsupported (leaves outputs untouched so caller falls back to fused_gr.cu launch_q8).
/// Sets `wrote_q8_out = true` if every token's `q8_mixed` was populated in the fused epilogue.
bool hip_hc_q8_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                          unsigned long long* stamp_buf, int stamp_i0, bool& wrote_q8_out);

}  // namespace slender::kernels
