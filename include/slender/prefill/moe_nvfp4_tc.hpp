// include/slender/prefill/moe_nvfp4_tc.hpp - Portable NVFP4 Tensor Core grouped MoE prefill for SlenderEngine.
//
// Supports Qwen4-35B-A3B (n_embd=2048, n_ff=512) and Qwen3.8-Flash-Next (n_embd=2560, n_ff=640) with native
// SlenderEngine GGML_TYPE_NVFP4 (type 40) expert blobs:
//   [0 .. up_off)       : Gate weights [n_ff, n_embd], 36 B / 64 values (4 UE4M3 scales + 32 B split-half E2M1)
//   [up_off .. down_off): Up weights   [n_ff, n_embd], 36 B / 64 values
//   [down_off .. tail)  : Down weights [n_embd, n_ff], 36 B / 64 values
//   [tail .. tail + 16) : FP32 per-expert global scale tail {s_gate, s_up, s_down, 0.0f}
//
// Architecture dispatch (compiled cleanly on sm_120a, plain sm_120, sm_89, sm_86, sm_80 with 0 B register spill):
//   - Blackwell sm_120a / sm_121a (built with 12x -> 12xa arch rewrite):
//       256x128x128 2-stage cp.async16 GEMM with 2-term FP4 activation decomposition (x = q0 + q1) and
//       `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`.
//   - Ada sm_89 / Ampere sm_86 & sm_80 / plain sm_120 (without 120a):
//       128x64x64 2-stage cp.async16 GEMM (28 KiB static SMEM -> 2-3 CTAs/SM), `__constant__` 2^-4-prescaled
//       UE4M3->FP16 LUT + branchless `__byte_perm` E2M1->FP16 decode, `mma.sync.aligned.m16n8k16.f16.f16.f16.f16`
//       (160 TFLOPS on Ada) inner accumulation promoted to FP32 once per K-tile.
//
// Fuses Gate + Up + SwiGLU (`silu(s_gate * gate) * (s_up * up)`) before Down, applying `s_down` in Down's FP32
// epilogue so the hidden state stays in normal FP16 dynamic range.
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::prefill::nvfp4_tc {

/// Maximum experts per batched launch (`ExpertBatch::blob` capacity).
constexpr int kMaxBatchExperts = 512;

/// Maximum experts supported in a single grouped layer plan.
constexpr int kMaxExperts = 1024;

/// Returns true on CUDA sm_80+ devices unless disabled by `SLENDER_PF_NVFP4_TC=0`.
bool available();

/// Returns true if the Blackwell sm_120a 2-term `mxf4nvf4` Tensor Core path is compiled and active on the current
/// device (false on sm_89/sm_86/sm_80, plain sm_120 without 120a, or when `SLENDER_PF_NVFP4_TC_FORCE_F16=1`).
bool sm120_fp4_active();

/// Returns true when the geometry and formats are supported:
///   (n_embd == 2048 && n_ff == 512) || (n_embd == 2560 && n_ff == 640), with gu_type == 40 && down_type == 40.
bool supported(int n_embd, int n_ff, int gu_type, int down_type);

/// Scratch bytes required by `run_grouped` for up to `max_rows` routed rows (`n_tokens * top_k`) and up to 512 experts.
size_t scratch_bytes(int max_rows, int n_embd, int n_ff);

/// Overload allowing explicit `max_experts` (up to `kMaxExperts`).
size_t scratch_bytes(int max_rows, int n_embd, int n_ff, int max_experts);

/// Grouped NVFP4 MoE prefill (Gate+Up+SwiGLU -> Down -> weighted scatter-add or per-row FP32 output).
///
/// Two calling modes:
///   1. Pre-grouped (`row_offsets_d != nullptr && token_idx_d != nullptr`):
///      - `row_offsets_d[0..n_experts]` gives the CSR range `[row_offsets_d[g], row_offsets_d[g+1])` for group `g`.
///      - Expert blob for group `g` is `expert_ids_d ? expert_blobs_d[expert_ids_d[g]] : expert_blobs_d[g]`.
///      - `token_idx_d[s]` maps sorted row `s` to its input token row in `x_in` (`[n_tokens, n_embd]`).
///      - If `router_w_d != nullptr`: `router_w_d[s]` is the scalar router weight for sorted row `s`; `y_out`
///        (`[n_tokens, n_embd]` FP32) is zeroed and receives weighted scatter-add `y_out[token_idx_d[s]] += w * down`.
///      - If `router_w_d == nullptr`: writes per-row FP32 `y_out[s]` (`[n_tokens * top_k, n_embd]`).
///   2. Un-grouped (`row_offsets_d == nullptr`, `expert_ids_d != nullptr`):
///      - `expert_ids_d[t * top_k + r]` holds the routed expert IDs (`[n_tokens * top_k]`, values in `[0, n_experts)`).
///      - Device-side planner groups rows by expert with zero host syncs.
///      - If `router_w_d != nullptr`: `router_w_d[t * top_k + r]` holds the router weights and `y_out`
///        (`[n_tokens, n_embd]` FP32) receives the weighted sum.
///      - If `router_w_d == nullptr`: writes per-row FP32 `y_out[t * top_k + r]` (`[n_tokens * top_k, n_embd]`).
///
/// Returns true on success, false if unsupported geometry, null/undersized scratch, or CUDA unavailable.
bool run_grouped(const uint8_t* const* expert_blobs_d, int n_experts,
                 const int32_t* expert_ids_d, const int32_t* row_offsets_d, const int32_t* token_idx_d,
                 const float* router_w_d, const float* x_in, float* y_out,
                 int n_tokens, int top_k, int n_embd, int n_ff,
                 uint64_t up_off, uint64_t down_off,
                 void* scratch, size_t scratch_sz, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// `prefill.cpp` fused-batch helpers (mirroring `slender::prefill::fused::{quantize_act, group, experts_native}`)
// ---------------------------------------------------------------------------------------------------------------

/// Bytes needed for prepared token-space activations (`prepare_act`): 2-term NVFP4 on sm_120a or FP16 on sm_80+/89.
size_t act_bytes(int n_tokens, int n_embd);

/// Bytes needed for the device-side layer plan (`plan_from_ids`: bounds, tile_off, blk_off).
size_t plan_bytes(int n_experts);

/// Bytes needed for `work_buf` passed to `run_batch_dm` for up to `max_rows` routed rows and `max_experts` experts.
size_t batch_work_bytes(int max_rows, int n_ff, int max_experts = kMaxBatchExperts);

/// Prepare token-space activations `x_in` (`[n_tokens, n_embd]` FP32) once per layer before the expert batch loop.
void prepare_act(const float* x_in, int n_tokens, int n_embd, void* act_buf, void* stream);

/// Device-side routing plan from `ids_d` (`[n_tokens * top_k]`): fills `plan_buf`, writes `slot_dev[t * top_k + r]`
/// (the sorted row in `dm_out` that `moe_combine` reads) and `src_dev[sorted_row] = t`. Zero host syncs.
void plan_from_ids(const int32_t* ids_d, int n_tokens, int top_k, int n_experts,
                   void* plan_buf, int32_t* slot_dev, int32_t* src_dev, void* stream);

/// Host-side batch descriptor (identical shape to `fused::WideBatch`) for resident + streamed-ring expert blobs.
struct ExpertBatch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kMaxBatchExperts] = {};
};

/// Execute Gate+Up+SwiGLU -> Down for experts `[batch.e0, batch.e1)`, writing FP32 rows directly into `dm_out`
/// (`[n_tokens * top_k, n_embd]`) at the sorted rows assigned by `plan_from_ids`, ready for `moe_combine`.
/// `blob_ptrs_d` is a device scratch array of at least `(batch.e1 - batch.e0)` `const uint8_t*` entries (may live at
/// the end of `work_buf`; `batch_work_bytes` includes space for `max_experts` pointers).
bool run_batch_dm(const ExpertBatch& batch, int n_experts, int n_tokens, int top_k, int n_embd, int n_ff,
                  uint64_t up_off, uint64_t down_off,
                  const void* plan_buf, const void* act_buf, const int32_t* src_dev,
                  void* work_buf, size_t work_sz, float* dm_out, void* stream);

}  // namespace slender::prefill::nvfp4_tc
