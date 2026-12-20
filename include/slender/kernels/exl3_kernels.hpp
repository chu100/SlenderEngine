// include/slender/kernels/exl3_kernels.hpp - Native ExLlamaV3 (EXL3) GPU kernels:
//   - CUDA sm_80+ (sm_86 / sm_89 / sm_120) Tensor-Core mma.sync.m16n8k16 decode & verify kernels
//   - AMD RDNA2 (gfx1032) HIP Wave32 v_dot2_f32_f16 decode & verify kernels
//   - Fused 2D H_128 FP16 weight reconstruction kernels for prefill HGEMM & parity verification.
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include "slender/kernels/exl3_common.hpp"
#include "slender/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace slender::kernels {

/// Whether native EXL3 GPU expert kernels are supported on the current device for the given
/// (gate, up, down) type IDs and (n_embd, n_ff) dimensions.
/// Returns true on CUDA sm_80+ (Ampere / Ada / Blackwell) and AMD HIP (Wave32) when all three
/// types are valid kExl3_* IDs and n_embd, n_ff are positive multiples of 128.
bool exl3_expert_supported(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

/// Grouped EXL3 MoE expert forward pass (decode / verify):
///   For each active group g in [0, *n_groups):
///     blob = (const uint8_t*) grp_ptr[g]  (starts with 64-byte Exl3ExpertHeader)
///     For each entry e in [grp_start[g], grp_start[g+1]):
///       x     = x_f32[ent_tok[e] * n_embd .. +n_embd)
///       g_val = svh_g * H_128(H_128(suh_g * x) @ W_gate)
///       u_val = svh_u * H_128(H_128(suh_u * x) @ W_up)
///       h[e]  = act(g_val) * u_val          (L.act == 0: SwiGLU, L.act == 1: GeGLU)
///       out[ent_dst[e] * n_embd .. +n_embd) = svh_d * H_128(H_128(suh_d * h[e]) @ W_down)
///
/// `scratch` must hold at least `cap_entries * n_ff * sizeof(float)` bytes (satisfied by
/// `native_expert_scratch_bytes`). Zero host sync; 100% CUDA Graph capture safe.
void exl3_expert_grouped(const NativeExpertLayout& L,
                         const unsigned long long* grp_ptr,
                         const int32_t* grp_start,
                         const int32_t* n_groups,
                         const int32_t* ent_dst,
                         const int32_t* ent_tok,
                         int64_t cap_groups,
                         int64_t cap_entries,
                         const float* x_f32,
                         void* scratch,
                         float* out,
                         void* stream,
                         int64_t grid_groups = 0);

/// Single-launch polymorphic mixed-tier grouped EXL3 forward pass (decode / verify).
/// Every active blob in `grp_ptr[0..*n_groups)` carries its own 64-byte Exl3ExpertHeader
/// (`bpw_x2[0..2]`, `cb_id`, offsets), bypassing tier partitioning completely.
/// `bpw_*_uniform`: > 0 when all tiers share that bpw_x2, else 0 (polymorphic per-expert header).
void exl3_expert_grouped_mixed(int64_t n_embd,
                               int64_t n_ff,
                               int act,
                               int bpw_g_uniform,
                               int bpw_u_uniform,
                               int bpw_d_uniform,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int64_t cap_groups,
                               int64_t cap_entries,
                               const float* x_f32,
                               void* scratch,
                               float* out,
                               void* stream,
                               int64_t grid_groups = 0);

/// Pillar S06: 2-launch STACK:0 fused Q8_0 shared expert + routed EXL3-LA MoE (N=2048, FF=512, T=1).
/// Launch 1 fuses Q8_0 shared GU+SwiGLU+Q8_1 with EXL3 routed GU+SwiGLU+suh_d+H_128_d -> L2 h_rot[512]
/// (16x fewer Down Hadamard transforms!). Launch 2 (PDL-chained on sm_90+) fuses Q8_0 shared Down + EXL3 Down
/// in an SM-exact balanced grid. Gated by SLENDER_EXL3_SH9 / SLENDER_EXL3_SH9 (default ON = 1, = 0 for A/B).
bool exl3_sh9_enabled() noexcept;
bool exl3_sh9_supported(int64_t n_embd, int64_t n_ff, int act) noexcept;
bool exl3_expert_grouped_sh9(int64_t n_embd,
                             int64_t n_ff,
                             int act,
                             int bpw_g_uniform,
                             int bpw_u_uniform,
                             int bpw_d_uniform,
                             const unsigned long long* grp_ptr,
                             const int32_t* grp_start,
                             const int32_t* n_groups,
                             const int32_t* ent_dst,
                             const int32_t* ent_tok,
                             int64_t cap_groups,
                             int64_t cap_entries,
                             const float* x_f32,
                             const void* x_q8_1,
                             void* scratch,
                             float* out,
                             const void* sh_gate,
                             const void* sh_up,
                             const void* sh_down,
                             void* sh_hq,
                             float* sh_out,
                             int sh_ntok,
                             void* stream);

/// Reconstruct a single EXL3 matrix W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh) (logical [K, N])
/// into row-major transposed FP16 [N, K] (row n has K contiguous FP16 elements, matching cuBLAS/GGUF layout).
/// Optional `row_stride` (in half elements; 0 => K) and `row_offset` (in half elements) support interleaved outputs.
void exl3_reconstruct_matrix_f16(const uint16_t* trellis,
                                 const uint16_t* suh,
                                 const uint16_t* svh,
                                 int64_t K,
                                 int64_t N,
                                 int bpw_x2,
                                 uint8_t cb_id,
                                 uint16_t* dst_nk,
                                 void* stream,
                                 int64_t row_stride = 0,
                                 int64_t row_offset = 0);

/// Reconstruct gate and up projections from an EXL3 expert blob into separate [n_ff, n_embd] FP16 matrices.
void exl3_reconstruct_gu_f16(const void* blob,
                             int64_t n_embd,
                             int64_t n_ff,
                             uint16_t* W_gate_out,
                             uint16_t* W_up_out,
                             void* stream);

/// Reconstruct gate and up projections from an EXL3 expert blob into prefill's interleaved [2*n_ff, n_embd]
/// FP16 layout (row 2*r = gate row r, row 2*r+1 = up row r), matching `iq_dequant_gu_f16`.
void exl3_reconstruct_gu_interleaved_f16(const void* blob,
                                         int64_t n_embd,
                                         int64_t n_ff,
                                         uint16_t* dst_interleaved,
                                         void* stream);

/// Reconstruct down projection from an EXL3 expert blob into row-major [n_embd, n_ff] FP16,
/// matching `iq_dequant_f16`.
void exl3_reconstruct_down_f16(const void* blob,
                               int64_t n_embd,
                               int64_t n_ff,
                               uint16_t* W_down_out,
                               void* stream);

// ---------------------------------------------------------------------------
// Fused Direct EXL3 Grouped Prefill (CUDA sm_80+ TC & AMD HIP RDNA2/3/4 Wave32 fdot2)
// ---------------------------------------------------------------------------
/// Routed rows per work-item tile (matches slender::prefill::fused::kTileRows).
constexpr int kExl3PrefillTileRows = 64;
/// Maximum experts per grouped prefill launch (fits comfortably in CUDA's 4 KiB parameter space).
constexpr int kExl3PrefillMaxBatch = 256;

/// Batch of experts [e0, e1) in table index order; blob[e - e0] points to the expert's EXL3 blob
/// on device (nullptr skips that expert).
struct Exl3PrefillBatch {
    int e0 = 0;
    int e1 = 0;
    bool keep_unrotated_h = false;   ///< Keep unrotated h_f16 (required when MoE-Down LoRA reads h_f16)
    const uint8_t* blob[kExl3PrefillMaxBatch] = {};
    // Optional F01 direct weighted-scatter-add: when scatter_acc != nullptr, Down GEMM epilogue accumulates
    // `val * scatter_w[row]` directly into `scatter_acc[scatter_tok[row] * n_embd + col]` (bypasses dm_f32).
    float* scatter_acc = nullptr;
    const int32_t* scatter_tok = nullptr;
    const float* scatter_w = nullptr;
};
static_assert(sizeof(Exl3PrefillBatch) <= 3800, "Exl3PrefillBatch must fit inside CUDA kernel params");

/// True on CUDA sm_80+ or AMD HIP RDNA2/3/4 Wave32 (gfx10xx/gfx11xx/gfx12xx, excluding gfx906/CDNA)
/// when n_embd and n_ff are positive multiples of 128.
bool exl3_prefill_fused_supported(int64_t n_embd, int64_t n_ff) noexcept;

/// True when exl3_prefill_fused_supported(n_embd, n_ff) and SLENDER_EXL3_FUSED_PF != 0 (default 1).
bool exl3_prefill_fused_enabled(int64_t n_embd, int64_t n_ff) noexcept;

/// Scratch bytes needed by exl3_prefill_group / exl3_prefill_group_bounds for `n_rows` over `n_expert`.
size_t exl3_prefill_group_bytes(int64_t n_rows, int n_expert) noexcept;

/// GPU-side grouping of routed expert `ids` [n_rows = tokens * k] into 64-row tile tables in `scratch`,
/// writing `slot[i]` (sorted row of pair i) and `src[row]` (token index i / k). Zero host sync.
void exl3_prefill_group(const int32_t* ids,
                        int64_t n_rows,
                        int k,
                        int n_expert,
                        void* scratch,
                        int32_t* slot,
                        int32_t* src,
                        void* stream);

/// Build 64-row tile tables in `scratch` from pre-sorted `bounds` [n_expert + 1] on device.
void exl3_prefill_group_bounds(const int32_t* bounds,
                               int n_expert,
                               void* scratch,
                               void* stream);

/// Fused grouped EXL3 prefill forward pass for batch `b` ([b.e0, b.e1) of `n_expert` experts):
///   Kernel 1: reads FP16 `x_f16` (via `src[row]` when src != nullptr, else contiguous `x_f16[row]`),
///             computes Gate + Up + act (0 = SwiGLU, 1 = GeGLU) directly from EXL3 trellises with
///             FP16-operand / FP32-accumulate Tensor Core MMA, writes FP16 `h_f16` [n_rows, n_ff].
///   Kernel 2: reads FP16 `h_f16`, computes Down directly from EXL3 trellises, writes FP32 `dm_f32`
///             [n_rows, n_embd].
/// Zero FP16 weight writeback, zero FP32 gate/up writeback, supports mixed bpw & all codebooks.
void exl3_prefill_experts(const Exl3PrefillBatch& b,
                          int n_expert,
                          int64_t n_rows,
                          int64_t n_embd,
                          int64_t n_ff,
                          int act,
                          const void* scratch,
                          const uint16_t* x_f16,
                          const int32_t* src,
                          uint16_t* h_f16,
                          float* dm_f32,
                          void* stream);

}  // namespace slender::kernels
