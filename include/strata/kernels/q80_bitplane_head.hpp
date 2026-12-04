#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// 2-stage mathematically 0-ULP exact bit-plane Q8_0 LM head for N=2048 (Qwen4-35B-A3B)
/// and N=2560 (Qwen3.8 Flash-Next), supporting ncols = 1..8 on CUDA sm_80+ (sm_86, sm_89, sm_120).
///
/// Each 32-value Q8_0 block (34 bytes: fp16 d + 32 int8 q) is losslessly decomposed into:
///   - hi_plane (26 B/block = 76.5% of Q8_0): fp16 d (2 B) + bits 2..5 nibbles (16 B) + bits 6..7 top (8 B)
///   - lo_plane ( 8 B/block = 23.5% of Q8_0): bits 0..1 low (8 B)
/// Total = 26 + 8 = 34 B/block (ZERO extra VRAM in in-place or split-plane mode).
///
/// Exact arithmetic identity for every int8 q in [-128, +127]:
///   u  = (uint8_t)q ^ 0x80u in [0, 255],   q = u - 128
///   h6 = u >> 2 in [0, 63],   l2 = u & 3 in [0, 3],   u = (h6 << 2) | l2
///   q  = (4 * h6 - 126.5) + (l2 - 1.5),   where |l2 - 1.5| <= 1.5 strictly.
///
/// Stage 1 reads ONLY hi_plane, computing exact center score s_hi(r) and rigorous interval bounds
///   ub(r) = s_hi(r) + margin(r),   lb(r) = s_hi(r) - margin(r)
/// where margin(r) = 1.01 * sum_b |d_b| * (1.5 * |dx_b| * sum_i |xq_{b,i}|) + 1e-4f
/// (1% multiplicative safety factor exceeds worst-case FP32 summation / FMA contraction error across NB <= 80).
/// Any row with !(ub(r) < max_{r'} lb(r')) survives Stage 1 (typically 2-80 rows out of 248,320 = <0.03%).
///
/// Stage 2 scores ONLY surviving rows with the exact Q8_0 x Q8_1 dot product in native_mmvq's exact
/// virtual-warp accumulation and warp-XOR reduction order (0-ULP bitwise identical to native_q8_0_mmvq),
/// returning the exact greedy argmax (ties to lowest row index) and optional exact winning logit.

inline constexpr int kQ80BpMaxCols = 8;

/// True iff n_in is supported by the bit-plane kernels (2048 or 2560) and ncols is in [1, kQ80BpMaxCols].
bool q80_bp_supported(int n_in, int ncols = 1) noexcept;

/// Byte sizes for separate hi_plane (26 B/block) and lo_plane (8 B/block).
/// q80_bp_hi_bytes(n_in, n_out) + q80_bp_lo_bytes(n_in, n_out) == 34 * (n_in / 32) * n_out (0 extra VRAM).
std::size_t q80_bp_hi_bytes(int n_in, int n_out) noexcept;
std::size_t q80_bp_lo_bytes(int n_in, int n_out) noexcept;

/// Device scratch bytes required by q80_bp_argmax_* for up to max_cols columns.
std::size_t q80_bp_scratch_bytes(int n_out, int max_cols = kQ80BpMaxCols) noexcept;

/// Repack GGUF Q8_0 rows into separate hi_plane (26*NB*n_out B) and lo_plane (8*NB*n_out B).
void q80_bp_pack_split(const void* q80_src, void* hi_plane, void* lo_plane,
                       int n_in, int n_out, void* stream);

/// Pack ONLY hi_plane (26*NB*n_out B) from GGUF Q8_0 rows (used when original Q8_0 buffer remains
/// intact for Stage 2 and legacy readers).
void q80_bp_pack_hi(const void* q80_src, void* hi_plane,
                    int n_in, int n_out, void* stream);

/// Losslessly repack a GGUF Q8_0 weight buffer IN PLACE (exact 34*NB*n_out B, 0 extra VRAM) into
/// per-row [d | nib | top | low] bit-plane layout.
void q80_bp_pack_inplace(void* q80_weights, int n_in, int n_out, void* stream);

/// Losslessly unpack an in-place bit-plane weight buffer back into standard GGUF Q8_0 blocks.
void q80_bp_unpack_inplace(void* bp_weights, int n_in, int n_out, void* stream);

/// 2-stage 0-ULP exact greedy argmax using separate hi_plane + lo_plane (0 extra VRAM when replacing Q8_0).
/// x_q8_1: [ncols, n_in/32] Q8_1 blocks (from native_quantize_q8_1).
/// out_ids: [ncols] device int32 argmax indices.
/// out_logits: optional [ncols] device float exact winning logits (may be nullptr).
void q80_bp_argmax_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                         int n_in, int n_out, int ncols, void* scratch,
                         int32_t* out_ids, float* out_logits, void* stream);

/// 2-stage 0-ULP exact greedy argmax using an in-place bit-plane buffer (34 B/block, 0 extra VRAM).
void q80_bp_argmax_inplace(const void* bp_weights, const void* x_q8_1,
                           int n_in, int n_out, int ncols, void* scratch,
                           int32_t* out_ids, float* out_logits, void* stream);

/// 2-stage 0-ULP exact greedy argmax using hi_plane (Stage 1) + intact GGUF Q8_0 buffer (Stage 2).
void q80_bp_argmax_with_q80(const void* hi_plane, const void* raw_q80, const void* x_q8_1,
                            int n_in, int n_out, int ncols, void* scratch,
                            int32_t* out_ids, float* out_logits, void* stream);

/// Full exact logits [ncols, n_out] from split hi_plane + lo_plane (0-ULP bitwise native_q8_0_mmvq).
void q80_bp_mmvq_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                       float* y, int n_in, int n_out, int ncols, void* stream);

/// Full exact logits [ncols, n_out] from an in-place bit-plane buffer (0-ULP bitwise native_q8_0_mmvq).
void q80_bp_mmvq_inplace(const void* bp_weights, const void* x_q8_1,
                         float* y, int n_in, int n_out, int ncols, void* stream);

/// Copy per-column Stage-1 survivor counts from the last q80_bp_argmax_* call into host array out_counts[0..ncols).
/// Synchronizes stream before reading.
void q80_bp_get_survivors(const void* scratch, int ncols, uint32_t* out_counts, void* stream);

}  // namespace strata::kernels
