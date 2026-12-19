// include/slender/kernels/q80_screen.hpp - 2-bit proxy head screener for Q8_0 output heads (N = 2048 and N = 2560).
//
// Packs a row-major GGML Q8_0 head [n_rows, n_in] on GPU once at load time into a compact 2-bit-per-weight proxy
// (plus per-32-weight fp16 scales, 2.5 bits/weight: ~151.6 MiB for 248,320 x 2048, ~189.5 MiB for 248,320 x 2560;
// ~3.4x smaller than Q8_0).  At draft time:
//   - Stage 1 scans all n_rows of the 2-bit proxy for B = 1..8 Q8_1 draft hidden vectors in a single kernel launch,
//     keeping the top 8 rows per 32-row tile per column.
//   - Stage 2 selects the top K_cand (default 256, configurable up to 512) candidate rows per column using a
//     scale-invariant 64-bit radix select, evaluates the STRICTLY 0-ULP EXACT Q8_0 dot product (matching
//     native_q8_0_mmvq's exact block iteration and reduction order), and returns the exact top-K (or argmax) per row.
//
// All device pointers must be valid on the active CUDA/HIP device.  All launches enqueue asynchronously on `stream`,
// allocate nothing, and are CUDA-graph capturable.
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::kernels {

constexpr int kQ80ScreenDefaultCand = 256;
constexpr int kQ80ScreenMinCand = 32;
constexpr int kQ80ScreenMaxCand = 512;
constexpr int kQ80ScreenMaxCols = 8;

/// True when `n_in` has compiled 2-bit proxy screening kernels (2048 and 2560).
bool q80_screen_supported(int n_in) noexcept;

/// Device buffer size (bytes) required for the 2-bit proxy of `n_rows` rows of `n_in` weights.
size_t q80_screen_bytes(int n_in, int64_t n_rows);

/// Device scratch size (bytes) required by q80_screen_topk / q80_screen_argmax for `n_rows` rows and `ncols` (1..8) columns.
size_t q80_screen_topk_scratch_bytes(int64_t n_rows, int ncols);

/// Packs a GGML Q8_0 [n_rows, n_in] weight matrix into the 2-bit proxy buffer `screen` (sized by q80_screen_bytes).
void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream);

/// Packs rows `[row0, row0 + n_pack)` of a mapped table of `n_rows_total` entries into `screen`, reading target row
/// `wr = idx_map ? idx_map[row] : row` directly from `head_weights` (shape `[n_vocab, n_in]`, either standard GGML Q8_0
/// when `!bp_inplace` or 4+2+2 in-place bit-plane layout when `bp_inplace`). Entries with `wr < 0 || wr >= n_vocab`
/// (e.g. unused dynamic OOV slots) are zeroed and masked to -inf in Stage 1.
void q80_screen_pack_mapped(const void* head_weights, const int32_t* idx_map, int64_t row0, int64_t n_pack,
                            int64_t n_rows_total, int n_in, int64_t n_vocab, bool bp_inplace, void* screen,
                            void* stream);

/// Two-stage screened top-K over `ncols` (1..8) contiguous Q8_1 activation columns of width `n_in`.
///   - `k`: number of exact top rows returned per column (1 <= k <= k_cand).
///   - `k_cand`: candidate budget rescored with exact Q8_0 arithmetic (clamped to [max(k, kQ80ScreenMinCand), kQ80ScreenMaxCand]).
///   - `idx_map`: optional device array [n_rows] mapping row index -> vocab token ID (nullptr = identity; negative = masked/unused).
///   - `out_val`: optional device array [ncols][k] receiving exact Q8_0 logits (descending, ties to lower row index).
///   - `out_tok`: device array [ncols][k] receiving token IDs (mapped via `idx_map` when non-null).
void q80_screen_topk(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     int ncols, int k, int k_cand, const int32_t* idx_map, void* scratch, float* out_val,
                     int32_t* out_tok, void* stream);

/// Extended two-stage screened top-K supporting direct rescore from the full target head (`mapped_head == true`,
/// reading row `idx_map ? idx_map[r] : r` of `head_weights` with `n_vocab` rows, ZERO gathered draft head copy) and
/// 4+2+2 in-place bit-plane weights (`bp_inplace == true`, strictly 0-ULP bitwise identical to native_q8_0_mmvq).
void q80_screen_topk_mapped(const void* screen, const void* head_weights, const void* x_q8_1, int n_in, int64_t n_rows,
                            int64_t n_vocab, int ncols, int k, int k_cand, const int32_t* idx_map, bool bp_inplace,
                            bool mapped_head, void* scratch, float* out_val, int32_t* out_tok, void* stream);

/// Convenience argmax (top-1) wrapper over `ncols` (1..8) Q8_1 activation columns.
/// `out_tok` receives [ncols] exact argmax row indices; `out_val` (optional) receives [ncols] exact Q8_0 logits.
void q80_screen_argmax(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                       int ncols, int k_cand, void* scratch, int32_t* out_tok, float* out_val, void* stream);

/// Packs a split-layout Q8_0 (Q8S: int8_t wq_s[n_rows, n_in], uint16_t wd_s[n_rows, n_in / 32]) weight matrix
/// into the 2-bit proxy buffer `screen` (sized by q80_screen_bytes).
void q8s_screen_pack(const int8_t* wq_s, const uint16_t* wd_s, int n_in, int64_t n_rows, void* screen, void* stream);

/// Two-stage screened top-K over `ncols` (1..8) contiguous Q8_1 activation columns against a split-layout Q8S head.
/// Stage 2 evaluates the exact aligned Q8S dot product matching `q8s_gemv` 0-ULP and adds `tok_offset` in finalize
/// so global token IDs `[tok_offset, tok_offset + n_rows)` tie-break cleanly to lower global ID.
void q8s_screen_topk(const void* screen, const int8_t* wq_s, const uint16_t* wd_s, const void* x_q8_1, int n_in,
                     int64_t n_rows, int ncols, int k, int k_cand, int32_t tok_offset, void* scratch, float* out_val,
                     int32_t* out_tok, void* stream);

}  // namespace slender::kernels
