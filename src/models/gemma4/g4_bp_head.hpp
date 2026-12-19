// src/models/gemma4/g4_bp_head.hpp - 0-ULP exact FP32-activation 6+2 bit-plane target LM head for Gemma 4.
//
// QUALITY MANDATE (g4_api.hpp): NEVER use Q8_1 dp4a activation quantization on Gemma 4's target LM head.
// This head repacks Q8_0 `token_embd.weight` IN-PLACE (0 MiB extra permanent weight VRAM) into 2 contiguous planes:
//   Plane 0 (26 B/blk = 76.47%): per-block contiguous [d (2B) | hi4[8] (16B) | mid2[8] (8B)] -> 572 MiB single stream
//   Plane 1 ( 8 B/blk = 23.53%): [lo2: V * NB * 8 B]                                         -> 176 MiB (skipped in S1)
// Stage 1 scans ONLY Plane 0 (~572 MiB vs 748 MiB, -23.5% HBM) with exact FP32 activations `x` and exact Cauchy-Schwarz
// residual bound `rho2[r] * ||x||_2`, pruning >99.9% of rows. Stage 2 recomputes ONLY surviving rows with exact
// full 8-bit FP32 FMA in the identical warp reduction order as `k_fp32_gemv_q8_0` -> 0-ULP bit-exact argmax, top-K,
// and lazy full logits.
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::models::gemma4::gpu {

inline constexpr int kBpMaxCols = 8;
inline constexpr int kBpMaxSurv = 16384;

/// Packed 4+2+2 head descriptor (weight buffer itself is owned by G4Model::owned; d_rho4 is owned here).
struct G4BpHeadWeights {
    const uint8_t* base = nullptr;   // points to token_embd.weight in-place (V * NB * 34 B)
    uint16_t* d_rho4 = nullptr;      // [V] FP16 round-up exact Cauchy-Schwarz residual L2 norm (~0.5 MiB)
    int n_in = 0;                    // N (2816)
    int n_out = 0;                   // V (262144)
    bool active() const { return base != nullptr && d_rho4 != nullptr && n_in > 0 && n_out > 0; }
};

/// Per-state scratch for the 4+2+2 progressive FP32 head (~0.6 MiB total; reuses `logits` for half2 [lb4, ub4]).
struct G4BpHeadScratch {
    void* d_hdr = nullptr;           // BpHdr device struct (< 16 KiB)
    int32_t* d_surv_ids = nullptr;   // [Tcap * kBpMaxSurv] surviving row ids
    float* d_tau_k = nullptr;        // [1] device scalar threshold for top-K screening
    int tcap = 0;
};

/// Repack host Q8_0 weights directly into device 4+2+2 bit-plane layout inside `d_dst` (`n_out * (n_in/32) * 34` B)
/// using a <=16 MiB transient staging buffer (freed before returning). Computes exact FP64->FP16(ru) `rho4`.
bool bp422_pack_from_host(const uint8_t* h_src_q80, uint8_t* d_dst, int n_in, int n_out, G4BpHeadWeights& out);

/// Free `d_rho4` owned by `G4BpHeadWeights` (does NOT free `base`).
void bp422_weights_free(G4BpHeadWeights& w);

/// Allocate / free per-state progressive head scratch.
void bp422_scratch_alloc(G4BpHeadScratch& sc, int tcap);
void bp422_scratch_free(G4BpHeadScratch& sc);

/// Run 0-ULP exact FP32 4+2+2 progressive argmax for `T` rows (`1 <= T <= 8`), 100% CUDA-Graph capturable.
/// Stores per-row FP16 bounds `half2(lb4_rd, ub4_ru)` into `logits_or_bounds` (aliasing `logits` buffer!) so
/// `bp422_topk_row` can reuse Stage 1 immediately without re-scanning Plane 0!
/// Writes exact softcapped argmax into `d_argmax[0..T-1]`.
void bp422_argmax_batch(const G4BpHeadWeights& w, const float* x, int T, float softcap,
                        void* logits_or_bounds, float* d_blk_val, int32_t* d_blk_idx,
                        int32_t* d_argmax, G4BpHeadScratch& sc, void* stream);

/// Run 0-ULP exact FP32 4+2+2 progressive top-K (`k <= 512`) on one row `r` whose `half2(lb4, ub4)` bounds were
/// produced by `bp422_argmax_batch`, returning a device pointer (`d_buf_a` or `d_buf_b`) to `k` packed
/// `(logit_desc, id_asc)` uint64 keys. If `n_ids > 0`, also computes exact softcapped logits for `d_ids[0..n_ids-1]`
/// into `d_vals[0..n_ids-1]`.
const uint64_t* bp422_topk_row(const G4BpHeadWeights& w, const float* x_row, float softcap,
                               const void* bounds_row, int k, uint64_t* d_buf_a, uint64_t* d_buf_b,
                               const int32_t* d_ids, int n_ids, float* d_vals,
                               G4BpHeadScratch& sc, void* stream);

/// Lazily materialize full exact 8-bit FP32 logits (+ optional softcap) for 1 row from the 3 planes into `out_logits`.
/// Bit-identical (0-ULP) to `k_fp32_gemv_q8_0` + `softcap`.
void bp422_full_logits_row(const G4BpHeadWeights& w, const float* x_row, float softcap,
                           float* out_logits, void* stream);

/// Query cumulative Stage-2 survival diagnostics (`total_rows_scored`, `total_survivors`).
void bp422_get_stats(const G4BpHeadScratch& sc, unsigned long long* out_scored,
                     unsigned long long* out_survivors, void* stream = nullptr);

}  // namespace slender::models::gemma4::gpu
