#pragma once

#include "slender/kernels/window_limits.hpp"

#include <cstddef>
#include <cstdint>

namespace slender::kernels {

/// 3-plane progressive 4+2+2 mathematically 0-ULP exact bit-plane Q8_0 LM head for N=2048 (Qwen4-35B-A3B)
/// and N=2560 (Qwen3.8 Flash-Next), supporting ncols = 1..kQ80BpMaxCols on CUDA sm_80+ (sm_86, sm_89, sm_120)
/// with an automatic non-TC DP4A fallback on < sm_80 or when SLENDER_Q80_BP_TC=0.
///
/// Each 32-value Q8_0 block (34 bytes: fp16 d + 32 int8 q) is losslessly decomposed into 3 strictly
/// contiguous 16-row-tiled sub-planes inside the exact same 34 B/block footprint (ZERO extra permanent
/// weight VRAM, ZERO stride holes):
///   - hi_plane (26 B/block = 76.47% of Q8_0):
///       * Plane 0 (18 B/block = 52.94%): [hi4_tiled (16 B/blk) | d_tiled (2 B/blk)]
///       * Plane 1 ( 8 B/block = 23.53%): [mid2_tiled (8 B/blk)]
///   - lo_plane ( 8 B/block = 23.53% of Q8_0):
///       * Plane 2 ( 8 B/block = 23.53%): [lo2_tiled (8 B/blk)]
/// Total = 18 + 8 + 8 = 34 B/block (0 extra permanent weight VRAM in both in-place and split modes).
/// Non-multiple-of-16 vocabularies (V % 16 != 0) store the tail (V % 16) rows compactly at the end of
/// each sub-plane so hi_bytes + lo_bytes == 34 * (n_in / 32) * n_out for every n_out > 0.
///
/// Exact arithmetic identities for every int8 q in [-128, +127]:
///   hi4  = q >> 4        in [-8, +7],   mid2 = (q >> 2) & 3 in [0, 3],   lo2 = q & 3 in [0, 3]
///   Stage 1 (4-bit, Plane 0 only = 18 B/blk):   q = (16*hi4 + 7.5) + r4,            |r4| <= 7.5
///   Stage 1.5 (6-bit, Plane 1 on survivors):    q = (16*hi4 + 7.5) + (4*mid2 - 6) + r2,  |r2| <= 1.5
///   Stage 2 (exact 8-bit):                      q = (int8_t)((hi4 << 4) | (mid2 << 2) | lo2)
///
/// Stage 1 streams ONLY Plane 0 (52.94% of Q8_0) with INT8 Tensor Cores (mma.sync.aligned.m16n8k32),
/// pruning with the exact tightened bound min(rho4[r] * ||x_t||_2, L1_4).
/// Stage 1.5 fast-skips all pruned tiles (__syncthreads_or) and refines ONLY Stage-1 surviving tiles
/// using Plane 1 (mid2, 8 B/blk) + exact min(rho2[r] * ||x_t||_2, L1_2) (4.12x tighter), guaranteeing
/// <0.1% surviving rows even on tight low-gap or outlier-heavy LLM logits while keeping confident tokens
/// at ~0.75 ms.
/// Stage 2 scores ONLY individual surviving rows with native_mmvq's exact virtual-warp accumulation and
/// warp-XOR reduction order (0-ULP bitwise identical to native_q8_0_mmvq).

inline constexpr int kQ80BpMaxCols = kWindowMaxT;

/// True iff n_in is supported by the bit-plane kernels (2048 or 2560) and ncols is in [1, kQ80BpMaxCols].
bool q80_bp_supported(int n_in, int ncols = 1) noexcept;

/// Byte sizes for contiguous hi_plane (26 B/block: Plane 0 + Plane 1) and lo_plane (8 B/block: Plane 2).
/// q80_bp_hi_bytes(n_in, n_out) + q80_bp_lo_bytes(n_in, n_out) == 34 * (n_in / 32) * n_out (0 extra VRAM).
std::size_t q80_bp_hi_bytes(int n_in, int n_out) noexcept;
std::size_t q80_bp_lo_bytes(int n_in, int n_out) noexcept;

/// Device scratch bytes required by q80_bp_argmax_* for up to max_cols columns.
std::size_t q80_bp_scratch_bytes(int n_out, int max_cols = kQ80BpMaxCols) noexcept;

/// Repack GGUF Q8_0 rows into separate contiguous hi_plane (26*NB*n_out B) and lo_plane (8*NB*n_out B).
void q80_bp_pack_split(const void* q80_src, void* hi_plane, void* lo_plane,
                       int n_in, int n_out, void* stream);

/// Pack ONLY contiguous hi_plane (26*NB*n_out B) from GGUF Q8_0 rows (used when original Q8_0 buffer
/// remains intact for Stage 2 and legacy readers).
void q80_bp_pack_hi(const void* q80_src, void* hi_plane,
                    int n_in, int n_out, void* stream);

/// Losslessly repack a GGUF Q8_0 weight buffer IN PLACE (exact 34*NB*n_out B, 0 extra permanent weight VRAM,
/// <= 16 MiB transient staging) into contiguous [hi_plane (26*NB*n_out B) | lo_plane (8*NB*n_out B)].
void q80_bp_pack_inplace(void* q80_weights, int n_in, int n_out, void* stream);

/// Losslessly unpack an in-place 4+2+2 bit-plane weight buffer back into standard GGUF Q8_0 blocks.
void q80_bp_unpack_inplace(void* bp_weights, int n_in, int n_out, void* stream);

/// 2-stage progressive 0-ULP exact greedy argmax using separate hi_plane + lo_plane.
/// x_q8_1: [ncols, n_in/32] Q8_1 blocks (from native_quantize_q8_1).
/// out_ids: [ncols] device int32 argmax indices.
/// out_logits: optional [ncols] device float exact winning logits (may be nullptr).
/// out_nonfinite: optional device uint32 non-finite flag(s). When nonfinite_stride <= 0, writes a single
///                uint32 (1 if any column encountered NaN/Inf, 0 otherwise) at out_nonfinite[0]; when
///                nonfinite_stride > 0, writes per-column flags at out_nonfinite[t * nonfinite_stride + 0]
///                and zeroes [1 .. nonfinite_stride).
void q80_bp_argmax_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                         int n_in, int n_out, int ncols, void* scratch,
                         int32_t* out_ids, float* out_logits, void* stream,
                         uint32_t* out_nonfinite = nullptr, int nonfinite_stride = 0);

/// 2-stage progressive 0-ULP exact greedy argmax using an in-place contiguous 4+2+2 bit-plane buffer.
void q80_bp_argmax_inplace(const void* bp_weights, const void* x_q8_1,
                           int n_in, int n_out, int ncols, void* scratch,
                           int32_t* out_ids, float* out_logits, void* stream,
                           uint32_t* out_nonfinite = nullptr, int nonfinite_stride = 0);

/// 2-stage progressive 0-ULP exact greedy argmax using hi_plane (Stage 1/1.5) + intact GGUF Q8_0 (Stage 2).
void q80_bp_argmax_with_q80(const void* hi_plane, const void* raw_q80, const void* x_q8_1,
                            int n_in, int n_out, int ncols, void* scratch,
                            int32_t* out_ids, float* out_logits, void* stream,
                            uint32_t* out_nonfinite = nullptr, int nonfinite_stride = 0);

/// Full exact logits [ncols, n_out] from split hi_plane + lo_plane (0-ULP bitwise native_q8_0_mmvq).
void q80_bp_mmvq_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                       float* y, int n_in, int n_out, int ncols, void* stream);

/// Full exact logits [ncols, n_out] from an in-place contiguous 4+2+2 bit-plane buffer (0-ULP bitwise native_q8_0_mmvq).
void q80_bp_mmvq_inplace(const void* bp_weights, const void* x_q8_1,
                         float* y, int n_in, int n_out, int ncols, void* stream);

/// Copy per-column Stage-2 scored row counts from the last q80_bp_argmax_* call into host array out_counts[0..ncols).
/// Synchronizes stream before reading.
void q80_bp_get_survivors(const void* scratch, int ncols, uint32_t* out_counts, void* stream);

/// Release cached auxiliary metadata (residual norms, Stage-0 SVD subspace tables, hot-seed ring)
/// associated with `key` (hi_plane or in-place bp_weights) before freeing the weight buffer.
void q80_bp_release(const void* key) noexcept;

/// Return the active Stage-0 exact WHT bit depth (0 = disabled, 2 = compact 2b-only, 3 = 2b+1b) cached for `key`.
int q80_bp_svd_rank(const void* key) noexcept;

/// Return permanent VRAM bytes consumed by cached Stage-0 WHT/subspace tables for `key` (0 if disabled).
std::size_t q80_bp_svd_vram_bytes(const void* key) noexcept;

/// Estimate permanent VRAM bytes for Stage-0 WHT-256 tables for a given bit depth:
///   wht_bits == 0 -> 0 bytes (pure 0-MiB 4+2+2 bit-plane)
///   wht_bits == 2 -> compact 2b-only WHT (d_mu + d_hi2 + d_meta; ~125.05 MiB @ 248K x 2048, drops 60.62 MiB d_lo1)
///   wht_bits == 3 -> full 2b+1b WHT (d_mu + d_hi2 + d_lo1 + d_meta; ~185.67 MiB @ 248K x 2048)
std::size_t q80_bp_wht_estimate_bytes(int n_in, int n_out, int wht_bits = 2) noexcept;

/// Estimate auxiliary metadata VRAM (d_rho + d_rho4_sb + hot-seed ring) allocated by q80_bp_pack_*.
std::size_t q80_bp_meta_vram_bytes(int n_out) noexcept;

/// Configure the pre-planned Stage-0 WHT bit depth (-1 = auto, 0 = disabled, 2 = compact 2b-only, 3 = 2b+1b)
/// computed by the VRAM ledger / Profile-CDF gate prior to expert-cache sizing.
/// Explicit SLENDER_HEAD_WHT / SLENDER_HEAD_SVD_R environment overrides ALWAYS take precedence.
void q80_bp_set_planned_wht_bits(int wht_bits) noexcept;
int q80_bp_planned_wht_bits() noexcept;

/// Pillar S08: WDDM TDR-safe device-side WHILE_T1 persistent decode helpers (CUDA 12.4+ cudaGraphCondTypeWhile).
struct alignas(64) WhileT1HostOut {
    uint32_t seq;
    int32_t tok;
    uint32_t nf;
    uint32_t plan_err;
};

/// Returns the device kernel pointer for `k_while_t1_init` (for cudaGraphAddKernelNode) or nullptr if unavailable.
void* while_t1_init_kernel_ptr() noexcept;

/// Enqueues the body-tail publish + bounded WDDM-safe host-doorbell poll kernel inside a captured WHILE graph body.
/// `cond_handle_bits` holds the raw `cudaGraphConditionalHandle` value.
void while_t1_launch_step_and_poll(const int32_t* m_out, const uint32_t* m_nf, const uint32_t* m_plan_err,
                                   WhileT1HostOut* h_out, const uint32_t* h_go, uint32_t* d_state,
                                   uint32_t max_chunk, unsigned long long watchdog_cycles,
                                   uint64_t cond_handle_bits, void* stream);

}  // namespace slender::kernels
