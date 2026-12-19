// include/slender/kernels/qsa_wht_indexer.hpp - Wave-1 Pillar L01:
// 0-ULP WHT-128 Progressive INT8 Indexer + 16-Subset Exact ReLU Cauchy-Schwarz Enclosure
// + Optional 12 GB UVA FP32 Backing (100% lossless, universal sm_80+, MSVC 14.44 clean).
#pragma once

#include "slender/kernels/qsa.hpp"

#include <cstdint>

namespace slender::kernels {

/// SoA WHT-128 INT8 indexer plane for one QSA layer (136 B/block vs 512 B/block FP32 = 3.76x smaller).
///   q8   : [max_blocks, 128] int8_t, 16-byte aligned (128 B/blk, coalesced uint4 loads)
///   meta : [max_blocks, 2]   float   ({scale, rho8_up}), 16-byte aligned (8 B/blk),
///          where rho8_up >= ||H_128 * k_b - scale * q8||_2 computed with exact FP64 outward rounding.
struct QsaWhtPlane {
    int8_t* q8 = nullptr;
    float* meta = nullptr;
    int64_t max_blocks = 0;
};

/// Optional device-side diagnostic counters accumulated by `qsa_wht_decode_select`.
struct QsaWhtStats {
    uint64_t queries = 0;
    uint64_t total_blocks = 0;
    uint64_t total_cert_in = 0;
    uint64_t total_cand = 0;
    uint64_t total_border = 0;
    uint64_t total_fallback = 0;
};

/// Total VRAM bytes for a WHT-128 INT8 plane of `max_blocks` blocks (16-byte aligned regions).
inline uint64_t qsa_wht_plane_bytes(int64_t max_blocks) {
    if (max_blocks <= 0) return 0;
    auto up16 = [](uint64_t v) -> uint64_t { return (v + 15ull) & ~15ull; };
    const uint64_t q8_b = up16(static_cast<uint64_t>(max_blocks) * 128ull);
    const uint64_t meta_b = up16(static_cast<uint64_t>(max_blocks) * 8ull);
    return q8_b + meta_b;
}

/// Carve a 16-byte aligned device buffer `base` into `plane`. Returns bytes consumed.
inline uint64_t qsa_wht_plane_init(int64_t max_blocks, void* base, QsaWhtPlane& plane) {
    plane = QsaWhtPlane{};
    if (max_blocks <= 0 || base == nullptr) return 0;
    auto up16 = [](uint64_t v) -> uint64_t { return (v + 15ull) & ~15ull; };
    uint8_t* p = static_cast<uint8_t*>(base);
    const uint64_t q8_b = up16(static_cast<uint64_t>(max_blocks) * 128ull);
    const uint64_t meta_b = up16(static_cast<uint64_t>(max_blocks) * 8ull);
    plane.q8 = reinterpret_cast<int8_t*>(p);
    plane.meta = reinterpret_cast<float*>(p + q8_b);
    plane.max_blocks = max_blocks;
    return q8_b + meta_b;
}

/// Pack `n_blocks` canonical FP32 pooled keys `[n_blocks, 128]` into `plane`.
/// Exact 7-stage orthonormal WHT-128 in FP64 + outward-rounded residual norm `rho8_up`.
void qsa_wht_pack_plane(const float* pooled_fp32, int64_t n_blocks, const QsaWhtPlane& plane,
                        const QsaShapes& s, void* stream);

/// Scratch bytes required by `qsa_wht_decode_select` for up to `nq` queries and `max_blocks` blocks.
/// Caller must zero this scratch buffer once after allocation; the kernels self-reset all histograms
/// and metadata on every invocation so the sequence is 100% CUDA-graph capturable with zero memsets.
uint64_t qsa_wht_decode_scratch_bytes(int64_t nq, int64_t max_blocks);

/// 0-ULP exact WHT-128 + 16-Subset ReLU Cauchy-Schwarz decode top-K selection.
///
///   plane       : VRAM WHT-128 INT8 plane (`136 B/blk`) maintained incrementally by append or pack
///   pooled_fp32 : canonical exact FP32 pooled keys `[max_blocks, 128]` in VRAM OR UVA pinned host RAM
///   dead        : spare/tail key `[128]` FP32
///   q_idx       : query heads `[nq, 4, 128]` FP32 (already normed and rotated)
///   steps       : `[nq, kStepCount]` device step records
///   ids         : `[nq, cap]` output logical cell IDs, 0-ULP bit-identical (`memcmp == 0`) to
///                 `qsa_block_scores` + `qsa_block_topk` across all finite, tied, and NaN/Inf inputs.
///
/// Capturable when `active_blocks <= 0`. Returns false if geometry or scratch is invalid.
bool qsa_wht_decode_select(const QsaWhtPlane& plane, const float* pooled_fp32, const float* dead,
                           const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                           int64_t cap, const QsaShapes& s, void* scratch, uint64_t scratch_bytes,
                           int32_t* ids, void* stream, int64_t active_blocks = -1,
                           QsaWhtStats* stats_dev = nullptr);

/// Optional modular stage entry points (called sequentially by `qsa_wht_decode_select`; useful for
/// per-stage microbenchmarking and L02 composition).
bool qsa_wht_decode_stage1_screen(const QsaWhtPlane& plane, const float* dead, const float* q_idx,
                                  const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                  void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks = -1);
bool qsa_wht_decode_stage2_filter_finalize(const float* pooled_fp32, const float* dead, const float* q_idx,
                                           const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                           const QsaShapes& s, void* scratch, uint64_t scratch_bytes, int32_t* ids,
                                           void* stream, QsaWhtStats* stats_dev = nullptr);

}  // namespace slender::kernels
