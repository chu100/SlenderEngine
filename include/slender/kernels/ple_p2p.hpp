// include/slender/kernels/ple_p2p.hpp - Queue 7 Item 7.2: VRAM-Sharded PLX P2P Engram Pool.
//
// Shards the quantized PLE (Engram) table (`Q8_0`, `IQ4_NL`, or `BF16`) contiguously across N GPUs
// (`devs = {d0, d1, ...}`, contiguous row ranges `[row_begin, row_end)` per GPU, with automatic
// partial hot-row sharding + host fallback when the table exceeds available multi-GPU VRAM).
//
// Works on BOTH P2P (PLX / NVLink) and non-P2P multi-GPU systems:
//   * P2P path (`p2p_ready_for(local_dev) == true`): single CUDA kernel `ple_p2p_gather_dequant_kernel`
//     on `local_dev` reads peer device pointers directly over PLX P2P (`const uint8_t* shard_ptrs[8]`)
//     and dequantizes `Q8_0` / `IQ4_NL` / `BF16` rows into `float* d_out` in ONE kernel launch with
//     ZERO host round-trips.
//   * Non-P2P fallback (`p2p_ready_for(local_dev) == false`): gathers remote rows via portable pinned
//     host staging (`cudaMemcpyAsync` D2H from owner -> H2D to `local_dev`) and runs local GPU dequant
//     using the exact same device dequant arithmetic, producing bitwise-identical outputs.
//
// Pure C++ header (no `<cuda_runtime.h>` dependency) so CUDA, HIP, and non-CUDA translation units
// can all include it cleanly.
#pragma once

#include "slender/kernels/ngram.hpp"
#include "slender/kernels/ple.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slender::core {
struct P2PMatrix;
}  // namespace slender::core

namespace slender::kernels {

/// One contiguous GPU-resident shard `[row_begin, row_end)` of the PLE (Engram) table.
struct PleShard {
    int device = -1;            ///< CUDA device ordinal owning this shard
    uint64_t row_begin = 0;     ///< inclusive global row index
    uint64_t row_end = 0;       ///< exclusive global row index
    uint8_t* dev_ptr = nullptr; ///< device allocation on `device` (`(row_end - row_begin) * row_bytes` bytes)
    size_t bytes = 0;           ///< allocation size in bytes
};

/// By-value kernel descriptor passed directly into `ple_p2p_gather_dequant_kernel`.
struct PleP2pShardTable {
    static constexpr int kMaxShards = 8;
    const uint8_t* shard_ptrs[kMaxShards] = {};
    uint64_t row_begin[kMaxShards] = {};
    uint64_t row_end[kMaxShards] = {};
    int n_shards = 0;
};

/// Configuration for `PleP2pShardPool::init(...)`.
struct PleP2pConfig {
    std::vector<int> devs;                       ///< GPU ordinals across which the table is sharded (1..8)
    std::vector<uint64_t> per_gpu_budget_bytes;  ///< optional per-GPU byte cap (empty = auto-query free VRAM)
    uint64_t reserve_bytes_per_gpu = 1ull << 30; ///< headroom kept free on each GPU when auto-sizing (default 1 GiB)
    bool allow_partial = true;                   ///< allow partial hot-row sharding `[0, resident_rows)` + host fallback
    int64_t initial_staging_rows = 256;          ///< initial staging capacity (rows); grows automatically if exceeded
};

/// Multi-GPU VRAM-sharded PLE (Engram) pool with PLX P2P direct gather+dequant and automatic non-P2P fallback.
class PleP2pShardPool {
public:
    static constexpr int kMaxShards = PleP2pShardTable::kMaxShards;

    PleP2pShardPool();
    ~PleP2pShardPool();
    PleP2pShardPool(const PleP2pShardPool&) = delete;
    PleP2pShardPool& operator=(const PleP2pShardPool&) = delete;
    PleP2pShardPool(PleP2pShardPool&& other) noexcept;
    PleP2pShardPool& operator=(PleP2pShardPool&& other) noexcept;

    /// Allocate contiguous VRAM shards across `cfg.devs` and upload rows from `host_table` (if non-null).
    ///
    /// - `fmt`: `PleQuantFormat::Q8_0` (136 B/row @ 128, 170 B/row @ 160), `PleQuantFormat::IQ4_NL`
    ///   (72 B/row @ 128, 90 B/row @ 160), or `PleQuantFormat::BF16`.
    /// - `p2p`: optional pre-verified `P2PMatrix`. When null, probes & enables verified P2P across `cfg.devs`
    ///   via `slender::core::enable_p2p_matrix` (respecting `SLENDER_NO_P2P` / `SLENDER_PEER_NO_P2P`).
    /// - If available VRAM holds fewer than `total_rows` and `cfg.allow_partial == true`, shards `[0, resident_rows)`
    ///   in VRAM and keeps `host_table` as host fallback for `[resident_rows, total_rows)`.
    bool init(const uint8_t* host_table, uint64_t total_rows, int head_dim, PleQuantFormat fmt,
              const PleP2pConfig& cfg, std::string& err, const slender::core::P2PMatrix* p2p = nullptr);

    /// Convenience initializer from an already-opened `PleTable`.
    /// - When `table.raw_data() != nullptr` (`PleIo::Mmap` / `PleIo::Shm`), uploads directly from the mapped bytes.
    /// - When `table.raw_data() == nullptr` (`PleIo::Direct`), streams 16 MiB chunks directly from `gguf_path`
    ///   into GPU VRAM shards with zero full-table host RAM spike (requires `gguf_path` non-empty and full residency).
    bool init_from_table(const PleTable& table, const PleP2pConfig& cfg, std::string& err,
                         const slender::core::P2PMatrix* p2p = nullptr,
                         const std::string& gguf_path = {});

    /// Stream quantized PLE rows directly from a GGUF file in 16 MiB chunks into multi-GPU VRAM shards
    /// with zero full-table host RAM spike. Supports `Q8_0`, `IQ4_NL`, and `BF16` at any valid `head_dim`.
    /// When `host_fallback == nullptr`, forces full-table VRAM residency (`allow_partial = false`).
    bool init_from_gguf(const std::string& gguf_path, const PleP2pConfig& cfg, std::string& err,
                        const slender::core::P2PMatrix* p2p = nullptr,
                        const uint8_t* host_fallback = nullptr);

    /// Release all device shards, staging buffers, streams, and events.
    void reset();

    bool valid() const;
    bool is_full_table() const;
    int num_shards() const;
    const PleShard& shard(int idx) const;
    PleP2pShardTable shard_table() const;

    uint64_t total_rows() const;
    uint64_t resident_rows() const;
    int head_dim() const;
    uint32_t row_bytes() const;
    PleQuantFormat format() const;

    /// True if `local_dev` can read `owner_dev` directly over P2P (always true when `local_dev == owner_dev`).
    bool p2p_can(int local_dev, int owner_dev) const;
    /// True if `local_dev` can read EVERY shard in the pool directly over P2P (enabling the 1-kernel P2P path).
    bool p2p_ready_for(int local_dev) const;

    /// Shard index owning `row_id`, or `-1` if `row_id` is not VRAM-resident.
    int owner_shard_for_row(uint64_t row_id) const;
    /// CUDA device ordinal owning `row_id`, or `-1` if `row_id` is not VRAM-resident.
    int owner_device_for_row(uint64_t row_id) const;

    /// Set/update the host backing pointer used for rows `[resident_rows(), total_rows())` in partial-sharding mode.
    void set_host_fallback(const uint8_t* host_table);
    const uint8_t* host_fallback() const;

    /// Gather `n_rows` quantized PLE rows indexed by host array `h_rows[0..n_rows-1]` and dequantize into
    /// `d_out` (`n_rows * head_dim` floats on `local_dev`) on `stream`.
    ///
    /// - P2P path (`p2p_ready_for(local_dev)` and all rows resident or OOB): uploads the tiny `h_rows` index
    ///   array asynchronously and launches ONE `ple_p2p_gather_dequant_kernel` reading peer pointers directly.
    /// - Non-P2P fallback (or partial-table host-fallback hits): gathers remote rows via portable pinned host
    ///   staging (`cudaMemcpyAsync` D2H -> H2D) and dequantizes on `local_dev` with bitwise-identical output.
    bool gather_dequant(int local_dev, const uint32_t* h_rows, int64_t n_rows, float* d_out, void* stream) const;

    /// Gather `n_rows` quantized PLE rows indexed by DEVICE array `d_rows[0..n_rows-1]` (on `local_dev`) and
    /// dequantize into `d_out` on `stream`.
    ///
    /// When `p2p_ready_for(local_dev) && is_full_table()`, launches ONE `ple_p2p_gather_dequant_kernel` with
    /// ZERO host round-trips (and is CUDA-graph capture safe). Otherwise falls back automatically via pinned
    /// host staging.
    bool gather_dequant_device_rows(int local_dev, const uint32_t* d_rows, int64_t n_rows, float* d_out,
                                    void* stream) const;

    /// Human-readable one-line summary of the pool geometry and P2P status.
    std::string summary() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Direct low-level launcher for `ple_p2p_gather_dequant_kernel` on the current CUDA device.
/// Caller guarantees peer access is enabled for every shard pointer in `table`.
void ple_p2p_gather_dequant_launch(const PleP2pShardTable& table, const uint32_t* d_rows, int64_t n_rows,
                                   int head_dim, PleQuantFormat fmt, float* d_out, void* stream);

}  // namespace slender::kernels
