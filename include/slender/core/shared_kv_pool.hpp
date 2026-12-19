// include/slender/core/shared_kv_pool.hpp - Queue 6 Item 6.14: Unified Shared Paged INT8 KV Pool + KVLEDGER.
//
// Allocates ONE unified GPU INT8 KV slab shared across all active conversations / batch slots (zero upfront
// per-session max_context reservation).
//
// STRICT --kv int8 FLOOR:
//   Every shared paged KV block stores K and V in INT8 (Q8 quantized) with one FP16 scale per 64 values,
//   matching SlenderEngine's existing `kv_q8` (`slender/kernels/kv_q8.hpp`) and `page_size=4` subpage layout:
//     k_q, v_q       : [subpage][kv_head][page_size=4][head_dim]       int8_t
//     k_scale, v_scale: [subpage][kv_head][page_size=4][head_dim / 64] uint16_t (FP16)
//     idx_k (optional): [subpage][idx_key_dim]                         float
//   Main KV is NEVER quantized below INT8 in this pool.
//
// Block granularity:
//   1 logical pool block = 64 tokens = 16 contiguous `page_size=4` subpages.
//   Physical block `phys_b` owns physical subpages `[phys_b * 16, phys_b * 16 + 16)`.
//   Per-slot `SlotPageTable` maps logical block `b -> phys_b` and expands that into a 4-token subpage table
//   (`subpage_table()` / `device_subpage_table()`) so existing `qsa_decode_attn`, `qsa_prompt_attn`,
//   `kv_append_q8_step`, and `kv_gather_q8_step` index physical pages directly with ZERO kernel changes.
//
// Prefix sharing & Copy-on-Write:
//   Every physical block carries `refcount[block_id]`. `clone_prefix` / `clone_range` share blocks zero-copy
//   by bumping refcounts. Before writing to any block, `ensure_unique` splits shared blocks (`refcount > 1`)
//   with a contiguous D2D block copy across all QSA layers.
#pragma once

#include "slender/core/geometry.hpp"
#include "slender/kernels/kv_q8.hpp"

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace slender::core {

/// Logical block and subpage constants for SharedKvPool.
inline constexpr int64_t kSharedKvBlockTokens = 64;
inline constexpr int64_t kSharedKvSubpageTokens = 4;  ///< matches qsa_real_shapes().page_size == 4
inline constexpr int64_t kSharedKvSubpagesPerBlock = kSharedKvBlockTokens / kSharedKvSubpageTokens;  ///< 16
inline constexpr int64_t kSharedKvQ8Group = slender::kernels::KV_Q8_GROUP;  ///< 64 values per FP16 scale

/// Configuration for initializing a unified SharedKvPool (strictly INT8 KV floor).
struct SharedKvPoolConfig {
    ModelGeometry geometry{};
    int64_t n_qsa_layers = 0;          ///< 0 => geometry.n_qsa_layers()
    int64_t total_blocks = 0;          ///< explicit 64-token block count (>0); if 0, derived from budget_bytes
    uint64_t budget_bytes = 0;         ///< VRAM budget in bytes used when total_blocks == 0
    int64_t max_slots = 64;            ///< maximum concurrent logical slots
    int64_t max_tokens_per_slot = 0;   ///< virtual context cap per slot for device subpage tables (0 => total_blocks * 64)
    bool include_indexer_keys = true;  ///< include optional QSA indexer pooled K keys in the unified GPU slab
    bool allocate_device = true;       ///< true: allocate unified GPU slab via cudaMalloc; false: metadata-only mode
    int device = -1;                   ///< CUDA device ordinal (-1 => current device)

    // Optional VRAM accounting inputs for KVLEDGER reporting (0 => omitted or queried live where applicable).
    uint64_t total_vram_bytes = 0;
    uint64_t dense_weights_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t expert_cache_bytes = 0;
    int64_t active_gdn_slots = 1;      ///< number of GDN recurrent state slots accounted in KVLEDGER
};

/// Per-QSA-layer device pointers carved from the unified GPU INT8 slab.
struct SharedKvLayerPointers {
    int8_t* k_q = nullptr;         ///< [total_subpages][n_head_kv][4][head_dim]
    int8_t* v_q = nullptr;         ///< [total_subpages][n_head_kv][4][head_dim]
    uint16_t* k_scale = nullptr;   ///< [total_subpages][n_head_kv][4][head_dim / 64]
    uint16_t* v_scale = nullptr;   ///< [total_subpages][n_head_kv][4][head_dim / 64]
    float* idx_k = nullptr;        ///< [total_subpages][idx_key_dim], or nullptr if include_indexer_keys == false
};

/// Per-slot virtual-to-physical block and 4-token subpage mapping table.
struct SlotPageTable {
    int slot_id = -1;
    bool active = false;
    int64_t reserved_tokens = 0;
    std::vector<int32_t> block_table;    ///< logical block b -> physical pool block phys_b (-1: unmapped)
    std::vector<int32_t> host_subpages;  ///< logical 4-token subpage sp -> phys_b * 16 + (sp % 16) (-1: unmapped)
    int32_t* dev_subpages = nullptr;     ///< device mirror at a fixed address for captured graphs / attention kernels
    int64_t dev_subpage_capacity = 0;
    int64_t synced_subpages = 0;         ///< high-water count of subpages written to dev_subpages (for clean -1 clear)
    bool device_dirty = false;

    int32_t logical_to_physical_block(int64_t logical_block) const {
        if (logical_block < 0 || static_cast<size_t>(logical_block) >= block_table.size()) return -1;
        return block_table[static_cast<size_t>(logical_block)];
    }

    int32_t logical_to_physical_subpage(int64_t logical_subpage) const {
        if (logical_subpage < 0 || static_cast<size_t>(logical_subpage) >= host_subpages.size()) return -1;
        return host_subpages[static_cast<size_t>(logical_subpage)];
    }

    /// 4-token subpage table mapping logical subpage indices directly to physical subpage slot indices
    /// for `qsa_decode_attn` / `qsa_prompt_attn` / `kv_append_q8_step`.
    const std::vector<int32_t>& subpage_table() const { return host_subpages; }
    const int32_t* device_subpage_table() const { return dev_subpages; }
    int32_t* device_subpage_table_mut() { return dev_subpages; }
    int64_t num_blocks() const { return static_cast<int64_t>(block_table.size()); }
    int64_t num_subpages() const { return static_cast<int64_t>(host_subpages.size()); }
};

/// Optional caller overrides when formatting KVLEDGER (non-zero fields override config values).
struct KvLedgerOverrides {
    uint64_t total_vram_bytes = 0;
    uint64_t dense_weights_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t expert_cache_bytes = 0;
    int64_t active_gdn_slots = 0;
    uint64_t host_overflow_bytes = 0;
};

/// Structured VRAM breakdown snapshot across Hybrid Groups (QSA INT8 KV + GDN recurrent state).
struct KvLedgerSnapshot {
    int64_t n_qsa_layers = 0;
    int64_t n_gdn_layers = 0;
    int64_t total_blocks = 0;
    int64_t used_blocks = 0;
    int64_t free_blocks = 0;
    int64_t block_tokens = kSharedKvBlockTokens;
    int64_t subpage_tokens = kSharedKvSubpageTokens;
    int64_t max_concurrent_tokens = 0;
    int64_t active_slots = 0;
    int64_t max_slots = 0;
    int64_t active_gdn_slots = 0;
    uint64_t qsa_kv_pool_bytes = 0;     ///< unified INT8 K/V + scales (+ optional idx_k) slab bytes
    uint64_t qsa_idx_pool_bytes = 0;    ///< indexer K keys portion of slab
    uint64_t page_table_bytes = 0;      ///< device subpage table bytes across all slots
    uint64_t gdn_state_per_slot_bytes = 0;
    uint64_t gdn_state_bytes = 0;       ///< total GDN recurrent + conv state bytes across active_gdn_slots
    uint64_t dense_weights_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t expert_cache_bytes = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t headroom_bytes = 0;
    uint64_t host_overflow_bytes = 0;
    bool kv_int8_floor = true;
};

/// Unified shared paged INT8 KV pool with reference-counted prefix sharing and Copy-on-Write.
class SharedKvPool {
public:
    SharedKvPool() = default;
    ~SharedKvPool();

    SharedKvPool(const SharedKvPool&) = delete;
    SharedKvPool& operator=(const SharedKvPool&) = delete;

    /// Pure geometry helper: exact bytes for ONE 64-token physical block across `n_qsa_layers` QSA layers
    /// (INT8 K + INT8 V + FP16 K/V scales + optional FP32 indexer pooled K keys).
    static uint64_t block_bytes_for_geometry(const ModelGeometry& g, int64_t n_qsa_layers = 0,
                                             bool include_indexer_keys = true);

    /// Pure geometry helper: exact GDN recurrent + conv state bytes for one sequence slot.
    static uint64_t gdn_state_bytes_for_geometry(const ModelGeometry& g);

    /// Allocate the unified GPU INT8 KV slab and per-slot device subpage tables.
    /// Returns false and populates `err` (if non-null) on invalid geometry or CUDA allocation failure.
    bool init(const SharedKvPoolConfig& cfg, std::string* err = nullptr);

    /// Free GPU allocations and reset all slots/refcounts. Safe to call multiple times.
    void shutdown();

    bool initialized() const;

    /// Allocate a logical slot with ZERO upfront KV blocks reserved. Returns slot id >= 0, or -1 if full.
    int alloc_slot();

    /// Release all blocks owned by `slot` (decrementing refcounts and returning 0-ref blocks to the free list).
    void free_slot(int slot);

    /// Allocate physical 64-token blocks on demand so `slot` can hold at least `total_tokens` tokens.
    /// Atomic on OOM: if free_blocks() is insufficient, no blocks are leaked and returns false.
    bool reserve_tokens(int slot, int64_t total_tokens, void* stream = nullptr);

    /// Release trailing blocks past `keep_tokens` (e.g. on rewind or reset). Keeps [0, ceil(keep_tokens/64)).
    bool trim_slot(int slot, int64_t keep_tokens, void* stream = nullptr);

    /// Zero-copy prefix sharing: map `dst_slot`'s prefix blocks covering `n_prefix_tokens` to `src_slot`'s
    /// physical blocks via refcount bumps (releasing any blocks previously held by `dst_slot`).
    bool clone_prefix(int dst_slot, int src_slot, int64_t n_prefix_tokens, void* stream = nullptr);

    /// Zero-copy block-range sharing: map `dst_slot`'s logical blocks `[start_block, start_block + num_blocks)`
    /// to `src_slot`'s physical blocks at the same logical indices, bumping refcounts.
    bool clone_range(int dst_slot, int src_slot, int64_t start_block, int64_t num_blocks, void* stream = nullptr);

    /// Copy-on-Write on a physical block id: if `refcount[block_id] <= 1`, returns `block_id` unchanged.
    /// Otherwise allocates a fresh physical block, D2D-copies all QSA layers' INT8 K/V/scales (+ optional idx_k)
    /// on `stream`, decrements `refcount[block_id]`, sets new block refcount to 1, and returns the new block_id.
    /// Returns -1 on invalid block_id, OOM, or CUDA copy error.
    int32_t ensure_unique(int32_t block_id, void* stream = nullptr);

    /// Copy-on-Write on `(slot, logical_block)`: ensures the mapped physical block has refcount == 1,
    /// updating the slot's block table and device subpage table if a CoW split occurred.
    bool ensure_unique(int slot, int64_t logical_block, void* stream = nullptr);

    /// Convenience write guard for `qsa_layer`: ensures `token_pos` is reserved and its 64-token block is CoW-unique.
    /// Fast-path O(1) with zero CUDA calls when the block is already allocated with refcount == 1 and synced.
    bool ensure_unique_token(int slot, int64_t token_pos, void* stream = nullptr);

    /// Upload `slot`'s dirty host subpage table to its fixed-address device subpage table on `stream`.
    bool sync_slot_page_table(int slot, void* stream = nullptr);

    /// Copy `slot`'s subpage table into an external device page_table buffer (padded with -1 past mapped subpages).
    bool sync_slot_to_device_table(int slot, int32_t* dst_dev_table, int64_t dst_n_subpages,
                                   void* stream = nullptr) const;

    // ---- Queries & accounting ----
    int32_t refcount(int32_t block_id) const;
    int64_t free_blocks() const;
    int64_t used_blocks() const;
    int64_t total_blocks() const;
    int64_t total_subpages() const;
    int64_t max_concurrent_tokens() const;
    int64_t active_slots() const;
    int64_t max_slots() const;
    int64_t n_qsa_layers() const;
    int64_t max_tokens_per_slot() const;

    uint64_t bytes_per_block() const;
    uint64_t k_block_bytes_per_layer() const;
    uint64_t scale_block_bytes_per_layer() const;
    uint64_t idx_block_bytes_per_layer() const;
    uint64_t slab_bytes() const;
    uint64_t page_table_bytes() const;
    uint64_t host_overflow_bytes() const;
    void set_host_overflow_bytes(uint64_t bytes);

    const SharedKvPoolConfig& config() const { return cfg_; }
    SharedKvLayerPointers layer_pointers(int64_t qsa_layer_ordinal) const;
    const SlotPageTable* slot_table(int slot) const;
    const int32_t* slot_device_subpage_table(int slot) const;
    int32_t* slot_device_subpage_table_mut(int slot);

    /// Structured KVLEDGER VRAM breakdown across Hybrid Groups (QSA INT8 KV + GDN state + headroom).
    KvLedgerSnapshot kv_ledger_snapshot(const KvLedgerOverrides* overrides = nullptr) const;

    /// Compact one-block `[KVLEDGER]` VRAM accounting string.
    std::string format_kv_ledger(const KvLedgerOverrides* overrides = nullptr) const;

    /// Print `format_kv_ledger()` to `out` (default stderr).
    void log_kv_ledger(std::FILE* out = stderr, const KvLedgerOverrides* overrides = nullptr) const;

private:
    int32_t alloc_block_locked();
    void release_block_locked(int32_t block_id);
    bool copy_physical_block_locked(int32_t dst_block, int32_t src_block, void* stream);
    bool sync_slot_locked(SlotPageTable& st, void* stream);
    void rebuild_slot_subpages_locked(SlotPageTable& st);
    bool valid_slot_locked(int slot) const;

    mutable std::mutex mu_;
    bool initialized_ = false;
    SharedKvPoolConfig cfg_{};
    int device_ = 0;

    int64_t n_qsa_layers_ = 0;
    int64_t total_blocks_ = 0;
    int64_t total_subpages_ = 0;
    int64_t max_blocks_per_slot_ = 0;
    int64_t max_subpages_per_slot_ = 0;

    // Exact per-block byte strides inside each per-layer array in the unified GPU slab.
    uint64_t k_block_bytes_ = 0;      ///< bytes of one 64-token block of k_q (or v_q) for 1 QSA layer
    uint64_t scale_block_bytes_ = 0;  ///< bytes of one 64-token block of k_scale (or v_scale) for 1 QSA layer
    uint64_t idx_block_bytes_ = 0;    ///< bytes of one 64-token block of idx_k for 1 QSA layer (0 if disabled)
    uint64_t block_bytes_total_ = 0;  ///< total bytes of one 64-token block across all QSA layers

    void* slab_dev_ = nullptr;
    uint64_t slab_bytes_ = 0;
    uint64_t idx_pool_bytes_ = 0;
    int32_t* page_tables_dev_ = nullptr;
    uint64_t page_table_bytes_ = 0;
    uint64_t host_overflow_bytes_ = 0;

    std::vector<SharedKvLayerPointers> layers_;
    std::vector<int32_t> refcounts_;
    std::vector<int32_t> free_list_;
    std::vector<SlotPageTable> slots_;
    int64_t active_slots_ = 0;
};

}  // namespace slender::core
