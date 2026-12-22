// src/models/nemochonk/nc_pager.hpp - native NVMe -> bounded pinned RAM -> fixed VRAM expert pager (Day-0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "nc_config.hpp"

namespace slender::nemochonk {

/// Byte layout of one routed-expert record in the 4K-aligned bank:
/// `[w1 codes][w1 E8M0 scales][w2 codes][w2 E8M0 scales]` (adjacent low-nibble-first MXFP4).
struct NcExpertLayout {
    int num_experts = 0;
    int hidden = 0;   ///< expert_hidden_dim (w1 rows, w2 cols)
    int latent = 0;   ///< expert_latent_dim (w1 cols, w2 rows)
    uint64_t w1_codes_bytes = 0;
    uint64_t w1_scales_bytes = 0;
    uint64_t w2_codes_bytes = 0;
    uint64_t w2_scales_bytes = 0;
    uint64_t record_bytes = 0;
};

NcExpertLayout make_expert_layout(const NemochonkConfig& cfg);

/// Synchronous, deterministic expert-record reader.  Records stream from the bank with unbuffered DirectFile reads
/// into a bounded pinned host cache (0 bytes = pure cold NVMe streaming through a single pinned staging record) and
/// are copied into a ring of fixed VRAM staging slots.  The bytes handed to the device are the same in both modes,
/// so a cold read and a RAM hit are bitwise identical.
///
/// Dual-drive mode (optional `bank_path2`): read routing is deterministic and depends only on the expert id -
/// `expert_id & 1 == 0` reads the first bank (`bank_path`), `expert_id & 1 == 1` reads `bank_path2`.  The second
/// bank must be a full copy of the first (same layout, same byte size, same bytes); it is size-checked at open and
/// never fallen back on silently.  With an empty `bank_path2` every read goes to `bank_path`, so single-drive
/// results and `ram_cache_bytes == 0` streaming stay bitwise identical to the pre-dual-drive pager.
class NcExpertPager {
public:
    NcExpertPager();
    ~NcExpertPager();
    NcExpertPager(const NcExpertPager&) = delete;
    NcExpertPager& operator=(const NcExpertPager&) = delete;

    /// `ram_cache_bytes` budgets the pinned cache (never exceeded); 0 disables it.  `vram_slots` >= 1.
    /// `bank_path2` is optional: empty = single drive; non-empty = second bank (full copy) for odd expert ids.
    /// A missing/unopenable or wrong-size first or second bank returns false with the exact path, expected size and
    /// the flag that selects it; it never falls back to another device.
    bool open(const std::string& bank_path, const std::string& bank_path2, const NcExpertLayout& layout,
              int num_moe_blocks, size_t ram_cache_bytes, int vram_slots, std::string& err);
    /// Single-drive convenience overload (same as open(bank_path, "", ...)).
    bool open(const std::string& bank_path, const NcExpertLayout& layout, int num_moe_blocks, size_t ram_cache_bytes,
              int vram_slots, std::string& err) {
        return open(bank_path, std::string(), layout, num_moe_blocks, ram_cache_bytes, vram_slots, err);
    }
    /// Marks the start of a new MoE layer so experts fetched during this layer are protected from evicting each other.
    void begin_layer();
    /// Issues batched async DirectFile reads for all experts in `experts[0..count-1]` that miss both VRAM and RAM,
    /// waiting once for all completions so the subsequent fetch() loop hits RAM without serial NVMe stalls.
    /// Single-drive (`D:`) benefits from NVMe queue depth; dual-SSD splits reads by `expert_id & 1`.
    bool prefetch(int moe_block, const int* experts, int count, std::string& err, void* stream = nullptr);
    /// Loads record (moe_block, expert) into a VRAM cache slot and returns its device pointer.
    /// On a VRAM cache hit, returns immediately with zero H2D copy and zero SSD read.
    bool fetch(int moe_block, int expert, const uint8_t** device_record, std::string& err, void* stream = nullptr);
    /// NC-4: read-only residency check (no cache touch, no stats, no async drain).
    bool is_vram_resident(int moe_block, int expert) const;
    /// NC-4: zero-copy VRAM hit.  Counts a vram hit and returns the device record pointer without draining any
    /// in-flight async lookahead prefetch, so hot GPU work can launch while speculative NVMe reads complete.
    /// Returns false when the expert is not VRAM-resident (leave `err` untouched).
    bool fetch_vram_hit(int moe_block, int expert, const uint8_t** device_record, std::string& err);
    /// NC-4 lossless CPU-expert path: returns a HOST pointer to the record without ever allocating a VRAM slot or
    /// issuing an H2D copy.  A RAM hit is returned directly; a cold expert is read into a RAM slot.  Counters match
    /// fetch(): ram_hits + records_fetched for every returned record, nvme_reads for a cold read.  Requires
    /// ram_slots > 0 and an expert that is not VRAM-resident.
    bool fetch_host(int moe_block, int expert, const uint8_t** host_record, std::string& err, void* stream = nullptr);
    /// Host pointer corresponding to the most recent fetch() that missed VRAM (nullptr on a VRAM hit).
    const uint8_t* last_host_record() const;
    /// NC-2: Temporarily borrows `min_bytes` from the tail of the VRAM expert cache for wide-chunk prefill
    /// (zero permanent VRAM tax). Caller must ensure no in-flight GPU work uses borrowed slots.
    bool borrow_tail_vram(size_t min_bytes, uint8_t** out_ptr, size_t* out_bytes, std::string& err,
                          void* stream = nullptr);
    /// Restores full VRAM expert cache slot count after a borrowed-arena prefill completes.
    void restore_tail_vram();
    /// When enabled during wide-chunk prefill, exclusive RAM->VRAM promotions skip D2H eviction swaps (0 wasted PCIe D2H).
    void set_streaming_no_d2h(bool enable);
    /// NC-4: Issues non-blocking background DirectFile reads into pinned RAM slots (e.g. d=+1/+2 lookahead)
    /// without waiting for completion; returns immediately. Call wait_prefetch_async() before using records.
    bool submit_prefetch_async(int moe_block, const int* experts, int count, std::string& err, void* stream = nullptr);
    bool wait_prefetch_async(std::string& err);
    /// NC-4: non-blocking speculative lookahead prefetch.  Starts NVMe reads without ever calling
    /// cudaStreamSynchronize: uses a free pinned RAM slot, or evicts a slot that is not pinned by the current layer
    /// (older-epoch records have no in-flight consumer on the CPU-expert path); if every slot is pinned by the
    /// current layer, the remaining speculative experts are skipped.  All speculative records are pinned at the
    /// current layer epoch, so the next layer's exact prefetch re-pins the ones it uses.  Experts already VRAM/RAM
    /// resident are skipped/touched.  A no-op (true) while another async batch is pending.  `out_cold` (optional,
    /// `count` bytes) receives 1 for each expert for which a cold NVMe read was actually submitted, else 0.
    bool submit_lookahead_async(int moe_block, const int* experts, int count, std::string& err,
                                uint8_t* out_cold = nullptr);
    /// Phase 3B.5b: rate-limited async decode VRAM promotion from pinned RAM.
    /// Pins every selected expert that is already VRAM-resident at the current layer epoch, then for each selected
    /// expert that is RAM-resident and not VRAM-resident increments its per-(moe_block, expert) decode hit count.
    /// Once the count reaches `min_hits`, the expert is promoted: an async H2D (copy_stream) of its RAM record into a
    /// free VRAM slot or a victim that is neither sticky nor pinned at the current layer epoch (so no expert of the
    /// active layer's selected set is ever evicted), rate-limited to `*budget` promotions and decrementing it.  A
    /// promotion is invisible to `fetch_vram_hit`/`is_vram_resident` until `poll_decode_promotions` observes the
    /// copy event complete (cudaEventQuery == cudaSuccess); its RAM source slot is protected from eviction until
    /// then.  Never calls cudaStreamSynchronize or blocks on the copy.  `out_promoted` (optional) receives the
    /// number of promotions enqueued.  Never evicts a selected expert of the active layer.
    bool note_decode_layer(int moe_block, const int* experts, int count, int min_hits, int* budget,
                           int* out_promoted, std::string& err);
    /// Polls pending async promotions without blocking: those whose H2D copy event is complete become VRAM-visible
    /// (and their RAM source slots are released); the rest stay pending.  `wait_all` (used only when leaving the
    /// decode path, e.g. a new request/reset) synchronizes the copy events instead.  Returns false on CUDA error.
    bool poll_decode_promotions(bool wait_all, std::string& err);
    /// Drains any pending promotions (waits), makes them visible, and clears the per-request decode hit counts.
    /// Call at the start of a new request / reset, before any prefill work touches the VRAM cache.
    bool reset_decode_promotions(std::string& err);
    /// Number of async VRAM promotions still pending (tests / diagnostics).
    size_t pending_promotions() const;
    /// Phase 3B.5a: sticky pinned-RAM retention for prefill-guided domain-warm decode.  Marks each
    /// (moe_block, expert) key sticky: a sticky slot is never chosen as an eviction victim and is skipped by the
    /// lookahead victim scan.  A key that is not RAM-resident is skipped when `load_missing` is false, or read from
    /// the bank into a free/non-sticky RAM slot when true (the caller must ensure no GPU H2D from RAM is in flight
    /// then).  `out_resident` (optional) receives the number of keys resident and sticky after the call.
    bool pin_ram_retained(const int* moe_blocks, const int* experts, int count, bool load_missing, int* out_resident,
                          std::string& err);
    /// Clears every sticky RAM mark (does not evict anything or change LRU order).
    void clear_ram_retained();
    /// Seeds the given keys (plan order: best-ranked first) into the VRAM cache with one asynchronous H2D per record
    /// from its pinned RAM copy, then synchronizes `stream`.  The key list is inserted in reverse plan order so the
    /// fresh LRU tail is the lowest-ranked seed (the first eviction victim); count is capped at the VRAM capacity.
    /// The VRAM cache is reset first, so call only with the tail restored and no GPU work using the old VRAM cache
    /// (after the prefill stream sync).  Seeded keys are visible to `fetch_vram_hit`/`fetch` but do not count as vram
    /// hits or fetched records; a key missing from RAM is read from the bank into a RAM slot first (counted in
    /// nvme_reads) unless `read_missing` is false, in which case the missing key is skipped (3B.5b: short/medium
    /// prompts never pull cold SSD reads during seeding).  `out_*` are optional diagnostics.
    bool seed_vram_from_ram(const int* moe_blocks, const int* experts, int count, std::string& err, void* stream,
                            uint64_t* out_h2d_bytes = nullptr, int* out_from_ram = nullptr,
                            int* out_from_ssd = nullptr, bool read_missing = true);
    /// Wave 1d-5: Dedicated non-blocking H2D copy stream + events for overlapping RAM->VRAM promotions
    /// with grouped MoE GPU compute (zero WDDM stall, zero extra VRAM).
    void* copy_stream();
    bool copy_wait_compute(void* compute_stream, std::string& err);
    bool record_copy_event(int idx, std::string& err);
    bool wait_copy_event(int idx, void* compute_stream, std::string& err);
    bool record_compute_done(void* compute_stream, std::string& err);
    void close();
    bool is_open() const;
    const NcExpertLayout& layout() const;
    int vram_slots() const;
    size_t ram_slots() const;
    /// True when the full expert bank fits in VRAM simultaneously (zero eviction, fixed slot == record index).
    bool all_vram_resident() const;
    /// Device base pointer of the VRAM expert cache (for zero-sync indexed GPU lookup when all_vram_resident()).
    uint8_t* vram_base_ptr() const;
    /// Preloads all records into deterministic VRAM slots (slot == moe_block * num_experts + expert).
    bool preload_all_to_vram(std::string& err, void* stream = nullptr);
    uint64_t nvme_reads() const;
    uint64_t ram_hits() const;
    uint64_t vram_hits() const;
    uint64_t records_fetched() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::nemochonk
