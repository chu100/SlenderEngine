// src/memory/paged_sparse_kv.hpp - MR-7c P4 (C1): the model-agnostic paged-sparse KV store.
//
// A 1M-token KV cache does not fit in VRAM, and attention over all of it is quadratic.  The store keeps the whole
// cache in pinned host RAM, only a bounded working set in VRAM, and it indexes the pages so a step can select the
// pages that matter (Quest: a per-page INT8 [k_min, k_max] channel bounding box bounds the page/query dot product).
// Nothing here is model code: the geometry is a PagedKvCfg (layers, heads, head_dim, page size, formats), so Inkling 2
// (8 x 8 x 128, P=64) and a Qwen 27B (16 x 4 x 256, P=128) are two rows of the same table.
//
// Tiers (b):
//   * host    the canonical store: one pinned, UVA-mapped page pool per layer (cudaHostAllocMapped), so a cold gather
//             reads it straight in a kernel.  No pageable memory: a miss never touches a pagefile-backed copy.
//   * sink    the first `sink_tokens` tokens' pages, always VRAM-resident, never evicted.
//   * tail    the last `local_tail_tokens` tokens' pages, always VRAM-resident, kept bit-exact (the slot is a byte
//             copy of the host page), promoted as tokens append and re-used when the window moves on.
//   * hot     a configurable LRU of `hot_cache_bytes` of pages.  Thinking-loop pages carry the evict-first priority;
//             workspace/evidence pages are the protected ones, so a thinking pass cannot push them out.
//   * scratch max_union slots, the gather destination when no hot slot can be claimed.  A scratch pointer is valid
//             only until the next gather on that layer; it is never recorded as residency.
//
// Index (c): for every page and channel (n_kv_heads x head_dim) the running [k_min, k_max] of the page's keys as INT8
// codes with one FP32 scale per page, updated in place whenever the page fills (a partial/active page included),
// rounding the min down and the max up so the box stays a bound of the page's *exact* keys - the quantity the
// estimator bounds.  The stored bytes carry their own block scales (each 32-value block its FP16 scale), so growing
// the page scale only rescales the index codes and never rewrites stored data.  KVARN6 is a reserved format slot with
// an empty dispatch row, so a 6-bit format drops in without touching page management.
//
// Selection (d): select_and_gather scores every candidate page against every query row against the INT8 index - the
// box's midpoint scaled by the page's token count, i.e. the page-mean term of Quest's estimator - takes each row's
// top_k_pages, unions them (e), gathers the union's cold pages once into the hot/scratch slots in one kernel, and
// writes selected_page_ids[], per_row_mask[m][j] (each row's own top-K, so a row's set is exactly its M=1 set) and
// device_page_ptrs[].  The extremes of the box stay available through index_codes() for a caller that wants to prune
// with the upper bound instead of ranking with the midpoint.
//
// Graph safety: select_and_gather_dev reads (q, seq_len, M, top_k) from a device-resident PagedSelectArgs and every
// launch has a fixed shape (PAGED_KV_MAX_ROWS row blocks, max_selected gather blocks), so a captured graph replays
// unchanged as the caller rewrites the args struct in place.  Nothing on that path reads the host.
//
// Prefill hook (f): select_pages_for_block takes a block of queries [B, n_q_heads, head_dim], unions the block's
// per-row top-K from the same INT8 index, ranks that union by the rows' aggregate score and returns the top-k pages,
// so a linear O(L*K) sparse prefill can be wired past 64K-128K without a second index.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

namespace slender::memory {

/// The rows the selection API is built for: a decode step has one row, a speculative/verify step up to eight.
constexpr int PAGED_KV_MAX_ROWS = 8;
/// The rows one block-sparse prefill hook call may pass.
constexpr int PAGED_KV_MAX_BLOCK = 256;

/// KV element formats.  F32 is exact (the reference), Q8_0 and Q4_0 are llama.cpp-shaped blocks (32 values, one FP16
/// scale each), KVARN6 is the reserved 6-bit slot, and NVFP4 is the P8 80 B/head (128-value) E2M1 + UE4M3 format.
enum class KvFmt : int { F32 = 0, Q8_0 = 1, Q4_0 = 2, KVARN6 = 3, NVFP4 = 4 };

/// One row of the quantizer dispatch table.  `block`/`bytes` are the storage geometry; the two kernels are the
/// stream-ordered quantize/dequantize pair (n must be a whole number of blocks).  A reserved row has block 0 and both
/// kernels null; nothing in the page manager is keyed on the format name.
struct KvQuantizer {
    KvFmt fmt;
    const char* name;
    int block;
    int bytes;
    void (*k_quantize)(const float* src, uint8_t* dst, int64_t n);
    void (*k_dequantize)(const uint8_t* src, float* dst, int64_t n);
};

const KvQuantizer* kv_quantizer(KvFmt fmt);  // the table's row, nullptr only out of range
int kv_fmt_rows();
const char* kv_fmt_name(KvFmt fmt);
int kv_fmt_block(KvFmt fmt);        // values per block (0 for a reserved slot)
int kv_fmt_block_bytes(KvFmt fmt);  // codes + scale, bytes (0 for a reserved slot)
bool kv_fmt_ready(KvFmt fmt);       // false while the dispatch row is empty (KVARN6)

/// The dispatch itself: quantize `n` f32 values into a format row, and back.  n must be a whole number of blocks;
/// both throw std::invalid_argument for a reserved or unknown format.
void kv_quantize(KvFmt fmt, const float* d_src, uint8_t* d_dst, int64_t n, cudaStream_t s = nullptr);
void kv_dequantize(KvFmt fmt, const uint8_t* d_src, float* d_dst, int64_t n, cudaStream_t s = nullptr);

/// The geometry.  Everything is derived from these fields, so the VRAM/host price can be asked for before allocating.
struct PagedKvCfg {
    int n_full_layers = 8;
    int n_kv_heads = 8;
    int n_q_heads = 8;
    int head_dim = 128;
    int page_size = 64;
    int max_tokens = 1 << 20;
    KvFmt kv_fmt_k = KvFmt::F32;
    KvFmt kv_fmt_v = KvFmt::F32;
    int sink_tokens = 0;
    int local_tail_tokens = 0;
    size_t hot_cache_bytes = 0;
    int top_k_pages = 8;
    /// MR-7c P5: the query rows one union must hold.  0 means PAGED_KV_MAX_ROWS (a decode up to eight rows, a
    /// speculative step).  A single-row decode sets 1 and pays for one row's union instead of eight - which is what
    /// makes the union capacity (and the scratch slots priced with it) affordable at 1M tokens.
    int union_rows = 0;
};

int64_t paged_kv_channels(const PagedKvCfg& c);     // n_kv_heads * head_dim
int64_t paged_kv_page_values(const PagedKvCfg& c);  // channels * page_size (K, and the same for V)
int64_t paged_kv_page_k_bytes(const PagedKvCfg& c);
int64_t paged_kv_page_v_bytes(const PagedKvCfg& c);
int64_t paged_kv_page_bytes(const PagedKvCfg& c);  // K + V, 32-byte aligned
int paged_kv_pages(const PagedKvCfg& c);           // max_tokens / page_size
int paged_kv_sink_pages(const PagedKvCfg& c);
int paged_kv_tail_pages(const PagedKvCfg& c);
int paged_kv_hot_slots(const PagedKvCfg& c);    // hot_cache_bytes / page_bytes, capped at the page count
int paged_kv_max_union(const PagedKvCfg& c);    // top_k_pages * PAGED_KV_MAX_ROWS, capped at the page count
int paged_kv_scratch_slots(const PagedKvCfg& c); // = max_union: one gather destination per selected page
int64_t paged_kv_host_pool_bytes(const PagedKvCfg& c);
int64_t paged_kv_vram_bytes(const PagedKvCfg& c);  // sink + tail + hot + scratch + index + tables

/// A select_and_gather output, allocated once.  `max_selected` is the union's capacity, `PAGED_KV_MAX_ROWS x` it is
/// the mask stride.  d_selected holds -1 past the union size, d_mask is zero past it, d_ptrs is 0 past it.
struct PagedSelect {
    int max_rows = 0;
    int max_selected = 0;
    int32_t* d_selected = nullptr;  // [max_selected], ascending page ids
    uint8_t* d_mask = nullptr;      // [max_rows][max_selected], 1 = that row selected the page
    uint64_t* d_ptrs = nullptr;     // [max_selected], VRAM byte pointer of each selected page's gathered copy
    int32_t* d_n = nullptr;         // [1], the union size (device-side, so a graph needs no sync)
};

void paged_select_init(PagedSelect& out, const PagedKvCfg& cfg, int max_rows, cudaStream_t s = nullptr);
void paged_select_free(PagedSelect& out);

/// The device-side selection arguments: the graph-safe form of (q, seq_len, M, top_k).  A caller that wants a graph
/// owns one allocation of this struct, writes it once per step at a fixed address, and calls select_and_gather_dev.
/// `q` is a device pointer to [PAGED_KV_MAX_ROWS][n_q_heads][head_dim] f32.
///
/// `include_tiers` (MR-7c P5) adds the always-resident sink and local-tail pages to the union whatever their score, so
/// an attention over the union is exact inside the local window the model's own bias covers - the tiers are mandatory
/// context, and a page that scores low because it is recent must still be present.  The mask marks them for every
/// active row.  It is data on the device path like the other four values, so a captured graph can switch it on.
struct PagedSelectArgs {
    const float* q = nullptr;
    int seq_len = 0;
    int m = 0;
    int top_k = 0;
    int include_tiers = 0;
};

class PagedSparseKv {
  public:
    explicit PagedSparseKv(const PagedKvCfg& cfg, cudaStream_t s = nullptr);
    ~PagedSparseKv();
    PagedSparseKv(const PagedSparseKv&) = delete;
    PagedSparseKv& operator=(const PagedSparseKv&) = delete;

    const PagedKvCfg& cfg() const;

    /// Everything cold, counters and LRU cleared; geometry unchanged.  Also called by the ring wrap.
    void reset(cudaStream_t s = nullptr);

    /// Block until the store's work is done and refresh the host mirrors (`Stats`, residency, the hot tables).
    void sync(cudaStream_t s = nullptr);

    /// (a) append `n_tokens` K/V rows (device f32, [n_tokens][channels] row-major, the page's keys/values in channel
    /// order) to the page's current fill: stored in the configured formats at the fill's byte offset, folded into the
    /// page's INT8 box, and then promoted into its sink/tail slot if it is in one.  A page id at or past the capacity
    /// starts a new ring lap (ids are taken modulo the page count, the store is cleared once per lap).
    void append_page(int layer_idx, int page_id, const float* d_k, const float* d_v, int n_tokens,
                     cudaStream_t s = nullptr);

    // (b) residency and the hot cache
    int pages_per_layer() const;
    int sink_pages() const;
    int tail_pages() const;
    int hot_slots() const;
    int scratch_slots() const;
    int max_union() const;
    void* host_pool();                                          // the pinned pool, layers-major
    const uint8_t* host_page(int layer_idx, int page_id) const;  // the canonical copy (host address, UVA)
    int page_filled(int layer_idx, int page_id);                 // tokens appended to the page (host mirror)
    int tokens_written() const;                                  // tokens appended, this lap (host counter)

    uint64_t resident_ptr(int layer_idx, int page_id);  // 0 = cold (host only), host mirror of the residency map
    bool resident(int layer_idx, int page_id);
    /// Prefetch/touch a list of page ids (device int32): a resident hot page moves later in the LRU, a cold one takes
    /// a hot slot and is copied from the host pool.  A resident workspace page stays protected; a page touched
    /// outside thinking is demoted from the thinking class.
    void touch_pages(int layer_idx, const int32_t* d_page_ids, int n, cudaStream_t s = nullptr);
    void touch_page(int layer_idx, int page_id, cudaStream_t s = nullptr);
    /// All pages gathered/touched from here on are thinking-loop pages (evict-first) until this is cleared.
    void set_thinking(bool on, cudaStream_t s = nullptr);
    bool thinking();
    int hot_owner(int layer_idx, int slot);  // page id in the slot, -1 if empty
    bool hot_slot_thinking(int layer_idx, int slot);
    int64_t hot_slot_tick(int layer_idx, int slot);
    bool page_thinking(int layer_idx, int page_id);  // was the page last gathered while thinking
    int64_t page_mass(int layer_idx, int page_id);   // times the page was gathered/touched
    int64_t tick();

    struct Stats {
        int64_t hits = 0;                // selected pages already VRAM-resident (sink/tail/hot)
        int64_t misses = 0;              // selected pages gathered from the host pool
        int64_t hot_claims = 0;          // of the misses, the ones that took a hot slot
        int64_t scratch_misses = 0;      // of the misses, the ones that had to use a scratch slot
        int64_t evictions = 0;           // hot slots reused
        int64_t thinking_evictions = 0;  // of those, the victim was a thinking-loop page
        int64_t tail_wraps = 0;          // tail slots whose owner moved on
        int64_t laps = 0;                // ring laps started
        int64_t gathers = 0;             // select_and_gather calls
        int64_t bytes_gathered = 0;      // host -> VRAM page bytes copied by gathers
    };
    Stats stats();  // host counters merged with a fresh device readback

    /// (c) the index of one page: the INT8 codes and the page scale.  `lo`/`hi` receive `min(channels, max_channels)`.
    void index_codes(int layer_idx, int page_id, int8_t* lo, int8_t* hi, float* scale, int64_t max_channels);

    // (d) selection and gather.  `d_q` is a device pointer to [M][n_q_heads][head_dim] f32; seq_len is in tokens.
    // The selected pointers are valid until the next gather on that layer (a scratch slot is reused).
    void select_and_gather(int layer_idx, const float* d_q, int seq_len, int M, PagedSelect& out,
                           cudaStream_t s = nullptr);
    void select_and_gather_dev(int layer_idx, const PagedSelectArgs* d_args, PagedSelect& out,
                               cudaStream_t s = nullptr);

    /// MR-7c P5: land a caller's OWN page list (device int32 ids) and write `out`'s pointers, so a block-sparse prefill
    /// can attend to `select_pages_for_block`'s pages without a second index pass.  The list is put in ascending page
    /// order (a small list is sorted; a large one is the caller's responsibility to pass ascending) so a consumer sees
    /// keys in the dense order, `out` receives it as its selection, every active row's mask set, and the VRAM pointer a
    /// page.  A page that is resident is a hit; a cold one is gathered once.  Host-synchronizes (a prefill call, outside
    /// any captured decode).
    int gather_pages(int layer_idx, const int32_t* d_page_ids, int n, PagedSelect& out, cudaStream_t s = nullptr);
    /// The same for the contiguous page range [first, first+count): what a prefill below its sparse threshold attends
    /// to (every page), in the store's own ascending order.  Returns the count gathered.
    int gather_page_range(int layer_idx, int first, int count, PagedSelect& out, cudaStream_t s = nullptr);

    // (f) the block-sparse prefill hook: `d_q_block` is [n_tokens][n_q_heads][head_dim] f32 on the device.  Returns
    // the number of page ids written to `d_out_ids` (device, capacity >= top_k) - the block's top-k pages by the
    // aggregate score of the pages in some row's top-k.  Synchronizes (it returns a count).
    int select_pages_for_block(int layer_idx, const float* d_q_block, int n_tokens, int seq_len, int top_k,
                               int32_t* d_out_ids, cudaStream_t s = nullptr);

    /// Dequantize one gathered page (a d_ptrs entry) into f32 K/V buffers of page_values each.
    void dequant_page(uint64_t page_ptr, float* d_k, float* d_v, int64_t n_values, cudaStream_t s = nullptr);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::memory
