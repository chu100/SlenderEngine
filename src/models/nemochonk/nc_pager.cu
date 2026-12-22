// src/models/nemochonk/nc_pager.cu - the 3-tier native expert pager: bank file(s) -> pinned RAM -> VRAM slots.
//
// Dual-drive mode: with a second bank path, even expert ids are read from the first bank (drive 0) and odd expert
// ids from the second bank (drive 1).  Both banks must be full copies of the same bank (same size, same bytes); the
// second bank is validated at open and a missing/wrong-size second bank fails loudly, never falling back silently.
#include "nc_pager.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "slender/platform/direct_file.hpp"

namespace slender::nemochonk {

NcExpertLayout make_expert_layout(const NemochonkConfig& cfg) {
    NcExpertLayout l;
    l.num_experts = cfg.num_experts;
    l.hidden = cfg.expert_hidden_dim;
    l.latent = cfg.expert_latent_dim;
    l.w1_codes_bytes = (uint64_t) l.hidden * (uint64_t) l.latent / 2;
    l.w1_scales_bytes = (uint64_t) l.hidden * (uint64_t) (l.latent / 32);
    l.w2_codes_bytes = (uint64_t) l.latent * (uint64_t) l.hidden / 2;
    l.w2_scales_bytes = (uint64_t) l.latent * (uint64_t) (l.hidden / 32);
    l.record_bytes = l.w1_codes_bytes + l.w1_scales_bytes + l.w2_codes_bytes + l.w2_scales_bytes;
    return l;
}

namespace {

/// Registers a 4K-aligned host buffer with CUDA for pinned I/O.  On failure returns false with an actionable error:
/// the RAM cache message names both budget controls and the 0 / pure-SSD escape hatch; the staging-record message
/// explains that the one-record buffer is always pinned and cannot be turned off.
bool pin_host_region(void* base, size_t bytes, bool ram_cache, std::string& err) {
    const cudaError_t reg = cudaHostRegister(base, bytes, cudaHostRegisterDefault);
    if (reg == cudaSuccess) return true;
    if (ram_cache) {
        err = "NEMOCHONK pager: cudaHostRegister failed for the " + std::to_string(bytes) + "-byte RAM cache (" +
              cudaGetErrorString(reg) + "); lower --ram-cache-gib / SLENDER_NC_RAM_CACHE_GIB (or set it to 0 for pure "
              "SSD streaming) and retry";
    } else {
        err = "NEMOCHONK pager: cudaHostRegister failed for the " + std::to_string(bytes) +
              "-byte pinned staging record (" + cudaGetErrorString(reg) +
              "); the 1-record staging buffer is always pinned, even with --ram-cache-gib 0 / "
              "SLENDER_NC_RAM_CACHE_GIB=0, so free host RAM (close other memory-heavy programs) and retry";
    }
    return false;
}

}  // namespace

/// O(1) Segmented LRU (SLRU) cache with flat direct-mapped key->slot table and in-flight epoch protection.
/// Probation holds 20% of slots (min 1 when capacity >= 2); Protected holds 80%.
struct SlruCache {
    struct Node {
        int prev = -1;
        int next = -1;
        int64_t key = -1;
        int8_t seg = -1;  // -1 = free, 0 = probation, 1 = protected
        uint64_t pin_epoch = 0;
        // Phase 3B.5a: sticky RAM retention.  Sticky nodes are never chosen as eviction victims (not even by the
        // all-pinned fallback while any non-sticky victim exists) and are skipped by lookahead's victim scan.  The
        // flag lives on the slot and is cleared when the slot is reused/replaced by a different key.
        bool sticky = false;
        // Phase 3B.5b: async decode promotion flags.  `pending` (VRAM cache): an H2D copy from RAM is in flight into
        // this slot, so the expert is not yet VRAM-visible and the slot cannot be evicted.  `h2d_pending` (RAM
        // cache): this record is the source of an in-flight promotion H2D (or a possibly-visible VRAM copy), so the
        // slot is not an eviction victim until the copy completes (then cleared by poll_decode_promotions).
        bool pending = false;
        bool h2d_pending = false;
    };
    struct List {
        int head = -1;  // MRU
        int tail = -1;  // LRU
        int size = 0;
    };

    int capacity = 0;
    int protected_cap = 0;
    int free_cursor = 0;
    List prob;
    List prot;
    std::vector<Node> nodes;
    std::vector<int32_t> key_to_slot;

    void reset(int cap, size_t total_keys) {
        capacity = cap;
        protected_cap = (cap <= 2) ? 0 : (int) (((int64_t) cap * 4) / 5);
        free_cursor = 0;
        prob = List{};
        prot = List{};
        nodes.assign((size_t) (cap > 0 ? cap : 0), Node{});
        key_to_slot.assign(total_keys, -1);
    }

    void clear() {
        capacity = 0;
        protected_cap = 0;
        free_cursor = 0;
        prob = List{};
        prot = List{};
        nodes.clear();
        key_to_slot.clear();
    }

    int find(int64_t key) const {
        if (key < 0 || (size_t) key >= key_to_slot.size()) return -1;
        return key_to_slot[(size_t) key];
    }

    void list_remove(List& l, int idx) {
        Node& n = nodes[(size_t) idx];
        if (n.prev != -1) nodes[(size_t) n.prev].next = n.next;
        else l.head = n.next;
        if (n.next != -1) nodes[(size_t) n.next].prev = n.prev;
        else l.tail = n.prev;
        n.prev = -1;
        n.next = -1;
        --l.size;
    }

    void list_push_front(List& l, int idx) {
        Node& n = nodes[(size_t) idx];
        n.prev = -1;
        n.next = l.head;
        if (l.head != -1) nodes[(size_t) l.head].prev = idx;
        else l.tail = idx;
        l.head = idx;
        ++l.size;
    }

    void touch(int slot, uint64_t pin_epoch) {
        Node& n = nodes[(size_t) slot];
        n.pin_epoch = pin_epoch;
        if (n.seg == 1) {
            list_remove(prot, slot);
            list_push_front(prot, slot);
        } else if (n.seg == 0) {
            list_remove(prob, slot);
            if (protected_cap > 0) {
                while (prot.size >= protected_cap && prot.tail != -1) {
                    const int demoted = prot.tail;
                    list_remove(prot, demoted);
                    nodes[(size_t) demoted].seg = 0;
                    list_push_front(prob, demoted);
                }
                n.seg = 1;
                list_push_front(prot, slot);
            } else {
                list_push_front(prob, slot);
            }
        }
    }

    // Allocates a free slot or evicts an LRU victim (preferring probation, skipping slots pinned at `pin_epoch` or
    // at `pin_epoch_keep` when given, sticky slots and in-flight async-promotion slots).  Speculative lookahead pins
    // its slots at the NEXT layer epoch while the current layer's slots stay pinned at the current epoch, so both
    // epochs must be protected from eviction.  With `strict` (3B.5b async promotion) the all-pinned fallback is
    // disabled: the call returns -1 when every slot is protected/pending, so an active layer's selected experts are
    // never evicted to make room for a speculative promotion.
    int acquire(int64_t key, uint64_t pin_epoch, bool& reused, int64_t* evicted_key = nullptr,
                uint64_t pin_epoch_keep = ~0ull, bool strict = false) {
        if (free_cursor < capacity) {
            const int slot = free_cursor++;
            Node& n = nodes[(size_t) slot];
            n.key = key;
            n.seg = 0;
            n.pin_epoch = pin_epoch;
            n.sticky = false;
            n.pending = false;
            n.h2d_pending = false;
            list_push_front(prob, slot);
            key_to_slot[(size_t) key] = slot;
            reused = false;
            if (evicted_key) *evicted_key = -1;
            return slot;
        }
        auto pick_from = [&](List& l) -> int {
            for (int idx = l.tail; idx != -1; idx = nodes[(size_t) idx].prev) {
                if (nodes[(size_t) idx].sticky) continue;   // 3B.5a: retained RAM experts are never evicted
                if (nodes[(size_t) idx].pending || nodes[(size_t) idx].h2d_pending) continue;  // 3B.5b in-flight H2D
                const uint64_t pe = nodes[(size_t) idx].pin_epoch;
                if (pe != pin_epoch && pe != pin_epoch_keep) return idx;
            }
            return -1;
        };
        int victim = pick_from(prob);
        List* from = &prob;
        if (victim == -1) {
            victim = pick_from(prot);
            from = &prot;
        }
        if (victim == -1 && strict) {
            reused = false;
            if (evicted_key) *evicted_key = -1;
            return -1;  // every slot is pinned by the active layer (or in flight); do not steal one
        }
        if (victim == -1) {
            // Fallback if layer top_k > capacity (e.g. tiny synthetic cache).  Non-sticky slots are preferred even
            // when they are pinned at the current epoch; a sticky slot is only evicted if nothing else remains (the
            // quota code keeps enough non-sticky headroom that this cannot happen in normal operation).  In-flight
            // promotion slots are never stolen; if every slot is in flight the call fails with -1.
            auto pick_any = [&](List& l, bool allow_sticky) -> int {
                for (int idx = l.tail; idx != -1; idx = nodes[(size_t) idx].prev) {
                    if (nodes[(size_t) idx].pending || nodes[(size_t) idx].h2d_pending) continue;
                    if (!allow_sticky && nodes[(size_t) idx].sticky) continue;
                    return idx;
                }
                return -1;
            };
            victim = pick_any(prob, false);
            from = &prob;
            if (victim == -1) {
                victim = pick_any(prot, false);
                from = &prot;
            }
            if (victim == -1) {
                victim = pick_any(prob, true);
                from = &prob;
            }
            if (victim == -1) {
                victim = pick_any(prot, true);
                from = &prot;
            }
            if (victim == -1) {
                reused = false;
                if (evicted_key) *evicted_key = -1;
                return -1;
            }
        }
        Node& n = nodes[(size_t) victim];
        if (evicted_key) *evicted_key = n.key;
        list_remove(*from, victim);
        // Only clear the key map when it still points at this slot: with a duplicate key in the RAM cache (possible
        // during the prefill streaming duplicate window and with retained keys seeded to VRAM) another slot may now
        // own the mapping, and clearing it would turn a live cache hit into a false miss.
        if (n.key >= 0 && (size_t) n.key < key_to_slot.size() && key_to_slot[(size_t) n.key] == victim)
            key_to_slot[(size_t) n.key] = -1;
        n.key = key;
        n.seg = 0;
        n.pin_epoch = pin_epoch;
        n.sticky = false;
        n.pending = false;
        n.h2d_pending = false;
        list_push_front(prob, victim);
        key_to_slot[(size_t) key] = victim;
        reused = true;
        return victim;
    }

    // Replaces the key stored in `slot` (which already holds `old_key`) with `new_key` and moves it to probation MRU.
    // Used by exclusive VRAM->RAM demotion swap (O(1), zero list churn / allocation).
    void replace_key(int slot, int64_t new_key, uint64_t pin_epoch) {
        Node& n = nodes[(size_t) slot];
        // Same duplicate-key guard as acquire(): only clear the old key's mapping when this slot owns it.
        if (n.key >= 0 && (size_t) n.key < key_to_slot.size() && key_to_slot[(size_t) n.key] == slot)
            key_to_slot[(size_t) n.key] = -1;
        if (n.seg == 0) list_remove(prob, slot);
        else if (n.seg == 1) list_remove(prot, slot);
        n.key = new_key;
        n.seg = 0;
        n.pin_epoch = pin_epoch;
        n.sticky = false;   // the slot now holds a different key: retention does not carry over
        n.pending = false;
        n.h2d_pending = false;
        list_push_front(prob, slot);
        if (new_key >= 0 && (size_t) new_key < key_to_slot.size()) key_to_slot[(size_t) new_key] = slot;
    }
};

struct NcExpertPager::Impl {
    slender::platform::DirectFile file;     // drive 0: even expert ids
    slender::platform::DirectFile file2;    // drive 1: odd expert ids; opened only when a second bank is configured
    bool dual = false;
    NcExpertLayout layout;
    int num_moe_blocks = 0;
    uint64_t total_records = 0;

    // pinned host cache / staging (page-aligned, registered with CUDA)
    void* ram_base = nullptr;
    size_t ram_bytes = 0;
    int ram_slots = 0;
    int ram_phys_slots = 0;          // ram_slots (+ 1 spare swap slot in exclusive mode)
    int spare_buf_idx = -1;          // physical buffer index of the spare swap slot (exclusive mode)
    std::vector<int> ram_buf_idx;    // SLRU slot -> physical buffer index in ram_base
    bool exclusive = true;           // default ON (SLENDER_NC_INCLUSIVE_CACHE=1 to restore inclusive)
    bool streaming_no_d2h = false;   // skip D2H eviction swaps during wide-chunk prefill streaming
    SlruCache ram_cache;
    void* staging_base = nullptr;

    uint8_t* ram_buf_ptr(int slot) const {
        return static_cast<uint8_t*>(ram_base) + (size_t) ram_buf_idx[(size_t) slot] * (size_t) layout.record_bytes;
    }
    uint8_t* spare_buf_ptr() const {
        return static_cast<uint8_t*>(ram_base) + (size_t) spare_buf_idx * (size_t) layout.record_bytes;
    }

    // hot-VRAM expert cache with O(1) residency map + SLRU eviction
    uint8_t* vram_base = nullptr;
    int vram_slots = 0;
    int full_vram_slots = 0;
    int vram_reserved_slots = 0;  // Phase 3B.5c Task 3: persistent tail reservation (RAM-KV prefill mirror, carved in-block)
    bool vram_borrowed = false;
    SlruCache vram_cache;

    // NC-4: Non-blocking background prefetch tracking (drained before reuse or fetch).
    size_t pending_async0 = 0;
    size_t pending_async1 = 0;
    cudaStream_t copy_st = nullptr;
    cudaEvent_t ev_comp_done = nullptr;
    std::vector<cudaEvent_t> ev_grp;

    // Phase 3B.5b: async decode VRAM promotion state.
    //   - decode_hits: per-(moe_block, expert) decode hit count, reset per request.
    //   - promotions: one entry per in-flight RAM->VRAM H2D copy on copy_st.  The VRAM node is `pending` and the RAM
    //     source node is `h2d_pending` until poll_decode_promotions() sees the event complete (or wait_all syncs it).
    struct Promotion {
        int64_t key = -1;
        int vslot = -1;
        int rslot = -1;
        cudaEvent_t ev = nullptr;
    };
    std::vector<uint16_t> decode_hits;
    std::vector<Promotion> promotions;

    // Marks a completed promotion visible and releases its RAM source slot.
    void finish_promotion(size_t idx) {
        Promotion& p = promotions[idx];
        if (std::getenv("SLENDER_NC_PAGER_TRACE") != nullptr)
            std::fprintf(stderr, "[PROMO] finish key=%lld vslot=%d rslot=%d\n", (long long) p.key, p.vslot, p.rslot);
        if (p.vslot >= 0 && (size_t) p.vslot < vram_cache.nodes.size()) vram_cache.nodes[(size_t) p.vslot].pending = false;
        if (p.rslot >= 0 && (size_t) p.rslot < ram_cache.nodes.size() &&
            ram_cache.nodes[(size_t) p.rslot].key == p.key) {
            ram_cache.nodes[(size_t) p.rslot].h2d_pending = false;
        }
        if (p.ev != nullptr) cudaEventDestroy(p.ev);
        promotions.erase(promotions.begin() + (std::ptrdiff_t) idx);
    }

    void drop_all_promotions() {
        for (Promotion& p : promotions) {
            if (p.vslot >= 0 && (size_t) p.vslot < vram_cache.nodes.size()) vram_cache.nodes[(size_t) p.vslot].pending = false;
            if (p.rslot >= 0 && (size_t) p.rslot < ram_cache.nodes.size() &&
                ram_cache.nodes[(size_t) p.rslot].key == p.key) {
                ram_cache.nodes[(size_t) p.rslot].h2d_pending = false;
            }
            if (p.ev != nullptr) cudaEventDestroy(p.ev);
        }
        promotions.clear();
    }

    // Waits for the in-flight promotion that owns `vslot` and makes it visible (only used by the non-hot fetch path).
    bool wait_pending_slot(int vslot, std::string& err) {
        for (size_t i = 0; i < promotions.size(); ++i) {
            if (promotions[i].vslot != vslot) continue;
            const cudaError_t q = cudaEventSynchronize(promotions[i].ev);
            if (q != cudaSuccess) {
                err = std::string("NEMOCHONK pager: promotion event sync failed: ") + cudaGetErrorString(q);
                return false;
            }
            finish_promotion(i);
            return true;
        }
        if (vslot >= 0 && (size_t) vslot < vram_cache.nodes.size()) vram_cache.nodes[(size_t) vslot].pending = false;
        return true;
    }

    bool drain_file(slender::platform::DirectFile& src, size_t n_expected, std::string& err) {        if (n_expected == 0) return true;
        std::vector<slender::platform::Completion> comps(n_expected);
        size_t got_total = 0;
        while (got_total < n_expected) {
            int got = 0;
            {
                IoWaitTimer wt(this);
                got = src.wait(comps.data(), (int) (n_expected - got_total), -1);
            }
            if (got < 0) {
                err = "NEMOCHONK pager: DirectFile batch wait failed";
                return false;
            }
            for (int j = 0; j < got; ++j) {
                if (!comps[(size_t) j].ok || comps[(size_t) j].bytes != (uint32_t) layout.record_bytes) {
                    err = "NEMOCHONK pager: short or failed DirectFile batch read";
                    return false;
                }
                ++nvme_reads;
            }
            got_total += (size_t) got;
        }
        return true;
    }

    bool drain_async(std::string& err) {
        const size_t p0 = pending_async0;
        const size_t p1 = pending_async1;
        pending_async0 = 0;
        pending_async1 = 0;
        if (p0 > 0 && !drain_file(file, p0, err)) return false;
        if (dual && p1 > 0 && !drain_file(file2, p1, err)) return false;
        return true;
    }

    uint64_t layer_epoch = 1;
    uint64_t nvme_reads = 0;
    uint64_t ram_hits = 0;
    uint64_t vram_hits = 0;
    uint64_t records_fetched = 0;
    const uint8_t* last_host_src = nullptr;
    bool open = false;

    // Phase 3B.5c P9: wall time spent blocked on DirectFile/NVMe waits (IOCP waits and cold-path stream syncs)
    // inside the CPU-expert phase.  Off by default: no clock reads and every counter stays 0 unless the engine
    // enables it (SLENDER_NC_CPU_PROF=1 or SLENDER_NC_DECODE_PROFILE=1).
    bool io_timing = false;
    uint64_t io_wait_ns = 0;
    static uint64_t io_now_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    struct IoWaitTimer {
        Impl* m;
        uint64_t t0;
        explicit IoWaitTimer(Impl* im) : m(im), t0(im->io_timing ? io_now_ns() : 0) {}
        ~IoWaitTimer() {
            if (m->io_timing && t0 != 0) m->io_wait_ns += io_now_ns() - t0;
        }
    };

    /// Reads `record` into `dst`, choosing the drive from `expert`: even expert ids -> first bank (drive 0), odd
    /// expert ids -> second bank (drive 1) when dual-drive is configured.  Both banks share the same layout and
    /// byte offsets, so the offset is identical on either drive.
    bool read_record(uint64_t record, int expert, uint8_t* dst, std::string& err) {
        slender::platform::DirectFile& src = (dual && (expert & 1) != 0) ? file2 : file;
        const uint64_t offset = record * layout.record_bytes;
        if (!src.submit(offset, dst, (uint32_t) layout.record_bytes, 0, err)) return false;
        slender::platform::Completion c;
        while (true) {
            int got = 0;
            {
                IoWaitTimer wt(this);
                got = src.wait(&c, 1, -1);
            }
            if (got > 0) break;
            if (got < 0) {
                err = "NEMOCHONK pager: DirectFile wait failed";
                return false;
            }
        }
        if (!c.ok || c.bytes != (uint32_t) layout.record_bytes) {
            err = "NEMOCHONK pager: short or failed DirectFile read";
            return false;
        }
        ++nvme_reads;
        return true;
    }

    void release() {
        if (copy_st != nullptr) {
            cudaStreamSynchronize(copy_st);  // drain any in-flight promotion H2D before freeing VRAM
        }
        drop_all_promotions();
        decode_hits.clear();
        if (vram_base != nullptr) {
            cudaFree(vram_base);
            vram_base = nullptr;
        }
        if (staging_base != nullptr) {
            cudaHostUnregister(staging_base);
            slender::platform::DirectFile::free_aligned(staging_base);
            staging_base = nullptr;
        }
        if (ram_base != nullptr) {
            cudaHostUnregister(ram_base);
            slender::platform::DirectFile::free_aligned(ram_base);
            ram_base = nullptr;
        }
        ram_slots = 0;
        ram_phys_slots = 0;
        spare_buf_idx = -1;
        ram_buf_idx.clear();
        ram_bytes = 0;
        ram_cache.clear();
        vram_slots = 0;
        full_vram_slots = 0;
        vram_reserved_slots = 0;
        vram_borrowed = false;
        pending_async0 = 0;
        pending_async1 = 0;
        for (cudaEvent_t ev : ev_grp) {
            if (ev != nullptr) cudaEventDestroy(ev);
        }
        ev_grp.clear();
        if (ev_comp_done != nullptr) {
            cudaEventDestroy(ev_comp_done);
            ev_comp_done = nullptr;
        }
        if (copy_st != nullptr) {
            cudaStreamSynchronize(copy_st);
            cudaStreamDestroy(copy_st);
            copy_st = nullptr;
        }
        vram_cache.clear();
        layer_epoch = 1;
        last_host_src = nullptr;
        open = false;
        dual = false;
        file.close();
        file2.close();
    }
};

NcExpertPager::NcExpertPager() = default;
NcExpertPager::~NcExpertPager() {
    if (impl_) impl_->release();
}

bool NcExpertPager::open(const std::string& bank_path, const std::string& bank_path2, const NcExpertLayout& layout,
                         int num_moe_blocks, size_t ram_cache_bytes, int vram_slots, std::string& err) {
    close();
    auto impl = std::make_unique<Impl>();
    // Startup timing trace (SLENDER_NC_PAGER_TRACE=1): where pager open spends its time (bank files, VRAM malloc,
    // RAM allocation, page pinning).
    const auto pt0 = std::chrono::steady_clock::now();
    const bool ptrace = std::getenv("SLENDER_NC_PAGER_TRACE") != nullptr;
    auto pts = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count();
    };
    double pt_bank = 0.0, pt_vram = 0.0, pt_alloc = 0.0, pt_pin = 0.0;
    if (layout.num_experts <= 0 || layout.record_bytes == 0 || layout.record_bytes % 4096 != 0 ||
        layout.record_bytes > 0xFFFFFFFFull) {
        err = "NEMOCHONK pager: invalid expert layout";
        return false;
    }
    if (num_moe_blocks <= 0 || vram_slots <= 0) {
        err = "NEMOCHONK pager: invalid block/slot count";
        return false;
    }
    impl->layout = layout;
    impl->num_moe_blocks = num_moe_blocks;
    impl->total_records = (uint64_t) num_moe_blocks * (uint64_t) layout.num_experts;
    const uint64_t expected = impl->total_records * layout.record_bytes;
    // Both banks are validated BEFORE any device/host allocation so a typo or a partial copy fails fast and cannot
    // be mistaken for an out-of-memory error.  Every failure below names the selected path, the expected size and the
    // flag that selects it; nothing falls back to another file or to a single drive.
    if (!impl->file.open(bank_path, err)) {
        err = "NEMOCHONK pager: primary bank open failed: " + err;
        return false;
    }
    if (impl->file.size() != expected) {
        // Keep the historical "bank size mismatch for <path> (expected N bytes, got M)" wording for the first bank
        // (docs/models/NEMOCHONK.md's troubleshooting section quotes it); NcEngine::open adds the nc_pack_bank hint.
        err = "NEMOCHONK pager: bank size mismatch for " + bank_path + " (expected " + std::to_string(expected) +
              " bytes, got " + std::to_string(impl->file.size()) + ")";
        impl->release();
        return false;
    }
    if (!bank_path2.empty()) {
        // Second drive: the full bank must also live there; odd expert ids are read from file2, even ids from file.
        impl->dual = true;
        if (!impl->file2.open(bank_path2, err)) {
            err = "NEMOCHONK pager: cannot open second bank (--ssd2 / SLENDER_NC_BANK2) at " + bank_path2 +
                  " (expected " + std::to_string(expected) + " bytes; it must be a full copy of the first bank " +
                  bank_path + "): " + err;
            impl->release();
            return false;
        }
        if (impl->file2.size() != expected) {
            err = "NEMOCHONK pager: second bank size mismatch for " + bank_path2 +
                  " (--ssd2 / SLENDER_NC_BANK2): expected " + std::to_string(expected) + " bytes, got " +
                  std::to_string(impl->file2.size()) + " bytes; the second bank must be a full copy of the first bank (" +
                  bank_path + "), not a partial split; copy the bank file to " + bank_path2 +
                  ", or drop --ssd2 / SLENDER_NC_BANK2 to use a single drive";
            impl->release();
            return false;
        }
    }
    pt_bank = pts();
    // Hot-VRAM expert cache.
    impl->vram_slots = vram_slots;
    if ((uint64_t) impl->vram_slots > impl->total_records) impl->vram_slots = (int) impl->total_records;
    impl->full_vram_slots = impl->vram_slots;
    const size_t vram_bytes = (size_t) impl->vram_slots * (size_t) layout.record_bytes;
    const cudaError_t alloc = cudaMalloc(&impl->vram_base, vram_bytes);
    if (alloc != cudaSuccess) {
        err = "NEMOCHONK pager: cudaMalloc failed for " + std::to_string(impl->vram_slots) + " VRAM cache slots (" +
              std::to_string(vram_bytes) + " bytes): " + cudaGetErrorString(alloc) +
              "; lower --vram-slots / SLENDER_NC_VRAM_SLOTS or free VRAM and retry";
        impl->release();
        return false;
    }
    impl->vram_cache.reset(impl->vram_slots, (size_t) impl->total_records);
    pt_vram = pts();
    // Pinned RAM cache (bounded) or a single pinned staging record for pure cold streaming.
    const char* inc_env = std::getenv("SLENDER_NC_INCLUSIVE_CACHE");
    impl->exclusive = !(inc_env != nullptr && inc_env[0] == '1');
    const size_t max_slots = (size_t) impl->total_records;
    size_t want_slots = ram_cache_bytes / (size_t) layout.record_bytes;
    if (want_slots > max_slots) want_slots = max_slots;
    if (impl->exclusive && want_slots >= 2 && (size_t) impl->vram_slots < max_slots) {
        impl->ram_phys_slots = (int) want_slots;
        impl->ram_slots = (int) (want_slots - 1);
        impl->spare_buf_idx = impl->ram_slots;
    } else {
        impl->exclusive = false;
        impl->ram_phys_slots = (int) want_slots;
        impl->ram_slots = (int) want_slots;
        impl->spare_buf_idx = -1;
    }
    if (impl->ram_slots > 0) {
        impl->ram_bytes = (size_t) impl->ram_phys_slots * (size_t) layout.record_bytes;
        void* base = slender::platform::DirectFile::alloc_aligned(impl->ram_bytes);
        if (base == nullptr) {
            err = "NEMOCHONK pager: cannot allocate the " + std::to_string(impl->ram_bytes) +
                  "-byte pinned RAM cache; lower --ram-cache-gib / SLENDER_NC_RAM_CACHE_GIB (or set it to 0 for pure "
                  "SSD streaming) and retry";
            impl->release();
            return false;
        }
        pt_alloc = pts();
        if (!pin_host_region(base, impl->ram_bytes, true, err)) {
            slender::platform::DirectFile::free_aligned(base);
            impl->release();
            return false;
        }
        pt_pin = pts();
        impl->ram_base = base;
        impl->ram_buf_idx.resize((size_t) impl->ram_slots);
        for (int s_i = 0; s_i < impl->ram_slots; ++s_i) impl->ram_buf_idx[(size_t) s_i] = s_i;
        impl->ram_cache.reset(impl->ram_slots, (size_t) impl->total_records);
    } else {
        impl->ram_bytes = (size_t) layout.record_bytes;
        void* base = slender::platform::DirectFile::alloc_aligned(impl->ram_bytes);
        if (base == nullptr) {
            err = "NEMOCHONK pager: cannot allocate the " + std::to_string(impl->ram_bytes) +
                  "-byte pinned staging record";
            impl->release();
            return false;
        }
        if (!pin_host_region(base, impl->ram_bytes, false, err)) {
            slender::platform::DirectFile::free_aligned(base);
            impl->release();
            return false;
        }
        impl->staging_base = base;
    }
    if (ptrace) {
        if (pt_alloc == 0.0) pt_alloc = pt_pin = pt_vram;
        std::fprintf(stderr,
                     "nemochonk: [pager] open %.1f ms: bank %.1f, vram-malloc %.1f, ram-alloc %.1f, pin %.1f, other %.1f "
                     "(ram %.2f GiB, %d slots)\n",
                     pts(), pt_bank, pt_vram - pt_bank, pt_alloc - pt_vram, pt_pin - pt_alloc, pts() - pt_pin,
                     (double) impl->ram_bytes / (1024.0 * 1024.0 * 1024.0), impl->ram_slots);
    }
    impl->open = true;
    // Phase 3B.5b: per-(moe_block, expert) decode hit counts for async VRAM promotion (reset per request).
    impl->decode_hits.assign((size_t) num_moe_blocks * (size_t) layout.num_experts, 0u);
    impl_ = std::move(impl);
    return true;
}

void NcExpertPager::begin_layer() {
    if (impl_) ++impl_->layer_epoch;
}

bool NcExpertPager::prefetch(int moe_block, const int* experts, int count, std::string& err, void* stream) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks) {
        err = "NEMOCHONK pager: expert block out of range";
        return false;
    }
    // Drain any in-flight lookahead prefetch before issuing a layer prefetch.
    if (!m.drain_async(err)) return false;
    // Pure cold streaming (ram_slots == 0) uses a single staging record, so batch prefetch is a no-op.
    if (m.ram_slots <= 0 || experts == nullptr || count <= 0) return true;

    struct Pending {
        slender::platform::DirectFile* src = nullptr;
        uint64_t tag = 0;
        bool done = false;
    };
    std::vector<Pending> pending0;
    std::vector<Pending> pending1;
    pending0.reserve((size_t) count);
    if (m.dual) pending1.reserve((size_t) count);

    bool synced_for_reuse = false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        if (expert < 0 || expert >= m.layout.num_experts) {
            err = "NEMOCHONK pager: expert index out of range";
            return false;
        }
        // Drain any in-flight async lookahead prefetch before reading cache metadata.
    if (!m.drain_async(err)) return false;
    const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
        if (m.vram_cache.find(key) >= 0) continue;  // already in VRAM
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            m.ram_cache.touch(rhit, m.layer_epoch);  // protect against eviction by sibling cold reads
            continue;
        }
        bool ram_reused = false;
        const int rslot = m.ram_cache.acquire(key, m.layer_epoch, ram_reused);
        if (rslot < 0) {
            err = "NEMOCHONK pager: no evictable RAM slot";
            return false;
        }
        if (ram_reused && !synced_for_reuse && s != nullptr) {
            cudaError_t se = cudaSuccess;
            {
                Impl::IoWaitTimer wt(&m);
                se = cudaStreamSynchronize(s);
            }
            if (se != cudaSuccess) {
                err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                return false;
            }
            synced_for_reuse = true;
        }
        uint8_t* dst = m.ram_buf_ptr(rslot);
        slender::platform::DirectFile& src = (m.dual && (expert & 1) != 0) ? m.file2 : m.file;
        const uint64_t offset = (uint64_t) key * m.layout.record_bytes;
        const uint64_t tag = (uint64_t) (i + 1);
        if (!src.submit(offset, dst, (uint32_t) m.layout.record_bytes, tag, err)) return false;
        if (m.dual && (expert & 1) != 0) pending1.push_back(Pending{&src, tag, false});
        else pending0.push_back(Pending{&src, tag, false});
    }

    auto drain = [&](slender::platform::DirectFile& src, size_t n_expected) -> bool {
        if (n_expected == 0) return true;
        std::vector<slender::platform::Completion> comps(n_expected);
        size_t got_total = 0;
        while (got_total < n_expected) {
            int got = 0;
            {
                Impl::IoWaitTimer wt(&m);
                got = src.wait(comps.data(), (int) (n_expected - got_total), -1);
            }
            if (got < 0) {
                err = "NEMOCHONK pager: DirectFile batch wait failed";
                return false;
            }
            for (int j = 0; j < got; ++j) {
                if (!comps[(size_t) j].ok || comps[(size_t) j].bytes != (uint32_t) m.layout.record_bytes) {
                    err = "NEMOCHONK pager: short or failed DirectFile batch read";
                    return false;
                }
                ++m.nvme_reads;
            }
            got_total += (size_t) got;
        }
        return true;
    };
    if (!drain(m.file, pending0.size())) return false;
    if (m.dual && !drain(m.file2, pending1.size())) return false;
    return true;
}

bool NcExpertPager::fetch(int moe_block, int expert, const uint8_t** device_record, std::string& err, void* stream) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks || expert < 0 || expert >= m.layout.num_experts) {
        err = "NEMOCHONK pager: expert index out of range";
        return false;
    }
    // Drain any in-flight async lookahead prefetch before reading cache metadata.
    if (!m.drain_async(err)) return false;
    const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
    const uint64_t record = (uint64_t) key;
    const size_t rec_bytes = (size_t) m.layout.record_bytes;

    // 1. O(1) Hot-VRAM cache hit: zero H2D copy, zero SSD read.
    const int vhit = m.vram_cache.find(key);
    if (vhit >= 0) {
        // 3B.5b: a promotion still in flight is awaited here (this path is never the CPU-expert decode hot path).
        if (m.vram_cache.nodes[(size_t) vhit].pending && !m.wait_pending_slot(vhit, err)) return false;
        m.vram_cache.touch(vhit, m.layer_epoch);
        ++m.vram_hits;
        ++m.records_fetched;
        const int rhit = (m.ram_slots > 0) ? m.ram_cache.find(key) : -1;
        m.last_host_src = (rhit >= 0) ? m.ram_buf_ptr(rhit) : nullptr;
        *device_record = m.vram_base + (size_t) vhit * rec_bytes;
        return true;
    }

    // 2. VRAM miss: acquire a VRAM slot (SLRU eviction, protecting experts pinned in current layer).
    bool vram_reused = false;
    int64_t evicted_vkey = -1;
    const int vslot = m.vram_cache.acquire(key, m.layer_epoch, vram_reused, &evicted_vkey);
    if (vslot < 0) {
        err = "NEMOCHONK pager: no evictable VRAM slot (all slots pinned or in flight)";
        return false;
    }
    uint8_t* dev = m.vram_base + (size_t) vslot * rec_bytes;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* host_src = nullptr;
    if (m.ram_slots > 0) {
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            uint8_t* rptr = m.ram_buf_ptr(rhit);
            ++m.ram_hits;
            if (!m.streaming_no_d2h && m.exclusive && vram_reused && evicted_vkey >= 0 && m.spare_buf_idx >= 0) {
                uint8_t* spare = m.spare_buf_ptr();
                const cudaError_t d2h = cudaMemcpyAsync(spare, dev, rec_bytes, cudaMemcpyDeviceToHost, s);
                if (d2h != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: exclusive D2H demote failed: ") + cudaGetErrorString(d2h);
                    return false;
                }
                const cudaError_t h2d = cudaMemcpyAsync(dev, rptr, rec_bytes, cudaMemcpyHostToDevice, s);
                if (h2d != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: cudaMemcpyAsync failed: ") + cudaGetErrorString(h2d);
                    return false;
                }
                std::swap(m.spare_buf_idx, m.ram_buf_idx[(size_t) rhit]);
                m.ram_cache.replace_key(rhit, evicted_vkey, m.layer_epoch);
                m.last_host_src = rptr;
                ++m.records_fetched;
                *device_record = dev;
                return true;
            }
            m.ram_cache.touch(rhit, m.layer_epoch);
            host_src = rptr;
        } else {
            if (!m.streaming_no_d2h && m.exclusive && vram_reused && evicted_vkey >= 0 && m.spare_buf_idx >= 0) {
                bool ram_reused = false;
                const int victim_rslot = m.ram_cache.acquire(evicted_vkey, m.layer_epoch, ram_reused);
                if (victim_rslot < 0) {
                    err = "NEMOCHONK pager: no evictable RAM slot for demotion";
                    return false;
                }
                if (ram_reused && s != nullptr) {
                    const cudaError_t se = cudaStreamSynchronize(s);
                    if (se != cudaSuccess) {
                        err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                        return false;
                    }
                }
                uint8_t* spare = m.spare_buf_ptr();
                uint8_t* vptr = m.ram_buf_ptr(victim_rslot);
                const cudaError_t d2h = cudaMemcpyAsync(vptr, dev, rec_bytes, cudaMemcpyDeviceToHost, s);
                if (d2h != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: exclusive D2H demote failed: ") + cudaGetErrorString(d2h);
                    return false;
                }
                if (!ram_reused && s != nullptr) {
                    const cudaError_t se = cudaStreamSynchronize(s);
                    if (se != cudaSuccess) {
                        err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                        return false;
                    }
                }
                if (!m.read_record(record, expert, spare, err)) return false;
                const cudaError_t h2d = cudaMemcpyAsync(dev, spare, rec_bytes, cudaMemcpyHostToDevice, s);
                if (h2d != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: cudaMemcpyAsync failed: ") + cudaGetErrorString(h2d);
                    return false;
                }
                m.last_host_src = spare;
                ++m.records_fetched;
                *device_record = dev;
                return true;
            }
            bool ram_reused = false;
            const int rslot = m.ram_cache.acquire(key, m.layer_epoch, ram_reused);
            if (rslot < 0) {
                err = "NEMOCHONK pager: no evictable RAM slot for fetch";
                return false;
            }
            if (ram_reused && s != nullptr) {
                const cudaError_t se = cudaStreamSynchronize(s);
                if (se != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            uint8_t* dst = m.ram_buf_ptr(rslot);
            if (!m.read_record(record, expert, dst, err)) return false;
            host_src = dst;
        }
    } else {
        if (s != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(s);
            if (se != cudaSuccess) {
                err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        if (!m.read_record(record, expert, static_cast<uint8_t*>(m.staging_base), err)) return false;
        host_src = static_cast<const uint8_t*>(m.staging_base);
    }
    const cudaError_t ce = cudaMemcpyAsync(dev, host_src, rec_bytes, cudaMemcpyHostToDevice, s);
    if (ce != cudaSuccess) {
        err = std::string("NEMOCHONK pager: cudaMemcpyAsync failed: ") + cudaGetErrorString(ce);
        return false;
    }
    m.last_host_src = host_src;
    ++m.records_fetched;
    *device_record = dev;
    return true;
}

bool NcExpertPager::is_vram_resident(int moe_block, int expert) const {
    if (!impl_ || !impl_->open) return false;
    if (moe_block < 0 || moe_block >= impl_->num_moe_blocks || expert < 0 || expert >= impl_->layout.num_experts)
        return false;
    const int64_t key = (int64_t) moe_block * impl_->layout.num_experts + expert;
    const int vs = impl_->vram_cache.find(key);
    // 3B.5b: an in-flight promotion is not VRAM-visible yet.
    return vs >= 0 && !impl_->vram_cache.nodes[(size_t) vs].pending;
}

bool NcExpertPager::is_ram_resident(int moe_block, int expert) const {
    if (!impl_ || !impl_->open || impl_->ram_slots <= 0) return false;
    if (moe_block < 0 || moe_block >= impl_->num_moe_blocks || expert < 0 || expert >= impl_->layout.num_experts)
        return false;
    const int64_t key = (int64_t) moe_block * impl_->layout.num_experts + expert;
    return impl_->ram_cache.find(key) >= 0;
}

bool NcExpertPager::fetch_vram_hit(int moe_block, int expert, const uint8_t** device_record, std::string& err) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks || expert < 0 || expert >= m.layout.num_experts) {
        err = "NEMOCHONK pager: expert index out of range";
        return false;
    }
    const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
    const int vhit = m.vram_cache.find(key);
    // 3B.5b: a promotion whose copy event has not been observed complete is invisible (the expert is still served
    // from its RAM copy by the CPU-expert path).
    if (vhit < 0 || m.vram_cache.nodes[(size_t) vhit].pending) return false;
    m.vram_cache.touch(vhit, m.layer_epoch);
    ++m.vram_hits;
    ++m.records_fetched;
    *device_record = m.vram_base + (size_t) vhit * (size_t) m.layout.record_bytes;
    return true;
}

bool NcExpertPager::fetch_host(int moe_block, int expert, const uint8_t** host_record, std::string& err, void* stream) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks || expert < 0 || expert >= m.layout.num_experts) {
        err = "NEMOCHONK pager: expert index out of range";
        return false;
    }
    if (!m.drain_async(err)) return false;
    const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
    const int rhit = m.ram_cache.find(key);
    if (rhit >= 0) {
        m.ram_cache.touch(rhit, m.layer_epoch);
        ++m.ram_hits;
        ++m.records_fetched;
        *host_record = m.ram_buf_ptr(rhit);
        return true;
    }
    if (m.ram_slots <= 0) {
        err = "NEMOCHONK pager: fetch_host requires a pinned RAM cache (--ram-cache-gib > 0)";
        return false;
    }
    if (m.vram_cache.find(key) >= 0) {
        err = "NEMOCHONK pager: fetch_host called for a VRAM-resident expert (exclusive cache has no RAM copy)";
        return false;
    }
    bool ram_reused = false;
    const int rslot = m.ram_cache.acquire(key, m.layer_epoch, ram_reused);
    if (rslot < 0) {
        err = "NEMOCHONK pager: no evictable RAM slot for fetch_host";
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (ram_reused && s != nullptr) {
        cudaError_t se = cudaSuccess;
        {
            Impl::IoWaitTimer wt(&m);
            se = cudaStreamSynchronize(s);
        }
        if (se != cudaSuccess) {
            err = std::string("NEMOCHONK pager: cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
            return false;
        }
    }
    uint8_t* dst = m.ram_buf_ptr(rslot);
    if (!m.read_record((uint64_t) key, expert, dst, err)) return false;
    ++m.ram_hits;
    ++m.records_fetched;
    *host_record = dst;
    return true;
}

const uint8_t* NcExpertPager::last_host_record() const { return impl_ ? impl_->last_host_src : nullptr; }

bool NcExpertPager::borrow_tail_vram(size_t min_bytes, uint8_t** out_ptr, size_t* out_bytes, std::string& err,
                                     void* stream) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (m.vram_borrowed) {
        err = "NEMOCHONK pager: VRAM tail already borrowed";
        return false;
    }
    if (!m.drain_async(err)) return false;
    const size_t rec_b = (size_t) m.layout.record_bytes;
    const size_t borrow_slots = (min_bytes + rec_b - 1) / rec_b;
    // Phase 3B.5c Task 3: a persistent tail reservation (RAM-KV prefill mirror) sits above the usable/borrowed region;
    // the borrowed arena is carved below it, so it can never overwrite the reserved mirror.
    const int keep_slots = m.full_vram_slots - m.vram_reserved_slots - (int) borrow_slots;
    if (borrow_slots == 0 || keep_slots < 16) {
        return false;  // not enough spare VRAM cache slots to borrow safely
    }
    if (stream != nullptr) {
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("NEMOCHONK pager: borrow sync failed: ") + cudaGetErrorString(se);
            return false;
        }
    }
    m.vram_slots = keep_slots;
    m.vram_borrowed = true;
    m.vram_cache.reset(keep_slots, (size_t) m.total_records);
    *out_ptr = m.vram_base + (size_t) keep_slots * rec_b;
    if (out_bytes) *out_bytes = borrow_slots * rec_b;
    return true;
}

void NcExpertPager::restore_tail_vram() {
    if (!impl_ || !impl_->open || !impl_->vram_borrowed) return;
    Impl& m = *impl_;
    m.vram_slots = m.full_vram_slots - m.vram_reserved_slots;
    m.vram_borrowed = false;
    m.vram_cache.reset(m.vram_slots, (size_t) m.total_records);
}

bool NcExpertPager::reserve_tail_vram(size_t want_bytes, uint8_t** out_ptr, size_t* out_slots, size_t* out_bytes,
                                      std::string& err) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (m.vram_reserved_slots != 0) {
        err = "NEMOCHONK pager: VRAM tail already reserved";
        return false;
    }
    if (m.vram_borrowed) {
        err = "NEMOCHONK pager: cannot reserve the VRAM tail while it is borrowed";
        return false;
    }
    if (want_bytes == 0) {
        if (out_ptr) *out_ptr = nullptr;
        if (out_slots) *out_slots = 0;
        if (out_bytes) *out_bytes = 0;
        return true;
    }
    const size_t rec_b = (size_t) m.layout.record_bytes;
    if (rec_b == 0) {
        err = "NEMOCHONK pager: invalid record size for VRAM tail reservation";
        return false;
    }
    const int reserved = (int) ((want_bytes + rec_b - 1) / rec_b);
    if (reserved <= 0 || reserved > m.full_vram_slots - 16) {
        err = "NEMOCHONK pager: VRAM tail reservation of " + std::to_string(reserved) + " slots leaves fewer than 16 usable slots (" +
              std::to_string(m.full_vram_slots) + " total)";
        return false;
    }
    if (!m.drain_async(err)) return false;
    m.vram_reserved_slots = reserved;
    m.vram_slots = m.full_vram_slots - reserved;
    m.vram_cache.reset(m.vram_slots, (size_t) m.total_records);
    if (out_ptr) *out_ptr = m.vram_base + (size_t) m.vram_slots * rec_b;
    if (out_slots) *out_slots = (size_t) reserved;
    if (out_bytes) *out_bytes = (size_t) reserved * rec_b;
    return true;
}

void NcExpertPager::release_tail_reservation() {
    if (!impl_ || !impl_->open) return;
    Impl& m = *impl_;
    if (m.vram_reserved_slots == 0) return;
    m.vram_reserved_slots = 0;
    if (!m.vram_borrowed) {
        m.vram_slots = m.full_vram_slots;
        m.vram_cache.reset(m.full_vram_slots, (size_t) m.total_records);
    }
}

int NcExpertPager::reserved_tail_slots() const { return (impl_ && impl_->open) ? impl_->vram_reserved_slots : 0; }

void NcExpertPager::set_streaming_no_d2h(bool enable) {
    if (impl_) impl_->streaming_no_d2h = enable;
}

bool NcExpertPager::submit_prefetch_async(int moe_block, const int* experts, int count, std::string& err,
                                          void* stream) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks) {
        err = "NEMOCHONK pager: async prefetch block out of range";
        return false;
    }
    if (!m.drain_async(err)) return false;
    if (m.ram_slots <= 0 || experts == nullptr || count <= 0) return true;
    bool synced_for_reuse = false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        if (expert < 0 || expert >= m.layout.num_experts) continue;
        const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
        if (m.vram_cache.find(key) >= 0) continue;
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            m.ram_cache.touch(rhit, m.layer_epoch + 1);
            continue;
        }
        bool ram_reused = false;
        const int rslot = m.ram_cache.acquire(key, m.layer_epoch + 1, ram_reused);
        if (rslot < 0) break;  // every RAM slot is pinned / in flight: skip the rest
        if (ram_reused && !synced_for_reuse) {
            if (m.copy_st != nullptr) {
                cudaError_t cse = cudaSuccess;
                {
                    Impl::IoWaitTimer wt(&m);
                    cse = cudaStreamSynchronize(m.copy_st);
                }
                if (cse != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: copy_stream sync failed: ") + cudaGetErrorString(cse);
                    return false;
                }
            }
            if (s != nullptr) {
                cudaError_t se = cudaSuccess;
                {
                    Impl::IoWaitTimer wt(&m);
                    se = cudaStreamSynchronize(s);
                }
                if (se != cudaSuccess) {
                    err = std::string("NEMOCHONK pager: async prefetch sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            synced_for_reuse = true;
        }
        uint8_t* dst = m.ram_buf_ptr(rslot);
        slender::platform::DirectFile& src = (m.dual && (expert & 1) != 0) ? m.file2 : m.file;
        const uint64_t offset = (uint64_t) key * m.layout.record_bytes;
        const uint64_t tag = (uint64_t) (i + 1);
        if (!src.submit(offset, dst, (uint32_t) m.layout.record_bytes, tag, err)) return false;
        if (m.dual && (expert & 1) != 0) ++m.pending_async1;
        else ++m.pending_async0;
    }
    return true;
}

bool NcExpertPager::wait_prefetch_async(std::string& err) {
    if (!impl_ || !impl_->open) return true;
    return impl_->drain_async(err);
}

bool NcExpertPager::submit_cold_async(int moe_block, const int* experts, int count, std::string& err) {
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks) {
        err = "NEMOCHONK pager: cold prefetch block out of range";
        return false;
    }
    // A prior async batch (the previous layer's lookahead) must complete before new tags/counts are mixed in; this
    // is the same drain the old blocking prefetch did and counts as NVMe wait in P9.
    if (!m.drain_async(err)) return false;
    if (m.ram_slots <= 0 || experts == nullptr || count <= 0) return true;
    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        if (expert < 0 || expert >= m.layout.num_experts) {
            err = "NEMOCHONK pager: expert index out of range";
            return false;
        }
        const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
        if (m.vram_cache.find(key) >= 0) continue;
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            m.ram_cache.touch(rhit, m.layer_epoch);  // protect against eviction by sibling cold reads
            continue;
        }
        bool ram_reused = false;
        // Exact current-layer read: pin at the current layer epoch (the old prefetch's pin), so note_decode_layer's
        // strict promotion victim scan and this layer's other reads never evict it before the cold wave consumes it.
        const int rslot = m.ram_cache.acquire(key, m.layer_epoch, ram_reused);
        if (rslot < 0) {
            err = "NEMOCHONK pager: no evictable RAM slot";
            return false;
        }
        (void) ram_reused;
        uint8_t* dst = m.ram_buf_ptr(rslot);
        slender::platform::DirectFile& src = (m.dual && (expert & 1) != 0) ? m.file2 : m.file;
        const uint64_t offset = (uint64_t) key * m.layout.record_bytes;
        const uint64_t tag = (uint64_t) (i + 1);
        if (!src.submit(offset, dst, (uint32_t) m.layout.record_bytes, tag, err)) return false;
        if (m.dual && (expert & 1) != 0) ++m.pending_async1;
        else ++m.pending_async0;
    }
    return true;
}

bool NcExpertPager::submit_lookahead_async(int moe_block, const int* experts, int count, std::string& err,
                                           uint8_t* out_cold) {
    if (out_cold != nullptr && count > 0) std::memset(out_cold, 0, (size_t) count);
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (moe_block < 0 || moe_block >= m.num_moe_blocks) {
        err = "NEMOCHONK pager: lookahead prefetch block out of range";
        return false;
    }
    // One async batch at a time: skipping is always safe (the next layer's exact prefetch reads whatever is missing).
    if (m.pending_async0 > 0 || m.pending_async1 > 0) return true;
    if (m.ram_slots <= 0 || experts == nullptr || count <= 0) return true;
    for (int i = 0; i < count; ++i) {
        const int expert = experts[i];
        if (expert < 0 || expert >= m.layout.num_experts) continue;
        const int64_t key = (int64_t) moe_block * m.layout.num_experts + expert;
        if (m.vram_cache.find(key) >= 0) continue;
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            m.ram_cache.touch(rhit, m.layer_epoch + 1);
            continue;
        }
        // Speculative fill: never wait/sync.  Use a free slot, or evict a slot that is NOT pinned by the current
        // layer (older epochs are already consumed by the host CPU path and have no in-flight GPU consumer here).
        // If every slot is pinned by the current layer, skip this expert (and the rest) instead of stealing work.
        if (m.ram_cache.free_cursor >= m.ram_cache.capacity) {
            bool has_victim = false;
            for (const SlruCache::Node& n : m.ram_cache.nodes) {
                // 3B.5a: retained (sticky) RAM experts are never victims, so they never count as a free victim here.
                // 3B.5b: RAM slots feeding an in-flight promotion H2D are not victims either.
                if (n.seg >= 0 && !n.sticky && !n.h2d_pending && n.pin_epoch != m.layer_epoch &&
                    n.pin_epoch != m.layer_epoch + 1) {
                    has_victim = true;
                    break;
                }
            }
            if (!has_victim) break;
        }
        bool ram_reused = false;
        // Pin the speculative record at the TARGET layer epoch, keeping the current layer's slots protected too, so the
        // next layer's exact prefetch finds (and re-pins) the predicted experts before any eviction can touch them.
        const int rslot = m.ram_cache.acquire(key, m.layer_epoch + 1, ram_reused, nullptr, m.layer_epoch);
        if (rslot < 0) break;  // every RAM slot is pinned / in flight: skip the rest
        (void) ram_reused;
        uint8_t* dst = m.ram_buf_ptr(rslot);
        slender::platform::DirectFile& src = (m.dual && (expert & 1) != 0) ? m.file2 : m.file;
        const uint64_t offset = (uint64_t) key * m.layout.record_bytes;
        const uint64_t tag = (uint64_t) (i + 1);
        if (!src.submit(offset, dst, (uint32_t) m.layout.record_bytes, tag, err)) return false;
        if (m.dual && (expert & 1) != 0) ++m.pending_async1;
        else ++m.pending_async0;
        if (out_cold != nullptr) out_cold[i] = 1;
    }
    return true;
}

void* NcExpertPager::copy_stream() {
    if (!impl_ || !impl_->open) return nullptr;
    if (impl_->copy_st == nullptr) {
        if (cudaStreamCreateWithFlags(&impl_->copy_st, cudaStreamNonBlocking) != cudaSuccess) {
            impl_->copy_st = nullptr;
        }
    }
    return impl_->copy_st;
}

bool NcExpertPager::copy_wait_compute(void* compute_stream, std::string& err) {
    if (!impl_ || !impl_->open || impl_->copy_st == nullptr) return true;
    if (impl_->ev_comp_done == nullptr) {
        if (cudaEventCreateWithFlags(&impl_->ev_comp_done, cudaEventDisableTiming) != cudaSuccess) {
            err = "NEMOCHONK pager: cudaEventCreate(ev_comp_done) failed";
            return false;
        }
    }
    const cudaError_t r = cudaEventRecord(impl_->ev_comp_done, static_cast<cudaStream_t>(compute_stream));
    if (r != cudaSuccess) {
        err = std::string("NEMOCHONK pager: ev_comp_done record failed: ") + cudaGetErrorString(r);
        return false;
    }
    const cudaError_t w = cudaStreamWaitEvent(impl_->copy_st, impl_->ev_comp_done, 0);
    if (w != cudaSuccess) {
        err = std::string("NEMOCHONK pager: copy_stream wait failed: ") + cudaGetErrorString(w);
        return false;
    }
    return true;
}

bool NcExpertPager::record_copy_event(int idx, std::string& err) {
    if (!impl_ || !impl_->open || impl_->copy_st == nullptr || idx < 0) return true;
    while ((int) impl_->ev_grp.size() <= idx) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "NEMOCHONK pager: cudaEventCreate(ev_grp) failed";
            return false;
        }
        impl_->ev_grp.push_back(ev);
    }
    const cudaError_t r = cudaEventRecord(impl_->ev_grp[(size_t) idx], impl_->copy_st);
    if (r != cudaSuccess) {
        err = std::string("NEMOCHONK pager: ev_grp record failed: ") + cudaGetErrorString(r);
        return false;
    }
    return true;
}

bool NcExpertPager::wait_copy_event(int idx, void* compute_stream, std::string& err) {
    if (!impl_ || !impl_->open || idx < 0 || idx >= (int) impl_->ev_grp.size()) return true;
    const cudaError_t w =
        cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream), impl_->ev_grp[(size_t) idx], 0);
    if (w != cudaSuccess) {
        err = std::string("NEMOCHONK pager: compute_stream wait(ev_grp) failed: ") + cudaGetErrorString(w);
        return false;
    }
    return true;
}

bool NcExpertPager::record_compute_done(void* compute_stream, std::string& err) {
    if (!impl_ || !impl_->open) return true;
    if (impl_->ev_comp_done == nullptr) {
        if (cudaEventCreateWithFlags(&impl_->ev_comp_done, cudaEventDisableTiming) != cudaSuccess) {
            err = "NEMOCHONK pager: cudaEventCreate(ev_comp_done) failed";
            return false;
        }
    }
    const cudaError_t r = cudaEventRecord(impl_->ev_comp_done, static_cast<cudaStream_t>(compute_stream));
    if (r != cudaSuccess) {
        err = std::string("NEMOCHONK pager: ev_comp_done record failed: ") + cudaGetErrorString(r);
        return false;
    }
    return true;
}

// ============================================================================
// Phase 3B.5a: prefill-guided sticky RAM retention + bulk VRAM seeding
// ============================================================================

bool NcExpertPager::pin_ram_retained(const int* moe_blocks, const int* experts, int count, bool load_missing,
                                     int* out_resident, std::string& err) {
    if (out_resident) *out_resident = 0;
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (count <= 0) return true;
    if (m.ram_slots <= 0) {
        err = "NEMOCHONK pager: RAM retention requires a pinned RAM cache (--ram-cache-gib > 0)";
        return false;
    }
    if (moe_blocks == nullptr || experts == nullptr) {
        err = "NEMOCHONK pager: RAM retention null key list";
        return false;
    }
    if (!m.drain_async(err)) return false;
    int resident = 0;
    for (int i = 0; i < count; ++i) {
        const int mb = moe_blocks[i];
        const int e = experts[i];
        if (mb < 0 || mb >= m.num_moe_blocks || e < 0 || e >= m.layout.num_experts) {
            err = "NEMOCHONK pager: RAM retention expert index out of range";
            return false;
        }
        const int64_t key = (int64_t) mb * m.layout.num_experts + e;
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            m.ram_cache.nodes[(size_t) rhit].sticky = true;
            ++resident;
            continue;
        }
        if (!load_missing) continue;
        // Caller contract: no in-flight GPU H2D is reading from RAM here (the engine calls this after the prefill
        // stream sync, before decode starts), so a reused RAM slot needs no stream sync.
        bool reused = false;
        const int rslot = m.ram_cache.acquire(key, m.layer_epoch, reused, nullptr);
        if (rslot < 0) continue;
        (void) reused;
        if (!m.read_record((uint64_t) key, e, m.ram_buf_ptr(rslot), err)) return false;
        m.ram_cache.nodes[(size_t) rslot].sticky = true;
        ++resident;
    }
    if (out_resident) *out_resident = resident;
    return true;
}

void NcExpertPager::clear_ram_retained() {
    if (!impl_ || !impl_->open) return;
    for (SlruCache::Node& n : impl_->ram_cache.nodes) n.sticky = false;
}

bool NcExpertPager::seed_vram_from_ram(const int* moe_blocks, const int* experts, int count, std::string& err,
                                       void* stream, uint64_t* out_h2d_bytes, int* out_from_ram,
                                       int* out_from_ssd, bool read_missing) {
    if (out_h2d_bytes) *out_h2d_bytes = 0;
    if (out_from_ram) *out_from_ram = 0;
    if (out_from_ssd) *out_from_ssd = 0;
    if (!impl_ || !impl_->open) {
        err = "NEMOCHONK pager: not open";
        return false;
    }
    Impl& m = *impl_;
    if (count <= 0) return true;
    if (m.vram_borrowed) {
        err = "NEMOCHONK pager: seed_vram_from_ram while the VRAM tail is borrowed";
        return false;
    }
    if (m.ram_slots <= 0) {
        err = "NEMOCHONK pager: seed_vram_from_ram requires a pinned RAM cache";
        return false;
    }
    if (stream == nullptr) {
        err = "NEMOCHONK pager: seed_vram_from_ram requires a CUDA stream";
        return false;
    }
    if (moe_blocks == nullptr || experts == nullptr) {
        err = "NEMOCHONK pager: seed_vram_from_ram null key list";
        return false;
    }
    if (!m.drain_async(err)) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t rec_b = (size_t) m.layout.record_bytes;
    // 3B.5b: no in-flight promotion may survive into a fresh VRAM seed.
    if (!m.promotions.empty()) {
        if (m.copy_st != nullptr) cudaStreamSynchronize(m.copy_st);
        m.drop_all_promotions();
    }
    // Fresh VRAM cache at the current usable capacity (full slots, or full - reserved tail while the RAM-KV prefill
    // mirror occupies the top of the slot block).  Keys are inserted in REVERSE plan order (worst-ranked first,
    // best-ranked last) so the fresh SLRU list has the best-ranked seed at its MRU head and the lowest-ranked seed at
    // its LRU tail: a later LRU eviction (GPU-expert fetch, or a 3B.5b async promotion choosing a cold victim) drops
    // the lowest-ranked seeds first.  (Inserting in plan order put the best seed at the LRU tail instead.)
    m.vram_cache.reset(m.vram_slots, (size_t) m.total_records);
    int from_ram = 0;
    int from_ssd = 0;
    uint64_t h2d_bytes = 0;
    const int n = count;  // slot assignment is sequential over actually-seeded keys; never exceeds the usable slots
    int used_slots = 0;
    for (int i = n - 1; i >= 0; --i) {
        if (used_slots >= m.vram_slots) break;
        const int mb = moe_blocks[i];
        const int e = experts[i];
        if (mb < 0 || mb >= m.num_moe_blocks || e < 0 || e >= m.layout.num_experts) {
            err = "NEMOCHONK pager: seed expert index out of range";
            return false;
        }
        const int64_t key = (int64_t) mb * m.layout.num_experts + e;
        const uint8_t* src = nullptr;
        const int rhit = m.ram_cache.find(key);
        if (rhit >= 0) {
            m.ram_cache.touch(rhit, m.layer_epoch);
            // The seeded key now lives in VRAM (the hot path serves it from there); its RAM copy is no longer
            // "retained": release the sticky flag so the LRU can give the slot back to the streaming/lookahead
            // working set.  Keeping VRAM-seeded keys sticky would pin ~40% of the 10 GiB RAM cache to records the
            // decode path never reads from RAM (measured: 2548 sticky slots left only 663 streaming slots and
            // made decode NVMe-bound).
            m.ram_cache.nodes[(size_t) rhit].sticky = false;
            src = m.ram_buf_ptr(rhit);
            ++from_ram;
        } else {
            // 3B.5b: short/medium prompts must never pull cold SSD reads during seeding: only RAM-resident keys
            // are seeded (the plan's touched-expert set is already bounded by unique prompt experts).
            if (!read_missing) continue;
            bool reused = false;
            const int rslot = m.ram_cache.acquire(key, m.layer_epoch, reused, nullptr);
            if (rslot < 0) continue;
            (void) reused;
            if (!m.read_record((uint64_t) key, e, m.ram_buf_ptr(rslot), err)) return false;
            src = m.ram_buf_ptr(rslot);
            ++from_ssd;
        }
        bool vreused = false;
        const int vslot = m.vram_cache.acquire(key, m.layer_epoch, vreused, nullptr);
        if (vslot < 0) break;
        if (vreused) {
            err = "NEMOCHONK pager: seed_vram_from_ram internal VRAM slot reuse";
            return false;
        }
        const cudaError_t ce =
            cudaMemcpyAsync(m.vram_base + (size_t) vslot * rec_b, src, rec_b, cudaMemcpyHostToDevice, s);
        if (ce != cudaSuccess) {
            err = std::string("NEMOCHONK pager: seed H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        h2d_bytes += (uint64_t) rec_b;
        ++used_slots;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = "NEMOCHONK pager: seed H2D sync failed";
        return false;
    }
    if (out_h2d_bytes) *out_h2d_bytes = h2d_bytes;
    if (out_from_ram) *out_from_ram = from_ram;
    if (out_from_ssd) *out_from_ssd = from_ssd;
    return true;
}

// ============================================================================
// Phase 3B.5b: rate-limited async decode VRAM promotion from pinned RAM
// ============================================================================

bool NcExpertPager::note_decode_layer(int moe_block, const int* experts, int count, int min_hits, int* budget,
                                      int* out_promoted, std::string& err) {
    if (out_promoted) *out_promoted = 0;
    if (!impl_ || !impl_->open) return true;
    Impl& m = *impl_;
    if (m.ram_slots <= 0 || moe_block < 0 || moe_block >= m.num_moe_blocks || experts == nullptr || count <= 0)
        return true;
    if (min_hits < 1) min_hits = 1;
    const size_t rec_b = (size_t) m.layout.record_bytes;
    int promoted = 0;
    for (int i = 0; i < count; ++i) {
        const int e = experts[i];
        if (e < 0 || e >= m.layout.num_experts) continue;
        const int64_t key = (int64_t) moe_block * m.layout.num_experts + e;
        const int vs = m.vram_cache.find(key);
        if (vs >= 0) {
            // Pin the active layer's VRAM-resident selected experts (defensive: fetch_vram_hit already touched them);
            // a pending promotion is already protected by its slot's pending flag.
            if (!m.vram_cache.nodes[(size_t) vs].pending) m.vram_cache.touch(vs, m.layer_epoch);
            continue;
        }
        const int rh = m.ram_cache.find(key);
        if (rh < 0) continue;  // not RAM-resident: nothing to promote from (never read SSD here)
        const size_t hi = (size_t) key;
        if (hi >= m.decode_hits.size()) continue;
        if (m.decode_hits[hi] < 0xFFFFu) ++m.decode_hits[hi];
        if ((int) m.decode_hits[hi] < min_hits) continue;
        if (budget != nullptr && *budget <= 0) continue;
        // Strict victim: a free slot or a slot that is neither sticky, in flight, nor pinned at the current layer
        // epoch (the active layer's selected VRAM experts).  It never falls back to stealing an active expert.
        bool reused = false;
        int64_t ev_key = -1;
        const int vslot = m.vram_cache.acquire(key, m.layer_epoch, reused, &ev_key, m.layer_epoch, /*strict=*/true);
        if (vslot < 0) break;  // every slot is pinned by the active layer / in flight: skip the rest of this layer
        if (m.copy_st == nullptr) {
            if (cudaStreamCreateWithFlags(&m.copy_st, cudaStreamNonBlocking) != cudaSuccess) {
                err = "NEMOCHONK pager: promotion copy_stream create failed";
                return false;
            }
        }
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "NEMOCHONK pager: promotion event create failed";
            return false;
        }
        uint8_t* src = m.ram_buf_ptr(rh);
        uint8_t* dst = m.vram_base + (size_t) vslot * rec_b;
        cudaError_t ce = cudaMemcpyAsync(dst, src, rec_b, cudaMemcpyHostToDevice, m.copy_st);
        if (ce == cudaSuccess) ce = cudaEventRecord(ev, m.copy_st);
        if (ce != cudaSuccess) {
            cudaEventDestroy(ev);
            err = std::string("NEMOCHONK pager: promotion H2D enqueue failed: ") + cudaGetErrorString(ce);
            return false;
        }
        m.vram_cache.nodes[(size_t) vslot].pending = true;  // invisible to fetch_vram_hit until polled complete
        m.ram_cache.nodes[(size_t) rh].h2d_pending = true;  // RAM source protected until the copy completes
        m.promotions.push_back(Impl::Promotion{key, vslot, rh, ev});
        if (std::getenv("SLENDER_NC_PAGER_TRACE") != nullptr)
            std::fprintf(stderr, "[PROMO] enqueue key=%lld vslot=%d rslot=%d (budget_after=%d)\n", (long long) key, vslot,
                         rh, budget != nullptr ? *budget : -1);
        ++promoted;
        if (budget != nullptr) --(*budget);
    }
    if (out_promoted) *out_promoted = promoted;
    return true;
}

bool NcExpertPager::poll_decode_promotions(bool wait_all, std::string& err) {
    if (!impl_ || !impl_->open) return true;
    Impl& m = *impl_;
    size_t i = 0;
    while (i < m.promotions.size()) {
        const cudaError_t q =
            wait_all ? cudaEventSynchronize(m.promotions[i].ev) : cudaEventQuery(m.promotions[i].ev);
        if (q == cudaSuccess) {
            m.finish_promotion(i);  // erase shifts the next entry into i
        } else if (!wait_all && q == cudaErrorNotReady) {
            ++i;
        } else {
            err = std::string("NEMOCHONK pager: promotion event query failed: ") + cudaGetErrorString(q);
            return false;
        }
    }
    return true;
}

bool NcExpertPager::reset_decode_promotions(std::string& err) {
    if (!impl_ || !impl_->open) return true;
    Impl& m = *impl_;
    if (!m.promotions.empty() && !poll_decode_promotions(/*wait_all=*/true, err)) return false;
    std::fill(m.decode_hits.begin(), m.decode_hits.end(), 0u);
    return true;
}

size_t NcExpertPager::pending_promotions() const { return impl_ ? impl_->promotions.size() : 0; }

void NcExpertPager::close() {
    if (impl_) {
        impl_->release();
        impl_.reset();
    }
}

bool NcExpertPager::is_open() const { return impl_ && impl_->open; }
const NcExpertLayout& NcExpertPager::layout() const {
    static const NcExpertLayout kEmpty;
    return impl_ ? impl_->layout : kEmpty;
}
int NcExpertPager::vram_slots() const { return impl_ ? impl_->vram_slots : 0; }
size_t NcExpertPager::ram_slots() const { return impl_ ? (size_t) impl_->ram_slots : 0; }
bool NcExpertPager::all_vram_resident() const {
    return impl_ && impl_->open && !impl_->vram_borrowed &&
           (uint64_t) impl_->vram_slots >= impl_->total_records && impl_->total_records > 0;
}
uint8_t* NcExpertPager::vram_base_ptr() const {
    return (impl_ && impl_->open) ? impl_->vram_base : nullptr;
}
bool NcExpertPager::preload_all_to_vram(std::string& err, void* stream) {
    if (!all_vram_resident()) return true;
    Impl& m = *impl_;
    if (!m.drain_async(err)) return false;
    const size_t rec_b = (size_t) m.layout.record_bytes;
    uint8_t* hbuf = static_cast<uint8_t*>(m.staging_base != nullptr ? m.staging_base : m.ram_base);
    if (hbuf == nullptr) {
        err = "NEMOCHONK pager: preload_all_to_vram missing staging buffer";
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    // Deterministic slot mapping: slot == record index (moe_block * num_experts + expert).
    m.vram_cache.reset(m.vram_slots, (size_t) m.total_records);
    for (int mb = 0; mb < m.num_moe_blocks; ++mb) {
        for (int e = 0; e < m.layout.num_experts; ++e) {
            const uint64_t rec = (uint64_t) mb * (uint64_t) m.layout.num_experts + (uint64_t) e;
            if (!m.read_record(rec, e, hbuf, err)) return false;
            const cudaError_t ce = cudaMemcpyAsync(m.vram_base + rec * rec_b, hbuf, rec_b,
                                                   cudaMemcpyHostToDevice, s);
            if (ce != cudaSuccess) {
                err = std::string("NEMOCHONK pager: preload_all_to_vram H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                err = "NEMOCHONK pager: preload_all_to_vram sync failed";
                return false;
            }
            m.vram_cache.key_to_slot[(size_t) rec] = (int32_t) rec;
        }
    }
    return true;
}
uint64_t NcExpertPager::nvme_reads() const { return impl_ ? impl_->nvme_reads : 0; }
void NcExpertPager::set_io_timing(bool enable) {
    if (impl_) impl_->io_timing = enable;
}
uint64_t NcExpertPager::io_wait_ns() const { return impl_ ? impl_->io_wait_ns : 0; }
uint64_t NcExpertPager::ram_hits() const { return impl_ ? impl_->ram_hits : 0; }
uint64_t NcExpertPager::vram_hits() const { return impl_ ? impl_->vram_hits : 0; }
uint64_t NcExpertPager::records_fetched() const { return impl_ ? impl_->records_fetched : 0; }

}  // namespace slender::nemochonk
