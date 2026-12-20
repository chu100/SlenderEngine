// MR-7c P8 Step 4 + Queue 3 (Tasks 3.3, 3.6, 3.8):
// Per-expert hot/cold VRAM cache + Prompt Loan + Prompt-Arena Lending + ExactMoE Wave/LRU Bulk-DMA Resolver.

#include "ink2_expert_cache.hpp"
#include "ink2_kernels.hpp"
#include "memory/detail.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace slender::ink2gpu {

bool ExpertCache::open(const ResidencyMap& res, void* stream) {
    close();
    res_ = &res;
    layers_.resize((size_t) NPHYS);
    managed_phys_.clear();
    total_managed_experts_ = 0;
    expert_bytes_ = res.nvfp4_expert_bytes();
    pool_cap_ = res.pool_slots();
    loan_allowed_ = [] {
        const char* e = std::getenv("SLENDER_INK2_NO_PROMPT_LOAN");
        return !(e != nullptr && e[0] == '1');
    }();
    // If any spilled layer fell back to pageable host RAM (`L.devmap == nullptr`) OR is non-NVFP4 (unmanaged by
    // ExpertCache), keep `res.stage(0)` reserved for `moe_apply` H2D staging copies instead of lending it to
    // Prompt Loan during decode (prevents staging from overwriting Prompt Loan slots on mixed-quant GGUFs!).
    bool has_unmanaged_pinned = res.has_pageable_layers();
    if (!has_unmanaged_pinned) {
        for (int phys : res.pinned_layers()) {
            const LayerExperts& L = res.layer(phys);
            if (L.where == Residency::Pinned &&
                (L.gu_type != 40 || L.dn_type != 40 || L.host == nullptr || L.devmap == nullptr)) {
                has_unmanaged_pinned = true;
                break;
            }
        }
    }
    stage_loan_cap_ = (loan_allowed_ && !has_unmanaged_pinned) ? res.loan_slots_cap() : 0;
    arena_loan_cap_ = 0;
    loan_cap_ = stage_loan_cap_;

    for (int phys : res.pinned_layers()) {
        const LayerExperts& L = res.layer(phys);
        if (L.where != Residency::Pinned || L.gu_type != 40 || L.dn_type != 40 ||
            L.host == nullptr || L.devmap == nullptr) {
            continue;
        }
        ManagedLayer& M = layers_[(size_t) phys];
        M.managed = true;
        M.phys = phys;
        M.managed_idx = (int) managed_phys_.size();
        M.visits = (phys >= CORE0 && phys < CORE1) ? 3 : 1;
        M.gu_e = L.gu_bytes / (size_t) NEXP;
        M.dn_e = L.dn_bytes / (size_t) NEXP;
        M.host_gu = L.host;
        M.host_dn = L.host + L.gu_bytes;
        M.devmap_gu = L.devmap;
        M.devmap_dn = L.devmap + L.gu_bytes;
        if (expert_bytes_ == 0) expert_bytes_ = M.gu_e + M.dn_e;

        CK(cudaMalloc((void**) &M.d_gu_ptrs, sizeof(const uint8_t*) * (size_t) NEXP));
        CK(cudaMalloc((void**) &M.d_dn_ptrs, sizeof(const uint8_t*) * (size_t) NEXP));

        M.h_gu_ptrs.resize((size_t) NEXP);
        M.h_dn_ptrs.resize((size_t) NEXP);
        M.slot_of.assign((size_t) NEXP, -1);
        M.heat.resize((size_t) NEXP);
        M.last_used_step.assign((size_t) NEXP, 0);
        for (int e = 0; e < NEXP; ++e) {
            M.h_gu_ptrs[(size_t) e] = M.devmap_gu + (size_t) e * M.gu_e;
            M.h_dn_ptrs[(size_t) e] = M.devmap_dn + (size_t) e * M.dn_e;
            // Deterministic initial tie-breaker so startup fill is 100% reproducible.
            M.heat[(size_t) e] = 1e-4f * (float) (NEXP - e) / (float) NEXP;
        }
        M.dirty_ptrs = true;
        managed_phys_.push_back(phys);
        total_managed_experts_ += NEXP;
    }

    if (managed_phys_.empty()) return true;

    // Task 3.6b: Allocate ONE contiguous GPU hit buffer `d_hits_all_[n_managed][NEXP]`, ONE pinned host mirror
    // `h_hits_all_`, and ONE device pointer array `d_hits_ptrs_[n_managed]` for single-sync harvesting and
    // committed-only DSpark verify histogram accumulation.
    cudaStream_t s = (cudaStream_t) stream;
    const size_t n_managed = managed_phys_.size();
    const size_t total_hit_elems = n_managed * (size_t) NEXP;
    const size_t total_hit_bytes = total_hit_elems * sizeof(uint32_t);
    CK(cudaMalloc((void**) &d_hits_all_, total_hit_bytes));
    CK(cudaMemsetAsync(d_hits_all_, 0, total_hit_bytes, s));
    if (cudaHostAlloc((void**) &h_hits_all_, total_hit_bytes, cudaHostAllocDefault) == cudaSuccess &&
        h_hits_all_ != nullptr) {
        h_hits_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        h_hits_all_ = new (std::nothrow) uint32_t[total_hit_elems];
        h_hits_pinned_ = false;
        if (h_hits_all_ == nullptr) {
            close();
            return false;
        }
    }
    std::memset(h_hits_all_, 0, total_hit_bytes);
    CK(cudaMalloc((void**) &d_hits_ptrs_, n_managed * sizeof(uint32_t*)));

    std::vector<uint32_t*> h_hits_ptrs(n_managed);
    for (size_t mi = 0; mi < n_managed; ++mi) {
        ManagedLayer& M = layers_[(size_t) managed_phys_[mi]];
        M.d_hits = d_hits_all_ + mi * (size_t) NEXP;
        h_hits_ptrs[mi] = M.d_hits;
    }
    CK(cudaMemcpyAsync(d_hits_ptrs_, h_hits_ptrs.data(), n_managed * sizeof(uint32_t*),
                       cudaMemcpyHostToDevice, s));

    // Pre-create lightweight cross-stream sync events for Task 3.8 ExactMoE wave DMA.
    {
        cudaEvent_t ev_ready = nullptr;
        cudaEvent_t ev_done = nullptr;
        CK(cudaEventCreateWithFlags(&ev_ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));
        dma_ready_event_ = ev_ready;
        dma_done_event_ = ev_done;
    }

    // Clamp slot counts to the actual number of managed cold experts (no wasted slots).
    if (pool_cap_ > total_managed_experts_) pool_cap_ = total_managed_experts_;
    if (pool_cap_ + stage_loan_cap_ > total_managed_experts_) {
        stage_loan_cap_ = (std::max)(0, total_managed_experts_ - pool_cap_);
    }
    loan_cap_ = stage_loan_cap_ + arena_loan_cap_;
    all_fit_on_loan_ = (pool_cap_ + loan_cap_ >= total_managed_experts_);

    slots_.assign((size_t) (pool_cap_ + loan_cap_), SlotOwner{});
    for (int i = 0; i < loan_cap_; ++i) slots_[(size_t) (pool_cap_ + i)].is_loan = true;

    // Populate permanent pool slots immediately; Prompt Loan (+ Arena Loan) activates in `begin_decode()`.
    loan_active_ = false;
    if (pool_cap_ > 0) fill_or_rebalance(stream, pool_cap_);
    else sync_ptrs(stream);

    const int whole_vram_exp = (int) res.vram_layers().size() * NEXP;
    const int decode_vram_exp = whole_vram_exp + pool_cap_ + loan_cap_;
    const int decode_cold_exp = NPHYS * NEXP - decode_vram_exp;
    std::fprintf(stderr,
                 "ink2gpu: P8 expert cache: %d/%d experts in VRAM during decode "
                 "(whole=%d, pool=%d, prompt_loan=%d, cold_uva=%d; window_limit=%d)\n",
                 decode_vram_exp, NPHYS * NEXP, whole_vram_exp, pool_cap_, loan_cap_, decode_cold_exp,
                 all_fit_on_loan_ ? 1024 : kRebalancePeriod);
    return true;
}

void ExpertCache::close() {
    for (ManagedLayer& M : layers_) {
        if (M.d_gu_ptrs) cudaFree(M.d_gu_ptrs);
        if (M.d_dn_ptrs) cudaFree(M.d_dn_ptrs);
        // `M.d_hits` is a slice into `d_hits_all_` and is freed once below.
        M = ManagedLayer{};
    }
    if (d_hits_all_) cudaFree(d_hits_all_);
    if (d_hits_ptrs_) cudaFree(d_hits_ptrs_);
    if (h_hits_all_) {
        if (h_hits_pinned_) cudaFreeHost(h_hits_all_);
        else delete[] h_hits_all_;
    }
    h_hits_pinned_ = false;
    if (dma_ready_event_) cudaEventDestroy((cudaEvent_t) dma_ready_event_);
    if (dma_done_event_) cudaEventDestroy((cudaEvent_t) dma_done_event_);
    d_hits_all_ = nullptr;
    d_hits_ptrs_ = nullptr;
    h_hits_all_ = nullptr;
    dma_ready_event_ = nullptr;
    dma_done_event_ = nullptr;

    layers_.clear();
    managed_phys_.clear();
    slots_.clear();
    res_ = nullptr;
    arenas_.clear();
    arena_bytes_ = 0;
    pool_cap_ = stage_loan_cap_ = arena_loan_cap_ = loan_cap_ = 0;
    expert_bytes_ = 0;
    loan_active_ = false;
    all_fit_on_loan_ = false;
    prefill_hits_pending_ = false;
    total_managed_experts_ = active_vram_slots_ = active_pool_slots_ = active_loan_slots_ = 0;
    committed_tokens_ = 0;
    lru_clock_ = 0;
    total_lookups_ = vram_hits_ = total_promotions_ = total_wave_dma_staged_ = 0;
}

void ExpertCache::clear_prompt_arenas(void* stream) {
    if (loan_active_ && arena_loan_cap_ > 0) {
        const int arena_base = pool_cap_ + stage_loan_cap_;
        for (int i = arena_base; i < arena_base + arena_loan_cap_; ++i) {
            SlotOwner& so = slots_[(size_t) i];
            if (so.phys >= 0) {
                ManagedLayer& M = layers_[(size_t) so.phys];
                M.h_gu_ptrs[(size_t) so.expert] = M.devmap_gu + (size_t) so.expert * M.gu_e;
                M.h_dn_ptrs[(size_t) so.expert] = M.devmap_dn + (size_t) so.expert * M.dn_e;
                M.slot_of[(size_t) so.expert] = -1;
                M.dirty_ptrs = true;
                so.phys = -1;
                so.expert = -1;
                so.last_used_step = 0;
            }
        }
        if (stream != nullptr) sync_ptrs(stream);
    }
    arenas_.clear();
    arena_bytes_ = 0;
    arena_loan_cap_ = 0;
    loan_cap_ = stage_loan_cap_;
    all_fit_on_loan_ = (pool_cap_ + loan_cap_ >= total_managed_experts_);
    slots_.resize((size_t) (pool_cap_ + loan_cap_), SlotOwner{});
    for (int i = 0; i < loan_cap_; ++i) {
        slots_[(size_t) (pool_cap_ + i)].is_loan = true;
    }
    recount_active_slots();
}

void ExpertCache::attach_prompt_arena(void* dev, size_t bytes) {
    clear_prompt_arenas(nullptr);
    add_prompt_arena(dev, bytes);
}

void ExpertCache::add_prompt_arena(void* dev, size_t bytes) {
    uint8_t* ptr = static_cast<uint8_t*>(dev);
    if (!loan_allowed_ || managed_phys_.empty() || expert_bytes_ == 0 || ptr == nullptr || bytes < expert_bytes_) {
        return;
    }
    // Defensive: reject duplicate or overlapping ranges.
    for (const ArenaRegion& r : arenas_) {
        if (ptr < r.ptr + r.bytes && r.ptr < ptr + bytes) return;
    }
    const int rem = (std::max)(0, total_managed_experts_ - pool_cap_ - stage_loan_cap_ - arena_loan_cap_);
    if (rem <= 0) return;
    const size_t raw_slots = bytes / expert_bytes_;
    const int add_slots = (int) (std::min)(raw_slots, (size_t) rem);
    if (add_slots <= 0) return;

    arenas_.push_back(ArenaRegion{ptr, bytes, add_slots});
    arena_bytes_ += bytes;
    arena_loan_cap_ += add_slots;
    loan_cap_ = stage_loan_cap_ + arena_loan_cap_;
    all_fit_on_loan_ = (pool_cap_ + loan_cap_ >= total_managed_experts_);

    slots_.resize((size_t) (pool_cap_ + loan_cap_), SlotOwner{});
    for (int i = 0; i < loan_cap_; ++i) {
        slots_[(size_t) (pool_cap_ + i)].is_loan = true;
    }
    recount_active_slots();

    if (res_ != nullptr) {
        const int whole_vram_exp = (int) res_->vram_layers().size() * NEXP;
        const int decode_vram_exp = whole_vram_exp + pool_cap_ + loan_cap_;
        const int decode_cold_exp = NPHYS * NEXP - decode_vram_exp;
        std::fprintf(stderr,
                     "ink2gpu: P8 prompt-arena loan: +%d slots (%.1f MiB, total arena=%d slots) -> %d/%d experts in "
                     "VRAM during decode (whole=%d, pool=%d, stage_loan=%d, arena_loan=%d, cold_uva=%d; window_limit=%d)\n",
                     add_slots, (double) bytes / (1024.0 * 1024.0), arena_loan_cap_,
                     decode_vram_exp, NPHYS * NEXP, whole_vram_exp, pool_cap_,
                     stage_loan_cap_, arena_loan_cap_, decode_cold_exp,
                     all_fit_on_loan_ ? 1024 : kRebalancePeriod);
    }
}

bool ExpertCache::covers_all_pinned(const ResidencyMap& res) const {
    for (int phys : res.pinned_layers()) {
        if (!has_layer(phys)) return false;
    }
    return true;
}

uint8_t* ExpertCache::slot_addr(int slot_idx) const {
    if (slot_idx < 0 || res_ == nullptr || expert_bytes_ == 0) return nullptr;
    if (slot_idx < pool_cap_) {
        uint8_t* base = res_->pool_dev();
        return base != nullptr ? (base + (size_t) slot_idx * expert_bytes_) : nullptr;
    }
    const int loan_idx = slot_idx - pool_cap_;
    if (loan_idx < stage_loan_cap_) {
        return res_->loan_slot_ptr(loan_idx);
    }
    const int arena_idx = loan_idx - stage_loan_cap_;
    if (arena_idx >= 0 && arena_idx < arena_loan_cap_) {
        int off = arena_idx;
        for (const ArenaRegion& r : arenas_) {
            if (off < r.slots) return r.ptr + (size_t) off * expert_bytes_;
            off -= r.slots;
        }
    }
    return nullptr;
}

void ExpertCache::recount_active_slots() {
    const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    active_pool_slots_ = 0;
    active_loan_slots_ = 0;
    for (int i = 0; i < avail_slots; ++i) {
        if (slots_[(size_t) i].phys >= 0) {
            if (i < pool_cap_) ++active_pool_slots_;
            else ++active_loan_slots_;
        }
    }
    active_vram_slots_ = active_pool_slots_ + active_loan_slots_;
}

void ExpertCache::sync_ptrs(void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    for (int phys : managed_phys_) {
        ManagedLayer& M = layers_[(size_t) phys];
        if (!M.dirty_ptrs) continue;
        CK(cudaMemcpyAsync(M.d_gu_ptrs, M.h_gu_ptrs.data(), sizeof(const uint8_t*) * (size_t) NEXP,
                           cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(M.d_dn_ptrs, M.h_dn_ptrs.data(), sizeof(const uint8_t*) * (size_t) NEXP,
                           cudaMemcpyHostToDevice, s));
        M.dirty_ptrs = false;
    }
}

void ExpertCache::harvest_hits(void* stream, bool update_heat, bool count_stats) {
    if (managed_phys_.empty() || d_hits_all_ == nullptr || h_hits_all_ == nullptr) return;
    cudaStream_t s = (cudaStream_t) stream;
    const size_t n_managed = managed_phys_.size();
    const size_t total_bytes = n_managed * (size_t) NEXP * sizeof(uint32_t);

    // Task 3.6b: Single contiguous D2H transfer + single stream synchronize + single async clear!
    CK(cudaMemcpyAsync(h_hits_all_, d_hits_all_, total_bytes, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemsetAsync(d_hits_all_, 0, total_bytes, s));

    constexpr float kDecay = 0.9375f;  // exponential decay per rebalance window
    if (update_heat) ++lru_clock_;
    for (size_t mi = 0; mi < n_managed; ++mi) {
        ManagedLayer& M = layers_[(size_t) managed_phys_[mi]];
        const uint32_t* hits = h_hits_all_ + mi * (size_t) NEXP;
        for (int e = 0; e < NEXP; ++e) {
            const uint32_t c = hits[(size_t) e];
            if (count_stats) {
                total_lookups_ += c;
                if (M.slot_of[(size_t) e] >= 0) vram_hits_ += c;
            }
            if (update_heat) {
                // Task 3.6a: Raw hits (no 1/visits penalty) — 3x-visited loop-core layers (L6..L17) naturally
                // earn 3x heat priority over 1x outer layers, maximizing total PCIe bytes avoided per VRAM slot.
                M.heat[(size_t) e] = M.heat[(size_t) e] * kDecay + (float) c;
                if (c > 0) {
                    M.last_used_step[(size_t) e] = lru_clock_;
                    const int sl = M.slot_of[(size_t) e];
                    if (sl >= 0) slots_[(size_t) sl].last_used_step = lru_clock_;
                }
            }
        }
    }
}

void ExpertCache::fill_or_rebalance(void* stream, int max_promotions) {
    if (managed_phys_.empty()) return;
    const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    if (avail_slots <= 0) {
        sync_ptrs(stream);
        return;
    }
    cudaStream_t s = (cudaStream_t) stream;
    ++lru_clock_;

    struct Cand {
        int phys;
        int expert;
        float heat;
        uint64_t last_used;
        bool in_vram;
    };
    std::vector<Cand> cands;
    cands.reserve((size_t) total_managed_experts_);
    for (int phys : managed_phys_) {
        const ManagedLayer& M = layers_[(size_t) phys];
        for (int e = 0; e < NEXP; ++e) {
            cands.push_back(Cand{phys, e, M.heat[(size_t) e], M.last_used_step[(size_t) e],
                                 M.slot_of[(size_t) e] >= 0});
        }
    }
    // Sort descending by heat, then LRU recency (ExactMoE Sec. 3.3), then (phys, expert) for determinism.
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.heat != b.heat) return a.heat > b.heat;
        if (a.last_used != b.last_used) return a.last_used > b.last_used;
        if (a.phys != b.phys) return a.phys < b.phys;
        return a.expert < b.expert;
    });

    // Collect free slots in reverse so `back()` fills permanent pool slots before temporary loan slots.
    std::vector<int> free_slots;
    for (int i = avail_slots - 1; i >= 0; --i) {
        if (slots_[(size_t) i].phys < 0) free_slots.push_back(i);
    }

    int promoted = 0;
    // 1. Fill any free slots with top-ranked cold experts (no eviction needed).
    for (const Cand& c : cands) {
        if (free_slots.empty() || promoted >= max_promotions) break;
        if (c.in_vram) continue;
        const int slot = free_slots.back();
        free_slots.pop_back();

        ManagedLayer& M = layers_[(size_t) c.phys];
        uint8_t* dst = slot_addr(slot);
        if (dst == nullptr || M.host_gu == nullptr || M.host_dn == nullptr) continue;
        CK(cudaMemcpyAsync(dst, M.host_gu + (size_t) c.expert * M.gu_e, M.gu_e, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(dst + M.gu_e, M.host_dn + (size_t) c.expert * M.dn_e, M.dn_e, cudaMemcpyHostToDevice, s));
        M.h_gu_ptrs[(size_t) c.expert] = dst;
        M.h_dn_ptrs[(size_t) c.expert] = dst + M.gu_e;
        M.slot_of[(size_t) c.expert] = slot;
        M.last_used_step[(size_t) c.expert] = lru_clock_;
        M.dirty_ptrs = true;
        slots_[(size_t) slot].phys = c.phys;
        slots_[(size_t) slot].expert = c.expert;
        slots_[(size_t) slot].last_used_step = lru_clock_;
        ++promoted;
        ++total_promotions_;
    }

    // 2. If all slots are full and we still have promotion budget, swap coldest/oldest resident with hottest cold
    //    only when the cold candidate beats the resident by >= 10% hysteresis (prevents thrashing).
    if (free_slots.empty() && promoted < max_promotions && avail_slots < total_managed_experts_) {
        // Gather resident slots sorted ascending by heat, breaking ties by LRU recency (oldest evicted first).
        std::vector<int> res_slots;
        res_slots.reserve((size_t) avail_slots);
        for (int i = 0; i < avail_slots; ++i) {
            if (slots_[(size_t) i].phys >= 0) res_slots.push_back(i);
        }
        auto slot_heat = [&](int sl) -> float {
            const SlotOwner& so = slots_[(size_t) sl];
            return layers_[(size_t) so.phys].heat[(size_t) so.expert];
        };
        std::sort(res_slots.begin(), res_slots.end(), [&](int a, int b) {
            const float ha = slot_heat(a);
            const float hb = slot_heat(b);
            if (ha != hb) return ha < hb;
            const uint64_t ta = slots_[(size_t) a].last_used_step;
            const uint64_t tb = slots_[(size_t) b].last_used_step;
            if (ta != tb) return ta < tb;
            return a < b;
        });

        size_t vic_i = 0;
        for (const Cand& c : cands) {
            if (promoted >= max_promotions || vic_i >= res_slots.size()) break;
            ManagedLayer& M = layers_[(size_t) c.phys];
            if (M.slot_of[(size_t) c.expert] >= 0) continue;
            const int vic_slot = res_slots[vic_i];
            const float vh = slot_heat(vic_slot);
            if (c.heat <= vh * 1.10f + 1e-6f) break;  // sorted descending, so no further candidate beats hysteresis
            ++vic_i;

            // Evict victim back to UVA devmap.
            const SlotOwner old = slots_[(size_t) vic_slot];
            ManagedLayer& Mold = layers_[(size_t) old.phys];
            Mold.h_gu_ptrs[(size_t) old.expert] = Mold.devmap_gu + (size_t) old.expert * Mold.gu_e;
            Mold.h_dn_ptrs[(size_t) old.expert] = Mold.devmap_dn + (size_t) old.expert * Mold.dn_e;
            Mold.slot_of[(size_t) old.expert] = -1;
            Mold.dirty_ptrs = true;

            // Promote hot candidate into vic_slot.
            uint8_t* dst = slot_addr(vic_slot);
            if (dst == nullptr || M.host_gu == nullptr || M.host_dn == nullptr) continue;
            CK(cudaMemcpyAsync(dst, M.host_gu + (size_t) c.expert * M.gu_e, M.gu_e, cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(dst + M.gu_e, M.host_dn + (size_t) c.expert * M.dn_e, M.dn_e, cudaMemcpyHostToDevice, s));
            M.h_gu_ptrs[(size_t) c.expert] = dst;
            M.h_dn_ptrs[(size_t) c.expert] = dst + M.gu_e;
            M.slot_of[(size_t) c.expert] = vic_slot;
            M.last_used_step[(size_t) c.expert] = lru_clock_;
            M.dirty_ptrs = true;
            slots_[(size_t) vic_slot].phys = c.phys;
            slots_[(size_t) vic_slot].expert = c.expert;
            slots_[(size_t) vic_slot].last_used_step = lru_clock_;
            ++promoted;
            ++total_promotions_;
        }
    }

    recount_active_slots();
    sync_ptrs(stream);
}

void ExpertCache::begin_decode(void* stream) {
    if (managed_phys_.empty()) return;
    const bool activating_loan = (!loan_active_ && loan_cap_ > 0);
    const bool prewarming = prefill_hits_pending_;
    if (!activating_loan && !prewarming) return;

    // Task 3.6b: If prefill recorded expert hits into `d_hits_all_`, harvest them into heat (without
    // polluting decode hit-rate counters) so the promotion pass below immediately pre-warms
    // `pool + stage_loan + arena_loan` BEFORE decode token 0!
    if (prewarming) {
        harvest_hits(stream, /*update_heat=*/true, /*count_stats=*/false);
        prefill_hits_pending_ = false;
    }
    if (activating_loan) {
        loan_active_ = true;
    }

    // On loan activation (or prefill pre-warm): fill ALL Prompt Loan + Prompt-Arena Loan slots,
    // and when pre-warming from prefill hits, also allow refreshing cold startup slots in `pool`.
    const int avail = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    const int budget = prewarming ? avail : loan_cap_;
    if (budget > 0) {
        fill_or_rebalance(stream, budget);
    }
}

void ExpertCache::begin_prefill(void* stream) {
    if (managed_phys_.empty() || !loan_active_) return;
    // Harvest decode hits before reclaiming BOTH Prompt Loan (`res.stage`) and Prompt-Arena Loan (`arena_dev_`).
    harvest_hits(stream, /*update_heat=*/true, /*count_stats=*/true);
    for (int i = pool_cap_; i < pool_cap_ + loan_cap_; ++i) {
        SlotOwner& so = slots_[(size_t) i];
        if (so.phys >= 0) {
            ManagedLayer& M = layers_[(size_t) so.phys];
            M.h_gu_ptrs[(size_t) so.expert] = M.devmap_gu + (size_t) so.expert * M.gu_e;
            M.h_dn_ptrs[(size_t) so.expert] = M.devmap_dn + (size_t) so.expert * M.dn_e;
            M.slot_of[(size_t) so.expert] = -1;
            M.dirty_ptrs = true;
            so.phys = -1;
            so.expert = -1;
            so.last_used_step = 0;
        }
    }
    loan_active_ = false;
    active_loan_slots_ = 0;
    active_vram_slots_ = active_pool_slots_;
    sync_ptrs(stream);
}

int ExpertCache::window_limit() const {
    const int avail = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    if (managed_phys_.empty() || avail >= total_managed_experts_ || (loan_active_ && all_fit_on_loan_)) {
        return 1024;
    }
    const int rem = kRebalancePeriod - (committed_tokens_ % kRebalancePeriod);
    return rem > 0 ? rem : kRebalancePeriod;
}

void ExpertCache::on_committed_tokens(int n_committed, void* stream) {
    if (managed_phys_.empty() || n_committed <= 0) return;
    const int prev_bucket = committed_tokens_ / kRebalancePeriod;
    committed_tokens_ += n_committed;
    const int next_bucket = committed_tokens_ / kRebalancePeriod;
    if (next_bucket == prev_bucket) return;

    // If all managed experts already fit in VRAM (pool + active loan), never sync or rebalance mid-generation!
    const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    if ((loan_active_ && all_fit_on_loan_) || avail_slots >= total_managed_experts_) return;

    // Rebalance at window boundary (strictly between committed windows -> placement invariant preserved!).
    harvest_hits(stream, /*update_heat=*/true, /*count_stats=*/true);
    const int spilled = (std::max)(0, total_managed_experts_ - avail_slots);
    const int max_prom = (spilled > 0) ? 24 : 8;
    fill_or_rebalance(stream, max_prom);
}

int ExpertCache::resolve_wave_dma(int phys, const int32_t* h_unique_experts, int n_unique,
                                  cudaStream_t compute_s, cudaStream_t copy_s) {
    if (!has_layer(phys) || h_unique_experts == nullptr || n_unique <= 0) return 0;
    // 0-spill / 16 GB fast path: every managed expert already fits in VRAM -> never touch!
    if (loan_active_ && all_fit_on_loan_ && active_vram_slots_ >= total_managed_experts_) return 0;
    const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    if (avail_slots <= 0 || active_vram_slots_ >= total_managed_experts_) return 0;

    ManagedLayer& M = layers_[(size_t) phys];
    ++lru_clock_;

    // 1. Mark current-wave experts as protected, refresh LRU recency on hits, and collect misses.
    bool in_wave[NEXP] = {};
    int misses[NEXP];
    int n_misses = 0;
    for (int i = 0; i < n_unique; ++i) {
        const int e = (int) h_unique_experts[i];
        if (e < 0 || e >= NEXP || in_wave[e]) continue;
        in_wave[e] = true;
        const int sl = M.slot_of[(size_t) e];
        if (sl >= 0) {
            slots_[(size_t) sl].last_used_step = lru_clock_;
            M.last_used_step[(size_t) e] = lru_clock_;
        } else {
            misses[n_misses++] = e;
        }
    }
    if (n_misses == 0) return 0;

    // 2. Collect free slots first, then evictable resident slots (strictly excluding current-wave experts).
    std::vector<int> free_slots;
    std::vector<int> evictable;
    evictable.reserve((size_t) avail_slots);
    for (int i = 0; i < avail_slots; ++i) {
        const SlotOwner& so = slots_[(size_t) i];
        if (so.phys < 0) {
            free_slots.push_back(i);
        } else if (!(so.phys == phys && in_wave[so.expert])) {
            evictable.push_back(i);
        }
    }

    const int n_free = (int) free_slots.size();
    const int can_stage = (std::min)(n_misses, n_free + (int) evictable.size());
    if (can_stage <= 0) return 0;

    // 3. ExactMoE Sec. 3.3 LRU eviction: oldest `last_used_step` first, heat as tie-breaker.
    const int need_evict = (std::max)(0, can_stage - n_free);
    if (need_evict > 0) {
        auto evict_less = [&](int a, int b) {
            const SlotOwner& sa = slots_[(size_t) a];
            const SlotOwner& sb = slots_[(size_t) b];
            if (sa.last_used_step != sb.last_used_step) return sa.last_used_step < sb.last_used_step;
            const float ha = layers_[(size_t) sa.phys].heat[(size_t) sa.expert];
            const float hb = layers_[(size_t) sb.phys].heat[(size_t) sb.expert];
            if (ha != hb) return ha < hb;
            return a < b;
        };
        if (need_evict < (int) evictable.size()) {
            std::partial_sort(evictable.begin(), evictable.begin() + need_evict, evictable.end(), evict_less);
        } else {
            std::sort(evictable.begin(), evictable.end(), evict_less);
        }
    }

    // 4. Cross-stream safety: before overwriting any evicted slot on `copy_s`, ensure prior kernels on
    //    `compute_s` have finished reading those slots.
    if (copy_s == nullptr) copy_s = compute_s;
    if (copy_s != compute_s && need_evict > 0) {
        if (dma_ready_event_ == nullptr) {
            cudaEvent_t ev = nullptr;
            CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            dma_ready_event_ = ev;
        }
        CK(cudaEventRecord((cudaEvent_t) dma_ready_event_, compute_s));
        CK(cudaStreamWaitEvent(copy_s, (cudaEvent_t) dma_ready_event_, 0));
    }

    // 5. Bulk-DMA missing NVFP4 experts (4.27 MiB each) from pinned host RAM via `copy_s`.
    int staged = 0;
    int free_i = 0;
    int evict_i = 0;
    for (int m = 0; m < can_stage; ++m) {
        const int slot = (free_i < n_free) ? free_slots[(size_t) free_i++] : evictable[(size_t) evict_i++];
        SlotOwner& so = slots_[(size_t) slot];
        if (so.phys >= 0) {
            ManagedLayer& Mold = layers_[(size_t) so.phys];
            Mold.h_gu_ptrs[(size_t) so.expert] = Mold.devmap_gu + (size_t) so.expert * Mold.gu_e;
            Mold.h_dn_ptrs[(size_t) so.expert] = Mold.devmap_dn + (size_t) so.expert * Mold.dn_e;
            Mold.slot_of[(size_t) so.expert] = -1;
            Mold.dirty_ptrs = true;
        }

        const int e = misses[m];
        uint8_t* dst = slot_addr(slot);
        if (dst == nullptr || M.host_gu == nullptr || M.host_dn == nullptr) continue;
        CK(cudaMemcpyAsync(dst, M.host_gu + (size_t) e * M.gu_e, M.gu_e, cudaMemcpyHostToDevice, copy_s));
        CK(cudaMemcpyAsync(dst + M.gu_e, M.host_dn + (size_t) e * M.dn_e, M.dn_e, cudaMemcpyHostToDevice, copy_s));
        M.h_gu_ptrs[(size_t) e] = dst;
        M.h_dn_ptrs[(size_t) e] = dst + M.gu_e;
        M.slot_of[(size_t) e] = slot;
        M.last_used_step[(size_t) e] = lru_clock_;
        M.dirty_ptrs = true;

        so.phys = phys;
        so.expert = e;
        so.last_used_step = lru_clock_;
        ++staged;
        ++total_promotions_;
        ++total_wave_dma_staged_;
    }

    // 6. Update slot counts, push dirty `d_gu_ptrs`/`d_dn_ptrs` in place, and synchronize `compute_s` on `copy_s`.
    recount_active_slots();
    sync_ptrs(copy_s);
    if (copy_s != compute_s) {
        if (dma_done_event_ == nullptr) {
            cudaEvent_t ev = nullptr;
            CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            dma_done_event_ = ev;
        }
        CK(cudaEventRecord((cudaEvent_t) dma_done_event_, copy_s));
        CK(cudaStreamWaitEvent(compute_s, (cudaEvent_t) dma_done_event_, 0));
    }
    return staged;
}

void ExpertCache::reset_stats(void* stream) {
    if (managed_phys_.empty()) return;
    cudaStream_t s = (cudaStream_t) stream;
    if (d_hits_all_ != nullptr) {
        const size_t total_bytes = managed_phys_.size() * (size_t) NEXP * sizeof(uint32_t);
        CK(cudaMemsetAsync(d_hits_all_, 0, total_bytes, s));
    }
    prefill_hits_pending_ = false;
    committed_tokens_ = 0;
    total_lookups_ = 0;
    vram_hits_ = 0;
    total_promotions_ = 0;
    total_wave_dma_staged_ = 0;
}

void ExpertCache::print_stats(const ResidencyMap& res, void* stream) {
    if (managed_phys_.empty()) return;
    harvest_hits(stream, /*update_heat=*/false, /*count_stats=*/true);
    const int whole_vram = (int) res.vram_layers().size() * NEXP;
    const int hot_vram = whole_vram + active_pool_slots_ + active_loan_slots_;
    const int cold_uva = NPHYS * NEXP - hot_vram;
    const double outer_hit_pct = total_lookups_ > 0 ? (100.0 * (double) vram_hits_ / (double) total_lookups_) : 100.0;
    // Overall 48-slot decode hit rate: resident visits (48 - managed_visits) are 100% VRAM hits.
    double managed_visits = 0.0;
    for (int phys : managed_phys_) managed_visits += (double) layers_[(size_t) phys].visits;
    const double resident_visits = (std::max)(0.0, (double) NLOG - managed_visits);
    const double overall_hit_pct =
        total_lookups_ > 0
            ? (100.0 * (resident_visits * (double) total_lookups_ / (std::max)(managed_visits, 1.0) + (double) vram_hits_) /
               ((double) NLOG * (double) total_lookups_ / (std::max)(managed_visits, 1.0)))
            : 100.0;
    std::fprintf(stderr,
                 "ink2gpu CACHE: resident=%d (whole=%d pool=%d loan=%d [stage=%d arena=%d]) spilled=%d | "
                 "outer_hit=%.2f%% (%llu/%llu) overall_48L_hit=%.2f%% promotions=%llu wave_dma=%llu\n",
                 hot_vram, whole_vram, active_pool_slots_, active_loan_slots_,
                 stage_loan_cap_, arena_loan_cap_, cold_uva,
                 outer_hit_pct, (unsigned long long) vram_hits_, (unsigned long long) total_lookups_,
                 overall_hit_pct, (unsigned long long) total_promotions_,
                 (unsigned long long) total_wave_dma_staged_);
}

}  // namespace slender::ink2gpu
