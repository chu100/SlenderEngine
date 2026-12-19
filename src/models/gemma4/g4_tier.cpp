// src/models/gemma4/g4_tier.cpp - the per-expert arena, the pinned cold set, SLRU tail cache, and the ranks (G1b-2 / M4).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#include "slender/platform/memory.hpp"
#include "g4_tier.hpp"

namespace slender::models::gemma4 {

namespace {
constexpr size_t kAlign = 256;
inline size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

void ck(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "slenderengine: tier: %s failed: %s (%s:%d)\n", what, cudaGetErrorString(e), __FILE__, line);
        std::exit(1);
    }
}
#define TCK(x) ck((x), #x, __LINE__)

bool file_readable(const std::string& path) {
    if (path.empty()) return false;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

std::string exe_dir() {
#if defined(_WIN32)
    char buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD) sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return {};
    std::string p(buf, n);
    const size_t pos = p.find_last_of("\\/");
    return pos == std::string::npos ? std::string() : p.substr(0, pos);
#elif defined(__linux__)
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    std::string p(buf);
    const size_t pos = p.find_last_of('/');
    return pos == std::string::npos ? std::string() : p.substr(0, pos);
#else
    return {};
#endif
}

}  // namespace

std::string g4_find_default_profile() {
    std::vector<std::string> cands;
    cands.emplace_back("data/gemma4-30x128.prof");
    cands.emplace_back("../data/gemma4-30x128.prof");
    cands.emplace_back("../../data/gemma4-30x128.prof");
    const std::string ed = exe_dir();
    if (!ed.empty()) {
        cands.emplace_back(ed + "/data/gemma4-30x128.prof");
        cands.emplace_back(ed + "/../data/gemma4-30x128.prof");
        cands.emplace_back(ed + "/../../data/gemma4-30x128.prof");
    }
    cands.emplace_back("/data/slenderenginestuff/SlenderEngine-refactor/data/gemma4-30x128.prof");
    for (const std::string& p : cands) {
        if (file_readable(p)) return p;
    }
    return {};
}

size_t g4_effective_vram_free(size_t* out_tot, bool* out_dxgi_clamped) {
    size_t fr = 0, tot = 0;
    TCK(cudaMemGetInfo(&fr, &tot));
    if (out_tot) *out_tot = tot;
    if (out_dxgi_clamped) *out_dxgi_clamped = false;
#if defined(_WIN32)
    static const bool wddm_budget_on = [] {
        const char* v = std::getenv("SLENDER_WDDM_BUDGET");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (wddm_budget_on) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            uint64_t budget = 0, usage = 0;
            std::string why;
            if (slender::platform::gpu_local_memory_budget(prop.luid, budget, usage, why)) {
                const size_t dxgi_headroom = budget > usage ? (size_t) (budget - usage) : 0;
                static bool said_dxgi = false;
                if (!said_dxgi) {
                    said_dxgi = true;
                    std::fprintf(stderr,
                                 "slenderengine: Windows WDDM local VRAM budget: %lld MiB budget, %lld MiB used (%lld MiB headroom; "
                                 "SLENDER_WDDM_BUDGET=0 opts out)\n",
                                 (long long) (budget >> 20), (long long) (usage >> 20),
                                 (long long) (dxgi_headroom >> 20));
                }
                fr = (std::min)(fr, dxgi_headroom);
                if (out_dxgi_clamped) *out_dxgi_clamped = true;
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    return fr;
}

G4Tier::~G4Tier() { free_all(); }

void G4Tier::free_all() {
    if (arena_) cudaFree(arena_);
    arena_ = nullptr;
    arena_bytes_ = 0;
    if (slru_arena_) cudaFree(slru_arena_);
    slru_arena_ = nullptr;
    slru_bytes_ = 0;
    slru_slots_ = 0;
    slru_free_count_ = 0;
    slru_borrowed_ = false;
    slru_table_.clear();
    if (ev_adapt_done_) cudaEventDestroy((cudaEvent_t) ev_adapt_done_);
    ev_adapt_done_ = nullptr;
    adapt_inflight_ = false;
    adapt_inflight_slots_.clear();
    adapt_fetches_ = 0;
    adapt_commits_ = 0;
    for (uint8_t* p : pinned_host_)
        if (p) cudaFreeHost(p);
    pinned_host_.clear();
    pinned_.clear();
    if (stage_) cudaFree(stage_);
    stage_ = nullptr;
    stage_bytes_ = 0;
    if (d_slot_ptrs_) cudaFree(d_slot_ptrs_);
    d_slot_ptrs_ = nullptr;
    if (d_is_cold_) cudaFree(d_is_cold_);
    d_is_cold_ = nullptr;
    if (d_cold_hits_) cudaFree(d_cold_hits_);
    d_cold_hits_ = nullptr;
    if (d_stats_) cudaFree(d_stats_);
    d_stats_ = nullptr;
    if (h_slot_ptrs_pin_) cudaFreeHost(h_slot_ptrs_pin_);
    h_slot_ptrs_pin_ = nullptr;
    if (h_is_cold_pin_) cudaFreeHost(h_is_cold_pin_);
    h_is_cold_pin_ = nullptr;
    if (h_cold_hits_pin_) cudaFreeHost(h_cold_hits_pin_);
    h_cold_hits_pin_ = nullptr;
}

bool G4Tier::open(int n_layers, int n_expert, int n_ff, const std::vector<int>& gu_type, const std::vector<int>& d_type,
                  const std::vector<size_t>& per_layer, size_t vram_free, size_t reserve_bytes, size_t staging_bytes,
                  double host_cap_gib, int want_h, const std::string& profile_path, std::string& err,
                  bool enable_slru) {
    free_all();
    (void) gu_type;
    (void) d_type;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_ff_ = n_ff;
    blob_.assign((size_t) n_layers, 0);
    stage_stride_ = 0;
    for (int l = 0; l < n_layers; ++l) {
        blob_[(size_t) l] = align_up(per_layer[(size_t) l], kAlign);
        stage_stride_ = (std::max)(stage_stride_, blob_[(size_t) l]);
    }
    slot_bytes_max_ = stage_stride_;

    // ---- the ranking (auto-probe shipped default when empty; explicit "none" forces built-in layer order)
    if (profile_path == "none") {
        if (!profile_.assign(G4Profile::by_layer(n_layers, n_expert), n_layers, n_expert, n_layers * n_expert, err))
            return false;
    } else if (!profile_path.empty()) {
        if (!profile_.load(profile_path, n_layers, n_expert, err)) return false;
    } else {
        const std::string found = g4_find_default_profile();
        if (!found.empty()) {
            std::fprintf(stderr, "slenderengine: tier: auto-loaded default routing profile: %s\n", found.c_str());
            if (!profile_.load(found, n_layers, n_expert, err)) return false;
        } else {
            if (!profile_.assign(G4Profile::by_layer(n_layers, n_expert), n_layers, n_expert, n_layers * n_expert, err))
                return false;
        }
    }

    // ---- both budgets, for THIS ranking (plus ~10% SLRU recency tail when enabled and cold > 0)
    const double recency_frac = enable_slru ? 0.10 : 0.0;
    plan_ = g4_plan_tier(n_layers, n_expert, blob_, profile_.rank, vram_free, reserve_bytes, staging_bytes, host_cap_gib,
                         want_h, 0, recency_frac);
    if (plan_.h <= 0) {
        err = "slenderengine: the tier has no room for a single expert\n  " + plan_.why;
        return false;
    }
    if (plan_.host_cap_relaxed) {
        const double unpinned_gib = (std::max)(0.0, plan_.host_avail_gib - plan_.cold_gib);
        std::fprintf(stderr,
                     "slenderengine: warning: relaxed auto --host-cap from %.2f GiB to %.2f GiB so cold expert set (%.2f GiB) "
                     "fits (~%.2f GiB of %.2f GiB available RAM stays unpinned; pass --host-cap to override)\n",
                     plan_.host_cap_base_gib, plan_.host_cap_gib, plan_.cold_gib, unpinned_gib, plan_.host_avail_gib);
    }

    // ---- the VRAM static-core arena: one slot per core resident expert, per layer's own exact size
    const int h = plan_.h;
    const std::vector<int>& lay_h = plan_.lay_h;
    size_t arena_bytes = 0;
    for (int l = 0; l < n_layers; ++l) arena_bytes += (size_t) lay_h[(size_t) l] * blob_[(size_t) l];
    arena_bytes = align_up(arena_bytes, 4096);
    if (arena_bytes == 0) {
        err = "slenderengine: the tier arena would be empty";
        return false;
    }
    TCK(cudaMalloc((void**) &arena_, arena_bytes));
    TCK(cudaMemset(arena_, 0, arena_bytes));
    arena_bytes_ = arena_bytes;
    std::vector<size_t> lay_off((size_t) n_layers, 0);
    {
        size_t at = 0;
        for (int l = 0; l < n_layers; ++l) {
            lay_off[(size_t) l] = at;
            at += (size_t) lay_h[(size_t) l] * blob_[(size_t) l];
        }
    }

    // ---- M4: dynamic SLRU recency tail arena (uniform stage_stride_ slots so any layer's cold expert fits)
    slru_slots_ = plan_.slru_slots;
    slru_bytes_ = slru_slots_ > 0 ? align_up((size_t) slru_slots_ * stage_stride_, 4096) : 0;
    if (slru_bytes_ > 0) {
        TCK(cudaMalloc((void**) &slru_arena_, slru_bytes_));
        TCK(cudaMemset(slru_arena_, 0, slru_bytes_));
        cudaEvent_t ev = nullptr;
        TCK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        ev_adapt_done_ = (void*) ev;
    }
    slru_table_.assign((size_t) slru_slots_, {});
    slru_free_count_ = slru_slots_;
    slru_tick_ = 0;
    slru_promotions_ = 0;
    adapt_inflight_ = false;
    adapt_inflight_slots_.clear();
    adapt_fetches_ = 0;
    adapt_commits_ = 0;

    // ---- the pinned cold set: every expert that is not in the static core, one copy, device-mapped
    pinned_host_.assign((size_t) n_layers, nullptr);
    pinned_.assign((size_t) n_layers, nullptr);
    double cold_gib = 0;
    for (int l = 0; l < n_layers; ++l) {
        const int n_cold = n_expert - lay_h[(size_t) l];
        if (n_cold <= 0) continue;
        const size_t nb = (size_t) n_cold * blob_[(size_t) l];
        void* hp = nullptr;
        TCK(cudaHostAlloc(&hp, nb, cudaHostAllocMapped));
        std::memset(hp, 0, nb);
        void* dp = nullptr;
        TCK(cudaHostGetDevicePointer(&dp, hp, 0));
        pinned_host_[(size_t) l] = (uint8_t*) hp;
        pinned_[(size_t) l] = (uint8_t*) dp;
        cold_gib += (double) nb / (double) (1 << 30);
    }

    // ---- the slot table: a core resident expert's arena byte, or its pinned byte (later promotable into SLRU)
    const size_t n_slots = (size_t) n_layers * (size_t) n_expert;
    slots_.assign(n_slots, {});
    is_core_.assign(n_slots, 0);
    expert_slru_slot_.assign(n_slots, -1);
    layer_cold_count_.assign((size_t) n_layers, 0);
    total_cold_ = 0;
    for (int l = 0; l < n_layers; ++l) {
        const int want_res = lay_h[(size_t) l];
        int r = 0, c = 0;
        for (int e = 0; e < n_expert; ++e) {
            const int64_t idx = (int64_t) l * n_expert + e;
            G4TierSlot& s = slots_[(size_t) idx];
            const int32_t rk = profile_.rank[(size_t) idx];
            if (rk >= 0 && rk < h) {
                s.dev = arena_ + lay_off[(size_t) l] + (size_t) r * blob_[(size_t) l];
                s.host = nullptr;
                s.dev_mapped = nullptr;
                is_core_[(size_t) idx] = 1;
                ++r;
            } else {
                s.dev = nullptr;
                s.host = pinned_host_[(size_t) l] + (size_t) c * blob_[(size_t) l];
                s.dev_mapped = pinned_[(size_t) l] + (size_t) c * blob_[(size_t) l];
                ++c;
            }
        }
        if (r != want_res) {
            err = "slenderengine: the tier's slot table does not match its resident count";
            return false;
        }
        layer_cold_count_[(size_t) l] = c;
        total_cold_ += c;
    }

    // ---- dedicated VRAM staging buffer for on-the-fly cold DMA (16 slabs of stage_stride_ so T=5..8 verify never spills to slow UVA)
    constexpr size_t kNumStageSlabs = 16;
    stage_bytes_ = (std::max)(plan_.stage_bytes, align_up(stage_stride_ * kNumStageSlabs, 4096));
    TCK(cudaMalloc((void**) &stage_, stage_bytes_));
    TCK(cudaMemset(stage_, 0, stage_bytes_));
    cold_slab_host_.assign(kNumStageSlabs, 0);
    for (size_t i = 0; i < cold_slab_host_.size(); ++i) cold_slab_host_[i] = (uint64_t) (stage_ + i * stage_stride_);

    // ---- M2/M4: pre-uploaded device pointer table + cold mask + cold hit counters + GPU stats + pinned host mirrors
    TCK(cudaHostAlloc((void**) &h_slot_ptrs_pin_, n_slots * sizeof(uint64_t), cudaHostAllocDefault));
    TCK(cudaHostAlloc((void**) &h_is_cold_pin_, n_slots * sizeof(uint8_t), cudaHostAllocDefault));
    TCK(cudaHostAlloc((void**) &h_cold_hits_pin_, n_slots * sizeof(uint32_t), cudaHostAllocDefault));
    std::memset(h_cold_hits_pin_, 0, n_slots * sizeof(uint32_t));
    for (size_t idx = 0; idx < n_slots; ++idx) {
        const G4TierSlot& s = slots_[idx];
        h_slot_ptrs_pin_[idx] = s.dev ? (uint64_t) s.dev : (uint64_t) s.dev_mapped;
        h_is_cold_pin_[idx] = s.dev ? 0u : 1u;
    }
    TCK(cudaMalloc((void**) &d_slot_ptrs_, n_slots * sizeof(uint64_t)));
    TCK(cudaMemcpy(d_slot_ptrs_, h_slot_ptrs_pin_, n_slots * sizeof(uint64_t), cudaMemcpyHostToDevice));
    TCK(cudaMalloc((void**) &d_is_cold_, n_slots * sizeof(uint8_t)));
    TCK(cudaMemcpy(d_is_cold_, h_is_cold_pin_, n_slots * sizeof(uint8_t), cudaMemcpyHostToDevice));
    TCK(cudaMalloc((void**) &d_cold_hits_, n_slots * sizeof(uint32_t)));
    TCK(cudaMemset(d_cold_hits_, 0, n_slots * sizeof(uint32_t)));
    TCK(cudaMalloc((void**) &d_stats_, 3 * sizeof(unsigned long long)));
    TCK(cudaMemset(d_stats_, 0, 3 * sizeof(unsigned long long)));

    on_ = true;
    core_arena_gib_ = (double) arena_bytes_ / (double) (1 << 30);
    slru_arena_gib_ = (double) slru_bytes_ / (double) (1 << 30);
    arena_gib_ = core_arena_gib_ + slru_arena_gib_;
    cold_gib_ = cold_gib;
    plan_.arena_gib = core_arena_gib_;
    plan_.slru_gib = slru_arena_gib_;
    plan_.cold_gib = cold_gib;

    // ---- THE RESERVE IS CHECKED, NOT PREDICTED (measured AFTER core + SLRU + stage + device tables are allocated).
    {
        size_t tot = 0;
        const size_t fr = g4_effective_vram_free(&tot, nullptr);
        if (fr < reserve_bytes) {
            shortfall_mib_ = (reserve_bytes - fr) >> 20;
            shrink_mib_ = shortfall_mib_ + 8 + (size_t) (shortfall_mib_ / 16);
            return true;   // open succeeded, but the caller must shrink and try again
        }
        shortfall_mib_ = 0;
    }
    return true;
}

void G4Tier::reset_cold_hits(void* stream) {
    if (!d_cold_hits_) return;
    const size_t n_slots = (size_t) n_layers_ * (size_t) n_expert_;
    TCK(cudaMemsetAsync(d_cold_hits_, 0, n_slots * sizeof(uint32_t), (cudaStream_t) stream));
}

bool G4Tier::borrow_slru_arena(void*& ptr, size_t& bytes, void* compute_stream, void* copy_stream) {
    ptr = nullptr;
    bytes = 0;
    static const bool lend_on = [] {
        const char* v = std::getenv("SLENDER_G4_SLRU_LEND");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (!lend_on || !on_ || slru_borrowed_ || slru_arena_ == nullptr || slru_bytes_ == 0) return false;

    // Wait for any in-flight decode / promotion work that could still be reading SLRU slots.
    if (compute_stream) TCK(cudaStreamSynchronize((cudaStream_t) compute_stream));
    else TCK(cudaDeviceSynchronize());
    if (copy_stream && copy_stream != compute_stream) TCK(cudaStreamSynchronize((cudaStream_t) copy_stream));

    // Evict every active SLRU occupant back to its pinned cold home (static core slots stay untouched).
    // Any in-flight async copies (never committed to slots_) are simply discarded now that copy_stream is synced.
    bool evicted_any = false;
    for (int s = 0; s < slru_slots_; ++s) {
        SlruEntry& ent = slru_table_[(size_t) s];
        if (ent.state == SlruState::Free) continue;
        if (ent.state == SlruState::Active && ent.layer >= 0) {
            const size_t ev_idx = (size_t) ent.layer * (size_t) n_expert_ + (size_t) ent.expert;
            slots_[ev_idx].dev = nullptr;
            if (h_slot_ptrs_pin_) h_slot_ptrs_pin_[ev_idx] = (uint64_t) slots_[ev_idx].dev_mapped;
            if (h_is_cold_pin_) h_is_cold_pin_[ev_idx] = 1u;
            expert_slru_slot_[ev_idx] = -1;
            ++layer_cold_count_[(size_t) ent.layer];
            ++total_cold_;
            evicted_any = true;
        }
        ent = {};
    }
    slru_free_count_ = slru_slots_;
    adapt_inflight_ = false;
    adapt_inflight_slots_.clear();

    // Sync updated device pointer/cold tables BEFORE prefill or subsequent decode graphs execute.
    if (evicted_any) {
        const size_t n_slots = (size_t) n_layers_ * (size_t) n_expert_;
        const cudaStream_t cp = copy_stream ? (cudaStream_t) copy_stream : (cudaStream_t) compute_stream;
        if (d_slot_ptrs_ && h_slot_ptrs_pin_) {
            TCK(cudaMemcpyAsync(d_slot_ptrs_, h_slot_ptrs_pin_, n_slots * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, cp));
        }
        if (d_is_cold_ && h_is_cold_pin_) {
            TCK(cudaMemcpyAsync(d_is_cold_, h_is_cold_pin_, n_slots * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, cp));
        }
        TCK(cudaStreamSynchronize(cp));
    }

    slru_borrowed_ = true;
    ptr = slru_arena_;
    bytes = slru_bytes_;
    return true;
}

void G4Tier::return_slru_arena() {
    if (!slru_borrowed_) return;
    // SLRU metadata was cleanly evicted & reset before lending; decode will re-warm SLRU naturally.
    slru_borrowed_ = false;
}

int G4Tier::maybe_promote(void* compute_stream, void* copy_stream, int max_promotions, long long* out_window_cold) {
    if (slru_borrowed_ || !d_cold_hits_ || !h_cold_hits_pin_) {
        if (out_window_cold) *out_window_cold = 0;
        return 0;
    }
    const size_t n_slots = (size_t) n_layers_ * (size_t) n_expert_;
    const cudaStream_t cs = (cudaStream_t) compute_stream;
    const cudaStream_t cp = copy_stream ? (cudaStream_t) copy_stream : cs;

    // Copy 15 KiB cold-hit counts D2H on compute_stream, zero on GPU, and wait for compute_stream to finish
    // reading any existing SLRU slots before we evict/overwrite them on copy_stream.
    TCK(cudaMemcpyAsync(h_cold_hits_pin_, d_cold_hits_, n_slots * sizeof(uint32_t), cudaMemcpyDeviceToHost, cs));
    TCK(cudaMemsetAsync(d_cold_hits_, 0, n_slots * sizeof(uint32_t), cs));
    TCK(cudaStreamSynchronize(cs));
    if (adapt_inflight_) {
        adapt_poll_commit(compute_stream, /*force_sync=*/true);
    }

    long long total_window_cold = 0;
    struct Cand {
        uint32_t hits;
        int32_t layer;
        int32_t expert;
    };
    std::vector<Cand> cands;
    if (slru_slots_ > 0 && max_promotions > 0) cands.reserve(64);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert_;
        for (int e = 0; e < n_expert_; ++e) {
            const uint32_t h = h_cold_hits_pin_[base + (size_t) e];
            if (h == 0) continue;
            total_window_cold += (long long) h;
            if (slru_slots_ > 0 && max_promotions > 0 && !is_core_[base + (size_t) e] &&
                expert_slru_slot_[base + (size_t) e] < 0) {
                cands.push_back({h, l, e});
            }
        }
    }
    if (out_window_cold) *out_window_cold = total_window_cold;
    if (cands.empty() || slru_slots_ <= 0 || max_promotions <= 0) return 0;

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    ++slru_tick_;
    int promoted = 0;
    for (const Cand& c : cands) {
        if (promoted >= max_promotions) break;
        const uint32_t min_hits = (slru_free_count_ > 0) ? 1u : 3u;
        if (c.hits < min_hits) break;

        // Pick a free slot if any exist, otherwise evict the oldest (LRU) active slot.
        int victim = -1;
        if (slru_free_count_ > 0) {
            for (int s = 0; s < slru_slots_; ++s) {
                if (slru_table_[(size_t) s].state == SlruState::Free) {
                    victim = s;
                    break;
                }
            }
        } else {
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < slru_slots_; ++s) {
                if (slru_table_[(size_t) s].state == SlruState::Active &&
                    slru_table_[(size_t) s].last_used_tick < oldest) {
                    oldest = slru_table_[(size_t) s].last_used_tick;
                    victim = s;
                }
            }
        }
        if (victim < 0) break;

        SlruEntry& ent = slru_table_[(size_t) victim];
        if (ent.state == SlruState::Active && ent.layer >= 0) {
            // Evict previous occupant back to its pinned dev_mapped address.
            const size_t ev_idx = (size_t) ent.layer * (size_t) n_expert_ + (size_t) ent.expert;
            slots_[ev_idx].dev = nullptr;
            h_slot_ptrs_pin_[ev_idx] = (uint64_t) slots_[ev_idx].dev_mapped;
            h_is_cold_pin_[ev_idx] = 1u;
            expert_slru_slot_[ev_idx] = -1;
            ++layer_cold_count_[(size_t) ent.layer];
            ++total_cold_;
        } else {
            --slru_free_count_;
        }

        const size_t idx = (size_t) c.layer * (size_t) n_expert_ + (size_t) c.expert;
        uint8_t* slot_dev = slru_arena_ + (size_t) victim * stage_stride_;
        TCK(cudaMemcpyAsync(slot_dev, slots_[idx].host, blob_[(size_t) c.layer], cudaMemcpyHostToDevice, cp));

        ent.layer = c.layer;
        ent.expert = c.expert;
        ent.last_used_tick = slru_tick_;
        ent.state = SlruState::Active;
        expert_slru_slot_[idx] = victim;
        slots_[idx].dev = slot_dev;
        h_slot_ptrs_pin_[idx] = (uint64_t) slot_dev;
        h_is_cold_pin_[idx] = 0u;
        --layer_cold_count_[(size_t) c.layer];
        --total_cold_;
        ++promoted;
        ++slru_promotions_;
    }

    if (promoted > 0) {
        // Update d_slot_ptrs_ and d_is_cold_ in-place on GPU so captured CUDA Graphs never need recapture.
        TCK(cudaMemcpyAsync(d_slot_ptrs_, h_slot_ptrs_pin_, n_slots * sizeof(uint64_t), cudaMemcpyHostToDevice, cp));
        TCK(cudaMemcpyAsync(d_is_cold_, h_is_cold_pin_, n_slots * sizeof(uint8_t), cudaMemcpyHostToDevice, cp));
        TCK(cudaStreamSynchronize(cp));
    }
    return promoted;
}

int G4Tier::adapt_poll_commit(void* compute_stream, bool force_sync) {
    if (!adapt_inflight_ || !ev_adapt_done_ || !on_ || slru_borrowed_) return 0;
    const cudaEvent_t ev = (cudaEvent_t) ev_adapt_done_;
    if (force_sync) {
        TCK(cudaEventSynchronize(ev));
    } else {
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) return 0;
        TCK(q);
    }

    const cudaStream_t cs = (cudaStream_t) compute_stream;
    ++slru_tick_;
    int committed = 0;
    for (int s : adapt_inflight_slots_) {
        if (s < 0 || s >= slru_slots_) continue;
        SlruEntry& ent = slru_table_[(size_t) s];
        if (ent.state != SlruState::Inflight || ent.layer < 0 || ent.expert < 0) continue;
        const size_t idx = (size_t) ent.layer * (size_t) n_expert_ + (size_t) ent.expert;
        uint8_t* slot_dev = slru_arena_ + (size_t) s * stage_stride_;
        ent.state = SlruState::Active;
        ent.last_used_tick = slru_tick_;
        expert_slru_slot_[idx] = s;
        slots_[idx].dev = slot_dev;
        h_slot_ptrs_pin_[idx] = (uint64_t) slot_dev;
        h_is_cold_pin_[idx] = 0u;
        --layer_cold_count_[(size_t) ent.layer];
        --total_cold_;
        TCK(cudaMemcpyAsync(d_slot_ptrs_ + idx, h_slot_ptrs_pin_ + idx, sizeof(uint64_t),
                            cudaMemcpyHostToDevice, cs));
        TCK(cudaMemcpyAsync(d_is_cold_ + idx, h_is_cold_pin_ + idx, sizeof(uint8_t),
                            cudaMemcpyHostToDevice, cs));
        ++slru_promotions_;
        ++adapt_commits_;
        ++committed;
    }
    adapt_inflight_slots_.clear();
    adapt_inflight_ = false;
    return committed;
}

int G4Tier::adapt_start_fetch(void* compute_stream, void* copy_stream, const std::vector<G4ColdCand>& cands,
                              int max_fetch) {
    if (slru_borrowed_ || !on_ || slru_slots_ <= 0 || max_fetch <= 0 || adapt_inflight_ || cands.empty() ||
        !ev_adapt_done_) {
        return 0;
    }
    auto score_of = [](const G4ColdCand& c) -> uint64_t {
        const uint64_t nt_boost = (c.max_nt >= 2u) ? ((uint64_t) c.max_nt * 2u) : 1u;
        return (uint64_t) c.hits * nt_boost;
    };
    std::vector<G4ColdCand> ranked = cands;
    std::sort(ranked.begin(), ranked.end(), [&](const G4ColdCand& a, const G4ColdCand& b) {
        const uint64_t sa = score_of(a);
        const uint64_t sb = score_of(b);
        if (sa != sb) return sa > sb;
        if (a.max_nt != b.max_nt) return a.max_nt > b.max_nt;
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    const cudaStream_t cs = (cudaStream_t) compute_stream;
    const cudaStream_t cp = copy_stream ? (cudaStream_t) copy_stream : cs;
    int launched = 0;

    for (const G4ColdCand& c : ranked) {
        if (launched >= max_fetch) break;
        if (c.layer < 0 || c.layer >= n_layers_ || c.expert < 0 || c.expert >= n_expert_ || c.hits == 0u) continue;
        const size_t idx = (size_t) c.layer * (size_t) n_expert_ + (size_t) c.expert;
        if (is_core_[idx] || expert_slru_slot_[idx] >= 0 || !slots_[idx].host) continue;

        bool dup = false;
        for (int s : adapt_inflight_slots_) {
            const SlruEntry& e = slru_table_[(size_t) s];
            if (e.layer == c.layer && e.expert == c.expert) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const uint64_t min_score = (slru_free_count_ > 0) ? 1ull : 3ull;
        if (score_of(c) < min_score) break;

        int victim = -1;
        if (slru_free_count_ > 0) {
            for (int s = 0; s < slru_slots_; ++s) {
                if (slru_table_[(size_t) s].state == SlruState::Free) {
                    victim = s;
                    break;
                }
            }
        } else {
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < slru_slots_; ++s) {
                const SlruEntry& e = slru_table_[(size_t) s];
                if (e.state == SlruState::Active && e.last_used_tick < slru_tick_ && e.last_used_tick < oldest) {
                    oldest = e.last_used_tick;
                    victim = s;
                }
            }
        }
        if (victim < 0) break;

        SlruEntry& ent = slru_table_[(size_t) victim];
        if (ent.state == SlruState::Active && ent.layer >= 0) {
            const size_t ev_idx = (size_t) ent.layer * (size_t) n_expert_ + (size_t) ent.expert;
            slots_[ev_idx].dev = nullptr;
            h_slot_ptrs_pin_[ev_idx] = (uint64_t) slots_[ev_idx].dev_mapped;
            h_is_cold_pin_[ev_idx] = 1u;
            expert_slru_slot_[ev_idx] = -1;
            ++layer_cold_count_[(size_t) ent.layer];
            ++total_cold_;
            TCK(cudaMemcpyAsync(d_slot_ptrs_ + ev_idx, h_slot_ptrs_pin_ + ev_idx, sizeof(uint64_t),
                                cudaMemcpyHostToDevice, cs));
            TCK(cudaMemcpyAsync(d_is_cold_ + ev_idx, h_is_cold_pin_ + ev_idx, sizeof(uint8_t),
                                cudaMemcpyHostToDevice, cs));
        } else {
            --slru_free_count_;
        }

        ent.layer = c.layer;
        ent.expert = c.expert;
        ent.last_used_tick = slru_tick_;
        ent.state = SlruState::Inflight;

        uint8_t* slot_dev = slru_arena_ + (size_t) victim * stage_stride_;
        TCK(cudaMemcpyAsync(slot_dev, slots_[idx].host, blob_[(size_t) c.layer], cudaMemcpyHostToDevice, cp));
        adapt_inflight_slots_.push_back(victim);
        ++launched;
        ++adapt_fetches_;
    }

    if (launched > 0) {
        TCK(cudaEventRecord((cudaEvent_t) ev_adapt_done_, cp));
        adapt_inflight_ = true;
    }
    return launched;
}

G4TierStats G4Tier::combined_stats(void* stream) const {
    G4TierStats out = stats_;
    if (d_stats_) {
        if (stream) TCK(cudaStreamSynchronize((cudaStream_t) stream));
        unsigned long long gpu[3] = {0, 0, 0};
        TCK(cudaMemcpy(gpu, d_stats_, sizeof(gpu), cudaMemcpyDeviceToHost));
        out.picks += (long long) gpu[0];
        out.cold += (long long) gpu[1];
        out.resident += (long long) (gpu[0] - gpu[1]);
        out.dma_bytes += (long long) gpu[2];
    }
    return out;
}

std::string G4Tier::line() const {
    char b[768];
    if (slru_slots_ > 0) {
        std::snprintf(b, sizeof b,
                      "tier: %s; %d core + %d SLRU slots (%d filled, %lld promotions) of %d experts (%d cold), arena "
                      "%.2f GiB (core %.2f + SLRU %.2f), cold set %.2f GiB pinned, staging %.1f MiB",
                      plan_.why.c_str(), plan_.resident, slru_slots_, slru_used(), slru_promotions_,
                      n_layers_ * n_expert_, total_cold_, arena_gib_, core_arena_gib_, slru_arena_gib_, cold_gib_,
                      (double) stage_bytes_ / 1048576.0);
    } else {
        std::snprintf(b, sizeof b,
                      "tier: %s; %d of %d experts resident (%d cold), arena %.2f GiB, cold set %.2f GiB pinned, staging "
                      "%.1f MiB",
                      plan_.why.c_str(), plan_.resident, n_layers_ * n_expert_, plan_.cold, arena_gib_, cold_gib_,
                      (double) stage_bytes_ / 1048576.0);
    }
    return b;
}

}  // namespace slender::models::gemma4
