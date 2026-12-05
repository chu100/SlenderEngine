// src/models/gemma4/g4_profile.cpp - the tier's ranking file and the two-budget `h` (G1b-2).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "g4_profile.hpp"

namespace strata::models::gemma4 {

namespace {
constexpr size_t kAlign = 256;

/// Pads a per-expert size the way the arena's slot does, so the budget compares like with like.
size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

/// The cold-staging slabs the plan budgets for: one an ENTRY of a decode step, and 16 is more than any model here picks
/// at once.  The staging is a step's resource, not a layer's: a step stages its eight picks, not its layer.
constexpr int kStageSlabs = 16;
}  // namespace

bool G4Profile::load(const std::string& path, int want_layers, int want_expert, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "g4: cannot open the expert profile " + path;
        return false;
    }
    std::vector<uint8_t> raw;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.insert(raw.end(), buf, buf + n);
    std::fclose(f);
    size_t at = 0;
    if (raw.size() >= 4 && std::memcmp(raw.data(), kMagic, 4) == 0) at = 4;
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (raw.size() < at + sizeof hdr) {
        err = "g4: " + path + " is too short to hold a profile header";
        return false;
    }
    std::memcpy(hdr, raw.data() + at, sizeof hdr);
    at += sizeof hdr;
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    if ((int) nl != want_layers || (int) ne != want_expert) {
        char b[256];
        std::snprintf(b, sizeof b, "g4: %s is a %ux%u profile but this model is %dx%d", path.c_str(), nl, ne, want_layers,
                      want_expert);
        err = b;
        return false;
    }
    if (version != kVersion) {
        char b[192];
        std::snprintf(b, sizeof b, "g4: %s is profile version %u, this build reads %u", path.c_str(), version, kVersion);
        err = b;
        return false;
    }
    if (n_ranked != (uint32_t) (want_layers * want_expert) || raw.size() < at + (size_t) n_ranked * 4) {
        char b[192];
        std::snprintf(b, sizeof b, "g4: %s ranks %u experts, not the whole %dx%d table", path.c_str(), n_ranked,
                      want_layers, want_expert);
        err = b;
        return false;
    }
    ranked.assign((size_t) n_ranked, {});
    for (uint32_t i = 0; i < n_ranked; ++i) {
        uint16_t p[2];
        std::memcpy(p, raw.data() + at + (size_t) i * 4, 4);
        const int l = (int) p[0], e = (int) p[1];
        if (l >= want_layers || e >= want_expert) {
            char b[192];
            std::snprintf(b, sizeof b, "g4: %s pair %u is (layer %d, expert %d), out of range", path.c_str(), i, l, e);
            err = b;
            return false;
        }
        ranked[(size_t) i] = {l, e, (int64_t) l * want_expert + e};
    }
    n_layers = want_layers;
    n_expert = want_expert;
    slots = (int) want;
    finalize(err);
    return err.empty();
}

bool G4Profile::assign(std::vector<G4ExpertRef> r, int want_layers, int want_expert, int want_slots, std::string& err) {
    n_layers = want_layers;
    n_expert = want_expert;
    slots = want_slots;
    ranked = std::move(r);
    finalize(err);
    return err.empty();
}

void G4Profile::finalize(std::string& err) {
    rank.assign((size_t) n_layers * n_expert, -1);
    for (size_t i = 0; i < ranked.size(); ++i) {
        const int64_t idx = ranked[i].index;
        if (idx < 0 || idx >= (int64_t) rank.size()) {
            err = "g4: the profile's pair list does not fit the model";
            return;
        }
        if (rank[(size_t) idx] >= 0) {   // a duplicate would make two slots for one expert: refuse rather than drop one
            char b[192];
            std::snprintf(b, sizeof b, "g4: the profile ranks (layer %d, expert %d) twice", ranked[i].layer,
                          ranked[i].expert);
            err = b;
            return;
        }
        rank[(size_t) idx] = (int32_t) i;
    }
    err.clear();
}

std::vector<G4ExpertRef> G4Profile::by_layer(int n_layers, int n_expert) {
    std::vector<G4ExpertRef> r;
    r.reserve((size_t) n_layers * n_expert);
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_expert; ++e) r.push_back({l, e, (int64_t) l * n_expert + e});
    return r;
}

int G4Profile::resident_in_layer(int layer, int h) const {
    int n = 0;
    for (int e = 0; e < n_expert; ++e)
        if (resident(layer, e, h)) ++n;
    return n;
}

double g4_compute_auto_host_cap_gib(double total_gib, double avail_gib) {
    if (avail_gib <= 0.0) return 7.5;
    if (total_gib > 0.0 && total_gib <= 36.0) {
        // On <= 36 GiB RAM systems (e.g. 32 GB Windows/Linux PCs), size pinned RAM from actual
        // available physical memory instead of a flat 7.5 GiB cliff: keep at least 7 GiB unpinned
        // for OS/WDDM/app working set, never pin more than 55% of available RAM, and cap at 12 GiB.
        const double safe_margin = (std::max)(0.0, avail_gib - 7.0);
        const double frac_cap = 0.55 * avail_gib;
        const double cap = (std::min)((std::min)(safe_margin, frac_cap), 12.0);
        return (std::max)(cap, (std::min)(0.40 * avail_gib, 7.5));
    }
    return (std::min)(0.45 * avail_gib, 24.0);
}

double g4_resolve_host_cap_gib(double requested_gib) {
    if (requested_gib > 0.0) return requested_gib;
    double total_gib = 0.0;
    double avail_gib = 0.0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total_gib = (double) ms.ullTotalPhys / (double) (1ULL << 30);
        avail_gib = (double) ms.ullAvailPhys / (double) (1ULL << 30);
    }
#elif defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
                total_gib = (double) kb / (1024.0 * 1024.0);
            } else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail_gib = (double) kb / (1024.0 * 1024.0);
            }
        }
        std::fclose(f);
    }
#endif
    return g4_compute_auto_host_cap_gib(total_gib, avail_gib);
}

G4TierPlan g4_plan_tier(int n_layers, int n_expert, const std::vector<size_t>& per_layer, const std::vector<int32_t>& rank,
                        size_t vram_free, size_t reserve_bytes, size_t staging_bytes, double host_cap_gib, int want_h,
                        int want_slots, double recency_frac) {
    (void) staging_bytes;
    (void) want_slots;
    G4TierPlan p;
    p.vram_free_gib = (double) vram_free / (double) (1 << 30);
    size_t mn = (size_t) -1, mx = 0;
    for (size_t b : per_layer) {
        if (b == 0) continue;
        mn = std::min(mn, b);
        mx = std::max(mx, b);
    }
    if (per_layer.empty() || mx == 0) {
        p.why = "no expert tensors to size a tier from";
        return p;
    }
    p.slot_bytes_min = mn;
    p.slot_bytes_max = mx;
    // ---- what one resident expert of each layer costs, with the slot's own alignment
    std::vector<size_t> slot((size_t) n_layers);
    size_t widest = 0;
    for (int l = 0; l < n_layers; ++l) {
        slot[(size_t) l] = align_up(per_layer[(size_t) l], kAlign);
        widest = std::max(widest, slot[(size_t) l]);
    }
    const size_t stg_fixed = align_up(widest * (size_t) kStageSlabs, 4096);

    const size_t kAllocFloor = (size_t) 32 << 20;
    const double kAllocFrac = 0.005;
    auto overhead_for = [&](double arena_bytes) { return (size_t) (arena_bytes * kAllocFrac) + kAllocFloor; };
    const double host_cap = g4_resolve_host_cap_gib(host_cap_gib);
    const int h_max = n_layers * n_expert;

    // Prefix sums over rank order so every budget evaluation is O(1).
    std::vector<size_t> rank_slot((size_t) h_max, 0);
    size_t total_all_bytes = 0;
    for (int l = 0; l < n_layers; ++l) {
        total_all_bytes += (size_t) n_expert * slot[(size_t) l];
        for (int e = 0; e < n_expert; ++e) {
            const int32_t rk = rank.empty() ? -1 : rank[(size_t) l * (size_t) n_expert + (size_t) e];
            if (rk >= 0 && rk < h_max) rank_slot[(size_t) rk] = slot[(size_t) l];
        }
    }
    std::vector<size_t> pref_bytes((size_t) h_max + 1, 0);
    std::vector<int> pref_res((size_t) h_max + 1, 0);
    for (int i = 0; i < h_max; ++i) {
        pref_bytes[(size_t) i + 1] = pref_bytes[(size_t) i] + rank_slot[(size_t) i];
        pref_res[(size_t) i + 1] = pref_res[(size_t) i] + (rank_slot[(size_t) i] > 0 ? 1 : 0);
    }

    auto lay_h = [&](int h, std::vector<int>& lh) {
        lh.assign((size_t) n_layers, 0);
        for (int l = 0; l < n_layers; ++l)
            for (int e = 0; e < n_expert; ++e) {
                const int32_t r = rank.empty() ? -1 : rank[(size_t) l * n_expert + e];
                if (r >= 0 && r < h) ++lh[(size_t) l];
            }
    };
    auto vram_fits = [&](int hh, int slru_s) -> bool {
        const size_t core_b = align_up(pref_bytes[(size_t) hh], 4096);
        const size_t slru_b = slru_s > 0 ? align_up((size_t) slru_s * widest, 4096) : 0;
        const size_t tot_a = core_b + slru_b;
        const size_t need = reserve_bytes + stg_fixed + overhead_for((double) tot_a);
        const size_t room = vram_free > need ? vram_free - need : 0;
        return tot_a <= room;
    };
    auto cold_gib_of = [&](int hh) -> double {
        return (double) (total_all_bytes - pref_bytes[(size_t) hh]) / (double) (1 << 30);
    };

    const int h_start = std::min(h_max, want_h > 0 ? want_h : h_max);
    int h_full = h_start;
    for (; h_full >= 0; --h_full) {
        if (vram_fits(h_full, 0) && cold_gib_of(h_full) <= host_cap) break;
    }
    if (h_full < 0) {
        int h_vram = h_start;
        for (; h_vram >= 0; --h_vram) {
            if (vram_fits(h_vram, 0)) break;
        }
        const size_t need0 = reserve_bytes + stg_fixed + overhead_for(0.0);
        const size_t room0 = vram_free > need0 ? vram_free - need0 : 0;
        const double c_vram = h_vram >= 0 ? cold_gib_of(h_vram) : cold_gib_of(0);
        char b[512];
        if (h_vram > 0) {
            std::snprintf(b, sizeof b,
                          "no expert fits both budgets: VRAM free %.2f GiB, reserve %zu MiB, cold-set staging %.2f GiB "
                          "-> arena room %.2f GiB (fits up to h = %d), where the cold set is %.2f GiB against a "
                          "%.2f GiB pinned cap (try --host-cap %.1f or smaller --max-context)",
                          (double) vram_free / (double) (1 << 30), reserve_bytes >> 20,
                          (double) stg_fixed / (double) (1 << 30), (double) room0 / (double) (1 << 30), h_vram, c_vram,
                          host_cap, c_vram + 0.5);
        } else {
            std::snprintf(b, sizeof b,
                          "no expert fits: VRAM free %.2f GiB, reserve %zu MiB, cold-set staging %.2f GiB -> arena room "
                          "%.2f GiB, and the cold set at h = 0 would be %.2f GiB against a %.2f GiB pinned cap",
                          (double) vram_free / (double) (1 << 30), reserve_bytes >> 20,
                          (double) stg_fixed / (double) (1 << 30), (double) room0 / (double) (1 << 30), c_vram,
                          host_cap);
        }
        p.why = b;
        return p;
    }

    int core_h = h_full;
    int slru_slots = 0;
    const int res_full = pref_res[(size_t) h_full];
    const int cold_full = h_max - res_full;
    if (recency_frac > 0.0 && cold_full > 0 && res_full >= 64 && widest > 0) {
        const size_t full_arena_b = align_up(pref_bytes[(size_t) h_full], 4096);
        int target_slru = (int) std::floor((double) full_arena_b * recency_frac / (double) widest);
        target_slru = std::min(target_slru, std::max(0, h_max - 64));
        auto find_core_for_slru = [&](int s, int& out_ch) -> bool {
            // Find largest ch in [1, h_full] that fits VRAM with `s` SLRU slots.
            int lo = 1, hi = h_full, best = -1;
            while (lo <= hi) {
                const int mid = lo + (hi - lo) / 2;
                if (vram_fits(mid, s)) {
                    best = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            if (best < 0) return false;
            const int r_best = pref_res[(size_t) best];
            const int c_best = h_max - r_best;
            if (r_best < 64 || s > c_best || cold_gib_of(best) > host_cap) return false;
            out_ch = best;
            return true;
        };
        int lo = 0, hi = target_slru, best_s = 0, best_ch = h_full;
        while (lo <= hi) {
            const int mid = lo + (hi - lo) / 2;
            int ch = h_full;
            if (mid == 0 || find_core_for_slru(mid, ch)) {
                best_s = mid;
                best_ch = (mid == 0) ? h_full : ch;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        core_h = best_ch;
        slru_slots = best_s;
    }

    std::vector<int> lh;
    lay_h(core_h, lh);
    const size_t core_b = align_up(pref_bytes[(size_t) core_h], 4096);
    const size_t slru_b = slru_slots > 0 ? align_up((size_t) slru_slots * widest, 4096) : 0;
    const double a = (double) core_b / (double) (1 << 30);
    const double slru_g = (double) slru_b / (double) (1 << 30);
    const double c = cold_gib_of(core_h);
    const int r = pref_res[(size_t) core_h];

    p.stage_bytes = stg_fixed;
    p.h = core_h;
    p.lay_h = lh;
    p.resident = r;
    p.cold = h_max - r;
    p.slru_slots = slru_slots;
    p.slru_bytes = slru_b;
    p.slru_gib = slru_g;
    p.arena_gib = a;
    p.cold_gib = c;

    const int h_up = std::min(h_max, h_full + 1);
    const bool vram_bound = (h_full < h_max) && !vram_fits(h_up, 0);
    const bool host_bound = (h_full < h_max) && (cold_gib_of(h_up) > host_cap);
    const size_t tot_a = core_b + slru_b;
    const size_t need_at_h = reserve_bytes + stg_fixed + overhead_for((double) tot_a);
    const size_t room_at_h = vram_free > need_at_h ? vram_free - need_at_h : 0;
    char b[440];
    if (slru_slots > 0) {
        std::snprintf(b, sizeof b,
                      "h %d core + %d SLRU of %d (%s; arena %.2f+%.2f of %.2f GiB, cold-set staging %.1f MiB, %zu MiB "
                      "reserve; cold %.2f of %.2f GiB pinned; slot %.2f-%.2f MiB)",
                      core_h, slru_slots, h_max,
                      vram_bound ? (host_bound ? "bound by VRAM and pinned RAM" : "bound by VRAM")
                                 : (host_bound ? "bound by pinned RAM" : "fits both budgets"),
                      a, slru_g, (double) room_at_h / (double) (1 << 30), (double) stg_fixed / 1048576.0,
                      reserve_bytes >> 20, c, host_cap, (double) mn / 1048576.0, (double) mx / 1048576.0);
    } else {
        std::snprintf(b, sizeof b,
                      "h %d of %d (%s; arena %.2f of %.2f GiB, cold-set staging %.1f MiB, %zu MiB reserve; cold %.2f of "
                      "%.2f GiB pinned; slot %.2f-%.2f MiB)",
                      core_h, h_max,
                      vram_bound ? (host_bound ? "bound by VRAM and pinned RAM" : "bound by VRAM")
                                 : (host_bound ? "bound by pinned RAM" : "fits both budgets"),
                      a, (double) room_at_h / (double) (1 << 30), (double) stg_fixed / 1048576.0, reserve_bytes >> 20, c,
                      host_cap, (double) mn / 1048576.0, (double) mx / 1048576.0);
    }
    p.why = b;
    return p;
}

}  // namespace strata::models::gemma4
