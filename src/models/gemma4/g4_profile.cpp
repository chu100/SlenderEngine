// src/models/gemma4/g4_profile.cpp - the tier's ranking file and the two-budget `h` (G1b-2).
#include <cmath>
#include <cstdlib>
#include <fstream>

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

G4TierPlan g4_plan_tier(int n_layers, int n_expert, const std::vector<size_t>& per_layer, const std::vector<int32_t>& rank,
                        size_t vram_free, size_t reserve_bytes, size_t staging_bytes, double host_cap_gib, int want_h,
                        int want_slots) {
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
    for (int l = 0; l < n_layers; ++l) slot[(size_t) l] = align_up(per_layer[(size_t) l], kAlign);

    // ---- VRAM: the arena, plus the COLD STAGING buffer, plus the allocator's own charge, must leave `reserve_bytes` free.
    // The staging is sized by the worst layer's cold set (g4_tier allocates exactly that), so it shrinks as h rises and
    // cannot be treated as a fixed constant: at h = 0 it is the whole file, at h = 128 a layer it is nothing.  Solving it
    // together with the arena is what keeps the 1,024 MiB floor from being spent by a buffer the plan never counted.
    //
    // `kAllocFloor` / `kAllocFrac` are MEASURED, not assumed, and the charge is a FRACTION of the allocation as well as a
    // floor: on this driver (CUDA 13.4, RTX 4070 Ti, WDDM) a 6.39 GiB arena plus a 529 MiB staging buffer left 977.6 MiB
    // free where the raw subtraction predicted 1,078.3 - a ~101 MiB charge - and at 64K a 2% smaller arena was still 2 MiB
    // over.  So the charge tracks the allocation.  0.5% + 32 MiB covers both observations, and `g4_tier` ALSO re-checks
    // cudaMemGetInfo after its allocations and refuses to open if the floor is missed: a wrong estimate here can never
    // become a silent breach, only a named failure.
    const size_t kAllocFloor = (size_t) 32 << 20;
    const double kAllocFrac = 0.005;
    auto overhead_for = [&](double arena_bytes) { return (size_t) (arena_bytes * kAllocFrac) + kAllocFloor; };
    const double host_cap = host_cap_gib;
    // `h` is a SLOT count over the whole table (h ranks resident), not a per-layer count: the ranking decides where they
    // land, and a routing profile is free to put 100 of layer 4's experts and 40 of layer 11's in the same budget.
    const int h_max = n_layers * n_expert;
    // Per-layer resident counts for a given h: rank < h is resident, so the count follows from the ranking.
    auto lay_h = [&](int h, std::vector<int>& lh) {
        lh.assign((size_t) n_layers, 0);
        for (int l = 0; l < n_layers; ++l)
            for (int e = 0; e < n_expert; ++e) {
                const int32_t r = rank.empty() ? -1 : rank[(size_t) l * n_expert + e];
                if (r >= 0 && r < h) ++lh[(size_t) l];
            }
    };
    // The staging the tier will allocate for this h: one ENTRY slab per pick of a step (16 covers every top-k these models
    // use), never the layer's whole cold set - a step does not stage its layer, it stages its eight picks.
    auto staging_for = [&](const std::vector<int>& lh) -> size_t {
        (void) lh;
        size_t widest = 0;
        for (int l = 0; l < n_layers; ++l) widest = std::max(widest, slot[(size_t) l]);
        return align_up(widest * (size_t) kStageSlabs, 4096);
    };
    auto cost = [&](const std::vector<int>& lh, double& arena_gib, double& cold_gib, int& resident, size_t& stage) {
        double arena = 0, cold = 0;
        resident = 0;
        for (int l = 0; l < n_layers; ++l) {
            // The arena is ONE allocation whose slot offsets are packed per layer, so the whole thing is rounded up to a
            // page (4 KiB) at the end - counted here so the budget sees the bytes cudaMalloc will really reserve.
            arena += (double) slot[(size_t) l] * (double) lh[(size_t) l];
            cold += (double) slot[(size_t) l] * (double) (n_expert - lh[(size_t) l]);
            resident += lh[(size_t) l];
        }
        arena = (double) (((size_t) arena + 4095) & ~(size_t) 4095);
        arena_gib = arena / (double) (1 << 30);
        cold_gib = cold / (double) (1 << 30);
        stage = staging_for(lh);
    };
    // The binding one is whichever leaves the smaller h.  Both are monotone in h (arena rises, cold falls), so a sweep
    // from the top is exact and cheap (30 layers x 128 ranks).
    //
    // `want_h` PINS h when it fits both budgets - that is what makes an A/B against the plan's h = 62 reproducible.  When
    // it does not (the pinned cap needs h >= ~56 on this card), the plan says so and falls through to the largest h that
    // does fit, rather than refusing to open: a --tier-h past the cap is a request the hardware cannot honour, and the
    // log line names it.
    std::vector<int> lh, lh_up;
    const int h_start = std::min(h_max, want_h > 0 ? want_h : h_max);
    int h = h_start;
    auto try_h = [&](int hh, double& a, double& c, int& r, size_t& stg) {
        lay_h(hh, lh);
        cost(lh, a, c, r, stg);
        const size_t need = reserve_bytes + stg + overhead_for((double) a * (double) (1 << 30));
        const size_t room = vram_free > need ? vram_free - need : 0;
        return a * (double) (1 << 30) <= (double) room && c <= host_cap;
    };
    for (; h >= 0; --h) {
        double a = 0, c = 0;
        int r = 0;
        size_t stg = 0;
        if (try_h(h, a, c, r, stg)) break;
    }
    if (h < 0) {   // not even h = 0 fits: report it, with the numbers that made it impossible
        lay_h(0, lh);
        double a0 = 0, c0 = 0;
        int r0 = 0;
        size_t st0 = 0;
        cost(lh, a0, c0, r0, st0);
        char b[400];
        std::snprintf(b, sizeof b,
                      "no expert fits: VRAM free %.2f GiB, reserve %zu MiB, cold-set staging %.2f GiB -> arena room "
                      "%.2f GiB, and the cold set at h = 0 would be %.2f GiB against a %.2f GiB pinned cap",
                      (double) vram_free / (double) (1 << 30), reserve_bytes >> 20, (double) st0 / (double) (1 << 30),
                      (a0 == 0 ? (double) vram_free / (double) (1 << 30) : 0.0), c0, host_cap);
        p.why = b;
        return p;
    }
    lay_h(h, lh);
    double a = 0, c = 0;
    int r = 0;
    size_t stg = 0;
    cost(lh, a, c, r, stg);
    p.stage_bytes = stg;
    p.h = h;
    p.lay_h = lh;
    p.resident = r;
    p.cold = (n_layers * n_expert) - r;
    p.arena_gib = a;
    p.cold_gib = c;
    lay_h(std::min(h_max, h + 1), lh_up);
    double a_up = 0, c_up = 0;
    int r_up = 0;
    size_t st_up = 0;
    cost(lh_up, a_up, c_up, r_up, st_up);
    const size_t room_at_h = vram_free > reserve_bytes + stg + overhead_for(a * (double) (1 << 30)) ? vram_free - reserve_bytes - stg - overhead_for(a * (double) (1 << 30)) : 0;
    const size_t room_up = vram_free > reserve_bytes + st_up + overhead_for(a_up * (double) (1 << 30)) ? vram_free - reserve_bytes - st_up - overhead_for(a_up * (double) (1 << 30)) : 0;
    const bool vram_bound = a_up * (double) (1 << 30) > (double) room_up;
    const bool host_bound = c_up > host_cap;
    char b[360];
    std::snprintf(b, sizeof b,
                  "h %d of %d (%s; arena %.2f of %.2f GiB, cold-set staging %.1f MiB, %zu MiB reserve; cold %.2f of "
                  "%.2f GiB pinned; slot %.2f-%.2f MiB)",
                  h, n_layers * n_expert,
                  vram_bound ? (host_bound ? "bound by VRAM and pinned RAM" : "bound by VRAM")
                             : (host_bound ? "bound by pinned RAM" : "fits both budgets"),
                  a, (double) room_at_h / (double) (1 << 30), (double) stg / 1048576.0, reserve_bytes >> 20, c, host_cap,
                  (double) mn / 1048576.0, (double) mx / 1048576.0);
    p.why = b;
    return p;
}

}  // namespace strata::models::gemma4
