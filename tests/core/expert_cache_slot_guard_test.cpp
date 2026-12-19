// SLENDER_MMQ_DIRECT: the expert cache's slot guard (set_slot_guard), slot_room and slot_tail on the uniform cache
// (open: off_ empty, the stride is the largest blob) and on the sized one (open_sized: off_ holds each slot's start).
// No guard asked (the default) must give today's sized layout byte for byte.  Needs a CUDA device (exits 77 without).
#include "slender/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    using slender::core::ExpertCache;
    std::string err;

    // slot_stride: the blob plus the guard, 256-byte aligned; guard 0 is the old (b + 255) / 256 * 256
    for (int64_t b : {1, 255, 256, 257, 1000, 2457600, 2949120, 3047424}) {
        check(ExpertCache::slot_stride(b) == (b + 255) / 256 * 256, "slot_stride without a guard is today's stride");
        check(ExpertCache::slot_stride(b, 256) == (b + 256 + 255) / 256 * 256, "slot_stride with a 256 B guard");
        check(ExpertCache::slot_stride(b, 256) - b >= 256, "a guarded slot has at least the guard after its blob");
    }

    // 1. uniform: off_ is empty; the guard is asked for but not applied (every slot is the largest blob)
    {
        ExpertCache c;
        c.set_slot_guard(256);
        if (!c.open(6, 3, 4, 1024, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        check(c.slot_guard() == 0, "uniform: no guard applied");
        for (int32_t s = 0; s < 6; ++s) {
            check(c.slot_room(s) == 1024, "uniform: slot_room is the blob size");
            check(c.slot_offset(s) == (uint64_t) s * 1024, "uniform: slot_offset");
        }
        // the last slot reads slot_offset(slots) - the end - without indexing an empty off_
        check(c.slot_tail(5, 1000, 24) == c.device_slot(5) + 1000, "uniform: the last slot's slack covers 24 B");
        check(c.slot_tail(5, 1000, 25) == nullptr, "uniform: the last slot has no room for 25 B past 1000");
        check(c.slot_tail(0, 1024, 0) == c.device_slot(0) + 1024, "uniform: need 0 at the slot's end");
        check(c.slot_tail(0, 1024, 1) == nullptr, "uniform: a full slot has no room");
        check(c.slot_tail(3, 512, 136) == c.device_slot(3) + 512, "uniform: a smaller blob's slack");
        check(c.slot_tail(-1, 10, 10) == nullptr && c.slot_tail(6, 10, 10) == nullptr, "uniform: a bad slot is null");
        c.close();
        check(c.slot_guard() == 0 && c.slot_tail(0, 10, 10) == nullptr, "uniform: closed");
    }

    // 2. sized without a guard (the default): today's layout, and slot_tail sees only the 256-byte rounding
    const std::vector<int64_t> blobs = {1000, 2457600, 700, 3047424, 256, 2949120};
    std::vector<uint64_t> plain(blobs.size() + 1, 0);
    for (size_t i = 0; i < blobs.size(); ++i) plain[i + 1] = plain[i] + ((uint64_t) blobs[i] + 255) / 256 * 256;
    {
        ExpertCache c;
        if (!c.open_sized(blobs, 3, 4, err)) { std::fprintf(stderr, "open_sized: %s\n", err.c_str()); return 1; }
        check(c.slot_guard() == 0, "sized, no guard: slot_guard 0");
        for (size_t s = 0; s <= blobs.size(); ++s) check(c.slot_offset((int64_t) s) == plain[s], "sized, no guard: today's offsets");
        check(c.slot_tail(0, 1000, 24) == c.device_slot(0) + 1000, "sized, no guard: the rounding's 24 B");
        check(c.slot_tail(0, 1000, 25) == nullptr, "sized, no guard: no more than the rounding");
        check(c.slot_tail(4, 256, 1) == nullptr, "sized, no guard: a blob of 256 has no room");
        check(c.slot_tail(5, 2949120, 1) == nullptr, "sized, no guard: the last slot (offset of the end)");
    }

    // 3. sized with the 256 B guard: every slot has >= 256 B after its blob; close() drops the applied guard and a
    //    reopen applies the kept request again
    {
        ExpertCache c;
        c.set_slot_guard(256);
        for (int round = 0; round < 2; ++round) {
            if (!c.open_sized(blobs, 3, 4, err)) { std::fprintf(stderr, "open_sized: %s\n", err.c_str()); return 1; }
            check(c.slot_guard() == 256, "sized, guard: slot_guard 256");
            uint64_t off = 0;
            for (size_t s = 0; s < blobs.size(); ++s) {
                const int32_t si = (int32_t) s;
                check(c.slot_offset(si) == off, "sized, guard: offsets");
                off += (uint64_t) ExpertCache::slot_stride(blobs[s], 256);
                check(c.slot_room(si) == (uint64_t) ExpertCache::slot_stride(blobs[s], 256), "sized, guard: slot_room");
                check(c.device_slot(si) == c.device_slot(0) + c.slot_offset(si), "sized, guard: device_slot");
                uint8_t* t = c.slot_tail(si, (uint64_t) blobs[s], 256);
                check(t == c.device_slot(si) + blobs[s], "sized, guard: slot_tail at the blob's end");
                check(c.slot_tail(si, (uint64_t) blobs[s], c.slot_room(si) - (uint64_t) blobs[s] + 1) == nullptr,
                      "sized, guard: no room past the slot");
            }
            check(c.slot_offset((int64_t) blobs.size()) == off, "sized, guard: the end");
            // the guard is writable device memory inside the arena (the prompt path zeroes it)
            uint8_t* t = c.slot_tail((int32_t) blobs.size() - 1, (uint64_t) blobs.back(), 256);
            check(t != nullptr && cudaMemset(t, 0, 256) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
                  "sized, guard: the last slot's guard can be zeroed");
            c.close();
            check(c.slot_guard() == 0 && c.slot_tail(0, 10, 10) == nullptr, "sized, guard: closed");
        }
        // asked for 0 again: today's layout
        c.set_slot_guard(0);
        if (!c.open_sized(blobs, 3, 4, err)) { std::fprintf(stderr, "open_sized: %s\n", err.c_str()); return 1; }
        check(c.slot_guard() == 0 && c.slot_offset((int64_t) blobs.size()) == plain.back(), "sized: guard reset to 0");
    }

    // 4. Item 7 Stage 4: per-tier sized VRAM slot pool planning (Q5_K / IQ4_XS / IQ3_S) & homogeneous invariance
    {
        constexpr uint64_t kQ5K = 2162688ull;    // 2.0625 MiB (Tier 0)
        constexpr uint64_t kIQ4XS = 1671168ull;  // 1.59375 MiB (Tier 1)
        constexpr uint64_t kIQ3S = 1351680ull;   // 1.2890625 MiB (Tier 2)
        constexpr int32_t kNL = 40, kNE = 256;
        // Build realistic 40x256 profile with 20% Q5_K, 25% IQ4_XS, 55% IQ3_S interleaved across ranks.
        std::vector<std::pair<int32_t, int32_t>> prof;
        prof.reserve((size_t) (kNL * kNE));
        for (int32_t e = 0; e < kNE; ++e)
            for (int32_t l = 0; l < kNL; ++l) prof.emplace_back(l, e);
        auto tier_blob = [](int32_t l, int32_t e) -> uint64_t {
            const int h = (int) ((l * 131 + e * 17) % 100);
            if (h < 20) return kQ5K;
            if (h < 45) return kIQ4XS;
            return kIQ3S;
        };
        // Check 8 GB (1707 uniform), 12 GB (3605 uniform), 16 GB (5684 uniform) budgets: expect ~+30%..+36% more slots.
        for (const int64_t uni : {int64_t{1707}, int64_t{3605}, int64_t{5684}}) {
            const uint64_t cap = (uint64_t) uni * kQ5K;
            const auto plan = slender::core::plan_mixed_sized_slots(prof, cap, 0, kQ5K, tier_blob);
            check(plan.uniform_slots == uni, "stage4 plan: uniform_slots matches cap/max_blob");
            check(plan.total_bytes <= cap, "stage4 plan: total_bytes stays within cap");
            check((int64_t) plan.slot_bytes.size() > uni * 125 / 100,
                  "stage4 plan: >+25% more VRAM slots on 3-tier mixed pack");
            check(plan.tiers.size() == 3, "stage4 plan: 3 distinct tier sub-pools");
            int64_t sum_tiers = 0;
            for (const auto& tc : plan.tiers) sum_tiers += tc.second;
            check(sum_tiers == (int64_t) plan.slot_bytes.size(), "stage4 plan: tier counts sum to total slots");
            check(plan.tiers[0].first == kQ5K && plan.tiers[1].first == kIQ4XS && plan.tiers[2].first == kIQ3S,
                  "stage4 plan: tiers sorted descending by stride");
        }
        // Homogeneous pack: 0% behavior change (exact uniform slot count, single tier).
        const uint64_t homo_cap = 3605ull * kIQ4XS;
        const auto homo = slender::core::plan_mixed_sized_slots(
            prof, homo_cap, 0, kIQ4XS, [](int32_t, int32_t) { return kIQ4XS; });
        check((int64_t) homo.slot_bytes.size() == 3605 && homo.uniform_slots == 3605,
              "stage4 plan: homogeneous pack keeps exact uniform slot count");
        check(homo.tiers.size() == 1 && homo.tiers[0].first == kIQ4XS && homo.tiers[0].second == 3605,
              "stage4 plan: homogeneous pack has 1 tier");
    }

    // 5. Item 7 Stage 4: real GPU VRAM overflow refusal, canary isolation & hierarchical reclaim on 3-tier slots
    {
        constexpr int64_t kQ5K = 2162688;
        constexpr int64_t kIQ4XS = 1671168;
        constexpr int64_t kIQ3S = 1351680;
        const std::vector<int64_t> tier_slots = {kQ5K, kIQ4XS, kIQ3S, kIQ3S};
        ExpertCache c;
        if (!c.open_sized(tier_slots, 2, 8, err)) { std::fprintf(stderr, "open_sized stage4: %s\n", err.c_str()); return 1; }
        const auto tc = c.slot_tier_counts();
        check(tc.size() == 3 && tc[0].first == (uint64_t) kQ5K && tc[0].second == 1 &&
              tc[1].first == (uint64_t) kIQ4XS && tc[1].second == 1 &&
              tc[2].first == (uint64_t) kIQ3S && tc[2].second == 2,
              "stage4 gpu: slot_tier_counts matches 3-tier layout");

        std::vector<uint8_t> big_blob((size_t) kQ5K, 0xEE);
        std::vector<uint8_t> mid_blob((size_t) kIQ4XS, 0xCC);
        std::vector<uint8_t> small_blob((size_t) kIQ3S, 0x5A);
        std::vector<uint8_t> canary_blob((size_t) kIQ3S, 0xA5);

        check(c.fill_slot_blocking(3, canary_blob.data(), err, kIQ3S), "stage4 gpu: fill canary slot 3");
        // Overflow guard: Q5_K and IQ4_XS MUST be refused into an IQ3_S slot (slot 2), leaving slot 3 untouched!
        check(!c.fill_slot_blocking(2, big_blob.data(), err, kQ5K), "stage4 gpu: refuse Q5_K into IQ3_S slot (blocking)");
        check(!c.fill_slot_queued(2, mid_blob.data(), err, kIQ4XS), "stage4 gpu: refuse IQ4_XS into IQ3_S slot (queued)");
        check(!c.fill_slot(2, big_blob.data(), nullptr, err, kQ5K), "stage4 gpu: refuse Q5_K into IQ3_S slot (async)");
        check(c.verify_slot(3, canary_blob.data(), err, kIQ3S), "stage4 gpu: canary slot 3 untouched after overflow refusal");

        // Normal exact-tier fill into slot 2 + verify both neighbors.
        check(c.fill_slot_blocking(2, small_blob.data(), err, kIQ3S), "stage4 gpu: exact IQ3_S fill into slot 2");
        check(c.verify_slot(2, small_blob.data(), err, kIQ3S), "stage4 gpu: verify slot 2");
        check(c.verify_slot(3, canary_blob.data(), err, kIQ3S), "stage4 gpu: verify slot 3 still intact");

        // Hierarchical placement: IQ3_S fits in Q5_K slot 0, then Q5_K reclaims slot 0 cleanly.
        check(c.fill_slot_blocking(0, small_blob.data(), err, kIQ3S), "stage4 gpu: IQ3_S hierarchical fill into Q5_K slot 0");
        check(c.verify_slot(0, small_blob.data(), err, kIQ3S), "stage4 gpu: verify IQ3_S inside Q5_K slot 0");
        check(c.fill_slot_blocking(0, big_blob.data(), err, kQ5K), "stage4 gpu: Q5_K reclaim of slot 0");
        check(c.verify_slot(0, big_blob.data(), err, kQ5K), "stage4 gpu: verify Q5_K after reclaim of slot 0");
        c.close();
    }

    // 6. Item 7 Stage 4: hierarchical adaptive swap matcher & ADAPT_FETCH=2 victim safety
    {
        constexpr uint64_t kQ5K = 2162688ull;
        constexpr uint64_t kIQ4XS = 1671168ull;
        constexpr uint64_t kIQ3S = 1351680ull;
        using slender::core::MixedAdaptCand;
        using slender::core::MixedAdaptVict;
        using slender::core::MixedAdaptSwap;

        // 6a. Q5_K candidate NEVER lands in IQ4_XS or IQ3_S slot even if victims have u=0.0.
        {
            std::vector<MixedAdaptCand> cands = {{10.0f, 0, 0, 1, kQ5K, kQ5K}};
            std::vector<MixedAdaptVict> victs = {
                {0.0f, 100, 0, 2, 10, kIQ3S, kIQ3S, true},
                {0.0f, 101, 0, 3, 11, kIQ4XS, kIQ4XS, true},
            };
            std::vector<MixedAdaptSwap> out;
            slender::core::pick_mixed_adaptive_swaps(cands, victs, 1.0f, false, out);
            check(out.empty(), "stage4 adapt: Q5_K refuses smaller IQ4_XS/IQ3_S slots");
        }

        // 6b. Pass 1 exact-size preference preserves Q5_K slot for Q5_K candidate even when IQ3_S candidate is hotter.
        {
            std::vector<MixedAdaptCand> cands = {
                {9.0f, 0, 0, 10, kIQ3S, kIQ3S},
                {6.0f, 1, 0, 11, kQ5K, kQ5K},
            };
            std::vector<MixedAdaptVict> victs = {
                {0.0f, 100, 0, 20, 0, kQ5K, kQ5K, true},
                {0.5f, 101, 0, 21, 1, kIQ3S, kIQ3S, true},
            };
            std::vector<MixedAdaptSwap> out;
            slender::core::pick_mixed_adaptive_swaps(cands, victs, 1.0f, false, out);
            check(out.size() == 2, "stage4 adapt: exact-tier Pass 1 pairs both candidates");
            bool q5k_got_q5k = false, iq3s_got_iq3s = false;
            for (const auto& s : out) {
                if (s.in == 11 && s.out == 20) q5k_got_q5k = true;
                if (s.in == 10 && s.out == 21) iq3s_got_iq3s = true;
            }
            check(q5k_got_q5k && iq3s_got_iq3s, "stage4 adapt: Pass 1 gives Q5_K->Q5_K and IQ3_S->IQ3_S");
        }

        // 6c. Pass 2 hierarchical upward fallback + later Q5_K reclaim (slot_room stays kQ5K!).
        {
            std::vector<MixedAdaptCand> cands = {{9.0f, 0, 0, 10, kIQ3S, kIQ3S}};
            std::vector<MixedAdaptVict> victs = {
                {12.0f, 5, 0, 21, 1, kIQ3S, kIQ3S, true},   // exact-tier slot is too hot
                {0.0f, 100, 0, 20, 0, kQ5K, kQ5K, true},    // larger slot is dead cold
            };
            std::vector<MixedAdaptSwap> out;
            slender::core::pick_mixed_adaptive_swaps(cands, victs, 1.0f, false, out);
            check(out.size() == 1 && out[0].in == 10 && out[0].out == 20,
                  "stage4 adapt: Pass 2 lets hot IQ3_S borrow cold Q5_K slot");
            // Next round: hot Q5_K reclaims slot 0 (which still has slot_room == kQ5K even though occupant is IQ3_S!).
            std::vector<MixedAdaptCand> cands2 = {{15.0f, 0, 0, 30, kQ5K, kQ5K}};
            std::vector<MixedAdaptVict> victs2 = {{2.0f, 50, 0, 10, 0, kQ5K, kIQ3S, true}};
            std::vector<MixedAdaptSwap> out2;
            slender::core::pick_mixed_adaptive_swaps(cands2, victs2, 1.0f, false, out2);
            check(out2.size() == 1 && out2[0].in == 30 && out2[0].out == 10,
                  "stage4 adapt: hot Q5_K reclaims Q5_K slot currently holding IQ3_S");
        }

        // 6d. Complement RAM safety: IQ3_S cannot evict VRAM-only Q5_K when complement_ram==true.
        {
            std::vector<MixedAdaptCand> cands = {{9.0f, 0, 0, 10, kIQ3S, kIQ3S}};
            std::vector<MixedAdaptVict> victs = {
                {0.0f, 100, 0, 20, 0, kQ5K, kQ5K, /*has_ram_copy=*/false},
            };
            std::vector<MixedAdaptSwap> out;
            slender::core::pick_mixed_adaptive_swaps(cands, victs, 1.0f, /*complement_ram=*/true, out);
            check(out.empty(), "stage4 adapt: complement RAM rejects IQ3_S evicting VRAM-only Q5_K");
        }

        // 6e. ADAPT_FETCH=2 hierarchical matcher: exact-tier first, upward fallback second, zero overflow.
        {
            const float cu[3] = {10.0f, 8.0f, 7.0f};
            const uint64_t creq[3] = {kIQ3S, kQ5K, kIQ4XS};
            const int32_t ve[3] = {100, 101, 102};
            const float vu[3] = {0.0f, 0.5f, 0.2f};
            const uint64_t vrm[3] = {kQ5K, kIQ3S, kIQ3S};
            int32_t matched[3] = {-1, -1, -1};
            slender::core::match_fetch_victims_hierarchical(cu, creq, 3, ve, vu, vrm, 3, 0.5f, matched);
            // cand 0 (IQ3_S, 10.0) gets coldest IQ3_S victim 102 (0.2) in Pass 1;
            // cand 1 (Q5_K, 8.0) gets Q5_K victim 100 (0.0) in Pass 1;
            // cand 2 (IQ4_XS, 7.0) CANNOT take remaining IQ3_S victim 101 -> -1!
            check(matched[0] == 102 && matched[1] == 100 && matched[2] == -1,
                  "stage4 fetch: exact-tier Pass 1 + hard refusal of IQ4_XS into IQ3_S slot");
        }
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "expert cache slot guard: %d checks failed\n", g_fail);
        return 1;
    }
    std::puts("expert cache slot guard: uniform, sized, guard, and stage 4 mixed-tier tests passed");
    return 0;
}
