#pragma once
// Which single-request window graph to free when the next one cannot be instantiated for lack of VRAM (#3702).
// Header-only so a CPU test can run it (src/core/window_evict_test.cpp).

#include <cstdint>

namespace slender::core {

/// The size T (1..max_t) whose captured graph is freed first: the largest size other than `keep` (the one being
/// captured) and `pinned` (a window of that size was prelaunched and must stay), among those with a graph (`have[t]`).
/// The larger sizes cost the most VRAM and are asked for least often, and a freed size is captured again when it is
/// next needed.  0: nothing to free.
inline int pick_window_victim(const bool* have, int max_t, int keep, int pinned) {
    for (int t = max_t; t >= 1; --t) {
        if (t == keep || t == pinned || !have[t]) continue;
        return t;
    }
    return 0;
}

/// Least-recently-used window size T (1..max_t) among `have[t]`, excluding `keep` and `pinned`.
/// Evicts the smallest `last_used[t]` and breaks ties by largest `t` (larger graphs cost more VRAM and are rarer),
/// preventing ping-pong re-capture thrash when rare T=5..8 graphs would otherwise evict a hot T=4 graph.
/// 0: nothing to free.
inline int pick_window_victim_lru(const bool* have, const uint64_t* last_used, int max_t, int keep, int pinned) {
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int t = max_t; t >= 1; --t) {
        if (t == keep || t == pinned || !have[t]) continue;
        const uint64_t used = last_used != nullptr ? last_used[t] : 0;
        if (victim == 0 || used < oldest) {
            victim = t;
            oldest = used;
        }
    }
    return victim;
}

}  // namespace slender::core
