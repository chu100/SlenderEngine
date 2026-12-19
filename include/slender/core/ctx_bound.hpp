// include/slender/core/ctx_bound.hpp - one definition of "the run's context" (MR-7c's --max-context), shared by the
// session that refuses a request and the state that grows behind it.
//
// Two layers have to agree on the same number, and neither may overshoot it:
//
//   * the session: how many tokens a sequence may still take (`ctx_room`), and whether a read or a step fits
//     (`ctx_fits`).  A request that would land one cell past the context is refused before the state is touched.
//   * the state: the full-attention slots double their cells with the sequence (`ctx_grow_cap`), and the doubling
//     stops at the run's context - so once the sequence reaches `ctx`, `cap == ctx`, and the last cell a sequence can
//     write is `ctx-1`, which is inside the allocation.  `kv_store`'s own `pos >= cap` check is then a second wall,
//     never the one that fires.
//
// Keeping the arithmetic here (instead of in two files) is what lets `tests/core/ctx_bound_test.cpp` prove the pair of
// properties directly - fill to ctx-1 is accepted, one past ctx is refused, and no cap ever exceeds ctx - for every
// (ctx, need) the engine allows, rather than for the one case a GPU run happens to reach.
#pragma once

#include <algorithm>
#include <cstdint>

namespace slender::core {

/// The cells a sequence of `held` tokens may take in a run of `ctx`.
inline int64_t ctx_room(int64_t ctx, int64_t held) noexcept { return std::max<int64_t>(0, ctx - held); }

/// Does a read of `n` tokens fit?  (The prefill check: `ctx - held >= n`, one past is a refusal.)
inline bool ctx_fits(int64_t ctx, int64_t held, int64_t n) noexcept {
    return n >= 0 && n <= ctx_room(ctx, held);
}

/// The capacity the full-attention slots grow to for a sequence that now needs cell `need` (its last written cell),
/// starting from `cap` (the floor when nothing is allocated yet).  Doubling, clamped to the run's context: a sequence
/// that has reached `ctx-1` has `cap == ctx`, so its last cell is the allocation's final row.
///
/// The clamp never shrinks: a run whose context is below the floor (started at `kFullCapFloor` cells before any
/// sequence asked for more) keeps the allocation it already has, because a slot cannot hand cells back - the sequence
/// stands on them.  The result is never below `cap` and never above `max(cap, ctx)`.
///
/// The contract is `need < ctx`: a caller that has a cell at or past the run's context refuses it (`ctx_fits`) instead
/// of asking for room.  For such an out-of-contract call the answer is still bounded and still never shrinks.
inline int ctx_grow_cap(int cap, int floor, int need, int64_t ctx) noexcept {
    const int start = cap > 0 ? cap : floor;
    const int bound = (int) std::max<int64_t>(start, std::max<int64_t>(floor, ctx));
    int want = start;
    while (want <= need && want < (1 << 30)) want *= 2;
    if (want > bound) want = bound;
    return want;
}

}  // namespace slender::core
