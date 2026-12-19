// tests/core/ctx_bound_test.cpp - the --max-context boundary (MR-7c's `--max-context` / `--ctx`).
//
// The report that started this: `--max-context 32768` printed `READY 1048576` (the model's own ceiling), and the
// full-attention slots grew by doubling past what the run asked for.  The WIP bounded the growth at the run's context
// (`ctx_grow_cap`) and refused an over-long prompt (`ctx_fits`), and this test is the pair of properties that makes the
// pair safe, proved for every context the engine accepts rather than for the one sequence a run happens to reach:
//
//   1. **No row is ever written past the slot's cap.**  A sequence that fills to `ctx-1` grows the slot until every cell
//      it writes is inside the allocation; the store's own `pos >= cap` wall never has to fire.  The byte accounting is
//      checked too: `kv_store` addresses row `pos` of a cache of `cap` rows of `kv_row_bytes`, so the last written row
//      must end at or before the allocation's end.
//   2. **One past the context is refused, and nothing is written.**  `prefill`/`step` return false before the sequence
//      or the state moves, observed at the boundary (ctx-1 fits, ctx does not; a step at ctx-1 is accepted, the next is
//      refused; a two-row step that would straddle it is refused).
//
// It also pins the reading of the flag itself (`context_from_args`, the shared parser) so a run cannot serve a context
// different from the one the command line names - the second half of the same report.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "slender/core/ctx_bound.hpp"
#include "slender/runtime/cli.hpp"

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// The kernel side's shapes, as `ink2_kernels.hpp` declares them: 8 key/value heads of 128 values a row, and the three
// storage modes' row sizes.  Restated here (this test compiles without CUDA) and used for the byte arithmetic below.
constexpr int kKvRow = 8 * 128;                                  // KVROW
constexpr int kFloor = 4096;                                     // kFullCapFloor
constexpr int64_t kModeF32 = (int64_t) kKvRow * 4;               // 4,096 bytes
constexpr int64_t kModeQ8 = (int64_t) (kKvRow / 32) * 34;        // 1,088 bytes
constexpr int64_t kModeQ4 = (int64_t) (kKvRow / 32) * 18;        // 576 bytes

/// The row `pos` a store writes and the allocation it lands in, for a cache of `cap` rows the session sized.
struct Store {
    bool in_allocation;   ///< pos is a row this allocation holds
    int64_t offset;       ///< the byte offset of the row's first value
    int64_t bytes;        ///< the allocation's size
};

Store store_of(int64_t pos, int64_t cap, int64_t row_bytes) {
    return {pos >= 0 && pos < cap, pos * row_bytes, cap * row_bytes};
}

/// A session over the same rule the Inkling 2 session uses: it holds `held` tokens of a run of `ctx`, and a read or a
/// step is accepted only when the cells it wants are still inside the run's context.  The accepted writes are recorded,
/// so "no row written past the slot's cap" is an observation about the state, not about a return value.  The initial
/// cap is the floor (`init_slots` allocates `kFullCapFloor` before the sequence asks for more), which is why a run with
/// a context below the floor legitimately holds a bigger cache than the run needs.
struct BoundarySession {
    int64_t ctx = 0;
    std::vector<int64_t> written;   // the cells the accepted reads/steps fed
    int64_t cap = kFloor;           // the full-attention slot's cells (grows with the sequence)
    int64_t row_bytes = kModeQ8;

    explicit BoundarySession(int64_t context) : ctx(context) {}

    int64_t held() const { return (int64_t) written.size(); }
    int64_t room() const { return slender::core::ctx_room(ctx, held()); }

    /// the forward's order: `ensure_cap(need = the cell about to be written)` then `kv_store(pos = that cell)`
    void write_cell() {
        cap = slender::core::ctx_grow_cap((int) cap, kFloor, (int) held(), ctx);
        written.push_back(held());
        check(written.back() < cap, "a written cell is inside the slot's cap");
        check(store_of(written.back(), cap, row_bytes).in_allocation, "a written row is inside the allocation");
    }
    bool prefill(int64_t n) {
        if (!slender::core::ctx_fits(ctx, held(), n)) return false;   // refused before anything is written
        for (int64_t i = 0; i < n; ++i) write_cell();
        return true;
    }
    bool step(int64_t n) {
        if (!slender::core::ctx_fits(ctx, held(), n)) return false;
        for (int64_t i = 0; i < n; ++i) write_cell();
        return true;
    }
};

}  // namespace

int main() {
    // ---- 1. fill to ctx-1: accepted, every written row inside the slot, the refusal not needed yet --------------
    for (int64_t ctx : {256, 4096, 4097, 5000, 32768, 32769, 65536, 131072}) {
        BoundarySession s(ctx);
        check(s.prefill(ctx - 1), "a prompt of ctx-1 tokens is accepted");
        check(s.held() == ctx - 1, "the sequence holds ctx-1 tokens");
        check(s.room() == 1, "one cell left after ctx-1 tokens");
        check(s.cap <= std::max<int64_t>(kFloor, ctx), "the slot never passes the floor or the run's context");
        check(s.written.back() == ctx - 2, "the last prompt token wrote cell ctx-2 (its read stored it)");

        // ---- 2. one past ctx: refused, and nothing moves ------------------------------------------------------
        const int64_t before_written = s.held();
        const int64_t before_cap = s.cap;
        check(!s.prefill(2), "a read that would pass ctx is refused");
        check(s.held() == before_written, "the refused read wrote nothing");
        check(s.cap == before_cap, "the refused read grew nothing");

        // the last legal cell, then the one past
        check(s.step(1), "the token on cell ctx-1 is accepted");
        check(s.held() == ctx, "the sequence is full at ctx");
        check(s.written.back() == ctx - 1, "the last accepted token wrote cell ctx-1");
        check(s.cap == std::max<int64_t>(kFloor, ctx), "the slot is exactly the floor or the run's context when full");
        check(s.cap <= std::max<int64_t>(kFloor, ctx), "the slot never passes the floor or the run's context");

        // the byte accounting: on a run whose context is above the floor, cell ctx-1 is the allocation's final row
        if (s.cap == ctx) {
            const Store at_full = store_of(ctx - 1, s.cap, s.row_bytes);
            check(at_full.offset + s.row_bytes == at_full.bytes,
                  "cell ctx-1 is the final row of the allocation, with nothing to spare");
            const Store past = store_of(ctx, s.cap, s.row_bytes);
            check(past.offset == at_full.bytes, "the row the state must never write starts one row past the allocation");
            check(!past.in_allocation, "cell ctx is outside the allocation");
        }

        check(!s.step(1), "a step on the cell past ctx is refused");
        check(!s.step(2), "a two-row step past ctx is refused");
        check(s.held() == ctx, "the refused steps wrote nothing");
        check(s.cap == std::max<int64_t>(kFloor, ctx), "the refused steps grew nothing");
        check(s.room() == 0, "no cells left at ctx");

        // the same run under the other two storage modes: the row arithmetic is what makes the last cell safe
        for (int64_t rb : {kModeF32, kModeQ8, kModeQ4}) {
            check(store_of(ctx - 1, s.cap, rb).in_allocation, "cell ctx-1 is inside the allocation in every KV mode");
        }
    }

    // ---- a context under the floor: the slot keeps the cells it already holds, and a sequence still fits ----------
    // (a slot cannot hand cells back - the sequence stands on them - so the floor, not the context, is the cache size;
    // what must hold is that the cells written stay inside the cap, and the context, not the cap, is the refusal line.)
    for (int64_t ctx : {256, 512, 1000, 3000}) {
        BoundarySession s(ctx);
        check(s.prefill(ctx - 1), "a small context still takes a prompt of ctx-1 tokens");
        check(s.cap == kFloor, "the slot keeps the floor's cells, never shrinking to a smaller context");
        check(s.written.back() == ctx - 2, "the last prompt token wrote cell ctx-2");
        check(s.step(1), "the token on cell ctx-1 is accepted");
        check(!s.step(1), "the cell past a small context is still refused");
        check(s.held() == ctx, "the sequence stops at the context, not at the cache's size");
        check(s.cap == kFloor, "the refusal changed nothing about the allocation");
        for (int64_t cell : s.written)
            check(cell < s.cap && store_of(cell, s.cap, s.row_bytes).in_allocation,
                  "every cell a small context wrote is inside the floor-sized slot");
    }

    // ---- the growth rule itself: doubling, clamped, monotone, never above the floor or the context ---------------
    for (int64_t ctx : {256, 4096, 4097, 5000, 32768, 32769, 65536, 131072}) {
        const int64_t ceiling = std::max<int64_t>(kFloor, ctx);
        for (int64_t need = 0; need <= ctx + 8; ++need) {
            const int cap = slender::core::ctx_grow_cap(0, kFloor, (int) need, ctx);
            check((int64_t) cap <= ceiling, "a grown cap never passes the floor or the context");
            // in the contract (need < ctx) the cap covers the cell; at or past the context no growth is required,
            // because that cell is refused before it is ever written
            if (need < ctx) check(cap > need, "a grown cap covers the cell it was asked for");
            else check(cap == ceiling || cap > need, "a cell at or past the context never grows beyond what it holds");
            const int again = slender::core::ctx_grow_cap(cap, kFloor, (int) need, ctx);
            check(again == cap, "growing a cap that already covers the cell changes nothing");
            // the clamp never shrinks a live slot, whatever the context
            for (int64_t live : {0, 1, kFloor / 2, kFloor, 8192}) {
                const int64_t ask = live > 0 ? live - 1 : 0;
                const int kept = slender::core::ctx_grow_cap((int) live, kFloor, (int) ask, ctx);
                check((int64_t) kept >= live, "a clamp never hands back cells the sequence stands on");
            }
        }
        // the doubling sequence, from a cap clamped to the same ceiling the engine starts under
        int cap = (int) std::min<int64_t>(kFloor, ceiling);
        for (int i = 0; i < 40 && (int64_t) cap < ceiling; ++i) {
            const int next = slender::core::ctx_grow_cap(cap, kFloor, (int) cap, ctx);
            check((int64_t) next <= ceiling, "each growth step stays inside the ceiling");
            check(next == cap * 2 || (int64_t) next == ceiling, "the growth is a doubling, or the clamp");
            check(next > cap, "each growth step is a real increase");
            cap = next;
        }
        check((int64_t) cap == ceiling, "the doubling reaches the floor or the run's context");
    }

    // ---- the room/fits arithmetic, including the edges ---------------------------------------------------------
    check(slender::core::ctx_room(10, 0) == 10, "an empty sequence has the whole context");
    check(slender::core::ctx_room(10, 9) == 1, "one cell left at ctx-1");
    check(slender::core::ctx_room(10, 10) == 0, "no cells left at ctx");
    check(slender::core::ctx_room(10, 11) == 0, "a sequence past the context reports no room, never a negative");
    check(slender::core::ctx_fits(10, 9, 1), "the last cell fits");
    check(!slender::core::ctx_fits(10, 9, 2), "two cells do not fit at ctx-1");
    check(!slender::core::ctx_fits(10, 10, 1), "one past the context does not fit");
    check(slender::core::ctx_fits(10, 0, 10), "a read of the whole context fits an empty sequence");
    check(!slender::core::ctx_fits(10, 0, 11), "a read of the context plus one does not fit");
    check(slender::core::ctx_fits(10, 0, 0), "a read of nothing fits anywhere");
    check(!slender::core::ctx_fits(10, 0, -1), "a negative read is not a fit");

    // ---- the flag: what the run serves is what the command line says ---------------------------------------------
    {
        using slender::runtime::context_from_args;
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--max-context", a4[] = "32768";
        char* argv[] = {a0, a1, a2, a3, a4};
        check(context_from_args(5, argv, 4096) == 32768, "--max-context is what the session serves");
    }
    {
        using slender::runtime::context_from_args;
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf";
        char* argv[] = {a0, a1, a2};
        check(context_from_args(3, argv, 32768) == 32768, "no flag: the engine's own 32768, never the model's ceiling");
    }

    std::printf("ctx boundary: %d checks passed\n", checks);
    return 0;
}
