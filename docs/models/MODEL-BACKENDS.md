# Adding a model family to SlenderEngine (the backend contract)

Status: MR-3…MR-8 of the multi-model refactor (`state/AUDIT-MULTI-MODEL.md`); design and remaining milestones in
`state/QUEUE-q36.md` rows MR-*. Flash-Next (`qwen4exp`) is not on this contract yet (R9).

## The three layers

| Layer | Where | Owns |
| --- | --- | --- |
| A. The contract | `include/slender/runtime/backend.hpp` | `ModelBackend`, `Session`, `Row`, `ChunkSink`, `BackendCaps` |
| B. A model backend | `src/models/<family>/` | its weights, its state layout, its execution order, its kernels |
| C. Shared infrastructure | `src/runtime/`, `src/memory/`, `src/kernels/`, `src/prefill/`, `src/artifact/` | GGUF access, dequant, GEMMs, MMQ, the CPU expert pool, residency, transfers, sampling, the plain driver, profiling |

The contract is deliberately small. There is **no layer list, no graph DSL and no universal step order**: a backend
builds its own order (Qwen's GDN/attention stack; Inkling's prelude → core ×3 → post-loop) and the runtime only
coordinates sessions, modes and resources.

```cpp
class Session {
    int slot() const;  int64_t position() const;
    bool prefill(const int32_t* ids, int64_t n, ChunkSink& sink);   // prompt chunks, cancellable
    bool step(const Row* rows, int n_rows);                          // stateful decode (1 row, or a verify window)
    int32_t pick(int row) const;                                     // greedy pick of the last step (device argmax)
    bool logits(int row, float* dst, int64_t n) const;               // one logit row
    void reset();                                                    // state to a fresh sequence; weights stay
};
class ModelBackend {
    const BackendInfo& info() const;   BackendCaps caps() const;
    int64_t vocab() const;  int slots() const;
    Session* session(int slot);        void reset_all();
    void sync();                       void report(std::FILE*);
};
```

## Adding a family

1. **Write the backend.** Implement `ModelBackend` and `Session` for the family. All architecture-specific state
   belongs in the session (attention cache, recurrent state, loop bank, convolutions, positions); the weights and
   any placement belong to the backend. A backend may be host-only (see `inkling2`'s session) or GPU-heavy
   (`qwen35moe`); the contract does not care.
2. **Export a factory:**
   ```cpp
   std::unique_ptr<slender::runtime::ModelBackend> mymodel_open(const slender::runtime::OpenRequest&, std::string& err);
   ```
   Read the flags you need from `req.argv` (the shared parser in `include/slender/runtime/cli.hpp` covers the common
   ones). Return `nullptr` and fill `err` on failure. If the request needs a capability the contract has no hook for
   yet, set `err = slender::models::kNeedsLegacyPath` and the entry path will take the model's own route.
3. **Register it:** one line in `src/models/backends.cpp`,
   `register_backend({{"my-arch", "My Model"}, &mymodel_open});` — `my-arch` is the GGUF `general.architecture`.
4. **Build it:** add the target and link it into `slender-q36`/`slender` (see `slender_inkling2`'s pattern). Adding a
   model library must not change another model's target.
5. **Gate it.** Capture the numbers before the change and compare after:
   - logits **bitwise** on fixed prompts when the change is a move (the R0 baseline is
     `refactor-baseline/2026-11-22-tag`; `memtools/refactor/r0_baseline.py compare --a … --b …`);
   - the model's own reference for a new path (Inkling: the eight INK-0 anchors, bitwise; Qwen: the recorded dumps);
   - `runtime_echo_backend_test`'s pattern for the contract itself.

## Rules the contract exists to enforce

- **O(1) virtual calls per prompt chunk and per decode window** — never per layer, expert or kernel. A backend's
  hot loop stays inside the backend and call-free across the contract.
- **No shared state framework duplication.** Residency, transfers and allocations are layer C; a backend asks for
  bytes, it does not grow its own tier manager. (The one exception on purpose: Flash-Next's SSD expert source stays
  as it is until R9, then becomes a residency provider.)
- **No per-model branches in shared code.** If the runtime needs to know a family's name, it is a capability or a
  hook, not an `if (arch == …)`.
- **The plain modes come free.** `--tokens`, `--bench-pp/--bench-tg` and (later) serve are layer C over `Session`;
  a backend that implements the contract gets them without writing a driver.

## Current families

| arch | backend | state | notes |
| --- | --- | --- | --- |
| `qwen35moe` | `src/models/qwen36/` (engine + adapter in `qwen36_engine.cu`, library `slender_qwen35`) | core path on the contract; serve over the contract (MR-3c) | RAM tier, VRAM slots, CPU pool, MTP drafts, checkpoints, vision |
| `inkling2` | `src/models/inkling2/` (library `slender_inkling2`) | host replay through the contract; `SLENDER_INK2_IDS` keeps the reference path | 24 blocks, loop ×3, relative bias, Situ MoE; state and GPU are MR-6/MR-7 |
| `echo-test` | `tests/runtime/echo_backend_test.cpp` | test only | the non-transformer proof that registration is one line |

The shared model definition both families fill (`Mat`, `Mix`, `Layer`, `Model`) is `src/models/model_types.hpp`; the
residency/transfer/blob-cache machinery is `src/memory/`. `src/models/backends.cpp` is still the only file that says
which families are in the build.
