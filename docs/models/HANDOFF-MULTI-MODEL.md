# HANDOFF: SlenderEngine multi-model runtime refactor (MR), 2026-11-22

Self-contained state for the next coding agent. Branch **`refactor/mm-runtime`**, worktree
`D:\Projects\FlashNextStuff\SlenderEngine-refactor`, base tag **`inkling-native-parity`** (`598610ce`), HEAD the MR-6
commit on top of the MR-0b commit on top of **`05967d41`**, working tree clean. A copy of this file is committed at
`docs/models/HANDOFF-MULTI-MODEL.md`.

> **Status 2026-11-28 (MR-7a: LANDED, deterministic, every gate passes).** The full-attention nondeterminism is fixed and
> gate 4 now passes. **Root cause:** the model runs on a `cudaStreamNonBlocking` stream (`GpuModel::open`), but
> `ensure_cap`, `reset_state`, `ensure_work` and `ensure_bank` still used the **synchronous** `cudaMemset`/`cudaMemcpy`,
> whose ordering is only against the legacy default stream - so zeroing a lazily-allocated full-attention cache could race
> the `kv_store` and `attention_kernel` launches reading it. `reset_state` had a second, independent bug: it zeroed
> `WINDOW * KVROW * float` on every slot, but a full-attention slot was only allocated `s.cap` (256) positions, a
> **3 MiB write past the end** of the allocation.
>
> **The fix:** every runtime memset/copy is now the `...Async` form on `impl->stream` (`ensure_cap`, `reset_state`,
> `ensure_work`, `ensure_bank`, expert staging, weight uploads), each site waits before it frees or reuses a buffer,
> `reset_state` syncs on entry and exit and zeroes `(size_t) s.cap * KVROW * sizeof(float)`, the **8 full-attention slots
> are allocated up front in `init_slots`** at cap 256 (with `ensure_cap` still doubling for the 1,050-token wrap),
> `Dev::raw` drains the stream before a regrow, and `attention_n` asserts `HD == kAttnThreads` plus `n_k >= 1`.
>
> **Measured:** **3 consecutive p1 runs are byte-identical** (`max|d| 0.000000`, argmax `68014` each) where the old binary
> answered 68014 or 220. **Gate 4 p1..p8 x 16 steps PASSES** - 8/8 argmax, top-10 10/10 every row, worst max|d|
> **1.50e-04** (p2), rms 1.3e-05. Gate 5, 1,050-token SWA wrap vs `mr6/wrap-inc.bin`: max|d| **7.479e-03**, rms
> **1.665e-03**, argmax `[150107, 150130]` exact. Gate 6 isolation/reset: **bitwise, max|d| 0.0**, picks `[68014, 54756]`.
> Gate 3 `ink2_dump_cmp.py`: **190/190 tensors, 7/7 top-k, ids match, rc=0** on p1 (worst 1.400e-04) and p2 (1.101e-04).
> Clean Release build, `ctest -R "runtime_|sampling"` **4/4**, Qwen R0 **5/5 bitwise** vs `2026-11-22-tag`.
>
> **VRAM and timings:** dense **1.57 GiB** + 48 slots' state **0.332 GiB** = **1.90 GiB**, plus one layer's expert window.
> A 13-token p1 prefill is **81,041 ms** on the GPU against MR-6's CPU **51,716 ms**, because prefill is still one token at
> a time and each layer streams its whole expert pair over PCIe; 16 steps are **74,946 ms** GPU vs **111,756 ms** CPU
> (~4.7 s vs 7.0 s per step). Making prefill fast is **MR-7b's** job by the user's own scoping, not something this change
> attempts.
>
> **For MR-7b's residency plan the number it needs: Inkling 2's expert weights are 13,385.27 MiB = 13.07 GiB on disk**
> (NVFP4 10,935 MiB, Q5_K 891, Q5_0 668.25, Q4_K 364.5, IQ4_XS 344.25, IQ4_NL 182.25) in 48 tensors, average layer pair
> 557.7 MiB, largest 668.2 MiB (layer 20).

> **Status 2026-11-27 evening (MR-7a: HOLD, nothing committed).** A CUDA path for Inkling 2 now exists in
> `src/models/inkling2/`: `ink2_kernels.{hpp,cu}` (software NVFP4 dequant/GEMV with the UE4M3 sub-block scales, the
> K-quants Q5_K/Q4_K/IQ4_XS and Q5_0/IQ4_NL, a double-accumulator GEMV, the Situ MoE with the per-expert scales, the
> FP32 router with top-8 and clamped renorm, the SWA-ring and full-cache attention with `attn_rel_bias` padded by one zero
> row and the virtual zero sink, the static/dynamic convs, the softcap-30 head), plus `inkling2_gpu.{hpp,cu}` (the device
> model: dense weights resident 1.57 GiB, experts streamed per layer because 10.94 GiB does not fit beside them, 48 slots'
> caches and four conv histories each, the same prelude/pass/post-loop order as the host) and `ink2_dump.hpp` (the MR-0b
> dump, shared by both forwards). `--inkling-cpu` and `SLENDER_INK2_CPU=1` keep the MR-6 host forward as the oracle;
> `--inkling-replay` is unchanged. `src/models/qwen36/` and `src/runtime/` arithmetic are untouched (two CLI flags only).
>
> **Why it is a HOLD.** The build is clean (`slender-q36.exe` `3FFF6193...`, `slender.exe` `9C7F28A4...`), `ctest
> -R "runtime_|sampling"` is **4/4**, and Qwen R0 is **5/5 bitwise** against `2026-11-22-tag` (p1 `1f83e7b7...`, p2k
> `54ae66b0...`, pin16 + pin_slots32 bitwise) - so no shared code regressed. On the Inkling side the per-layer numbers
> are exact: slots 0-5 match the NumPy reference with worst per-slot deltas of 1.9e-6, 1.9e-6, 3.8e-6, 7.6e-6, 1.5e-5
> and 1.5e-5, and slot 11 matches through `moe` (1e-6 .. 7.6e-6). But slot 11's `attn_post` is **1.16e+02** - a ~4x
> error in the post-attn conv, the one tensor that breaks there - and **the logits go non-finite from the seventh
> token** of a 13-token prompt, so gate 3's 189-tensor comparison, gate 4's p1..p8 x 16 steps, gate 5's 1,050-token wrap
> and gate 6's reset parity cannot be measured. Nothing was committed.
>
> **Fixed on the way, each diagnosed from a dump:** `cudaMemcpy` does not order against a non-blocking stream (all host
> reads now go through one `read_back` helper); a dual `__restrict__` cache store silently dropped V (split into two
> kernels); `mix_states`' shared-memory carve-out overlapped its `double` arrays; the conv history was reading a buffer
> the R projection had overwritten (separate `xk`/`xv` now hold the pre-conv projections); `d_keep` was freed while async
> copies into it were in flight (now a member); `w.r` (384 floats) received a 1024-wide V column; and a full-attention
> slot's cache started at capacity 0 so every `kv_store` was refused. **Still open:** the token-6 fault - the first
> things to check are `ensure_cap` freeing a cache that earlier async copies still reference, a history read at
> `lag == filled`, and the `bank_n`/`prev_n` bookkeeping when a pass both pushes and mixes. `memtools/inkling/
> ink2_forward.py` now honours `INK2_SLOTS=<csv>` so any reference slot can be dumped for that comparison.

> **Status 2026-11-27 (MR-6 LANDED: stateful CPU incremental decode; nothing pushed).**
> `InkSession` now holds real decode state instead of re-running the sequence per token: **40 sliding-window slots with a
> 1,024-token KV ring** (every application whose weight block is a local block) plus **8 append-only full-attention
> caches** (logical 5, 11, 17, 23, 29, 35, 41, 47), and **48 × 4 short-conv histories** (K pre-conv, V pre-conv, attn-out
> pre/post, MoE pre/post). Depth banks and cross-pass messages need no cache — they are token-local — which is why 48
> `SlotState`s are the whole state. Prefill is **batched and fills that state in one pass** (so a prompt costs what the
> replay costs), and `--inkling-replay` keeps the whole-sequence forward as the permanent oracle. `SLENDER_INK2_COLS=<f>`
> dumps every column of one causal forward, which is how the gate compares 16-step decodes without paying the replay's
> O(n²) seventeen times a prompt.
>
> **Parity is bitwise.** All eight INK-0 prompts × 16 greedy steps: **every one of the 128 rows `max|d| 0.000000`**, rms 0,
> top-10 **10/10**, argmax match, every pick list reproduced from the logits. Isolation/reset (two runs in one process,
> the driver's `reset_all()` between them) is **byte-identical**, picks `68014, 54756`. The 1,024-token eviction is proven
> by a ring check over 2,048 writes (at every position the live window is exactly `min(pos+1, 1024)`, no stale key) plus
> a 1,050-token end-to-end incremental-vs-oracle comparison. Qwen R0 **5/5 bitwise** (`SLENDER_Q36_KV=q8_0`), `ctest`
> **4/4**. Only `src/models/inkling2/inkling2.cu` + the `--inkling-replay` flag in `cli.{hpp,cpp}` changed; `src/models/
> qwen36/` and `src/runtime/` arithmetic untouched.
>
> **Two pre-existing defects found and fixed:** `attn_rel_bias.weight` has `ne = [16, 1024]` (loads `[1024][16]`) and the
> attention clamps distance ≥ `RELEXT` to row `RELEXT = 1024` — one past the table; llama.cpp pads it by one zero row
> (`ggml_pad(..., 0, 1)`), the host path did not (it only survived by reading neighbouring heap). And `Hist::push`
> rotated from `NCONV-2` into `prev[i+1]`, writing index 3 of a 3-entry array.
>
> **Speed, measured (same binary, warm page cache, 13-token prompt, 16 steps):** replay 43,775 ms prefill + **881,785 ms**
> for 16 steps vs stateful 51,716 ms + **111,756 ms** — per step **55.1 s → 7.0 s, 7.9× faster**. Prefill is ~18 % slower
> because it also writes every slot's K/V and four conv histories (one-off). What still dominates a step is per-layer
> expert dequantization, which is MR-7's job. Detail: WORKLOG "MR-6".

> **Status 2026-11-26 (MR-0b LANDED as two commits on `refactor/mm-runtime`; nothing pushed).**
> **`05967d41`** ([Engine] Inkling 2: the depth mix has no virtual zero sink — 1 file, +1/−1) is the standalone bugfix; the
> **MR-0b** commit on top carries the diagnostic dumps (`SLENDER_INK2_DUMP_TENSORS=<dir>`, default off, plus the
> `head_rows`/`logit_cols` refactor) and the doc set.
>
> *Commit 1* fixes a pre-existing defect the MR-0b dumps exposed: `mix_states` added a virtual zero logit to the **depth**
> softmax, which the model does not have (llama.cpp's own graph uses `ggml_soft_max_ext` with no sink there; the sink
> belongs to the attention only). Measured on a clean Release build (198/198, 0 errors, `slender-q36.exe` sha256
> `DF90E260…`, `slender.exe` `A91969D2…`): `ctest` **4/4**, Qwen R0 **5/5 bitwise**, Inkling **8/8 argmax**, step1
> **54756**, max|d| vs INK-0 **0.56961-1.15696 → 0.31831-0.96749** and rms **0.11600-0.27091 → 0.07063-0.25730** (six
> prompts tighter, p2 wider 0.61161 → 0.96749). The decisive number is not the oracle band but that the C++ logits now
> equal the NumPy reference's to **2.6e-05** (p1) and **1.8e-05** (p2), where the old binary was 0.92-1.20 away.
>
> *Commit 2* (MR-0b) gates clean on the same tree: build 198/198, `ctest` **4/4**, Qwen R0 **5/5 bitwise** (and 5/5 against
> Commit 1), Inkling 8/8 + step1 **bitwise vs `05967d41`** with `max|d| 0.000000` (that reference is kept untracked in
> `mr6/post-fix-ref/` as MR-6's parent oracle), and `ink2_dump_cmp.py` **189/189 per-application tensors + 7/7 top-k on both
> p1 and p2** (worst 1.42e-4; logits 2.6e-05 / 1.8e-05). **MR-6 has not been started** — its acceptance band is exactly
> this tensor comparison. Detail: WORKLOG "MR-0b".
>
> **Environment trap found here:** every CUDA binary on this box (`slender-q36.exe` included, and even a minimal
> `cudaFree(0)` probe) crashes with `0xC0000005` **when launched from `D:\Projects\FlashNextStuff\…`**, while the identical
> binary (same sha256) runs clean from `D:\mr0b-run\`, `%TEMP%` or `C:\`. It is pre-existing (an old `build-inkling`
> binary shows it too). All gates were run from `D:\mr0b-run\` with the hashed binaries; `build-refactor`'s copies still
> crash in place.

> **Status 2026-11-24 (MR-5 committed `ca6de947`; branch `refactor/mm-runtime`, clean tree).**
> `src/qwen35/q36_engine.cu` is retired: `src/models/qwen36/` (`qwen36_engine.cu` 10,369 lines + `q36_swq.cu`,
> `q36_main.cpp`, `q36_kernels.cuh`, `q36_fa2q.cuh`, `q36_gdn_tc.cuh`), `src/models/inkling2/` (`inkling2.{hpp,cu}`,
> 1,041 lines: loader + `namespace ink2` + `InkBackend`/`InkSession`), `src/memory/` (621 lines: `detail`, `alloc`, `kv`,
> `transfer`, `blob_store`, `residency`), and `src/models/model_types.hpp` (116). `slender_memory` and `slender_inkling2`
> are new libraries; `slender_qwen35` compiles `src/models/qwen36/` + the manifest; `model_path` moved to
> `src/runtime/cli`; `kNeedsLegacyPath` moved to `include/slender/models/backends.hpp`. Measured on the committed tree
> (`build-refactor`, `slender-q36.exe` sha256 `F22D6110...`): both exes build, `ctest -R "runtime_|sampling"` 4/4, R0
> compare vs `2026-11-22-tag` **15/15** (Qwen p1/p2k/pin16 bitwise, placement identical, Inkling 8/8 + step1 bitwise
> `max|d| 0.000000`, speed16 32.0 vs 35.6), two-request `--batch 1/2` identical to the MR-3c reference, solo gate
> 10/10. The move is text-verified pure (`refactor-baseline/mr5_verify.py`: 11,844 original lines, 0 missing beyond 19
> documented seams; the line map is `refactor-baseline/mr5_split.py`). `place_experts` deliberately stayed with the
> engine - `Engine`'s 5,000-line inline struct would have to be hoisted into a header first; the machinery it uses
> lives in `src/memory/`. **Next: MR-0b, then MR-6/MR-7.** Detail: WORKLOG "MR-5". §1 and §6 below still describe the
> 2026-11-22 handoff point and are kept as written.

> **Status 2026-11-24: MR-3c is committed (`144d400b`); the branch is at that commit with a clean tree.**
> `Serve` now runs over `ModelBackend`/`Session` in `src/runtime/serve.{hpp,cpp}`, with MTP drafts/verify, pictures
> and checkpoints as `caps`-gated hooks. Gate at that tip: two sequential `GEN` requests under `--batch 1` and
> `--batch 2` identical to the pre-refactor binary, `q36_solo_gate.py` 10/10, R0 compare 15/15 (Qwen p1/p2k/pin16
> bitwise, placement identical, Inkling 8/8 + step1 bitwise), `ctest -R "runtime_|sampling"` 4/4. The multi-request
> blocker was a port defect — the non-admitted decode step built its row with the slot hard-coded to 0 — not
> placement (WORKLOG "MR-3c resolved"). **The next stage is MR-5.** §1 and §6 below describe the 2026-11-22 handoff
> point and are kept as written; read their tables together with this note.

## 1. Verified state at handoff (measured, this session)

Gate = `refactor-baseline/2026-11-22-tag` (R0) → `refactor-baseline/tip-2c598b9f`. Engine binary
`build-refactor/slender-q36.exe`, sha256 `1D8155EE0DF0DB988ACA29ABC15FF5B931FB12D992B6C4F617D270D182547EAA`;
no source under `src/`/`include/` changed between the MR-4 gate and the tip, so one binary produced every result below.

| Check | Result |
| --- | --- |
| Qwen p1 logits (29-token parity prompt, 2 rows) | **bitwise** equal to R0, `1f83e7b7759253e9b3fd5f42b785f23b2c48e6ce4330e31e5f963514655cc08c` |
| Qwen p2k logits (2,048 tokens) | **bitwise** equal, `54ae66b0236d53392c277dd68e036d37746b3b86b56c8dfc2dcaa1ec7c19ba5c` |
| Qwen pin_slots32 (placement pinned, `--expert-slots 32`) | **bitwise** equal |
| Qwen placement counters | identical: `32 of 256` experts a layer, chunk 2048, KV q8_0 0.73 GiB/session, same buffers line |
| Qwen speed16 (29-token prompt, 16 greedy steps, median of 2–3) | **32.9 tok/s** vs R0 35.6 (**−7.6 %**, gate band 25 %) |
| Qwen `--bench-pp 4096 --bench-tg 64` | 1,437 / 1,771 / 1,770 pp; 27.7 / 25.0 / **1.3** tg — the 1.3 is a thrash outlier, recorded as an observation, **never gated** (see §5) |
| Inkling 2, all eight INK-0 anchors through `--tokens` | **8/8 bitwise** equal to R0 (`max|d| 0.000000`, 200,058 values each); argmax 68014, 68014, 68014, 150721, 25, 68014, 68014, 68014 |
| Inkling step row (prompt + token 68014) | **bitwise** equal to R0's 14-token reference (`ink-p1-step1.bin`); greedy `68014, 54756` |
| Inkling `SLENDER_INK2_IDS` reference path | unchanged (no contract line) and **bitwise** equal to R0 |
| In-repo tests at the tip | **4/4**: `qwen35_sampling_test`, `runtime_sampling_test`, `runtime_registry_test`, `runtime_echo_backend_test` |
| `slender_runtime` contract proof | `runtime_echo_backend_test`: a third, non-transformer family registered with one line and driven through `runtime::run_plain` |

Artifacts (outside the repo, deliberate): `refactor-baseline/2026-11-22-tag/` (R0: logits, logs, ids, JSON),
`refactor-baseline/tip-2c598b9f/` (this gate), `refactor-baseline/mr4b/anchors/` (8 anchor ids + dumps),
`memtools/refactor/r0_baseline.py` (capture/compare tool).

**Failed or incomplete checks, stated plainly:** (a) the synthetic bench is not repeatable on this box (1.3–60.9
tok/s for the same binary) and is therefore not a gate; (b) speed16 is only a coarse ±25 % band, not a 1.5 % one;
(c) `slender.exe` (the Flash-Next entry) was **not built** in `build-refactor`, only `slender-q36`; (d) MR-3c..R9 are
not started.

## 2. Commits on the branch (oldest first)

| Commit | What | Gate |
| --- | --- | --- |
| `0b1cb81f` | MR-2: host sampler (`Sampling`, penalties, `draw_cands`, `sample`) → `src/runtime/`, new `slender_runtime` lib, qwen35 header a shim, unit test | bitwise Qwen p1/p2k/pin16, Inkling p1; 2 tests |
| `5b26cb53` | MR-3a: `run()`'s command line + "arguments → ready engine" → `detail::QwenOpts/qwen_parse_args/qwen_preflight/qwen_open` (pure move) | all logits bitwise, 6/6 |
| `56fd8be5` | MR-3b: the backend contract (`backend.hpp`), registry, manifest (`src/models/backends.cpp`), Qwen adapter; `run()` asks the registry | Qwen logits bitwise **through the contract**, placement identical, 3 tests |
| `abe68bce` | MR-4a: `--tokens` / `--bench-*` → `src/runtime/driver.cpp` over `Session`; shared `cli.{hpp,cpp}`; `ModelBackend::sync()` | bitwise, 6/6 |
| `cdc0c43b` | MR-4: Inkling 2 registered; `InkSession` = whole-sequence host forward; `SLENDER_INK2_IDS` keeps the direct path | 8/8 anchors bitwise, step row bitwise, env path bitwise, Qwen p1 bitwise |
| `549d0f1b` | MR-8: `tests/runtime/echo_backend_test.cpp`, a third family proving one-line registration; touches only `tests/` + CMake | 3/3 tests |
| `2c598b9f` | Docs: `docs/models/MODEL-BACKENDS.md` (contract, five steps to add a family, rules, gate recipe) | — |
| `ca6de947` | MR-5: `q36_engine.cu` split into `src/models/qwen36/`, `src/models/inkling2/`, `src/memory/` | R0 15/15 bitwise, ctest 4/4, pure move |
| `05967d41` | Inkling 2: the depth mix has no virtual zero sink (`mix_states` `den` starts at 0) — standalone bugfix | ctest 4/4, Qwen 5/5 bitwise, Inkling 8/8 + step1 54756, max\|d\| 0.32-0.97, C++ = NumPy at 2.6e-05 |
| *(MR-0b)* | Inkling intermediate dumps (`SLENDER_INK2_DUMP_TENSORS`, default off) + `head_rows`/`logit_cols` | build 198/198, ctest 4/4, Qwen 5/5, Inkling bitwise vs `05967d41`, 189/189 tensors + 7/7 top-k on p1/p2 |
| *(MR-6, this branch tip)* | Inkling stateful decode: 40 rings + 8 full caches + 48 × 4 conv histories, batched state-filling prefill, `--inkling-replay` oracle, `SLENDER_INK2_COLS` | 8/8 prompts × 16 steps **bitwise** (128/128 rows max\|d\| 0.000000), isolation/reset byte-identical, ring proven, Qwen 5/5, ctest 4/4 |

## 3. Architecture as built

Three layers, one thin contract, **no layer list, no graph DSL, no universal step order**.

- **A. Contract** `include/slender/runtime/backend.hpp`: `Session{slot, position, prefill(ids, n, ChunkSink&),
  step(Row*, n), pick(row), logits(row, dst, n), reset}`; `ModelBackend{info, caps, vocab, slots, session(i),
  reset_all, sync, report}`; `Row{session, tok[2], n}` (the engine's `Group`), `ChunkSink`, `BackendCaps`,
  `OpenRequest{argc, argv}`, `BackendFactory`. Virtual calls are O(1) per prompt chunk / decode window.
- **B. Backends**: `qwen35moe` = the existing `Model`/`Engine` wrapped by `QwenBackend`/`QwenSession` inside
  `src/qwen35/q36_engine.cu`; `inkling2` = `InkBackend`/`InkSession` beside `namespace ink2` in the same TU.
  Both keep their own state layout, execution order and kernels; the engine's buffers/graphs are untouched.
- **C. Shared**: `src/runtime/` — `sampling`, `registry` (arch → factory; registration is a **call**, idempotent,
  first-wins; a static initializer would be dead-stripped), `cli` (shared `EngineOpts`/`parse_engine_args`/`parse_ids`),
  `driver` (`run_plain` over any backend), plus the manifest `src/models/backends.cpp` (one line per family).
  Unchanged and shared: `src/kernels`, `src/prefill`, `src/artifact` (GGUF, dequant), `src/core` (Flash-Next, R9).

Capabilities without a contract hook (MTP drafting, vision, checkpoints, multi-slot batch) make the factory return
`slender::models::kNeedsLegacyPath` *before* touching CUDA; `run()` then takes the model's own path exactly as before.

## 4. Build and test (exact)

```
cmd /c D:\Projects\FlashNextStuff\build-refactor.bat        # MSVC 14.44 + nvcc 13.4, Ninja, sm_89, Release, tests ON
cd D:\Projects\FlashNextStuff\build-refactor
ctest -R "runtime_|sampling"                                 # 4/4
python memtools\refactor\r0_baseline.py qwen    --exe build-refactor\slender-q36.exe --out refactor-baseline\<step>
python memtools\refactor\r0_baseline.py speed   --exe build-refactor\slender-q36.exe --out refactor-baseline\<step> --reps 3
python memtools\refactor\r0_baseline.py inkling --exe build-refactor\slender-q36.exe --out refactor-baseline\<step>
python memtools\refactor\r0_baseline.py compare --a refactor-baseline\2026-11-22-tag --b refactor-baseline\<step> --speed-tol 25
```

Inkling one prompt through the backend (≈2.3 min per forward): `slender-q36 --model <inkling.gguf> --tokens @<ids>
--n 1 --dump-full-logits <out.bin>`; the 8-anchor sweep's ids/dumps are in `refactor-baseline/mr4b/anchors/`.
Qwen config is fixed at `--max-context 65536 --prefill auto --mtp 0 --pool-workers 19` and `SLENDER_Q36_KV=q8_0`.

Environment notes for the next session: this box's shell is denied writes under `state/`, `memtools/`, `logs/`
(use the editor tools there; artifacts belong in the workspace root like `refactor-baseline/`); `.git` writes and the
CMake/Ninja jobserver need an approved escalation; the model files are in `C:\Users\Rafid\.cache\huggingface\hub`
(21.11 GiB Qwen UD-Q4_K_M + its `.q36blobs`, 14.65 GiB Inkling UD-IQ4_XS).

## 5. Decisions and why (do not silently undo these)

1. **Bitwise logits are the correctness gate**, not the oracle band: the tag's build reproduces its own dumps byte for
   byte across build directories, so a move that shifts one float must fail.
2. **The synthetic bench is not gated.** The same binary measured 1.3–60.9 tok/s on it (hybrid mode, an 18.68 GiB
   file-mapped blob cache on a 32 GB box). Speed is a median-of-N 16-step decode within 25 %.
3. **Placement counters are compared separately** (`hybrid_layer`, `context`, `buffers`, `packed_giveback`), because on
   a 12 GB card placement decides the sampled text; identical text alone would not prove identical math.
4. **Registration is a call** (`slender::models::register_backends()` at the entry point), because `slender_qwen35` is a
   static library and a self-registering object can be dropped.
5. **Capabilities fall back rather than pretend** (`kNeedsLegacyPath`), which is why nothing that worked before changed
   behaviour.
6. **The Inkling replay stays** as the permanent correctness reference (`SLENDER_INK2_IDS`), and the backend's
   `InkSession` deliberately has the same shape until MR-6 gives it state.
7. **The recovery snapshot is a file archive, not a branch** (`backups/refactor-2026-11-22-daily-wip/`, 34 files,
   every SHA256 verified) so no commit was written for another session's work.
8. **Refactoring and new behaviour are separate commits**; the two behaviour-adding steps (Inkling backend, echo
   backend) are behind their own gates.

## 6. Exact remaining work, in order

| Step | Work | Files | Gate |
| --- | --- | --- | --- |
| **MR-3c (done, `144d400b`)** | `Serve` over the contract: replace `serve(Engine&)`'s direct `E.*` use with `Session::prefill/step/pick/logits` + a `caps`-gated capability interface for MTP drafts, vision and checkpoints; delete `kNeedsLegacyPath` for Qwen if the hooks cover them | `src/runtime/serve.{hpp,cpp}` (new), `src/qwen35/q36_engine.cu`, `src/models/backends.cpp` | same protocol trace via `tools/qwen35/q36_solo_gate.py`, `q36_batch_gate.py`; same text on a fixed seed; Qwen logits bitwise; Inkling unaffected |
| **MR-5 (done, `ca6de947`)** | Split `q36_engine.cu` (12.3k lines) into `src/models/qwen36/{model,engine,mixers,attention,experts,mtp,cache}.*`, `src/memory/{alloc,residency,transfer,blob_store}.*`, and move `namespace ink2` + the Inkling backend into `src/models/inkling2/`; per-file compile options (`q36_swq.cu`'s `--use_fast_math`) must travel | as listed; `CMakeLists.txt` | Qwen logits bitwise in every mode; placement counters identical; speed16 within band; Inkling 8/8 bitwise; LTO for the model lib if cross-TU inlining costs > bandwidth |
| **MR-0b** | `SLENDER_INK2_DUMP_TENSORS=<dir>`: per-application `l_in`/`l_out` plus Q/K/V/R/attn/router/expert/messages for chosen slots; a comparator against the NumPy dump | `src/models/inkling2/`, `memtools/inkling/` | **done (2026-11-26)**: switch default off with no math change; build 198/198, ctest 4/4, Qwen R0 5/5 bitwise, Inkling 8/8 + step1 **bitwise vs `05967d41`**, `ink2_dump_cmp` **189/189 tensors + 7/7 top-k on p1 and p2** (worst 1.42e-4). It found the depth-mix sink, fixed standalone in `05967d41` |
| **MR-6** | Inkling state: per-application KV + conv state, the depth bank and cross-pass messages in the session; incremental decode; the replay becomes `--inkling-replay` | `src/models/inkling2/inkling2.cu` (+ the flag in `cli.{hpp,cpp}`) | **done (2026-11-27)**: 40 × 1,024-token rings + 8 append-only full caches + 48 × 4 conv histories, batched prefill that fills the state; **8/8 prompts × 16 steps bitwise vs the causal oracle** (all 128 rows max\|d\| 0.000000, top-10 10/10), isolation/reset byte-identical, ring proven over 2,048 writes, Qwen 5/5 bitwise, ctest 4/4. Wall clock not yet faster: expert dequantization dominates (MR-7) |
| **MR-7a (landed 2026-11-28)** | Inkling on the GPU: software NVFP4 + K-quant GEMV, Situ MoE, SWA/full attention, convs, cross-pass control, depth mix, softcap head; `--inkling-cpu` keeps the host oracle | `src/models/inkling2/` | **All gates pass:** 3x p1 runs byte-identical (max\|d\| 0.000000, argmax 68014 x3); p1..p8 x 16 steps 8/8 argmax, top-10 10/10, worst max\|d\| 1.50e-04; 1,050-token wrap 7.479e-03 / rms 1.665e-03, argmax exact; isolation/reset bitwise 0.0; dump gate 190/190 + 7/7 top-k both prompts; build + ctest 4/4 + Qwen R0 5/5 bitwise. VRAM 1.90 GiB. GPU prefill 81.0 s vs CPU 51.7 s (sequential; MR-7b), 16 steps 74.9 s vs 111.8 s. Detail: WORKLOG "MR-7a: landed" |
| **MR-9 (R9)** | Flash-Next on the contract: `ExpertSource` behind a `memory::Residency` provider, `QsaState` behind its `Session`, `generate.cpp` reduced to the registry; **the refactor is not complete before this is validated** | `src/core/*`, `src/program/generate.cpp`, `src/models/qwen4exp/` | Flash-Next's identity gates + Q-STD; daily launcher files untouched |
| - **MR-7b is in (2026-11-29).** Inkling parity is clean (**argmax 68014, zero NaNs, logits max|d| 2.55e-05**) and the
  path is fast in both phases: **decode 62.4 ms/step = 16.0 tok/s** (q8_0; 17.9 on q4_0), falling to 14.7 / 14.3 / 3.3
  tok/s at 4K / 8K / 32K, and prefill **17.9 / 16.8 / 16.5 / 13.6 tok/s** at 1K / 4K / 8K / 32K - the 1,050-token prefill
  went **5,341 s -> 58.9 s (91x)**. Three structural bugs were fixed for parity: the pinned down-projection read out of
  the gate/up region (`L.host` instead of `+ L.gu_bytes`, the source of the L20/L21 NaN), the staging region sized for
  one token but written with a sub-batch (which zeroed whole tokens' columns), and the control `cat` layout
  (`[2][ncols][NE]` vs the GEMV's `[ncols][2*NE]`, exact only at ncols=1). `mix_states` is parallel now (PASS-NUMERICAL,
  1.68e-04 -> 1.26e-04). Spilled-expert service was chosen by measurement, not preference: **staging 2.002 ms/token vs
  UVA-direct 5.925 ms vs H2D ceiling 0.996 ms** for eight experts (`ink2_spill_bench`), so UVA stays an opt-in loser.
  **Gates:** build 288/288, ctest **4/4**, p1..p8 x 16 **128/128 argmax** (f32; 126/128 q8_0, one rank1/rank2 tie
  0.0076 apart), wrap argmax exact + top-10 10/10, tau >8,192 pass, 3x determinism **byte-identical**, isolation
  **bitwise**, Qwen R0 **3/3 bitwise** (517/517/541 slots), paging **0.000 GB/h**. VRAM **9.35 GiB** (dense 1.57 +
  resident experts 7.06 + staging 0.56 + state 0.153) and **6.01 GiB pinned** in host RAM; placement 13 resident
  (6-17 + 22) and 11 pinned (0-5, 18-21, 23), arena 6,156 MiB. **Open for MR-7c:** the 1,050-token wrap is max|d| 1.33
  against `mr6/wrap-inc.bin` where MR-7a had 7.48e-03 - bitwise chunk-invariant and 7.3e-05 at 128 tokens, so it is a
  length-accumulated difference (most likely attention f32 vs the host's double); and prefill's dense projections are
  still GEMV, not BF16 + cuBLAS Tensor Cores. Detail: WORKLOG "MR-7b".
MR-7b+ | Resume Inkling decoding/GPU work on the new backend (the original INK-7/8 rows) | — | the INK queue rows |

Also open, smaller: `gemma4` registration when MM2b-3 resumes (its loader is `load_gemma4` in the q36 TU); a
`--families` listing driven by the registry; `src/q35`'s old name in paths vs the family name.

## 7. Invariants the next agent must keep

- `speed-fork` (`700c374d`), `inkling-port` (`598610ce`), the daily checkout `SlenderEngine` (34 uncommitted
  entries), `SlenderEngine-mm`, `SlenderEngine-q36opt` and both backups are **untouched**; work only in
  `SlenderEngine-refactor` on `refactor/mm-runtime`.
- No merge back into the daily checkout without the user's word; no pushes.
- Every structural commit is a pure move with a bitwise gate; behaviour changes get their own commit and their own
  reference (the oracle or the replay).
- Numbers are tagged measured (with their folder) or estimate; an estimate is never a ceiling.
