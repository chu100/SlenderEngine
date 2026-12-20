# What SlenderEngine changes

This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). Since 2026-11-06 it's based on upstream `v0.2.11` (engine 0.1.57); before that it was based on commit `c62d5e3` (engine 0.1.55). It makes Qwen3.8-Flash-Next IQ3_S
generate faster on one PC by changing software only: same model, quant, context and RAM tier size.

**The move to 0.2.11** is a merge of upstream `v0.2.11` into this branch, with this fork's engine commits replayed on top. The first merge left some out; they're back, all still off by default: PR #1 (`771cd474`, `effb88b9`, `382c3f11`), the engine part of `f0c9a5b3` (`SLENDER_ROUTE_TAIL_SKIP_FILE`, `SLENDER_PARK_TAIL_MAX`, `SLENDER_TIER_*_MIB`) and `SLENDER_SPEC_CUM_MIN`, which now only cuts the MTP's min-p window, never DFlash2's. With the MTP drafter, the 0.2.11 build measured the same as the 0.1.55 one (3 runs each, worklog).

**See every changed line:** [compare with upstream v0.2.11](https://github.com/rafid-dev/SlenderEngine/compare/c3b3f50...speed-fork).
**See every test, including what failed:** [docs/models/WORKLOG.md](docs/models/WORKLOG.md).
**How long prompts read in fewer passes (the prompt room):** [docs/models/PROMPT-ROOM.md](docs/models/PROMPT-ROOM.md).

## Defaults

Since 2026-11-07 the engine applies the fork's own settings by itself, so a plain start runs what the fork's launcher ran. A variable you set yourself, or one in a config's `"env"`, always wins. `SLENDER_FORK_DEFAULTS=0` turns all of them off and gives upstream's defaults. The engine names what it set in one line at start (`slender: fork defaults: ...`).

| Where | Set when unset | Why |
|---|---|---|
| Every build | `SLENDER_ROUTE_TAIL_SKIP=0`, `SLENDER_PREFILL_CPU_SHARE_MAX=1024`, `SLENDER_PF_SMALL=0` | No expert skipped, and 0.2.11's two prompt rules that change answers turned off. Answers are the full model's |
| Windows, NVIDIA, an IQ pack (`--pack`) | `SLENDER_UNBUFFERED_LOAD`, `SLENDER_RAM_ADAPT`, `SLENDER_COLD_OVERLAP`, `SLENDER_COLD_KEPT_READERS`, `SLENDER_PARTIAL_PIN`, `SLENDER_RAM_ADAPT_PAR`, `SLENDER_RAM_ADAPT_BG`, `SLENDER_KV_LEND`, `SLENDER_DIRECT_BATCH`, `SLENDER_STAGER_IN_PLACE`, `SLENDER_DENSE_ARENA` (all `=1`), `SLENDER_STAGER_RING=128`, `SLENDER_STAGER_THREADS=3`, `SLENDER_STAGER_BATCH=1`; a prompt lend cap of 90% | Measured lossless on the PC under Result. Each switch steps aside by itself where it doesn't apply (for example K/V lending without streamed int8 K/V, the arena when one allocation fails) |
| The same, with `--resident-budget-gib` (any size) | `SLENDER_RAM_THROUGH=1` | Read-through needs the RAM tier. Its loss at 14 GiB here came from memory pressure, not the size (see Read-through) |
| The same, with `--resident-budget-gib` on a PC with 28 GB of RAM or more | `SLENDER_PREFILL_AUTO_MAX=16384` | 50K prompts in 6 expert passes instead of 7 (+7.9%). An explicit ceiling skips the #2090 RAM guard, which was measured with the full `--resident-experts` copy, so smaller PCs keep the guard |
| Windows, NVIDIA, an IQ pack (`--pack`) | `SLENDER_HC_UPMIX=1` | The prompt path's hyper-connection up GEMM and mix as one kernel (sm_80+): 50K +4.3%, logits byte-identical. See [the prompt room page](docs/models/PROMPT-ROOM.md#also-on-by-default-since-2026-11-09-the-fused-hyper-connection-read) |
| The same, with `--serve` and `--draft dflash2` | `SLENDER_DF2_ROOM_MIN=4096`, `SLENDER_DF2_ROOM_CHUNK=1`, `SLENDER_DF2_ROOM_HEAD=1` | A prompt of 4,096+ new tokens borrows the drafter's weights and the output head for its buffers and reads in larger chunks: 50K +10-11%, 29K +14%. First-token KL 0.0003-0.0022. See [the prompt room page](docs/models/PROMPT-ROOM.md) |
| The same, with `--serve` and `--mtp` (no `--batch`) | `SLENDER_MTP_ROOM_MIN=4096`, `SLENDER_MTP_ROOM_CHUNK=1`, `SLENDER_MTP_ROOM_HEAD=1` | The same with the MTP drafter's experts: 50K +10-19.5%. A room that can't apply is left out with a note |

Per-PC settings stay in `FAST-SETUP.bat`: the RAM tier and headroom, worker and reader cores, and the second SSD. Linux, AMD and GGUF files get only the first row.

`FAST-SETUP.bat` asks whether to skip experts. No (the default) keeps skip 0. Yes writes `SLENDER_ROUTE_TAIL_SKIP=7` to its launcher: about 22% faster on the PC under Result, but answers change (KL 0.081). `--skip N` answers without asking.

## Result

Measured 2026-11-05 on Windows 11 26H2. Model card sampling, thinking on, a fresh engine per run, 3 runs a setting. i7-14700KF, 32 GB DDR5-6000, RTX 4070 Ti 12 GB, two 990 PRO 1 TB. IQ3_S, `--kv int8`, 262K context, 10 GiB tier, checkpoints off. 27 runs, 0 failed. Mean text tok/s (low-high).

| Engine | `--spec`, workers | Switches | SSDs | Text | After 26K file | Follow-up | Image | Prompt read | ms/step |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream | 3, 13 | Three memory switches | 1 | 28.2 (26.9-29.9) | 20.8 | 22.0 | 15.2 | 941 | 64.6 |
| **Upstream, best we tried** | 4, 7 on P-cores | Three memory switches | 1 | **30.0** (29.1-31.5) | 22.9 | 23.4 | 15.2 | 945 | 64.9 |
| Upstream | 3, 13 | Those + read overlap, page locking | 1 | 23.6 (23.2-24.2) | 17.8 | 17.4 | 14.5 | 931 | 75.4 |
| Upstream | 4, 7 on P-cores | Those + read overlap, page locking | 1 | 24.9 (23.2-26.1) | 15.6 | 18.5 | 16.1 | 938 | 78.2 |
| Upstream | 4, 13 | Those + read overlap, page locking | 1 | 22.3 (21.2-23.3) | 18.3 | 17.8 | 14.0 | 928 | 81.1 |
| Upstream | 3, 7 on P-cores | Those + read overlap, page locking | 1 | 24.2 (23.5-24.7) | 16.9 | 18.0 | 15.5 | 925 | 73.8 |
| This fork | 3, 13 | All, one SSD | 1 | 41.4 (40.4-42.5) | 35.6 | 34.6 | 31.8 | 948 | 41.6 |
| This fork | 4, 7 on P-cores | All, one SSD | 1 | 41.8 (39.8-42.8) | 33.8 | 32.0 | 30.5 | 932 | 43.7 |
| **This fork, best** | 4, 7 on P-cores | All | 2 | **48.9** (48.1-49.8) | 43.3 | 42.2 | 38.6 | 1,410 | 40.4 |

- **Best against best:** +39% on one SSD, +63% on two. The upstream best came about an hour after these fork runs and wasn't mixed in with them. The fork with two SSDs ran 45.9 in a later batch, closer to those runs, which would make it +53%.
- **Same settings:** +75% at `--spec 3` with 13 workers, +68% at `--spec 4` with 7. These flatter the fork. Upstream's read overlap creates threads for every layer, and upstream ran faster with overlap and page locking off. Which of the two costs it wasn't tested. The fork arms also have its own switches on.
- **The second SSD alone:** text +17%, prompt reading +51%. On one SSD the fork's code doesn't speed up prompt reading.
- **The gain is time per step, not tokens per step.** Tokens per step were 1.7-2.0 on every row.
- **Expert skip:** both engines ran upstream's default `SLENDER_ROUTE_TAIL_SKIP=7`. With it off, the fork's daily setup went from 45.9 to 35.9 tok/s (-22%), 3 runs each, mixed order. `tools/quant_quality.py` against skip 0, 4,995 positions, repeatable: KL 0.081, top-1 agreement 90.7%, perplexity 4.035 to 4.148, and on the agent text KL 0.196, 89.5%, 4.699 to 5.109. Upstream reports KL 0.003-0.006 on other packs and cards; the reason for the gap isn't established. A tool-call test like upstream #5225's was clean at both settings, 60 requests each. No task suite was run.

The three memory switches are `SLENDER_UNBUFFERED_LOAD`, `SLENDER_RESIDENT_HEADROOM_GIB=1.5` and `SLENDER_RAM_ADAPT`. Slender 0.2.10 hasn't been compared this way.

This has only been measured on the PC above. Other cards and CPUs may gain less or lose speed. The placement settings below are for this CPU's layout.

## The changes that matter

| Change | How to use it | On by default in this fork? | Where |
|---|---|---|---|
| **RTX 40 speed switches:** a `sm_89` table for 7 exact kernels the family had no table for | `SLENDER_SM89_PERF=0` turns it off | **Yes** | `src/core/nv_defaults.cpp` |
| **No extra copy on unbuffered reads:** a blob is read straight into its aligned buffer | `SLENDER_DIRECT_IN_PLACE=0` turns it off | **Yes, on Windows** | `src/core/expert_source.cpp` |
| **Reads split across two SSDs:** with a copy of `experts.bin` on a second drive, each read of 256 KiB or more takes half from each | `SLENDER_EXPERTS_MIRROR=<path>` | No | `src/core/expert_source.cpp` |
| **Kept reader threads:** read overlap no longer creates threads for every layer, which had used up its gain | `SLENDER_COLD_KEPT_READERS=1`, `SLENDER_COLD_READER_CPU=<first cpu>` | No | `src/core/expert_source.cpp` |
| **Parallel RAM moves during the draft** | `SLENDER_RAM_ADAPT_PAR=1`, `SLENDER_RAM_ADAPT_BG=1` | No | `src/program/generate.cpp`, `src/core/expert_source.cpp` |
| **Read-through RAM tier:** a missed expert's read lands straight in the RAM place of the layer's least used expert, instead of being copied there later. +5-13% at 10 GiB here, -19% at 14 GiB under memory pressure | `SLENDER_RAM_THROUGH=1`, `SLENDER_RAM_THROUGH_VERIFY=N` checks the tier against the file | Yes, with a RAM tier, since 2026-11-07 (see Defaults) | `src/core/expert_source.cpp`, `src/program/generate.cpp` |
| **K/V-tail lending:** the part of the pinned K/V copy that a request can't reach holds extra RAM-tier experts, so no new RAM is used. SSD misses -27%, short decode +11%, answers byte-identical at temperature 0 | `SLENDER_KV_LEND=1` | No | `src/core/expert_source.cpp`, `src/program/generate.cpp` |
| **In-place prompt stager:** while a prompt is read, a file-tier blob is read unbuffered straight into its pinned stage buffer, with no copy in between. With fewer, smaller reads it's +8.5% to +13.9% on prompt reading, and the CPU drops from 87% to 10% busy. Answers byte-identical at temperature 0 | `SLENDER_STAGER_IN_PLACE=1`, with `SLENDER_STAGER_THREADS=3`, `SLENDER_STAGER_BATCH=1`, `SLENDER_STAGER_RING=128` (tuned for two 990 PROs) | No | `src/core/expert_source.cpp`, `src/prefill/prefill.cpp` |

## Settings used for the result

`FAST-SETUP.bat` works these out for your PC ([README](README.md#easy-setup)). By hand, they are upstream options plus the switches above. Adjust the CPU numbers and the path for your PC.

```bat
set SLENDER_UNBUFFERED_LOAD=1
set SLENDER_RESIDENT_HEADROOM_GIB=1.5
set SLENDER_RAM_ADAPT=1
set SLENDER_RAM_THROUGH=1
set SLENDER_EXPERTS_MIRROR=C:\SlenderMirror\experts.bin
rem P-cores only, the host thread on the eighth
set SLENDER_POOL_CORES=2,4,6,8,10,12,14
set SLENDER_COLD_OVERLAP=1
set SLENDER_COLD_KEPT_READERS=1
set SLENDER_COLD_READER_CPU=22
set SLENDER_PARTIAL_PIN=1
set SLENDER_RAM_ADAPT_PAR=1
set SLENDER_RAM_ADAPT_BG=1
rem each SSD read is handed over as it lands, not in batches of 16
set SLENDER_DIRECT_BATCH=1
rem skip 0: no missed expert is skipped, so answers aren't changed by it
set SLENDER_ROUTE_TAIL_SKIP=0
rem not written by FAST-SETUP: K/V lending and the in-place prompt stager (tuned for two 990 PROs)
set SLENDER_KV_LEND=1
set SLENDER_STAGER_IN_PLACE=1
set SLENDER_STAGER_THREADS=3
set SLENDER_STAGER_BATCH=1
set SLENDER_STAGER_RING=128
```

Engine args: `--pool-workers 7 --spec 4 --spec-min-p 0.5 --adapt-swaps 24 --resident-budget-gib 10 --conversation-cache-mib 0 --max-context 262144 --kv int8 --pcie-frac 0`.

The dual SSD copy must be the same file as the pack's `experts.bin`. The engine only compares file sizes, so copy it again if the pack changes.

`FAST-SETUP.bat` no longer writes 14 GiB. It asks how much RAM to use, defaulting to 10 GiB on a 32 GB PC, and writes `--conversation-cache-mib 0`. [README](README.md#how-much-memory-it-uses) has the numbers for that setting and for running beside a large app.

## What setup installs

| Setting | What setup installs |
|---|---|
| Experts cached in RAM | **10 GiB**, or what you choose |
| Saved conversation checkpoints in RAM | **Off** |
| Drafting | DFlash2 (`"drafting": "dflash2"`, the server sets `--draft dflash2 --spec 6 --draft-conf 0.8`) when its drafter is in `Slender-data\dflash2`, else the MTP layer with `--spec 4 --spec-min-p 0.5`. The DFlash2 drafter is CC BY-NC-ND |
| CPU workers | One per P-core, leaving the first for the host (7 here) |
| SSDs | Two if you pick a second drive |
| Read-through | **On at 10 GiB or below** |

## Read-through

| Windows 26H2, 10 GiB, 3 runs each, mixed order | Off | On | Change |
|---|---:|---:|---:|
| Coding answers | 44.2 tok/s | 49.2 tok/s | +11% |
| Generating after a 50K prompt | 34.0 tok/s | 39.9 tok/s | +17% |
| Follow-up question | 36.7 tok/s | 41.5 tok/s | +13% |
| Whole run | 40.9 tok/s | 46.4 tok/s | **+13%** |
| Experts read from the SSD | 108,837 | 83,899 | -23% |
| Written to the page file | 0-0.8 GB/h | 0 GB/h | |

- **Other batches on this PC at 10 GiB:** +5.2%, +6.0% and +10.9% over the whole run. The gain varies, and "off" here is slower than in the table at the top, for reasons not established. The Windows update and other open apps both changed between them.
- **On the RTX 4060 8 GB laptop:** +30% and +15% on short prompts at 10 GiB, without and with read-ahead. At 16 GiB with the browser closed, +8-13% on short and long-context answers, and about flat on follow-ups. Measured and reported by that laptop's owner.
- **Correctness:** the whole cache was compared with the file up to about 80,000 reads on this PC and about 120,000 on the laptop, and nothing differed. With answers made repeatable on this PC at 10 GiB, the answers were the same with it on and off.
- **At 14 GiB on this 32 GB PC it lost about 19%** (40.3 against 49.5 tok/s). That's memory pressure, not the tier size: with that little RAM left the driver can't lock the whole cache, and reads landing in ordinary memory took about twice as long. A first test with ordinary memory at 10 GiB, one run each, was just as slow with plenty of RAM free. The RTX 4060 laptop gained 8-13% at 16 GiB. So a tier that fits your RAM keeps it on; a tier that crowds the RAM loses either way.
- **Not measured:** other amounts of RAM on this PC.

## Two SSDs alone

From an earlier stage of this fork, two 990 PRO, 4 runs each. With everything on, it hasn't been measured separately.

| | One SSD | Two SSDs | Gain |
|---|---:|---:|---:|
| Text generation | 42.2 tok/s | 47.4 tok/s | +12% |
| Reading a prompt | 997 tok/s | 1,389 tok/s | +39% |
| Generating after a 26K file | 31.4 tok/s | 37.3 tok/s | +19% |
| Follow-up question | 34.5 tok/s | 41.5 tok/s | +20% |
| Answering about an image | 24.8 tok/s | 31.6 tok/s | +28% |

Setup refuses a second partition of the same disk, hard disks and USB drives. To turn it off, run `FAST-SETUP.bat --no-mirror` and delete the `SlenderMirror` folder.

The copy is written with its whole size reserved first, so it lands in a few large pieces. A copy written as it goes on a well-used system drive came out in 68,990 pieces here, and about 880 experts (layers 27-36) read 3x slower from it: 820-1,048 µs against 283-304 µs one at a time, 2 GB/s against 7 with 3 threads. In the suite that showed no change in prompt reading, and decode after a 50K prompt was within noise (mean +14%). FAST-SETUP warns when an existing copy has more than 1,000 pieces; delete it and run setup again to rewrite it.

## Beside a large app

With Roblox Studio open using about 12 GiB, these settings kept writes to the page file at 0.0-0.1 GB/h (2 runs of about 3.5 minutes): `--max-context 65536 --resident-budget-gib 1 --pool-workers 4 --vram-reserve-mib 1024`, with no `--kv-resident`. Speed fell to about 20 tok/s at short context and 15 tok/s at 50K, and context is limited to 64K. Whether Studio stuttered wasn't measured.

## Answers

With `SLENDER_IQ_MT_MIN=1`, `SLENDER_ROUTE_TAIL_SKIP=0`, `SLENDER_PREFILL_CPU_SHARE=0` and `--prompt-cache 0 --adapt-swaps 0 --pcie-frac 0`, upstream, this fork
and the tuned setup at `--spec 3` gave byte-identical answers on 3 short prompts. `--spec 4` changes the wording on upstream and this fork alike. Partial page-locking's
PCIe path and the RAM moves did not run in that check. In normal use answers can vary between runs on any engine: `SLENDER_PREFILL_CPU_SHARE` splits short prompts by measured timing, and upstream's reproducibility list does not turn it off.

## Disk parking (opt-in)

The engine holds one conversation at a time. A request that doesn't continue it (an agent's subagent, a title, a second chat) or an engine restart
replaces it, and the next turn of the first conversation reads its whole history again: about two minutes at 150K tokens on this PC. With
`--park-dir DIR` (or `"park_dir"` in the config) the server keeps such conversations on the SSD as session files, using the engine's existing
`SAVE` / `RESTORE`, and restores one instead of reading it again (`serve/park.py`). No extra RAM, and nothing changes what the engine computes.

- **Park on switch:** before a request that leaves a conversation of 4,096+ tokens, that conversation is saved (skipped when its file is up to date).
- **Restore when it pays:** a saved file is restored when reading the tokens it covers would take longer than restoring the whole file
  (about 0.6 ms a token to read, 0.2 s + 17 µs a token to restore).
- **Idle save:** after `park_idle_s` (60) idle, a conversation that grew is saved again, so a restart or crash costs a restore, not a re-read.
- **Shared openings:** an opening that two new conversations share (an agent's system prompt and tools) is saved once on its own and restored for the next.
- **Queue:** while several requests wait, the one that continues the held conversation goes first, then the one with the least to read; after 20 s, arrival order.
- **Retention:** lifetimes from the last use (under 32K tokens 30 minutes, longer 24 hours, shared openings 7 days), a 24 GiB budget
  (`park_budget_gib`), at least 50 GB free on the drive (`park_min_free_gb`), a daily write cap (`park_write_cap_gb`, 200). `"park_private": true`
  halves the lifetimes and deletes the folder on a clean stop. The index keeps lengths, times and block hashes, never token ids or text; the files do
  hold the conversation, so keep the folder out of shared places.
- **Namespaces:** a request with `X-Slender-Park-Space: sandbox` parks apart (30-minute lifetimes) and never restores or evicts another's file.
- **Control:** `GET /v1/park` lists the files (sizes, ages), `POST /v1/park/clear` and `POST /v1/park/delete {"id": ...}` remove them; `/metrics` has a `park` block.
- **Not with `--parallel`** (the engine refuses session files there), and not for conversations with images.
- **Add `--session-save-reclaim` to the engine's args.** A save needs about 350 MB of RAM for a moment on top of the engine's 2.5 GiB free-RAM
  floor; with this flag the engine first drops its older in-RAM checkpoints (about 118 MB each), which a parked conversation no longer needs.
  Without it, a save on a PC with little free RAM is refused and that switch reads the conversation again, as before. With the in-RAM
  conversation cache off (`--conversation-cache-mib 0`) there is usually only the one checkpoint the file needs, so on a 32 GB PC with a
  10 GiB RAM tier (about 2.8 GiB free) the save also needs `--conversation-cache-min-free-mib 2048` (the floor that only saves and parking use).

## Also in the code, all off by default

| Switch | What it is | Result |
|---|---|---|
| `SLENDER_ROUTE_TRACE`, `SLENDER_WINDOW_TRACE`, `SLENDER_PROMPT_TRACE`, `SLENDER_ADAPT_TIMING` | Measurement only | |
| `SLENDER_MTP_TOP2` | Counts how often the draft's second choice was right (the calls were missing) | Measurement only |
| `SLENDER_RAM_ADAPT_ANY`, `SLENDER_RAM_ADAPT_ROUTED`, `_UNUSED`, `_PER` | More RAM moves | No gain: fewer file reads, but copying costs more |
| `SLENDER_SPEC_CUM_MIN` | Stops drafting on a low joint chance | Within noise or worse |
| `SLENDER_ADAPT_TAIL_WEIGHT`, `SLENDER_ADAPT_SSD_BOOST` | Cache scoring | Not used |
| `SLENDER_DIRECT_AHEAD` | Read-ahead from the router's prediction | The first version was about 18% slower. With `SLENDER_LOOKAHEAD_K=5`: +2.7% here, no gain on top of read-through, 45% of its reads wasted. More on an RTX 4060 laptop |
| `SLENDER_POOL_FUSED`, `SLENDER_IQ3_VBMI`, `SLENDER_LM_CPU_ROWS`, `SLENDER_HEAD_FAST_LOAD`, `SLENDER_HEAD_ALIAS_SHORT`, `SLENDER_REFILL_PINNED`, `SLENDER_EXPERTS_MIRROR_SHARE`, `SLENDER_POOL_PHASE_TIMING` | From PR #1, for 8 GB cards, see [its report](docs/models/LAPTOP-RTX4060.md) | Here `SLENDER_POOL_FUSED` gave about 0.5% over a whole run, and `SLENDER_IQ3_VBMI` can't run on this CPU. The others aren't measured alone here |
| `SLENDER_HEAD_ALIAS_NARROW` | With `--prefill-head-alias`, lends only the slots the chunk needs | About 9% faster than the full loan at the same chunk. With layer-major, long prompts are 6-18% faster, but its answers differ (KL 0.02 at 50K), so that stays off |
| `SLENDER_DIRECT_POLL`, `SLENDER_PROC_HIGH` | Polling and process priority | No gain |
| `SLENDER_PARK_TAIL_MAX` | Skips saving a conversation when only its last tokens were rewritten | Saved nothing: the RAM floor already refused those saves |
| `SLENDER_TIER_LOW_MIB`, `_HIGH_MIB`, `_STEP_MIB` | Resizes the RAM tier while running | Not used, no result recorded |
| `SLENDER_ROUTE_TAIL_SKIP_FILE=R` | The route tail skip from rank R, only for experts that would be read from the file. Changes answers | 10 GiB, 2 runs: about +12% at short context, +21% at 50K. Quality not measured |
| `SLENDER_DF2_ROOM_VERIFY=1` | Checks the output head's bytes after every reload by the prompt room (the room is on by default, see Defaults; this check is off) | Matched in every run |
| `SLENDER_DF2_PARK=N` | From the RX 6600 branch: parks the DFlash2 drafter in RAM while a long prompt's super-chunks read (layer-major, HIP) | Not measured on CUDA |

## Limits

- Only the CUDA build on Windows was built and run. The HIP, SYCL and Metal builds were not built, on either base.
- On the 0.2.11 base, the all-switches-off byte-identical check hasn't been repeated. K/V lending and the in-place stager were checked byte-identical on the 0.1.55 base.
- `nv_defaults_test` covers the `sm_89` table. Run it after building.
- Tokens per step moves about 8% between runs of the same settings, so a small gain needs many runs. Numbers before 2026-11-05 in the worklog mostly use temperature 0.6.
- On the 0.1.55 base, with all switches off, this branch gave byte-identical answers to the installed engine on 6 prompts at the settings under Answers, with `--adapt-swaps 1 --adapt-every 1000000`. `tools/test_setup_choices.py` has 2 errors in `test_the_encoder_is_built_native`, in code this branch doesn't change.

## Qwen3.6-35B-A3B on a 12 GB card

The `src/qwen35` path runs Qwen3.6-35B-A3B in hybrid mode on a 12 GB card with 32 GB of RAM at the full 262K context with an 8-bit K/V cache, short decode ~94-96 tok/s without MTP and ~134 with `--mtp 2` (one run, 2026-11-15; 106-119 on 2026-11-13), ~80-88 after a 50K-token prompt, a 50K prompt read at ~4,500 tok/s, and a follow-up that reads only its new tokens (~0.2 s) (RTX 4070 Ti, i7-14700KF, DDR5). `FAST-SETUP-35B.bat` installs and tunes it. The switches (all opt-in), the configuration and the measurements: [docs/archive/QWEN36-12GB.md](docs/archive/QWEN36-12GB.md).

The license is upstream's MIT license, unchanged.
