# SlenderEngine on Two or More GPUs (Layer Split & Tensor Parallel)

This page documents multi-GPU **pipeline layer-split** execution (`--layer-split`, `--gpu 0,1[,2,3]`) across 2 or more NVIDIA or AMD GPUs.

> [!NOTE]
> - **Unified Single-Binary `--tp [N|auto]` (Linux & Windows MSVC + WDDM):** Multi-GPU TP (`--tp 2`, `--tp 4`, `--tp auto`, `--tp-weights auto`) is **built directly into the single `slenderengine` / `slenderengine.exe` binary** by default on CUDA — zero separate `-split-*` executables needed! Pass `--tp auto` with `--gpu 0,1[,2,3]` to automatically choose between **Weighted Asymmetric Tensor Parallelism** (`--tp-weights auto|w0,w1,...`) and **Smart Asymmetric Layer-Split** (`--layer-split`, documented below) — see [SPLIT_ENGINE.md](SPLIT_ENGINE.md) and [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#multi-gpu-2x--4x).
> - **Native `--kv nvfp4` (`-45%` KV VRAM):** Works across TP2/TP4 and single-GPU (`2.23 GiB/card` for TP4 1M context, `-5.50 GiB` total; `0.95 GiB/card` for TP2 256K).
> - **Current multi-GPU benchmarks:** Legacy Slender 0.1.x Flash-Next tables have been removed from this page. See [BENCHMARKS.md](BENCHMARKS.md) for verified 2× TP2, 4× TP4, and 4× PP4 Qwen4 measurements.
> - **Environment variables:** Canonical prefix is `SLENDER_*` (run `slenderengine --help-env`); legacy `SLENDER_*` names remain accepted transparently as aliases.

> **On this page:** [Using it](#using-it) · [Mismatched GPUs, `--tp auto`, `--kv nvfp4` & Multi-GPU LoRA](#mismatched-gpus---tp-auto---kv-nvfp4--multi-gpu-lora) · [Prefill-Pinned Mismatched Rigs (`--prefill-gpu`)](#prefill-pinned-mismatched-rigs---prefill-gpu) · [Cross-NUMA & Mixed V100 + P100](#cross-numa--mixed-v100--p100) · [Main, Helper, Off](#main-helper-off) · [How the split works](#how-the-split-works) ·
> [Tuning options](#tuning-options) · [Pipeline windows](#pipeline-windows) · [Two models on two cards](#two-models-on-two-cards) ·
> [DeepSeek](#deepseek-v41-flash) · [Small cards](#small-cards-what-a-split-gives-up-when-it-is-short-of-memory) · [Limits](#limits)

## Using it

Pass `--gpu 0,1` (or `--gpu 0,1,2,3`) directly to `slenderengine` (or use `examples/config.qwen4-2gpu.json` / `examples/config.qwen4-4gpu.json`). SlenderEngine sets `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` internally before CUDA init and auto-detects P2P vs non-P2P pinned-host staging:

```bash
# Unified --tp auto (auto-routes Weighted Asymmetric TP vs Smart Asymmetric Layer-Split)
slenderengine --gpu 0,1 --tp auto \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 131k

# 2x GPUs with auto layer split
slenderengine --config examples/config.qwen4-2gpu.json --gpu 0,1 \
  --pack pack/qwen4-q8 -m models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

# Explicit layer split (e.g. layers 0-19 on GPU 0, 20-39 on GPU 1)
slenderengine --gpu 0,1 --layer-split 20 -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -c 131k
```

In `python -m server`, pass `--gpu 0,1` and `--tp auto` (or `--tp 2` / `--tp 3` / `--tp 4` + `--tp-weights auto|w0,w1,...`), or set `"gpu": "0,1"`, `"tp": "auto"`, and `"tp_weights": "auto"` in your preset JSON — see [SERVING_AND_WEBUI.md](SERVING_AND_WEBUI.md) and [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#multi-gpu-2x--4x).

## Mismatched GPUs, `--tp auto`, `--kv nvfp4` & Multi-GPU LoRA

SlenderEngine natively supports **mismatched multi-GPU rigs** across different VRAM sizes, bandwidths, and CUDA compute capabilities (e.g. `RTX 5060 Ti 16 GB + RTX 3060 12 GB` or `RTX 3060 Ti 8 GB + RTX 4060 8 GB`) on **both Linux and Windows MSVC + WDDM**:

- **Single unified binary + multi-arch fatbins:** Multi-GPU TP2/TP4 is embedded directly into `slenderengine` / `slenderengine.exe` by default on CUDA (`SLENDER_BUILD_SPLIT=ON`, `SLENDER_BUILD_SPLIT_EMBEDDED=ON`; pass `-DSLENDER_BUILD_SPLIT_STANDALONE=ON` only if you want legacy standalone `slenderengine-split-*` binaries). Build once for mixed GPU generations with `-DCMAKE_CUDA_ARCHITECTURES="86;120a" -DSLENDER_SPLIT_ARCHS="86;120"` (or `"86;89;120"`, plus `75` for Turing) so every card executes its native SM kernels with 0 register spills.
- **Windows WDDM support (`FNX_CUDA_MEMOP=auto|native|kernel`):** Under Windows WDDM, `FNX_CUDA_MEMOP=auto` probes stream-memop support at startup and automatically falls back to bit-exact kernel `write_u32`/`wait_u32` synchronization when needed (see [SPLIT_ENGINE.md](SPLIT_ENGINE.md#windows-msvc--wddm-multi-gpu-support)).
- **Unified `--tp [N|auto]` router:** Probed from each GPU's memory bandwidth, free VRAM, and compute capability (`min_cc_for_tp = 75`, `max_bw_ratio = 2.2`, per-card VRAM safety margin):
  - **Weighted Asymmetric TP (`--tp-weights auto | w0,w1,...`, env `SLENDER_TP_WEIGHTS`):** Selected when the model fits across the cards' VRAM within the BW ratio bound. Water-filling assigns bandwidth- & VRAM-weighted 32-aligned partitions (with a **`1.05` symmetry deadband** so nearly matched cards stay evenly split) — e.g. **`56:44`** automatically on `RTX 5060 Ti 16 GB + RTX 3060 12 GB`.
  - **Smart Asymmetric Layer-Split:** Selected automatically when TP doesn't fit VRAM or cards fail the TP BW/CC cutoff (e.g. `RTX 3060 Ti 8 GB + RTX 4060 8 GB`). Places the fastest/largest GPU on `last_st` (LM head + drafter) and weights layer placement by bandwidth + free VRAM (`proportional_layers_bw`).
- **Native `--kv nvfp4` (alias `--kv fp4`) & mixed `gate != up` GGUFs:** Pass `--kv nvfp4` to cut KV VRAM **`-45%` vs `int8`** with better KL than `int8` (`9.42e-3` vs `1.16e-2`), zero Hadamard rotation, and fused sigmoid gate ON — fitting **TP4 1M context in `2.23 GiB/card`** (`-5.50 GiB` total) and **TP2 256K in `0.95 GiB/card`**. Standard `llama.cpp` mixed `gate != up` GGUFs (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ3_M`, including `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`) also work out of the box in TP2/TP4 and `--tp auto`.
- **Multi-GPU LoRA Phase 2b (zero extra cross-card comm):** Pass `--lora FILE[:SCALE]` or `--lora-scaled FILE SCALE` (repeatable) on both layer-split and TP2/TP4 (`slenderengine --tp 2 --lora adapter.gguf:1.0 ...`). Dense projections + 3D MoE `ffn_down_exps` + host `token_embd` are TP-sharded per card with **0% overhead when unused**, exact **TP1 = TP2 = TP4** parity, and full **DFlash2** compatibility (see [SPLIT_ENGINE.md](SPLIT_ENGINE.md)).
- **Wave 3C split optimizations (default-ON where helpful):** `SLENDER_HEAD_SCREEN=1` + `SLENDER_DF2_SHARD_HEAD=1` share one per-card sharded 2-bit `Q8S` screen across target LM head and CUDA-graph-captured DFlash2 (freeing ~600 MiB on Card 0); `SLENDER_TP4_HIER_AR=auto|0|1|2` offers opt-in 2-phase (`1`, -50% PXB) and 3-phase (`2`, -75% PXB) PIX-first 4-card all-reduce (`auto` selects flat when flat wins decode).

## Prefill-Pinned Mismatched Rigs (`--prefill-gpu`)

When pairing a fast compute card with an older or slower high-VRAM card (for example **`RTX 5060 Ti 16 GB + Tesla V100 16 GB`** or **`RTX 5060 Ti 16 GB + RTX 3060 12 GB`**), running symmetric TP or a layer split forces the slower GPU to hold up prompt prefill. Pass `--prefill-gpu <N>` (where `<N>` is the physical `nvidia-smi` / `--gpu` index of the fast GPU, or visible index if `--gpu` is omitted) to keep **100% of prompt prefill** on GPU `<N>` while using the secondary card(s) strictly as decode-only VRAM expert-cache tiers:

```bash
# Example 1: GPU 0 = RTX 5060 Ti 16 GB (fast prefill), GPU 1 = V100 16 GB or RTX 3060 12 GB (decode-only VRAM peer)
slenderengine --gpu 0,1 --prefill-gpu 0 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -c 131k

# Example 2: fast card is GPU 1 (e.g. GPU 0 = V100/RTX 3060, GPU 1 = RTX 5060 Ti) — --gpu is reordered to 1,0 automatically
slenderengine --gpu 0,1 --prefill-gpu 1 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -c 131k

# Example 3: Python HTTP server + Web UI (forwards reordered --gpu, --peer-device 1, and --peer-prefill-rows 0)
python -m server --gpu 0,1 --prefill-gpu 0 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --max-context 131072 --port 8080

# Example 4: 3–4 mismatched GPUs (GPU 0 owns 100% of prefill; GPUs 1,2 act as decode-only --expert-cache-device1..2 auto)
slenderengine --gpu 0,1,2 --prefill-gpu 0 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -c 131k
```

**How `--prefill-gpu <N>` works:**

- **Validation & automatic ordering:** `<N>` must be a non-negative integer present in `--gpu` (if `--gpu` is set). The engine reorders `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` (with `CUDA_DEVICE_ORDER=PCI_BUS_ID`) before runtime init so GPU `<N>` becomes primary device 0.
- **2 GPUs:** Automatically wires the secondary GPU as `--peer-device` with `--peer-prefill-rows 0` (unless you explicitly pass `--peer-prefill-rows <R>`), so the second GPU contributes its full VRAM as an adaptive P2P expert-cache tier during decode without ever running prompt prefill rows.
- **3–4 GPUs:** Automatically wires secondary GPUs as decode-only expert-cache tiers (`--expert-cache-device1..3 auto`).
- **Incompatible with `--tp` and `--layer-split`:** Tensor parallelism and pipeline layer-split run prefill across every participating GPU. Omit `--tp` and `--layer-split` when using `--prefill-gpu` (combining them fails fast with an actionable error).

## Cross-NUMA & Mixed V100 + P100

On dual-socket workstations and mixed Volta + Pascal rigs (such as `V100 16 GB + 2× P100 16 GB`, 48 GB HBM2 total):

- **Mixed `sm_60;70` CUDA 12.8 fatbin:** Build with `-DSLENDER_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES="60;70"` using CUDA 12.8. Per-device `SLENDER_PF_WMMA` (`auto`) and `SLENDER_SM70_TABLE=1` stay active on the V100 while `sm_60` P100 stages use safe Pascal paths.
- **NUMA-contiguous stage ordering (`SLENDER_NUMA_STAGE_ORDER=1`, default ON; `0` disables):** Discovers each GPU's NUMA node via Linux sysfs (zero `libnuma` dependency) and orders layer-split stages contiguously by socket so cross-socket UPI hops are capped at **1**. Automatically pins `df2_first` when `cc(stage 0) > cc(last_st)` and applies a `1.25×` `sm_60` layer weight.
- **NUMA-local pinned staging:** Inter-stage pinned host staging buffers are allocated on the local/receiver GPU's NUMA node via `SYS_mbind` + `cudaHostRegister`.
- **3-card socket-local hierarchical all-reduce (`SLENDER_HIER_NUMA=1`, default ON; `0` disables):** In 3-card `src/split/` runs where 2 cards share one socket and 1 sits across UPI, reduces locally inside the same-socket pair before crossing UPI (0 register spills, zero peer APIs). See [NVIDIA_V100.md](NVIDIA_V100.md#mixed-volta--pascal-v100--2-p100--cross-numa).

## Main, Helper, Off

Every card has one of three roles.

| Role | What it does |
| --- | --- |
| **Main** | Runs the last stage of the split: the output head, the draft layer and the check of its guesses. A prompt chunk waits on it. Exactly one card is Main. |
| **Helper** | Holds a share of the layers and of the expert cache, so more of the model sits on graphics cards instead of being read from the drive. The effect on speed depends on the cards and the workload. |
| **Off** | Slender does not touch the card (a game, the screen, a card that is too small). |

The Main card is the last card in the engine's order. The first card runs the first layers and, by default, the picture reader.

**Recommended card ordering** (automatic in `slenderengine --gpu ...` under `--layer-split auto` and `--tp auto`):

- The faster/larger card is placed as Main (`last_st`, running the output head and drafter). Cards within 5% keep your given order (`--gpu 0,1`), and a manual `--layer-split` always keeps your order.
- Under `SLENDER_NUMA_STAGE_ORDER=1` (default ON), dual-socket stages are additionally grouped contiguously by NUMA node to cap cross-socket UPI hops at 1.

**Which cards count:** integrated chips beside a discrete GPU are skipped unless explicitly named; each extra card in a layer split needs room for its own dense-weight copy (unless `--trim-stage-weights` is active), KV cache, and prompt buffers.

**Limits & backend notes:**

- Cards older than Turing (`sm_75`): Volta (`sm_70`) is first-class with CUDA 12.8 ([NVIDIA_V100.md](NVIDIA_V100.md)), and mixed `V100 + P100` (`sm_60;70`) builds with `-DSLENDER_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES="60;70"`.
- Mixing NVIDIA and AMD cards in one engine process is not supported; an engine drives one backend at a time. AMD cards share a model among themselves via a HIP build (`-DSLENDER_ENABLE_HIP=ON`, [AMD_HIP.md](AMD_HIP.md)).

## How the split works

The layers are cut into contiguous ranges, one per card. The first card runs layers 0 to K-1, the next runs K onward, and the
last card also runs the output head and the draft (MTP) layer. Each card keeps an expert cache for its own layers only, so two
cards hold about twice the experts one card holds.

This section describes **pipeline parallelism** (`--layer-split`); for **tensor parallelism** (TP2/TP4), see [SPLIT_ENGINE.md](SPLIT_ENGINE.md). Under `--layer-split`, a token crosses from one card to the next once per verify window (a few hundred KB through pinned RAM). No NVLink or peer-to-peer access is needed, cards on x4 or x1 slots work, and each card's PCIe share is probed on its own link. A `--pcie-frac` you give applies to every card and skips those probes.

**What each card holds**

- Every card: a copy of the dense weights, its own session state (the KV cache of the full context), its verify window, its
  prompt-path buffers, and an expert cache for its layers filled from the expert profile.
- The last card: also the output head and the draft layer (about 0.8 GB).
- Host RAM: the expert arena once, shared by all cards. The CPU pool computes whatever no card holds.

Prompts are read in chunks that flow through the cards in turn: while a later card reads chunk c, the first card reads chunk c+1.
Conversation checkpoints save and restore every card's state.

**`"layer_split"`** is `"auto"` (placed by each card's free VRAM) or the first layer of each later card: one rising number per
card after the first, not a count per card. With four cards and a 48-layer model, `"24,36,42"` puts layers 0-23 on the first
card, 24-35 on the second, 36-41 on the third and 42-47 on the last. The server checks the value before the start and says what
is wrong.

**`auto`** tries every placement for two, three or four cards (proportional to free VRAM beyond that) and keeps the one whose
caches hold the most of the expert profile, hottest pairs weighted most. Ties go to the placement that leaves the fullest card
the most room. The startup log prints the choice:

```
slender generate: layer split auto: K=19 - the caches hold 11767 of 12288 profiled pairs (fullest device 100%)
slender serve: layer split: layers 0-18 (CUDA0), 19-47 (CUDA1), one hand-off per window
```

**Card order with `auto`:** the faster card goes last, because the last stage runs the head, the draft layer and the verify, and
a prompt chunk waits on it. Cards within 5% keep your order, and so does a manual split. `"gpu_order": "as_given"` keeps your
order under `auto` as well. The log line `layer split: card order ...` says when the order changed.

**Unequal cards under `auto`.** The search asks for at least 3 layers per card and, on two cards, first for a placement in which
each card owns at least its share of the layers by its room for experts. The log line says which rule chose the split. Prefill
that stays flat from 4K to 16K tokens is the sign of an idle card. On an unequal pair, sweep `"layer_split"` once, because a
4K-only benchmark cannot see it. On x16 plus x4 rigs the link-miss scaling can move `auto` off the balanced placement;
`SLENDER_SPLIT_UNIFORM=1` (with `"gpu_order": "as_given"`) prices every link the same.

## Tuning options

These are engine flags and environment variables. Put flags in the config's `"args"` and variables in its `"env"` object, then
restart. Defaults are off unless the table says otherwise.

| Setting | What it does | Notes |
| --- | --- | --- |
| `"split_skip_if_fits": true` (flag `--split-skip-if-fits`) | Runs on the first card alone when it holds every profiled expert plus the context's KV, the draft layer and the reserve. Otherwise the split stays. | Opt-in. Needs `--layer-split auto`. |
| `SLENDER_SPLIT_OWN=1` or `auto` | Gives every card its own prompt buffers. `auto` does it only where the buffers are at most 12% of each card's VRAM. | Output differs from the default's (stable and coherent). |
| `SLENDER_PREFILL_HELP=1` | The idle card computes a share of the streamed experts of a one-chunk prompt. `SLENDER_PREFILL_HELP_FRAC=f` fixes the share. | Helps prompts up to about 3.3K tokens on slow links only; not bit-identical; native packs on the MMQ prompt path only. |
| `SLENDER_SPLIT_MTP_BATCH=1` | The last card fills the draft layer's prompt K/V in batches, as on one card. | Needs a `--native` pack and a paged or ring draft K/V; says why once if it declines. |
| `SLENDER_STAGE_TRIM=1` | Each card loads only its own layers' dense weights (needs explicit `--layer-split K`, not `auto`). The freed VRAM goes to that card's expert cache. | Output can differ slightly. |
| `--vram-reserve-later-mib N` | A separate VRAM reserve for the later cards (default: `--vram-reserve-mib`). Use it when the display sits on the last card. | `--vram-reserve-mib 300 --vram-reserve-later-mib 1800` gives the first card that VRAM. |
| `--prefill-pipe R` (or `SLENDER_PREFILL_PIPE=R`) | Reads each prompt in the chunk count with the least pipeline time for b/a = R tokens. `1` evens out today's chunk count. | Opt-in. |
| `SLENDER_SPLIT_RING=N` | Sets the prompt path's streamed ring to N slots (`0`: the pinned-share rule). A split uses 96 when at least 75% of the (layer, expert) pairs sit in some card's cache. | The startup line `lend sizing: ...` shows the result. |
| `SLENDER_SPLIT_CHUNK16K=1` | Keeps the 16384-token auto chunk on AMD gfx12 splits (default 8192). | |
| `SLENDER_SPLIT_OVERLAP=1` | Overlapped hand-off between stages on different cards. | Helps AMD; no gain on NVIDIA. See [below](#overlapped-hand-off). |
| `--split-device D1[,D2..]` | The later stages' devices (default: the next visible ones). `--layer-split K --split-device 0` runs both stages on one card; a bit-exact hand-off check, not a speed mode. | |

*(Legacy `SLENDER_*` env names remain accepted as backwards-compatible aliases.)*

**The resident RAM mode works on a split.** `--resident-experts` (the low-RAM mode) leaves out of the RAM copy the experts any
card's cache holds. An adaptive swap copies the evicted expert back into RAM from the card that owns its layer. A RAM budget
(`--resident-budget-gib`) works on a split as well ([UNSLOTH_Q4.md](UNSLOTH_Q4.md)). With `--pcie-frac 0 --adapt-every 0` the
split's greedy output is the same in either mode.

**Under WDDM (Windows and WSL2)** only 8 GiB of the expert arena is pinned on a multi-GPU run; the rest streams through the
pinned staging ring. Linux pins the whole arena. `SLENDER_ARENA_PIN_GIB=N` pins at most N GiB, `0` the whole arena, on any OS.

### Overlapped hand-off

By default each verify window runs the stages one after another. `SLENDER_SPLIT_OVERLAP=1` (stages on different cards only) gives
the hand-off a ready flag, so the next stage's graph is launched while the earlier stage still runs and waits on the flag on
its GPU. It takes one stream sync and one graph launch per window off the critical path. Batch windows keep the serial order, and
it is off beside `--pipeline-windows`. The wait is bounded by `SLENDER_SPLIT_WAIT_MS` (default 30000, `0` = no bound); on timeout
the window fails with an error naming the setting and the server restarts the engine.

## Pipeline windows

`--pipeline-windows 2` lets the first card start the next verify window while the last card still verifies this one. The next
window is a guess: that this window is accepted whole and that its bonus token is the one the draft layer predicts. If the guess
holds, half of the next window is already done. If not, the first card restores its state and builds the window from the real
tokens. The tokens are the serial loop's, up to CPU rounding.

- **Default:** on for AMD RDNA4 (gfx1200 / gfx1201) with `--serve`, the draft layer, and a split of two or more stages when the
  drafter can sit on the first card, otherwise three or more. The log says "is on by default for a layer split of N stages".
  `--pipeline-windows 0` or `SLENDER_PIPELINE_AUTO=0` turns it off. NVIDIA builds keep it opt-in (`--pipeline-windows 2`).
  The Intel Arc engine turns it on for exactly two Arc B-series (Battlemage) cards, with `--serve` and the draft layer (`--spec 2`
  or more): on 2x Arc Pro B65 decode is 17% to 23% faster, and setup writes `--spec 2` for those cards ([INTEL_ARC.md](INTEL_ARC.md)).
  It runs exactly two cards, so one card, Arc A-series cards and three or more cards stay serial.
- **Draft layer placement:** with the pipeline on, the draft layer loads on the first card, whose window has finished when the
  chain starts. `SLENDER_MTP_STAGE0=0` keeps the old place.
- **Off, with one log line saying why:** `--batch` slots, `--peer-device`, the helper caches (`--expert-cache-device1..3`, which
  `--remote-expert-opt` builds on), a split onto one GPU, no draft layer, and on three or more stages `--pipeline-windows 1` and
  `--adapt-async 1`. A request with repetition penalties or coupled draft sampling decodes serially.
- **Cost:** a second verify window on each card, 160 MiB less expert cache per card, plus two copies of the first card's
  recurrent state (about 3 MiB per GDN layer it runs).
- **Config:** `"args": [ ..., "--pipeline-windows", "2" ]` with `"layer_split": "20"`.

`--remote-expert-opt` does something only with a helper cache; on a plain layer split it is inert.
The `SLENDER_PIPELINE_*` tuning and test variables are read only with `SLENDER_PIPELINE_DEBUG=1`.

## Two models on two cards

The other way to use two cards is two models, one per card, each answering on its own. In the app, turn on **Run multiple
models** on the Models page. The card list then says which card a loaded model uses ("In use by ..."), starts that card as Off
for the next model, and explains a failed start on a card that is taken. Two models at once on two makes is not supported.

**Measured on:** a PC with two of four Radeon AI PRO R9700 cards, Linux, AMD build, Q2_0 on one card and IQ3_XXS on the other.
Both loaded (33 s and 59 s with the files cached, 114 s the first time) and answered chats at about 60 tokens/s each. Unloading
one left the other answering. The same app code drives NVIDIA cards, but two models on two NVIDIA cards were not run.

## DeepSeek V4.1-Flash

DeepSeek V4.1-Flash runs in the app and the Terminal and spreads its experts and its dense weights over several cards. It does not use
the Qwen layer split described above. On four Radeon AI PRO R9700 cards it reaches about 31 tokens/s. Hardware, sets and speeds:
[MODELS.md](MODELS.md#deepseek-v41-flash).

## Small cards: what a split gives up when it is short of memory

Two 8 GB cards used to stop at the start ("expert cache: no room", "the GPU has too little free VRAM for the prompt path"): every card loads a copy of the
dense weights (3.5 GiB for IQ3_S) beside its session, its share of the head and the draft layer, a working expert cache and the prompt path's buffers. A split now
walks the same steps a single card does, per card, mildest first, and says each one in one line (`short of GPU memory: ...`). The context you asked for and the
number of requests are never changed; the cost is speed. A card with room never takes a step. Cards that hold every expert of their layers (two 96 GB cards) give the same
greedy answers as before (5 of 5 hashes); a card that holds only part of them has a cache 256 MiB smaller (the last paragraph), which can change the last bits.

1. **Trim**: a card that is too short for a full copy of the dense weights loads only the weights of its own layers (`--trim-stage-weights`, bit-exact in itself). Under `auto`
   the split is then chosen from what each card has free, so every card gets the same cache bytes per layer. `SLENDER_STAGE_TRIM=0` keeps the copies.
2. **KV window**: when no placement can start the prompt path, the search runs again with 20480, 8192, then 4096 cells of the KV window in VRAM (the rest streams from RAM).
3. **Drafter**: the draft layer (or DFlash2) is dropped on the card that holds it when that card cannot hold it and a working cache. `SLENDER_MTP_KEEP=1` keeps it.
4. **Prompt buffers**: a stage whose cache cannot lend the prompt path a 256-token chunk keeps 16 slots behind the loan instead of 128; CUDA0 reads prompts with its own small buffers.
5. **Head**: the output head moves to pinned host memory on the card that holds it (about 3x slower logits), only when the cache would otherwise have no room.
6. **Fewer cards**: under `auto`, a card with under 3 GiB free is left out of the split, and so is the card with the least room when even the whole walk cannot pay for every
   layer on the cards that are left; with none left, the start is the single card's, with the rest of the experts in RAM.

A later stage also keeps 256 MiB free for what it allocates after its cache (cuBLAS, the MMQ pool, as the single card has done since 0.2.7): two 16 GB cards used to start and then
run out of memory in the first long prompt. `SLENDER_SPILL_OFF=1` turns every step off; `SLENDER_DEFAULTS=026` keeps the 0.2.6 reserve.

When a start still ends because a card ran out of memory, retry without a drafter (or pass `--draft-fallback none` / remove `--mtp`), and inspect the engine's last diagnostic line.

## Limits

- Every card needs compute capability 7.5 (RTX 20 or newer), unless you opt into the CUDA 12 engine for older cards.
- Works across cards: images (`--vision`), control vectors, KV streaming (`--kv-resident`) and mid-prompt checkpoints
  (`--prompt-cache-every`). Each card keeps its own part.
- The older helper-GPU caches (`--expert-cache-device1..3`, [SECOND_GPU.md](SECOND_GPU.md)) take the visible GPUs no stage runs on.
  A weak helper can make decoding slower, because its per-layer round trip costs more than the CPU pool needs for those experts.
- `--mmap-experts` needs a canonical pack (`experts.bin`); a native (IQ) pack says so at start.
- The prompt path has its own buffers on every card (1.5 GB each at the default 2048-token chunk; `--prefill 1024` halves that).
  An explicit `--expert-cache` on the first card is capped to leave room for them.
- More cards pay off when the model's routed experts do not fit the faster ones. An extra slow card costs its own round per
  window and can make a good pair slower.
- **The split pays most when the CPU pool is the bottleneck.** On two identical RTX 2080 Ti 22 GB over a dual-socket Xeon E5-2696 v4 (AVX2 only,
  88 logical CPUs), a plain split moved decode from 35.2 to 51.0 tok/s (+45%) and an 11.6K-token prompt from 672 to 908 tok/s (+35%) at 180 W,
  engine 0.1.49, six 300-token coding prompts. `SLENDER_DECODE_TIMING=1` shows why: the window fell from 70.06 to 37.96 ms, almost entirely
  because the CPU pool fell from 9.52 to 0.79 ms per window. The 5080 + 3090 measurement below, where decode with the second card is on par
  with the 5080 alone, was taken over a fast CPU (Ryzen 9 9950X3D). When the CPU pool is what the window waits on, moving half the layers to a
  second identical card removes that work. This is one pair of cards and one CPU, so there is no threshold, and the window breakdown from the
  engine log is not the same statistic as the decode numbers beside it. Setup splits across two cards by itself; with two identical older cards
  on a slow workstation CPU, compare one card against the split and tell us in [#3930](https://github.com/Niko1221/Strata/pull/3930).
- For several conversations at once, `--batch N --batch-groups G --trim-stage-weights` pipelines them through the cards
  ([BATCHING.md](BATCHING.md)).

## Current Multi-GPU Benchmarks

Legacy upstream Slender 0.1.x Flash-Next layer-split tables previously listed here have been removed. For current verified SlenderEngine 2× TP2, 4× TP4, and 4× PP4 Qwen4 measurements, see [BENCHMARKS.md](BENCHMARKS.md).
