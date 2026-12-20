# Qwen3.6-35B-A3B on a 12 GB card with 32 GB of RAM

This page is for running [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) on the `src/models/qwen36` engine path
with a 12 GB NVIDIA card and 32 GB of RAM, at the full 262,144-token context with an 8-bit K/V cache. It lists the
switches that give the best measured speed, what each does and what was measured. The experts don't fit in VRAM on
such a card, so the engine runs in its hybrid mode: some experts in VRAM, the rest computed on the CPU from RAM.

> **Measured on:** RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5-6000, two NVMe SSDs, Windows 11, CUDA 13.4 (sm_89).
> Unsloth's `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (the plain file for the tables below, the MTP repo's file for the MTP
> results), thinking on, the model card's sampling (temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5),
> server runs. Other cards and PCs will differ.

## Quick setup

`FAST-SETUP-35B.bat` installs and tunes it in one go. The first run is setup's own Qwen3.6 install (`START-HERE.bat
--family qwen36 --model UD-Q4_K_M --build --context 262144 --no-start`: the Unsloth MTP GGUF, an engine built for your
card, the tokenizer). A copy of the GGUF already in the Hugging Face cache (`hf download`, huggingface_hub; `HF_HUB_CACHE` /
`HF_HOME` are honoured) is used instead of downloading it: hard-linked on the same drive, read where it is on another. When neither
folder has it, setup asks for its path (the file or its folder) and downloads only on Enter (`--yes`: no question). Then `tools/fast_setup_q36.py` reads your card (VRAM, compute capability), RAM and CPU and writes
`slender-qwen36-fast.json` and `run-qwen36-fast.bat` beside setup's files with the configuration below: every switch,
`--mtp 2`, `--hybrid-rows 256`, the context by VRAM (262K from 10 GB, 128K from 6 GB, else 64K) and `--pool-workers`
by CPU. On a card before Ampere (GTX 16, RTX 20: compute capability under 8.0) it leaves out the five tensor-core
prompt switches (`FA2`, `FA2P`, `FA2Q`, `FA2_SEG`, `GDN_TC`); the engine builds for sm_75 and, run on this PC through
its compute_75 code with those switches off, gave the same bits as the sm_89 build. It warns when the RAM is short for
the experts' mapped file (about 28 GB with Windows and a few apps) and when a small card also drives the desktop.
`--dry-run` shows the plan; `--simulate "gpu=...,cc=7.5,vram=4,ram=16,p=6,e=4"` plans for another PC. Only this PC
was measured; a 16 GB PC with a 4 GB card is expected to page (see Limits).

## The configuration

Engine arguments (the run config's `args`):

```
--native <path>\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --prefill auto --mtp 2 --pool-workers 19 --hybrid-rows 256
```

The config also needs `"arch": "qwen35moe"` and a `tokenizer` folder made by `tools/slender_tokenizer.py --gguf <file>
--out <folder>`. `--mtp 2` needs the file with the MTP block (Unsloth's `Qwen3.6-35B-A3B-MTP-GGUF`); a GGUF without
it loads too (the `nextn_predict_layers` key is optional): use `--mtp 0` there.

Environment (all off by default; set them before starting the server). Most switches give the same output bits as
the engine without them, or change only where an expert is computed. Three settings change the arithmetic or the
grouping of a prompt and move the output at noise level: `SLENDER_Q36_DENSE_MMQ`, `SLENDER_Q36_CK_EXACT` and
`--hybrid-rows 256` (see Quality):

```bat
rem cache and context
set SLENDER_Q36_KV=q8_0
set SLENDER_Q36_KV_RAM=1
set SLENDER_Q36_KV_WINDOW=16384
set SLENDER_Q36_KV_GROW=1
rem decode
set SLENDER_Q36_HANDOFF=1
set SLENDER_Q36_HO_THREAD=1
set SLENDER_Q36_HO_GRAPH=1
set SLENDER_Q36_HO_DMA=1
set SLENDER_Q36_REBAL_ASYNC=1
set SLENDER_Q36_REBAL_LAG=8
set SLENDER_Q36_PROMPT_DECAY=1
set SLENDER_Q36_ATT_Q8G=1
set SLENDER_Q36_ATT_TR=1
set SLENDER_Q36_Q8ST=1
set SLENDER_Q36_GEMV_ILP=1
set SLENDER_POOL_FUSED=1
set SLENDER_Q36_GPU_TOPK=1
rem the MTP step
set SLENDER_Q36_SPEC_TOPK=1
set SLENDER_Q36_COMMIT_GRAPH=1
set SLENDER_Q36_MTP_GRAPH=1
set SLENDER_Q36_DRAFT_VOCAB=131072
rem the CPU experts and the MTP prompt pass
set SLENDER_Q36_HO_FAST=1
set SLENDER_KQ_PREFETCH=2
set SLENDER_Q36_MTP_KVONLY=1
rem prompts
set SLENDER_Q36_LM=1
set SLENDER_Q36_LM_TAIL=1
set SLENDER_Q36_FA2=1
set SLENDER_Q36_FA2P=1
set SLENDER_Q36_FA2Q=1
set SLENDER_Q36_FA2_SEG=32768
set SLENDER_Q36_ATT_MFLOATS=13
set SLENDER_Q36_GDN_TC=1
set SLENDER_Q36_GDN_COLS=16
set SLENDER_Q36_MOE_OUT2=1
set SLENDER_Q36_SGEMM8=1
set SLENDER_Q36_DENSE_MMQ=1
set SLENDER_Q36_LAZY_F16=1
set SLENDER_Q36_SWQ=1
set SLENDER_Q36_QSCATTER=1
set SLENDER_Q36_CKPT=1
set SLENDER_Q36_CK_EXACT=1
```

One optional setting trades decode speed for faster long prompts:

- `SLENDER_Q36_CHUNK=4096` with `SLENDER_Q36_LM_CHUNKS=2`: a 50K read +5%, but the bigger chunk buffers take 14 expert
  slots a layer and decode drops 4-5%.

For output bits identical to the engine without switches, leave out `SLENDER_Q36_DENSE_MMQ`, `SLENDER_Q36_LAZY_F16` and
`SLENDER_Q36_CK_EXACT` and keep `--hybrid-rows` at its default (128): the "Bit-identical set" column below.

## Results

**With MTP** (the MTP repo's UD-Q4_K_M, 262K, quiet PC, runs of 2026-11-13, before the four MTP-step switches): short
questions 105.8-118.7 tok/s against 94.1-95.7 with `--mtp 0` on the same file (+15%), a 50K prompt read 4,124-4,304
against 4,393-4,556 (-5%: the prompt also runs the MTP layer), decode after it 77.7-88.4 against 75.4-83.2, follow-ups
the same. 66% of the drafted tokens are accepted under the model card's sampling. MTP drafts are checked by the full
model, so the output distribution is the model's own.

**With the four MTP-step switches** (the configuration above, 2026-11-14, a download running on the PC): short
questions 119.1 and 120.8 tok/s in two runs (a third had one stalled question: 111.8) against 103.9-117.7 without them
on the same day; one run after a 50K prompt 90.7 tok/s against 87.0, its follow-up 91.9 against 86.6, the 50K read
unchanged (4,176 against 4,225). A step went from 22.2 to 19.5 ms with the timers on.

Server runs at 262K context, two alternated runs each. "Before" is the engine before this work at 65K (its f32 cache
did not fit 131K); llama.cpp is b8abe41a5 with `--fit on` at 131K.

| | Before (65K) | Bit-identical set | + `DENSE_MMQ` | The configuration above | llama.cpp (131K) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short questions, decode (tok/s) | 47.5-48.4 | 99.0-99.3 | 98.0-98.1 | **93.0-97.2** | 43-45 |
| 50K-token prompt read (tok/s) | 1,023-1,028 | 4,208-4,234 | 4,513-4,531 | **4,418-4,522** | 599 (1,588 with `-ub 2048`) |
| Decode after a 50K prompt (tok/s) | 10.9-11.0 | 82.0-82.9 | 81.3-82.3 | **80.5-83.3** | 42 |
| Decode after the follow-up (tok/s) | 10.7-10.9 | 80.7-81.5 | 82.3-82.7 | **77.9-82.1** | 42 |
| Follow-up after a 50K prompt | the whole conversation read again (~50 s) | ~880 tokens read in ~1.1 s | same | **33 tokens read in 0.21 s** | 36 tokens read |
| Page-file writes | 0.6-1.1 GB/h | 0.00 GB/h | 0.00-0.01 | 0.00-1.16 | 0.5-4.2 GB/h |

The last configuration's two runs were made with other programs open (0.4-0.6 GiB of RAM free), the two columns
before it on a quiet PC, so its decode and prompt-read ranges are not a like-for-like comparison with them; what
it adds for certain is the follow-up. Short follow-ups after a 50K prompt: 64 / 128 / 200 new tokens are read in
~0.3 / ~0.6 / ~0.9 s (before: ~1.0-1.1 s whatever the length). With 4096-token chunks on top of `DENSE_MMQ`
(quiet PC): short 94.0-94.6, 50K read 4,748-4,757, after 50K 78.3-79.7.

Decode 100K into a conversation measured ~58 tok/s on the CLI before the last decode round (not re-measured since).
The first start writes the expert blob cache (~30 s); later starts are ready in 24-30 s.

**Quality.** The configuration above against the engine without the switches: the same bits where the expert
placement is the same (checked byte for byte with greedy decoding, up to 200 steps, and at 50K), and rounding level
for the few switches that change the order of sums: first-token KL at most 0.0007 with the same top-1, where reading
the same prompt in other chunk sizes gives ~0.0005. The 8-bit cache: 0.0007 at 8K, 0.000002 at 30K. The tensor-core
prompt attention 0.0001-0.0004, the tensor-core delta-rule scan 0.00002. Switches that move experts between VRAM and
the CPU (`REBAL_ASYNC`, `PROMPT_DECAY`, `KV_GROW`) change only where an expert is computed: first-token KL 0, the same
greedy text over 200 steps. `SLENDER_Q36_DENSE_MMQ` is a real change of arithmetic (8-bit activations): first-token KL
0.00012, the same top-1 and greedy text over 32 steps, later steps mean 0.0008 and at most 0.0088; on four more
prompts first-token KL 0.000016-0.00235, where reading the same prompts in other chunk sizes gives 0.000022-0.0053.
4096-token chunks: first-token KL 0.00006.

The three output-changing settings together (`DENSE_MMQ`, `CK_EXACT`, `--hybrid-rows 256`) against none of them, four
prompts, 128 steps each: first-token KL 0.00003-0.0046 with the same top-1. On the same prompts, reading in other
chunk sizes gives 0.00002-0.0053 and the 8-bit against the f16 cache 0.00002-0.0033, so the change is inside what
regrouping a prompt already does. `LAZY_F16`, `SWQ` and `QSCATTER` give the same bits as the setup without them;
`GPU_TOPK` gives the same sampled text with a fixed seed.

## What each switch does

**Defaults on a card under 12 GiB** (no switch needed): the experts' host copy is a read-only mapped file
(`<model>.q36blobs`, written once) so Windows can drop cold experts without page-file writes; the token embeddings live
in host memory; the packed Q8_0 decode copy is off. `SLENDER_Q36_BLOB_CACHE=0`, `SLENDER_Q36_EMBD_HOST=0` and
`SLENDER_Q8_PACKED=1` turn these back.

**Cache and context**
- `SLENDER_Q36_KV=q8_0`: an 8-bit K/V cache (half of f16, a quarter of the f32 default).
- `SLENDER_Q36_KV_RAM=1`, `SLENDER_Q36_KV_WINDOW=16384`: the first cells of the cache in VRAM, the rest in pinned RAM.
- `SLENDER_Q36_KV_GROW=1`: as the context passes the window, each new 4,096-cell segment takes expert slots instead of
  RAM, so long conversations keep the cache in VRAM (each layer keeps at least `SLENDER_Q36_KV_GROW_MIN`, 8, slots).
  At 100K the speed matches the cache-all-in-VRAM setup.

**Decode**
- `SLENDER_Q36_HANDOFF=1`: a decode step is queued whole; each layer's GPU part publishes its routing to mapped memory
  and waits on a flag for the CPU experts, instead of a host round trip per layer.
- `SLENDER_Q36_HO_THREAD=1`: the CPU experts on a host thread of their own.
- `SLENDER_Q36_HO_GRAPH=1`: the hybrid decode step as a CUDA graph (one per power of two of context), +11%.
- `SLENDER_Q36_HO_DMA=1`: the CPU experts' results reach the GPU by two DMA copies inside the graph instead of the GPU
  reading mapped host memory value by value (the merge 1.29 → 0.06 ms a token).
- `SLENDER_Q36_REBAL_ASYNC=1`, `SLENDER_Q36_REBAL_LAG=8`: expert slot swaps copied in the background, used 8 tokens later.
- `SLENDER_Q36_PROMPT_DECAY=1`: after a long prompt the slots follow the answer, not the prompt.
- `SLENDER_Q36_ATT_Q8G=1`: decode attention over the 8-bit cache reading each cell once for the 8 query heads that
  share it, from 16K cells of context (`SLENDER_Q36_ATT_Q8G_MIN`, 64 chunks of 256); `SLENDER_Q36_ATT_TR=1`: its 8 head
  scores by a transposing butterfly.
- `SLENDER_Q36_Q8ST=1`: the dense Q8_0 matrix-vector products read each row as aligned 16-byte words through shared
  memory (375 → ~435 GB/s on the large matrices; `SLENDER_Q36_Q8ST_BLOCKS`, default 1024).
- `SLENDER_Q36_GEMV_ILP=1`: the router's matrix-vector product with its loads issued ahead.
- `SLENDER_POOL_FUSED=1`: the CPU pool runs an expert's gate/up and down rows in one batch, with no barrier between.
- `SLENDER_Q36_GPU_TOPK=1`: the sampler's top-k candidates and the penalized tokens' logits are found on the GPU, so
  ~1 KB comes back a token instead of the 248,320-float logit row (host part of a sampled token 0.45 → 0.155 ms). It
  falls back to the whole row when a penalty could raise a logit. Logit ties now go to the lowest token id.
- `--pool-workers 19`: CPU expert threads (13 is the setup default; 19 measured best here, 10 next).

**Prompts**
- `SLENDER_Q36_LM=1`, `SLENDER_Q36_LM_TAIL=1`: layer-major prompts: each layer runs over a super-chunk of chunks before
  the next, so streamed experts cross PCIe once per super-chunk; the last partial chunk joins the last super-chunk.
- `SLENDER_Q36_FA2=1`, `SLENDER_Q36_FA2P=1`, `SLENDER_Q36_FA2Q=1`: tensor-core prompt attention (FP16 in, FP32
  accumulate), K/V tiles pipelined through shared memory, two blocks per SM.
- `SLENDER_Q36_FA2_SEG=32768`, `SLENDER_Q36_ATT_MFLOATS=13`: the attention's FP16 copy and score buffers in small
  segments, freeing ~0.9 GiB at 262K for expert slots.
- `SLENDER_Q36_GDN_TC=1`: the delta-rule recurrence on tensor cores (`src/models/qwen36/q36_gdn_tc.cuh`, from the split
  engine's `gdn_tc_prompt.cuh`), sm_80 and later. `SLENDER_Q36_GDN_COLS=16` sets the fallback kernel's column blocks.
- `SLENDER_Q36_MOE_OUT2=1`, `SLENDER_Q36_SGEMM8=1`: the expert combine pass and the small FP32 GEMMs (router, delta-net
  alpha / beta, shared-expert gate).
- `SLENDER_Q36_DENSE_MMQ=1`: 8-bit activations in the prompt's dense projections (int8 MMQ with q8_1 activations), as
  decode already uses. A 50K read +7%. `SLENDER_Q36_LAZY_F16=1` (acts only with it): the FP16 copy of a chunk's input
  is made only when a projection falls back to cuBLAS.
- `SLENDER_Q36_SWQ=1`: the prompt experts' SwiGLU and the 8-bit image for the down product in one kernel
  (`src/models/qwen36/q36_swq.cu`). `SLENDER_Q36_QSCATTER=1`: each token's activations quantized once for its 8 experts
  instead of once per expert. Together a 50K read +4% (noisy pairs).
- `SLENDER_Q36_CKPT=1`: the recurrent state saved at the end of a prompt, so a follow-up continues from it instead of
  reading the conversation again. `SLENDER_Q36_CK_EXACT=1`: the checkpoint sits at the prompt's last `<|im_start|>`
  itself instead of the chunk boundary below it, so a follow-up reads only its new tokens (33 instead of ~880 after a
  50K prompt).
- `--hybrid-rows 256` (existing argument, default 128): reads of up to 256 tokens run on the VRAM slots and the CPU
  pool instead of streaming every expert (a 230-token follow-up 0.99 → 0.61 s). 512 was faster for 448-token
  follow-ups but slower for a cold 480-token first prompt; 1024 was 3.4x slower on a 900-token read.

**MTP step** (measured 2026-11-14 with `--mtp 2`; in the configuration above and the fast setup)
- `SLENDER_Q36_SPEC_TOPK=1`: a verify row's token is drawn from the GPU's top-k candidates, as `GPU_TOPK` does for the
  plain step, instead of copying the 248K-logit row and sorting it on the host: draws 1.05 → 0.38 ms a step. The same
  candidates, order and draw, so the same sampled text.
- `SLENDER_Q36_COMMIT_GRAPH=1`: the delta-rule state's replay after a verify window as one graph (0.71 → 0.57 ms).
- `SLENDER_Q36_MTP_GRAPH=1`: the MTP block's passes as graphs with the CPU handoff captured (draft passes -0.1 ms).
- `SLENDER_Q36_DRAFT_VOCAB=131072` (or `--draft-vocab`): the draft head reads only the first 131,072 token ids. A draft
  only proposes and the full model verifies it, so the model's logits are untouched: draft passes 2.63 → 1.80 ms a
  step, 67-69% of drafts accepted either way; 65536 and 32768 lose acceptance (65% and 61%).
- All four: a step 22.2 → 19.5 ms with the timers on. With the first three, six seeded answers and a 50K prompt with
  its follow-up gave the same text and the same accepted drafts as without them.

**CPU experts and the MTP prompt pass** (measured 2026-11-15, `--mtp 2`, one run each with a fixed seed; in the configuration
above and the fast setup)
- `SLENDER_Q36_HO_FAST=1`: the CPU expert handoff without per-call allocations, the graph's CPU jobs queued before the
  graph launches, a pause instruction in the routing-flag spin. Short answers 120.3 → 128.0 tok/s, the same text.
- `SLENDER_KQ_PREFETCH=2`: the CPU expert rows prefetch the row two ahead (gate, up and down rows); the same arithmetic.
  120.3 → 129.7, the same text; with `HO_FAST` **134.1**. A distance of 4 gave 129.4.
- `SLENDER_Q36_MTP_KVONLY=1`: the MTP block's pass over a prompt writes only its K/V cells (the same kernels), with no
  attention, experts or expert stream for prompt rows. A 50K read 4,318 → 4,527 tok/s, the same text.
- Opt-in, not in the configuration: `SLENDER_Q36_SLOT_FIX=1` (the slot budget no longer subtracts the prompt-chunk
  buffers twice: 62 → 67 expert slots a layer, 133.4 alone but not on top of the two above in two runs, and the text
  changes because more experts run on the GPU's kernels); `SLENDER_Q36_DRAFT_PMIN=<p>` (stop drafting after a draft whose
  top probability is under p: at 0.3 it skipped under 2% of drafts for 123.1 and moved the text).

**Several requests at once** (`"parallel": N` / `--batch N`; measured 2026-11-15, 4 requests, 500-token coding answers,
one run each; opt-in, not in the fast setup). The RAM K/V cache (`KV_RAM`, `KV_WINDOW`, `KV_GROW`) runs one session only,
so these runs leave it out and use 16K or 32K per request.
- Batch windows with `HO_GRAPH` no longer crash: a window is a CUDA graph only when its hybrid layers can be captured.
- `SLENDER_Q36_ROWS_HO=1`: batch windows use the CPU handoff and the graph.
- `SLENDER_Q36_BATCH_TOPK=1`: each request's token drawn from the GPU's top-k candidates, as `GPU_TOPK` does for one request.
- `SLENDER_Q36_ROWS_SPLIT=1`: the requests are split into two groups on two CUDA streams; the GPU runs one group's layer
  while the CPU pool computes the other group's missed experts. Logits bitwise equal to the unsplit window (checked in the
  engine with `SLENDER_Q36_SPLIT_CHECK=1` on 19 windows). `SLENDER_Q36_SPLIT_PARTS` (2-4) and `SLENDER_Q36_SPLIT_STREAMS=1`
  (one stream) were slower; `SLENDER_Q36_ROWS_TIME=1` / `SLENDER_Q36_SPLIT_BENCH=1` time the windows.
- `SLENDER_Q36_VRAM_RESERVE_MIB=<n>` (default 768): VRAM kept free below the expert slots (320 gives more slots; with
  `SLOT_FIX` a placement change).
- With all of them, `SLOT_FIX`, reserve 320 and `--pool-workers 13`: 16K per request 187-194 tok/s in all, each request
  47.7-51.8 tok/s (without the split 172-181, 43.9-48.1); 32K 183-187, each 47.0-49.8 (without 164-173). One request at a
  time on the same settings: 112-123. A 4-request window is ~12.6 ms of GPU work beside ~13.5 ms of CPU experts (memory
  bandwidth bound), ~17.8 ms in all.

**Diagnostics and measured-but-not-used**
- `SLENDER_Q36_PROF=1/2/3`: prompt stage times, exact per-stage times, decode stage times. `SLENDER_POOL_PHASE_TIMING=1`:
  the CPU pool's phases in the summary. `SLENDER_Q36_EXPERT_HIST=1`: rows per expert in the prompt's expert passes.
- `SLENDER_Q36_GGML_MOE=1` with `SLENDER_Q36_GGML_MOE_PATH=<dll>` (`src/qwen35/q36_ggml_moe.cpp`): the prompt's expert
  GEMMs through llama.cpp's current kernel. Same quality, no gain under real routing.
- `SLENDER_Q36_GDN_NTL=2`: two column tiles a head in the tensor-core scan: 36% slower here.
- `SLENDER_Q36_STREAM_SPLIT=N`: a streamed layer's resident experts copied from VRAM, the rest from host. Same bits;
  first reads on the CLI 16-20% faster, server follow-ups no faster.
- `SLENDER_Q36_ORACLE=nocpu|noattn|nomoe|nomoecopy|nodense`: skips one part of the work to time the rest. The output
  is garbage; it is for measuring only. `SLENDER_Q36_HOST_TIMING=1`: the host part of each decoded token.
  `SLENDER_Q36_HO_LOG=1`: a trace of the handoff.
- `SLENDER_Q36_LOOKUP=N`: drafts copied from the context: a loss on this card (each verified row brings CPU experts).
- `SLENDER_Q36_TRIM=1` / `=2`: drop the host copies of the experts held in VRAM from the working set (on every slot change /
  at load and after each streamed prompt). Same bits. `=1` freed 3-6 GB of RAM but cost ~20% decode (evicted experts
  fault back); `=2` freed nothing that lasts, because each streamed prompt reads every expert's host copy again.
- `SLENDER_Q36_TIER_GIB=N`: N GiB of pinned host copies of the experts not in VRAM, refilled by DMA from VRAM as experts
  leave it, the rest read from the mapped file. Same bits. On this PC (13.5 GiB): -12 to -16% short decode and -8% on
  a 50K read, because Windows pins only about half the RAM and what the tier cannot hold comes back from the SSD; meant
  for PCs whose RAM cannot hold the experts at all, where it still needs a stickier policy and direct SSD reads.
  `SLENDER_Q36_TIER_ADAPT=0`, `SLENDER_Q36_TIER_SWAPS`, `SLENDER_Q36_TIER_FILLS`, `SLENDER_Q36_TIER_SPARE` tune it.
- `SLENDER_Q36_FAULTS=1`: the process's page faults and working set after load and after each prompt (the summary prints
  them at the end in any case).
- `SLENDER_Q36_W0=1`: after each request, a speculative step's parts (draft passes, verify window, draws, commit; a sync
  ends each part, so the run is a little slower) and the CPU experts' time of a layer call against its expert jobs.
  `SLENDER_Q36_W0C=1`: per verify row, the probability that the main model's draw equals the draft, for the draft as it
  is, for a draft picked after the request's penalties, and for a sampled draft kept with min(1, p/q).

## Limits

- **RAM.** 32 GB is tight: the engine maps the 18.7 GB expert file and holds about 4.3 GB of its own (23-24 GB working
  set). With Claude, a browser and a 4 GB program beside it, runs stayed at full speed (page-file writes 0.5-2.4 GB/h);
  with a larger program open, the expert file paged and speeds fell by a third or more. Close large programs for the
  best speed. Trimming or pinning the experts did not help on 32 GB (`TRIM`, `TIER_GIB` above).
- **Short reads.** A read of 257 to about 2,000 new tokens streams every expert of every layer and takes 1.0-1.2 s
  whatever its length.
- **What bounds the speed now** (timed with `SLENDER_Q36_ORACLE`). Decode: the GPU part of a step alone runs 120-127
  tok/s; the CPU experts add 2.1-2.5 ms a token. A 50K prompt read takes 11.2 s; with the expert products and the
  expert stream both skipped it takes 7.5 s, and skipping the products alone saves nothing, because the stream from
  the mapped expert file (~8 GB/s effective) sits right behind them.
- **VRAM margin.** At 262K with 4096-token chunks and no growing window, ~0.5 GiB stayed free and the driver demoted
  engine memory to system RAM once (heavy paging). The growing window avoids that.
- **Full-length prompts.** Prompt reading at 262K is limited by attention (it grows with the square of the length).
- **Builds.** Measured on CUDA only, on sm_89. The engine also builds for sm_75 (`cp.async` and the tensor-core
  kernels are guarded; the fast setup turns those switches off there), not run on such a card. The HIP build of this
  code was not compiled here.
- **MTP.** A verify step of 3 rows costs about 2x a plain step, so `--mtp 2` gains ~15% on short answers and less
  after a long prompt (each draft row reads the whole cache in attention). Measured split of a 22.2 ms step
  (2026-11-14): the 3-row window's GPU work 8.0 ms (the same as one plain token: the dense weights are read once), the
  CPU experts of its three rows 9.7 ms (about 36 us for each expert not in VRAM, bound by memory bandwidth), the two
  draft passes 2.6, the draws 1.05, the commit 0.7. The drafts are accepted with probability 0.80 and 0.75 against a
  bound of 0.88 for any one-token draft, so the CPU experts, not the drafts, limit it.
