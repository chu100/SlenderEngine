# SlenderEngine Benchmarking, Verification & Baselines

Standardized methodology, pre-push regression gates, copy-paste benchmark recipes, and verified hardware baselines for SlenderEngine users, testers, and PR reviewers.

> **On this page:** [1. Benchmarking Rules](#1-benchmarking-rules-required-for-valid-numbers) · [2. Pre-Push Regression Checklist](#2-required-pre-push--regression-test-checklist) · [3. Standard Benchmark Matrix](#3-standard-benchmark-matrix) · [4. Reference Baselines](#4-reference-baselines)

---

## 1. Benchmarking Rules (Required for Valid Numbers)

Any benchmark number reported in an issue, PR, or release note **must** follow all five rules below:

1. **One live GPU run at a time on an idle GPU — zero concurrent builds or tests.**
   - Never run `cmake --build`, `ctest`, another engine instance, browser video decode, or background CUDA/HIP jobs while measuring.
   - Verify an idle GPU before every run (`nvidia-smi` or `rocm-smi` should show ~0% utilization and baseline memory).
   - For A/B speed comparisons, alternate arms (`A → B → A → B`) over 2–4 runs on the same prompt and seed, and report the range or median.
2. **Always test Qwen4-35B-A3B with a drafter — never report plain `T=1` as a headline Qwen4 decode number.**
   - Use **DFlash2** (`--draft dflash2 --draft-pack <q4.pack> --draft-fallback none --spec 4` — or `--spec 6` on 8–16 GB) **or MTP** (`--mtp <shard1.gguf> --mtp-q4 head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5`).
   - Plain `T=1` (no drafter) may be shown only as a secondary diagnostic row alongside a drafted headline.
3. **Always use `--kv int8` on Qwen4 with the VRAM-tier resident KV window:**
   - **12–16 GB VRAM:** `--kv int8 --kv-resident 32768`
   - **8 GB VRAM:** `--kv int8 --kv-resident 20480`
   - **4 GB VRAM:** `--kv int8 --kv-resident 4096`
   - Never substitute `--kv q4_0` or `--kv fp16` when comparing against SlenderEngine Qwen4 baselines.
4. **Warm up the expert cache before measuring steady-state decode.**
   - Run at least one warm-up generation so the GPU SLRU expert cache and host resident tier settle.
   - Always report **cold ramp** (first turn after launch) separately from **warm steady-state** decode.
5. **Separate pure prefill (`tok/s`) from TTFT (`ms` / `s`).**
   - Pure prefill measures prompt ingestion throughput inside the engine.
   - TTFT includes tokenization, `--serve` checkpoint/park/restore overhead, prompt-cache lookup, and post-prefill head/slot refill on long prompts. Never conflate the two.

---

## 2. Required Pre-Push / Regression Test Checklist

Run every check below before pushing engine, kernel, or runtime changes (substitute `<preset>` with your CMake preset, e.g. `cuda-native`, `cuda-sm89`, `cuda-sm120`, `cuda-sm75`, `cuda-sm70-volta`):

### 2.1 CTest Suite (Single-Threaded on Idle GPU)

```bash
ctest --test-dir build/<preset> -j 1 --output-on-failure
```

Always run with `-j 1` so GPU parity tests never contend for VRAM or compute. Key required guards:

| Guard | What It Verifies |
|---|---|
| `gguf_split_test` | Multi-shard GGUF / Engram split metadata and shard path resolution |
| `share_rules_test` | Expert-sharing and CPU/GPU tier-routing rules |
| `nv_defaults_test` | NVIDIA per-arch defaults and opt-out switch handling |
| `gr_parity` | Gated-residual / RMSNorm kernel numerical parity |
| `batch_rows_parity` | Multi-row batched decode kernel parity |
| `qsa_slots_parity` | QSA sparse-attention slot/cell parity (`qsa_slots_parity*`) |
| `qsa_merge_daily_parity_*` | QSA daily-driver merge parity (`_default` and `_daily`) |
| `prefill_fused_iq_test_qwen4` | Fused Qwen4 prefill I-quant/K-quant kernel parity (`2048x512`) |
| `cuda_spill_guard` | Release CUDA register-spill and `.local` stack-frame gate |

To run just the core guards quickly while iterating:

```bash
ctest --test-dir build/<preset> -j 1 --output-on-failure \
  -R '^(gguf_split_test|share_rules_test|nv_defaults_test|gr_parity|batch_rows_parity|qsa_slots_parity|qsa_merge_daily_parity_.*|prefill_fused_iq_test_qwen4|cuda_spill_guard)$'
```

### 2.2 Bit-Exact `--deterministic` Parity (Short + 50K)

`--deterministic` disables async/adaptive expert-fetch heuristics and nondeterministic split-K reductions so repeated runs must match **100% of generated token IDs**:

```bash
# 1. Repeatability check: run twice on a short prompt and twice on a 50K prompt -> exact diff=0
for run in 1 2; do
  build/<preset>/slenderengine \
    --pack pack/qwen4-ud-q4km \
    --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --draft dflash2 --draft-pack pack/qwen4-dflash2-q4_0.pack --draft-fallback none --spec 4 \
    --kv int8 --kv-resident 32768 --ctx 65536 --prefill auto \
    --resident-experts --ram-keep-gib 4 --ple-io direct \
    --tokens-file prompts/short_code.ids --max-new 192 --temperature 0 --deterministic \
    > /tmp/det_short_run${run}.out 2> /tmp/det_short_run${run}.err
done
diff -u /tmp/det_short_run1.out /tmp/det_short_run2.out

for run in 1 2; do
  build/<preset>/slenderengine \
    --pack pack/qwen4-ud-q4km \
    --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --draft dflash2 --draft-pack pack/qwen4-dflash2-q4_0.pack --draft-fallback none --spec 4 \
    --kv int8 --kv-resident 32768 --ctx 65536 --prefill auto \
    --resident-experts --ram-keep-gib 4 --ple-io direct \
    --tokens-file prompts/ctx_50k.ids --max-new 192 --temperature 0 --deterministic \
    > /tmp/det_50k_run${run}.out 2> /tmp/det_50k_run${run}.err
done
diff -u /tmp/det_50k_run1.out /tmp/det_50k_run2.out
```

**New kernel A/B gate:** Whenever adding a new kernel or optimization switch, run the same short + 50K `--deterministic` pair with the feature **OFF vs ON**:
- Exact / reordering-free kernels must achieve **100% identical token IDs**.
- Any non-0-ULP kernel must additionally pass the [Q-STD Quality Gate](#34-quality-gate-q-std).

### 2.3 Multi-Turn `--serve` Park / Restore / Extend / Re-Park Check (>32K Host KV)

Verify that host-paged KV (>32K context) survives park, lazy host KV snapshot restore, multi-turn extension, and re-park with **0 errors** and **exact token match** under default `--prompt-cache` ON, `--kv-resident 32768`, and `SLENDER_IDX_FP16=1`:

```bash
# Automated A/B/A conversation-cache parity gate (requires idle GPU + configured model)
SLENDER_IDX_FP16=1 python3 tools/conversation_cache_parity.py --run
```

For a targeted `>32K` multi-turn smoke check directly against `slenderengine --serve`:

```bash
SLENDER_IDX_FP16=1 build/<preset>/slenderengine --serve \
  --pack pack/qwen4-ud-q4km \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft dflash2 --draft-pack pack/qwen4-dflash2-q4_0.pack --draft-fallback none --spec 4 \
  --kv int8 --kv-resident 32768 --ctx 65536 --prefill auto \
  --resident-experts --ram-keep-gib 4 --ple-io direct \
  --prompt-cache 2 --conversation-cache-mib 4096 --deterministic
```

Exercise and verify all four transitions across a `>32K` conversation (e.g. 40K–50K tokens) interleaved with a second conversation:
1. **Park:** Turn 1 ingests `>32K` tokens, decodes, and parks cleanly when switching to Conversation B.
2. **Restore:** Switching back to Conversation A restores the lazy host KV snapshot with **0 errors**.
3. **Extend:** Turn 2 appends new prompt tokens and decodes — tokens must **match an unparked deterministic run 100%**.
4. **Re-park:** Switching away and back a second time re-parks and restores cleanly with **0 errors** and no VRAM/RAM leak.

### 2.4 Register Spill Audit

Every new or modified CUDA decode/prefill kernel must have **`STACK 0` and `LOCAL 0`** (zero register spills and zero spilled local arrays):

```bash
# Automated spill check across compiled kernel libraries (no GPU required)
python3 tools/check_cuda_spills.py \
  build/<preset>/libslender_kernels.a \
  build/<preset>/libslender_core.a

# Or via CTest
ctest --test-dir build/<preset> -R '^(cuda_spill_guard|check_cuda_spills_unit)$' --output-on-failure

# Direct per-kernel resource inspection (registers, stack frame, local, shared memory)
cuobjdump --dump-resource-usage build/<preset>/libslender_kernels.a \
  | grep -E 'Function |REG:|STACK:|LOCAL:|SHARED:'
```

Do **not** raise allowances in `tools/check_cuda_spills.py` to mask new spills in hot decode or prefill kernels.

---

## 3. Standard Benchmark Matrix

### 3.1 Short / Warm Code (Greedy & Sampled, 192–256 Tokens)

Always measure **both** greedy and sampled decode on a realistic coding prompt (after 1 warm-up pass), because speculative acceptance rates are meaningfully higher under greedy decoding than under standard sampling:

```bash
# Common Qwen4 flags (DFlash2 — or swap for MTP flags below)
QWEN4_COMMON=(
  --pack pack/qwen4-ud-q4km
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  --draft dflash2 --draft-pack pack/qwen4-dflash2-q4_0.pack --draft-fallback none --spec 4
  --kv int8 --kv-resident 32768 --ctx 65536 --prefill auto
  --resident-experts --ram-keep-gib 4 --ple-io direct
)
# MTP alternative (8–16 GB+):
# --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mtp-q4 head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5

# A. Greedy short/warm code (256 tokens)
build/<preset>/slenderengine "${QWEN4_COMMON[@]}" \
  --tokens-file prompts/short_code.ids --max-new 256 --temperature 0

# B. Sampled short/warm code (192–256 tokens, fixed seed)
build/<preset>/slenderengine "${QWEN4_COMMON[@]}" \
  --tokens-file prompts/short_code.ids --max-new 256 \
  --seed 42 --temperature 0.7 --top-p 0.95 --top-k 40

# C. Quick synthetic throughput sweep (512 prefill, 192–256 decode)
build/<preset>/slenderengine "${QWEN4_COMMON[@]}" --bench-pp 512 --bench-tg 256
```

### 3.2 Long-Context Depth Ladder (`2K` → `225K`)

Test the full context ladder across **all 8 standard depths**:

`2K` · `4K` · `16K` · `36K` · `50K` · `72K` · `143K / 150K` · `225K`

*(Note: `36K` is specifically chosen to cross the `32768` VRAM KV window on 12–16 GB cards so host-KV paging behavior is exposed immediately.)*

```bash
# Copy-paste depth ladder (adjust --kv-resident: 32768 for 12-16 GB, 20480 for 8 GB, 4096 for 4 GB)
KV_RESIDENT=32768
for DEPTH in 2048 4096 16384 36864 51200 73728 153600 230400; do
  echo "=== Depth: ${DEPTH} tokens ==="
  build/<preset>/slenderengine \
    --pack pack/qwen4-ud-q4km \
    --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --draft dflash2 --draft-pack pack/qwen4-dflash2-q4_0.pack --draft-fallback none --spec 4 \
    --kv int8 --kv-resident "${KV_RESIDENT}" --ctx 262144 --prefill auto \
    --resident-experts --ram-keep-gib 4 --ple-io direct \
    --bench-pp "${DEPTH}" --bench-tg 192
done
```

For real-text depth runs (strongly preferred for acceptance-rate reporting), replace `--bench-pp "${DEPTH}" --bench-tg 192` with `--tokens-file prompts/ctx_${DEPTH}.ids --max-new 192 --seed 42 --temperature 0.7 --top-p 0.95 --top-k 40`.

**Required metrics table template for every depth:**

| Depth | Pure Prefill (`tok/s`) | TTFT (`s`) | Warm Decode (`tok/s`) | `ms/rd` | `tok/rd` | Expert Hit % (VRAM / RAM) | KV VRAM Hit % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2K` | | | | | | | `100%` |
| `4K` | | | | | | | `100%` |
| `16K` | | | | | | | `100%` |
| `36K` | | | | | | | |
| `50K` | | | | | | | |
| `72K` | | | | | | | |
| `143K / 150K` | | | | | | | |
| `225K` | | | | | | | |

### 3.3 Hardware Tiers to Report

| Tier | Target Hardware / Preset | Quant & Context Recipe | Copy-Paste Command |
|---|---|---|---|
| **4 GB VRAM / 16 GB RAM** | GTX 1650 (`sm_75`), RTX 3050 4 GB (`sm_86`) · auto `low_vram_profile` | Qwen4 `GSQ-RCO IQ2_S` & **Mixed 40/60 v6** (`40% UD-Q4_K_M + 60% IQ2_S`), 262K lazy `--kv int8 --kv-resident 4096` + `DFlash2 Q4_0` | `slenderengine --config examples/config.qwen4-4gb-16gb-mixed.json --bench-pp 512 --bench-tg 192`<br>*(or `examples/config.qwen4-4gb-16gb-iq2s.json`)* |
| **8 GB VRAM Laptop** | RTX 4060 Laptop (`sm_89`), 32 GB RAM | Qwen4 `IQ4_XS` / `UD-Q4_K_M`, `131K` ctx (`--kv int8 --kv-resident 20480`) + MTP/DFlash2 | `slenderengine --config examples/config.qwen4-8gb-128k.json --pack pack/qwen4-ud-q4km --native <shard1.gguf> --mtp <shard1.gguf> --bench-pp 4096 --bench-tg 192` |
| **12 GB VRAM** | RTX 4070 Ti (`sm_89`), 32 GB DDR5 | Qwen4 `UD-Q4_K_M` (`262K`, `--kv int8 --kv-resident 32768`); Qwen3.6 `UD-Q4_K_M` (`262K`, `--kv q8_0 --kv-ram --mtp 2`) | `slenderengine --config examples/config.qwen4-12gb-16gb.json --ctx 262144 --kv-resident 32768 --pack pack/qwen4-ud-q4km --model <shard1.gguf> --mtp <shard1.gguf> --bench-pp 51200 --bench-tg 192` |
| **16 GB VRAM** | RTX 5060 Ti 16 GB (`sm_120`) | Qwen4 `UD-Q4_K_M` & `Q8_0` (`65K–262K`, `--kv int8 --kv-resident 32768`), Gemma 4, Inkling-2, MiniCPM-5 | `slenderengine --config examples/config.qwen4-12gb-16gb.json --ctx 262144 --kv-resident 32768 --pack pack/qwen4-ud-q4km --model <shard1.gguf> --mtp <shard1.gguf> --bench-pp 4080 --bench-tg 256` |
| **Multi-GPU (`2×` / `4×`)** | `2×` and `4×` RTX 5060 Ti 16 GB | Qwen4 `UD-Q4_K_M` & `Q8_0`, `50K` & `150K` ctx (`TP2`/`TP4`/`PP4`, P2P & non-P2P) | `slenderengine --config examples/config.qwen4-4gpu.json --gpu 0,1,2,3 --pack pack/qwen4-q8 --native <q8-shard1.gguf> --mtp <q8-shard1.gguf> --bench-pp 51200 --bench-tg 192`<br>*(use `config.qwen4-2gpu.json --gpu 0,1` for 2×)* |
| **Legacy NVIDIA (`sm_70`)** | Tesla V100 16/32 GB (**CUDA 12.8 required**) | Build with `cmake --preset cuda-sm70-volta`; Qwen4 `UD-Q4_K_M` (16 GB) or `Q8_0` (32 GB) | `slenderengine --config examples/config.qwen4-v100.json --pack pack/qwen4-ud-q4km --native <shard1.gguf> --mtp <shard1.gguf> --bench-pp 4096 --bench-tg 192` |
| **AMD Radeon / APU (HIP)** | RDNA2 (`gfx103x`), RDNA3 (`gfx110x`), RDNA4 (`gfx120x`), Strix Halo (`gfx1151`) | HIP build ([AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md)); verify hipBLASLt tuning table is logged at startup | `HIP_VISIBLE_DEVICES=0 SLENDER_HIPBLASLT_TABLE=on build-hip/slenderengine --pack <pack> --native <shard1.gguf> --kv int8 --spec 4 --mtp <shard1.gguf> --bench-pp 4096 --bench-tg 192` |

> **Laptop / Windows notes:** On 8 GB laptops, plug into AC power and close browsers (run `tools/windows/prep_ram.ps1` on Windows to reclaim standby RAM) — run-to-run thermal variance on mobile GPUs is typically ±5%, so always report ≥2 alternated runs.

### 3.4 Quality Gate (Q-STD)

Run the **Q-STD** quality gate whenever a PR touches **quantization, mixed-quant packing, KV quantization, attention/GDN math, or any non-0-ULP kernel**. Full methodology and thresholds are documented in [docs/models/QUALITY.md](models/QUALITY.md) and [`tools/qstd/README.md`](../tools/qstd/README.md).

**Metrics required against the `Q8_0` oracle** (and BF16 reference logits via `tools/qstd/fetch_bf16.py` where available):

| Metric | What to Report | Gate Target |
|---|---|---|
| **Teacher-Forced KL** | Mean KL, `KL99`, max KL vs `Q8_0` / BF16 oracle | Within `1.25×` median of prompt-chunk rounding controls (P1–P3) |
| **JSD** | Jensen–Shannon divergence (bounded, symmetric) | Report alongside KL for quant/pack changes |
| **Sampler TV** | Total Variation distance at model-card sampling (`TV99`) | Within rounding control envelope |
| **Top-1 / Top-5** | Teacher-forced Top-1 and Top-5 agreement | **0 flips** where reference top-1 probability `>= 0.90` |
| **PPL / NLL** | Independent-text perplexity / NLL delta | `<= +0.1%` overall, `<= +0.2%` per domain |

```bash
# 1. Fetch BF16 reference lane (one-time) and configure tools/qstd/qstd.example.json
python3 tools/qstd/fetch_bf16.py

# 2. Calibrate once per accepted baseline build
python3 tools/qstd/calibrate.py cal-baseline --config qstd.local.json

# 3. Score a candidate on both lanes and emit REPORT-<name>.md
python3 tools/qstd/run.py run-pr --lane sol  --arms candidate --cand cand.json --config qstd.local.json
python3 tools/qstd/run.py run-pr --lane bf16 --arms candidate --cand cand.json --config qstd.local.json
python3 tools/qstd/analyze.py candidate --cal cal-baseline --run run-pr --kind prompt --config qstd.local.json
```

Verdicts: **`PASS-EXACT`** (byte-identical logits) · **`PASS-NUMERICAL`** (within calibrated rounding envelope on every gate) · **`HOLD`** (owner decision required — all weight/precision/placement changes) · **`FAIL`** (regression or broken determinism).

---

## 4. Reference Baselines

All numbers below are **real hardware measurements** matching the verified figures in [README.md](../README.md), [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md), [QWEN36-12GB.md](archive/QWEN36-12GB.md), [PERFORMANCE.md](models/PERFORMANCE.md), and [LAPTOP-RTX4060.md](models/LAPTOP-RTX4060.md).

### 4.1 Qwen4-35B-A3B Across Hardware Tiers (`--kv int8`)

| Hardware Tier | Quant / Pack | Drafter & Context | Pure Prefill (`tok/s`) | Warm Decode (`tok/s`) | Multi-User / Notes |
|---|---|---|---:|---:|---|
| **RTX 5060 Ti 16 GB** (`sm_120`, 1×) | `UD-Q4_K_M` | MTP (`c=1`, `16K+`) | **3,519–3,875** (`4K`) | **135.7–147.1** (`65%` acc, `2.50 tok/rd`) | `c=12`: **286.8 tok/s** · plain `T=1`: `81.8 tok/s` · Bit-exact |
| **RTX 5060 Ti 16 GB** (`sm_120`, 1×) | `Q8_0` | MTP compact Q4 / Q8 (`c=1`) | **2,415.5** (`4K`) | **75.3** (Q4 MTP) / **58.6** (Q8 MTP) | Cold first turn: `86.8` · `c=12`: **187.4** (`219+` shared prefix) · plain `T=1`: `43.4` |
| **12 GB VRAM Budget** (32 GB RAM) | `UD-Q4_K_M` | MTP (`c=1`, `--kv-resident 32768`) | — | **120.2** | `c=12`: **196.3 tok/s** · zero OOM · Bit-exact |
| **8 GB VRAM Budget** (32 GB RAM) | `UD-Q4_K_M` | MTP (`c=1`, `128K`, `--kv-resident 20480`) | — | **86.4** | Zero OOM · Bit-exact |
| **2× RTX 5060 Ti 16 GB** (`TP2`, P2P) | `UD-Q4_K_M` | MTP (`c=1`) | **4,666** (`4K`) | **245.6** | Non-P2P fallback: **217.7 tok/s** |
| **4× RTX 5060 Ti 16 GB** (`TP4`, P2P) | `UD-Q4_K_M` | MTP (`c=1`) | **5,005** (`4K`) | **320.4** | `c=8`: **501.0 tok/s** · TTFT **30.9 ms** · Bit-exact |
| **4× RTX 5060 Ti 16 GB** (`TP4`, P2P) | `Q8_0` | MTP (`c=1`) | **4,870** (`4K`) | **287.3** | `c=8`: **400.4 tok/s** · TTFT **33.0 ms** · non-P2P: `212.9` / `310.8` |
| **4× RTX 5060 Ti 16 GB** (`PP4`, 256K VRAM) | `Q8_0` | MTP (`c=1`, 100% VRAM) | **3,393** (`4K`) | **141.5–143.0** | `c=12`: **703.4 tok/s** · 256K full-VRAM residency |
| **4 GB / 16 GB Tier** (GTX 1650 `sm_75` / RTX 3050 4 GB) | `GSQ-RCO IQ2_S` | `DFlash2 Q4_0`, `262K` lazy (`--kv-resident 4096`) | — | **67.13** (`50K`) · **66.74** (`100K`) | `2.21 GiB` VRAM · `9.39 GiB` RAM (0% NVMe) · TF-KL `0.0556` vs `UD-Q4_K_M` |
| **4 GB / 16 GB Tier** (GTX 1650 `sm_75` / RTX 3050 4 GB) | **Mixed 40% `UD-Q4_K_M` + 60% `IQ2_S` (v6)** | `DFlash2 Q4_0`, `262K` lazy (`--kv-resident 4096`) | — | **61.62** (`50K`) · **64.47** (`100K`) | `2.21–2.23 GiB` VRAM · `9.5 GiB` RAM · **TF-KL `0.0150`** (3.7× lower KL, Top-1 `95.8%`, Top-5 `100%`) |

### 4.2 Other Model Families & Real-System Reference Points

| Hardware | Model & Quant | Setup | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
|---|---|---|---:|---:|---|
| **RTX 5060 Ti 16 GB** (`sm_120`, Linux) | **Gemma 4 26B-A4B** (`UD-Q4_K_M`) | `--kv q8_0` + Q8_0 Assistant MTP (`64K`) | **3,084–3,260** (`pp512`) · **2,593** (`16K`) | **127.5** (`1K–2K`) · **113.9** (`64K`) | Plain: `96.7` / `94.0` · Lossless 65/65 greedy parity |
| **RTX 5060 Ti 16 GB** (`sm_120`, Linux) | **Inkling-2-Mini** (Native `NVFP4`) | DSpark `--spec 8`, `262K` PagedSparseKV | **5,513.6** (`4K`) · **3,900–3,943** (`50K`) | **126.4–156.9** (`4K`) · **51.1–62.3** (`50K`) | 12/12 bit-exact · 12/10/8 GB budget: `40.3 / 28.7 / 14.9` |
| **RTX 5060 Ti 16 GB** (`sm_120`, Linux) | **MiniCPM5-15B-A2.5B** (Pure `Q8_0`) | DSpark `--spec 8` | **7,351.5** (`4K`) | **142.8–145.7** (short) · **92.6** (`4K`) | 5/5 bit-exact · 12 GB budget: `32.0` DSpark / `12.9` plain |
| **RTX 4070 Ti 12 GB** (`sm_89`, Win11, 32 GB DDR5) | **Qwen3.6-35B-A3B** (`UD-Q4_K_M`) | `262K` `--kv q8_0 --kv-ram --mtp 2` | **~4,500** (`50K`) | **134** (short) · **~98** (`50K`) | Plain: `93.0–99.3` short / `80.5–83.3` after 50K (`4,418–4,531` 50K read) |
| **RTX 4070 Ti 12 GB** (`sm_89`, Win11, 32 GB DDR5) | **Qwen3.8-Flash-Next** (`IQ3_S`) | `262K` `--kv int8`, skip 0, 10 GiB RAM cache | **2,864–2,881** (`50K`) · **2,684–2,712** (`30K`) | **42.8–44.1** (short) · **36.6–43.0** (`50K`) | Follow-up: `34.1–39.6 tok/s` · `0.0 GB/h` page-file writes |
| **RTX 4060 Laptop 8 GB** (`sm_89`, R7 8845HS, 32 GB) | **Qwen3.8-Flash-Next** (`IQ3_S`) | `262K` MTP (`--spec 4 --spec-min-p 0.5`), tuned | **743** (`4K`) · **847** (`16K`) | **34.9** (chat) · **35.5** (agent) | Agent turn TTFT: **5.3 s** (down from ~10 s) |

---

## <img src="media/models/qwen.svg" width="18" height="18" align="absmiddle" alt=""> Qwen4-35B-A3B (1M Context · Vision · 1–4 GPUs)

Runs with `int8` conversation memory, fast direct-from-SSD lookup streaming (`5.3 s` load vs `185 s`), built-in draft speedup, and GPU image reading. Full kernel and wave history in [Performance History](models/PERFORMANCE.md).

### Single-GPU Results (1× RTX 5060 Ti 16 GB, Linux)

| Workload | Quant | Measured Speed | Notes / Answer Quality |
|---|---|---:|---|
| Single user, normal | `UD-Q4_K_M` | **81.8 tok/s** | 3.35× llama.cpp (`24.4 tok/s`) · Bit-exact |
| Single user + draft speedup | `UD-Q4_K_M` | **135.7–147.1 tok/s** | 5.56–6.02× llama.cpp · Bit-exact final output |
| `12 GB` / `8 GB` GPU limit + draft | `UD-Q4_K_M` | **120.2 / 86.4 tok/s** | 32 GB RAM budget · zero OOM · Bit-exact final output |
| Prompt read (`4K` tokens) | `UD-Q4_K_M` | **3,519–3,875 tok/s** | Bit-exact |
| Multi-user server (`12` chats, 16 GB / 12 GB) | `UD-Q4_K_M` | **286.8 / 196.3 tok/s** | Continuous batching · Bit-exact |
| Single user, normal (`4K` ctx) | `Q8_0` | **43.4 tok/s** | 1.49× llama.cpp (`29.2 tok/s`) · Bit-exact |
| Single user + draft (`Q8` / compact `Q4`) | `Q8_0` | **58.6 / 75.3 tok/s** | Up to 2.58× llama.cpp · Bit-exact final output |
| `12 GB` GPU limit + draft | `Q8_0` | **53.0 tok/s** | Simulated 12 GB limit · Bit-exact final output |
| Prompt read (`4K` tokens) | `Q8_0` | **2,415.5 tok/s** | Bit-exact |
| Multi-user server (`4` / `8` / `12` chats) | `Q8_0` | **95.0 / 178.3 / 187.4 tok/s** | **219+ tok/s** shared prefix · Bit-exact |
| Image reading (`mmproj-F16` on GPU) | `F16` | **23 ms** (256 px) / **216 ms** (1024 px) | Verified end-to-end |

### 12 GB Windows PC (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5, Windows 11)

- **`UD-Q4_K_M` + draft (`--spec 4`, `16K` ctx, `--kv int8`, warmed server, thinking on):** **140.1 tok/s median** across 12 measured turns (IQR `133.3–147.6 tok/s`, peaking at `156–171 tok/s` on warm prose turns), zero SSD paging.

### Multi-GPU Results (2× & 4× RTX 5060 Ti 16 GB, Linux)

| Setup | Quant | Single User + Draft | `4K` Prompt Read | Multi-User Throughput | Notes |
|---|---|---:|---:|---:|---|
| **2× GPUs (Tensor Split)** | `UD-Q4_K_M` | **245.6 tok/s** | **4,666 tok/s** | — | Without P2P: `217.7 tok/s` |
| **4× GPUs (Tensor Split)** | `Q8_0` | **287.3 tok/s** | **4,870 tok/s** | **400.4 tok/s** (`8` chats) | 3.97× 1-GPU · Bit-exact |
| **4× GPUs (Tensor Split)** | `UD-Q4_K_M` | **320.4 tok/s** | **5,005 tok/s** | **501.0 tok/s** (`8` chats) | Bit-exact |
| **4× GPUs (Pipeline, 100% VRAM)** | `Q8_0` | **141.5–143.0 tok/s** | **3,393 tok/s** | **703.4 tok/s** (`12` chats) | 256K full-VRAM · Bit-exact |

- **1M context with `int8` memory:** Up to **256K tokens** fits completely in 16 GB VRAM; full **1M (`1,048,576`)** native context runs cleanly using host RAM while keeping ~3,000 VRAM expert slots.

---

## <img src="media/models/gemma4.png" width="18" height="18" align="absmiddle" alt=""> Gemma 4 26B-A4B (64K Context · Optional Draft Speedup)

Runs `UD-Q4_K_M` with `q8_0` conversation memory, fast batched prompt reading, and an optional `Q8_0` draft model (`--mtp`), while always keeping at least 1 GB VRAM free.

| Hardware | Mode | Writing Speed (`1K–2K` / `64K`) | Prompt Read (`2K` / `8K` / `16K`) | Answer Quality |
|---|---|---:|---:|---|
| **RTX 5060 Ti 16 GB (Linux)** | Default (normal) | **96.7 / 94.0 tok/s** | **3,021 / 2,822 / 2,593 tok/s** | Rounding-level loss ([more info](models/QUALITY.md)) |
| **RTX 5060 Ti 16 GB (Linux)** | Default + `Q8_0` draft (`--mtp`) | **127.5 / 113.9 tok/s** | **3,021 tok/s** | Bit-exact vs default |
| **RTX 4070 Ti 12 GB (Windows 11)** | Default (`serve`, `64K`) | **97.8 tok/s** | — | Rounding-level loss ([more info](models/QUALITY.md)) |
| **RTX 4070 Ti 12 GB (Windows 11)** | Default + `Q8_0` draft (`serve`, `64K`) | **107.5 tok/s** | — | Bit-exact vs default |
| **RTX 4070 Ti 12 GB (Windows 11)** | llama.cpp (reference, same PC) | 43.8–46.1 tok/s | 2,898 tok/s (`8K`) | Reference |

> *Quality note:* Opt-in `--fast` mode is **off by default** because it noticeably changes answers on Gemma 4.

---

## <img src="media/models/qwen.svg" width="18" height="18" align="absmiddle" alt=""> Qwen3.6-35B-A3B (262K Context)

Measured on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5)** with thinking on and 262K context (`q8_0` RAM-resident memory). Full details in [Qwen3.6 12 GB Tuning](archive/QWEN36-12GB.md):

| Task | SlenderEngine (Draft On) | SlenderEngine (Normal) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Writing after a 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up prompt read (after 50K) | **~0.2 s** (new tokens only) | **~0.2 s** (new tokens only) | Re-reads or 42 tok/s gen |
| Disk paging | 0.00 GB/h | 0.00–0.01 GB/h | 0.5–4.2 GB/h |

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="media/models/inkling-light.png"><img src="media/models/inkling-light.png" width="18" height="18" align="absmiddle" alt=""></picture> Inkling-2-Mini (262K Context)

Measured on **RTX 5060 Ti 16 GB (Linux)** using native NVFP4 weights:

| Task | Prompt Length | Prompt Read | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---:|---:|---:|---|
| Reasoning | 29 | 185.0 tok/s | 73.7 tok/s | **114.8 tok/s** | Bit-exact |
| Coding | 35 | 424.4 tok/s | 74.8 tok/s | **130.4 tok/s** | Bit-exact |
| JSON / Structured | 39 | 468.8 tok/s | 74.8 tok/s | **156.9 tok/s** | Bit-exact |
| Writing | 26 | 176.1 tok/s | 75.1 tok/s | **107.9 tok/s** | Bit-exact |
| `1.5K` Context | 1,455 | **5,329.3 tok/s** | 68.0 tok/s | **80.4 tok/s** | Bit-exact |
| `4K` Context | 4,096 | **5,513.6 tok/s** | 67.5 tok/s | **126.4 tok/s** | Bit-exact |
| `50K` Copy | 49,500 | **3,943.3 tok/s** | 52.8 tok/s | **62.3 tok/s** | Bit-exact |
| `50K` Reasoning | 49,452 | **3,900.2 tok/s** | 52.8 tok/s | **51.1 tok/s** | Bit-exact |

**Smaller GPUs (8 / 10 / 12 GB VRAM)** — strict memory limits, zero crashes:

| GPU Limit | VRAM Used | Task | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---|---:|---:|---|
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`4K`) | 27.8 tok/s | **40.3 tok/s** | Bit-exact |
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`32K`) | — | **35.2 tok/s** | Bit-exact |
| **10 GB** (`--vram-budget 7.0`) | 8.33 GiB | Coding (`4K`) | 19.1 tok/s | **28.7 tok/s** | Bit-exact |
| **8 GB** (`--vram-budget 5.0`) | 6.33 GiB | Coding (`4K`) | 10.4 tok/s | **14.9 tok/s** | Bit-exact |

---

## <img src="media/models/minicpm.png" width="18" height="18" align="absmiddle" alt=""> MiniCPM5-15B-A2.5B (Pure Q8_0)

Measured on **RTX 5060 Ti 16 GB (Linux)** using full `Q8_0` weights (no extra compression on load):

| Task | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---:|---|
| Reasoning | 109.7 tok/s | **142.8 tok/s** | Bit-exact |
| Coding | 109.5 tok/s | **145.7 tok/s** | Bit-exact |
| `4K` Context | — | **92.6 tok/s** | Bit-exact |
| `12 GB` GPU limit | 12.9 tok/s | **32.0 tok/s** | Bit-exact |
| Prompt Read (`4K` tokens) | **7,351.5 tok/s** (0.55 s) | — | Bit-exact |

---

## <img src="media/models/qwen.svg" width="18" height="18" align="absmiddle" alt=""> Qwen3.8-Flash-Next (262K Context, SSD-Streamed)

Measured on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)**, `IQ3_S`, `--kv int8`, 10 GiB RAM cache, thinking on (more in [Performance History](models/PERFORMANCE.md)):

| Task | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| Writing after a 50K prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (`2,064–2,145` with defaults) |
| Disk paging / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |

---

## Related Guides

- [Hardware Guides](HARDWARE_GUIDES.md) — build presets & tier-specific recipes (`4 GB` → `4× GPU`, RTX 20, V100, AMD HIP)
- [DFlash2, MTP, DSpark & Mixed Quant](DFLASH2_AND_SPECULATIVE.md) — drafter flags and `iq_pack.py` v6 mixed packing
- [Quality Standard (Q-STD)](models/QUALITY.md) — full numerical verification methodology
- [Models & CLI Quick Reference](MODELS_QUICKREF.md) — verified flags across all 5 model families
