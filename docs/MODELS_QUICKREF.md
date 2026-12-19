# Models & CLI Quick Reference

One `slenderengine` binary auto-detects the model family from your GGUF header or `safetensors` directory (and embeds multi-GPU TP2/TP4 on CUDA Linux & Windows). Run `slenderengine --families` to confirm compiled architectures (`qwen4exp qwen35moe inkling2 minicpm5_moe gemma4`; on HIP builds, `inkling2`, `minicpm5_moe`, `gemma4`, and vision are opt-in via `-DSLENDER_HIP_INKLING2=ON`, `-DSLENDER_HIP_MINICPM5=ON`, `-DSLENDER_HIP_GEMMA4=ON`, `-DSLENDER_HIP_VISION=ON`).

## Zero-Config CLI, LoRA & `--help-env`

```bash
# Zero-config serve worker (-m = --model/--native, -c 262k = --ctx 262144, --draft <pack> = DFlash2 shorthand)
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Stack canonical GGUF LoRA adapters (2D dense + 3D MoE experts; repeatable; 0.00 ms overhead when unused)
slenderengine -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --lora adapterA.gguf:0.8 --lora adapterB.gguf -c 32k --bench-pp 512 --bench-tg 128

# List every canonical SLENDER_* environment variable, default, scope, and exact/approx mode
slenderengine --help-env
```

- **Always-visible 1-line startup summary:** Every start prints `slenderengine: auto: ctx=... kv=... kv_res=... spec=... prefill=... experts=... cache=... adapt_fetch=... [exact|approx: ...]` showing the exact resolved configuration (`--verbose` / `SLENDER_VERBOSE=1` prints full per-kernel diagnostics).
- **LoRA adapters (`--lora` / `--lora-scaled`):** Supports canonical llama.cpp GGUF LoRA files for both **2D dense projections** (`attn_*`, `ssm_*`, `idx_*`, `router`, `hc_*`, `ffn_*`, `shexp`, `token_embd`) and **3D MoE routed experts** (`[in_dim, out_dim, n_expert]`, including host copies for CPU miss workers). Multiple `--lora <file.gguf>[:scale]` or `--lora-scaled <file.gguf> <scale>` flags stack into one contiguous GPU arena with **0.00 ms overhead when unused**.
- **Canonical `SLENDER_*` env vars:** Use `SLENDER_*` (see `slenderengine --help-env`). Legacy `SLENDER_*` names remain accepted transparently as backwards-compatible aliases.
- **Config override guarantee:** On **all 5 model families**, CLI flags passed after `--config <file.json>` always override values in the JSON file (last-wins semantics).

---

## Family Comparison & Verified CLI Flags

| Concept | Qwen4 / Flash-Next (`qwen4exp`) | Gemma 4 26B-A4B (`gemma4`) | Qwen3.6-35B-A3B (`qwen35moe`) | Inkling-2-Mini (`inkling2`) | MiniCPM5-15B (`minicpm5_moe`) |
|---|---|---|---|---|---|
| **Checkpoint** | `-m` / `--model` / `--native <shard1.gguf>` + optional `--pack <dir>`, `--ple-gguf <engram>` | `-m` / `--model` / `--native <file.gguf>` | `-m` / `--model` / `--native <file.gguf>` | `-m` / `--model` / `--native <dir-or-gguf>` | `-m` / `--model` / `--native <file.gguf>` |
| **Context** | `-c` / `--ctx` / `--max-context` (accepts `k/K/m/M`, e.g. `262k`; up to `1M`) | `-c` / `--ctx` / `--max-context` (64K–256K) | `-c` / `--ctx` / `--max-context` (dflt `32768`, up to `262144`) | `-c` / `--ctx` / `--max-context` (dflt `32768`, up to `262144`) | `-c` / `--ctx` / `--max-context` (dflt `32768`) |
| **KV Format** | `--kv nvfp4\|int8\|fp16\|q4_0\|k8v4` (`nvfp4`/`fp4` cuts KV VRAM `-45%` vs `int8`, `576 B/cell`, better KL than `int8`, zero Hadamard; CUDA + HIP + TP2/TP4 + `--park`) | `--kv q8_0\|f16\|fp8\|f32` (dflt `q8_0`) | `--kv q8_0\|fp16\|f32\|q4_0` (use `q8_0` + `--kv-ram` at 262K on 12 GB) | `--kv` / `--inkling-kv q8_0\|q4_0\|f32` (dflt `q8_0`) | Fixed internal KV (`--kv` unused) |
| **Sparse / Paged KV** | `--kv-resident N` (min `4096`; auto `32768` on 12–16 GB / `16384` on 8 GB / `4096` on 4 GB), `--kv-grow` (lazy 16K-chunked host KV; capped upfront reserve on `<=40 GiB` RAM at 524K) | Native SWA + full attention (`NQ=4` shared-KV global attn ON by default, `SLENDER_G4_GLOBAL_NQ4=0` opts out; `--kv-keys` keeps derived key cache) | `--kv-ram` (`SLENDER_Q36_KV_RAM=1`) for host-paged 262K KV | `--sparse-kv`, `--sparse-topk <tokens>` (dflt `16384` tokens = 256 pages of 64; `all`/`0` for exact), `--inkling-sparse-kv-fmt q8_q4\|q8_q8\|q4_q4\|nvfp4\|f32` | — |
| **VRAM / RAM Control** | `--expert-cache auto\|N`, `--vram-reserve-mib M` (exact user value honored without hidden 256 MiB stack), `--resident-experts` (auto `SLENDER_RAM_ADAPT=4` + `SLENDER_DIRECT_AHEAD=2` on partial complements), `--ram-keep-gib N`, `--ple-io direct\|mmap\|ram` (compact GPU PLE for `IQ4_NL`, `Q8_0`, `Q5_0`), `--ssd-stripe D1,D2` | `--reserve-mib M` (dflt `1024`), `--host-cap GiB` (auto), `--tier`/`--no-tier`, `--slru`/`--no-slru`, `--tier-h H`, `--profile PATH\|none`, `ADAPT_FETCH=2` 3-way overlap (`SLENDER_G4_ADAPT_FETCH=0` opts out) | `--vram-budget auto\|GiB` / `--expert-vram` | `--vram-budget auto\|GiB` / `--expert-vram` | `--vram-budget auto\|GiB` (total VRAM), `--expert-vram GiB` (experts only), `--max-cols N` |
| **Speculative Drafter** | **MTP:** `--mtp <shard1> --mtp-q4 all\|proj\|head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5`<br>**DFlash2:** `--draft <file.pack>` (shorthand for `--draft dflash2 --draft-pack <file.pack>`) `--spec 6 --draft-conf 0.5` | `--mtp <assistant-Q8_0.gguf> --mtp-q4 all\|proj\|head\|off` (`SLENDER_G4_MTP_Q4` auto-ON on `<=16 GiB`, `-47.1%` MTP VRAM) `--draft-n 4 --draft-pmin 0.25` | `--mtp <0..7>` (or `--drafter auto\|none`), `--draft-vocab N` | `--drafter auto\|dspark\|none\|<path>`, `--spec <2..8>`, `--mtp <path>` | `--drafter auto\|dspark\|none\|<path>`, `--spec <2..8>`, `--dspark <path>`, `--mtp <N\|path>` |
| **LoRA Adapters** | `--lora FILE[:SCALE]`, `--lora-scaled FILE SCALE` (dense + 3D MoE GGUF, repeatable, single-GPU & TP2/TP4, 0.00 ms when unused) | — | — | — | — |
| **In-Process Vision** | `libslender_vision` (0 MiB at rest): `--mmproj PATH`, auto sibling `*mmproj*.gguf`, `--no-mmproj`/`--no-vision`, `--vision-max-tokens N` (dflt `4096`), `--image PATH`, `--emb PATH` | `libslender_vision` (0 MiB at rest): `--mmproj PATH`, auto sibling `*mmproj*.gguf`, `--no-mmproj`/`--no-vision`, `--vision-budget N` (dflt `280`), `--image PATH`, `--emb PATH` | Pre-encoded `SVE1` (`--vision`, `--emb`) | — | — |
| **Concurrency** | `--batch N` / `--slots N`, `--batch-mtp`, `--batch-groups G`, `--gpu 0,1[,2,3]`, `--tp 2\|4\|auto`, `--tp-weights auto\|w0,w1`, `--layer-split auto` | Single-slot (`max_slots=1`) | `--batch N` / `--slots N`, `--batch-mtp` | Single-slot | Single-slot |
| **Benchmark / CLI** | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--tokens-file PATH`, `--max-new N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` |

> **Gemma 4 note:** Do **not** pass `--fast`. Full speed (coalesced FP32 dense GEMV, CUDA Graphs, FlashDecoding, SLRU, chunked TC prefill, bit-plane LM head, MTP) is already **ON by default**; `--fast` is deprecated and ignored with a warning (pass `--exact` only if you want the slow FP32 reference oracle).

---

## In-Process Vision (0 MiB VRAM at Rest — Qwen4 & Gemma 4)

Both **Qwen4-35B-A3B** and **Gemma 4 26B-A4B** include a built-in, 2-slot layer-streaming CUDA vision encoder (`libslender_vision`) staged in pinned host RAM (see [VISION.md](VISION.md) for full details and `python -m server` / `MediaManager` (`server/media.py`) + `GENI` usage):

- **Zero VRAM overhead at rest:** Vision weights stay in pinned host RAM and stream layer-by-layer only while an image is being encoded (no separate `slender-vision` subprocess or 2 GiB VRAM reserve).
- **Sibling auto-discovery:** Place any `*mmproj*.gguf` (`mmproj-F16.gguf` preferred over `mmproj-BF16.gguf`) in the same folder as your model GGUF, or pass `--mmproj path/to/mmproj-F16.gguf` explicitly. Pass `--no-mmproj` (alias: `--no-vision`) to disable auto-discovery.

```bash
# Gemma 4 26B-A4B in-process Vision CLI example (auto-expands <|image|> placeholder)
slenderengine \
  --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mmproj models/mmproj-F16.gguf \
  --vision-budget 280 \
  --image photo.png \
  --tokens-file prompt_with_image_token.ids \
  --ctx 16384 --kv q8_0 --max-new 128

# Qwen4-35B-A3B in-process Vision CLI example
slenderengine \
  --pack pack/qwen4-ud-q4km \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj models/mmproj-F16.gguf \
  --vision-max-tokens 4096 \
  --image photo.png \
  --tokens-file prompt_with_image_pads.ids \
  --prefill auto --ctx 16384 --kv int8 --spec 4 --max-new 128
```

---

## Quantization Compatibility Matrix

| Model Family | Supported Weight Formats & Quant Types | Recommended Daily-Driver Quants |
|---|---|---|
| **Qwen4-35B-A3B** | `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K` (`UD-Q4_K_M`, `UD-Q4_K_XL`), **standard `llama.cpp` mixed `gate != up` GGUFs** (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ3_M`, incl. `nokeepai/Qwen4-35B-A3B-Unbound-GGUF` via `iq_pack.py --compat-bf16` & TP2/TP4), `Q3_K`, `Q2_K`, `Q2_0`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ1_S`, `IQ1_M`, `NVFP4`, `FP8`, plus **v6 Mixed Per-Expert** (`40% Hot Q4 + 60% Cold IQ2_S`) | **12–16 GB:** `UD-Q4_K_M` or `Q8_0` (pair with `--kv nvfp4`)<br>**8 GB:** `UD-Q4_K_M` (`--kv nvfp4`)<br>**4 GB / 16 GB:** Mixed 40/60 v6 or `GSQ-RCO IQ2_S` |
| **Gemma 4 26B-A4B** | Standard GGML K-quants & I-quants (`UD-Q4_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`) + `Q8_0` Assistant MTP GGUF | **12–16 GB:** `UD-Q4_K_M` + `Q8_0` MTP |
| **Qwen3.6-35B-A3B** | Standard GGML K-quants & I-quants (`UD-Q4_K_M`, `Q4_K_M`, `IQ4_XS`, `Q8_0`) | **12 GB+ / 32 GB RAM:** `UD-Q4_K_M` |
| **Inkling-2-Mini** | Native **NVFP4 `safetensors`** directory **AND 24 GGML GGUF quants** (`Q2_0`..`Q8_0`, `Q2_K`..`Q6_K`, `IQ1`..`IQ4`, `MXFP4`, `NVFP4`) on GPU, CPU, and DSpark | **RTX 50 (`sm_120`):** Native NVFP4 `safetensors`<br>**RTX 20/30/40:** `Q4_K_M`, `IQ4_XS`, or `Q8_0` GGUF |
| **MiniCPM5-15B-A2.5B** | **All 25 GGML quant types** (`Q2_0`..`Q8_0`, `Q2_K`..`Q6_K`, `IQ1_S`..`IQ4_XS`, `MXFP4`, `NVFP4`) on GPU, CPU, and DSpark (incl. 4 GB GTX 1650 non-TC path) | **12–16 GB:** Pure `Q8_0`<br>**4–8 GB:** `Q4_K_M` or `IQ4_XS` |
| **Qwen3.8-Flash-Next** | `IQ3_S`, `IQ3_XXS`, `IQ2_XS`, `Q2_0`, `UD-Q4_K_XL` (SSD-streamed native packs) | **12 GB+ / 32 GB RAM:** `IQ3_S` |
