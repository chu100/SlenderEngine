# Models & CLI Quick Reference

One `slenderengine` binary auto-detects the model family from your GGUF header or `safetensors` directory. Run `slenderengine --families` to confirm compiled architectures (`qwen4exp qwen35moe inkling2 minicpm5_moe gemma4`).

**Config override guarantee:** On **all 5 model families**, CLI flags passed after `--config <file.json>` always override values in the JSON file (last-wins semantics).

---

## Family Comparison & Verified CLI Flags

| Concept | Qwen4 / Flash-Next (`qwen4exp`) | Gemma 4 26B-A4B (`gemma4`) | Qwen3.6-35B-A3B (`qwen35moe`) | Inkling-2-Mini (`inkling2`) | MiniCPM5-15B (`minicpm5_moe`) |
|---|---|---|---|---|---|
| **Checkpoint** | `--model` / `--native <shard1.gguf>` + `--pack <dir>` + optional `--ple-gguf <engram>` | `--model` / `--native <file.gguf>` | `--model` / `--native <file.gguf>` | `--model` / `--native <dir-or-gguf>` | `--model` / `--native <file.gguf>` |
| **Context** | `--ctx` / `--max-context` (dflt `4096`, up to `1048576`) | `--ctx` / `--max-context` (dflt `4096`, 64K–256K) | `--ctx` / `--max-context` (dflt `32768`, up to `262144`) | `--ctx` / `--max-context` (dflt `32768`, up to `262144`) | `--ctx` / `--max-context` (dflt `32768`) |
| **KV Format** | `--kv int8\|fp16\|q4_0\|k8v4` (dflt `fp16`; always use `int8` on Qwen4) | `--kv q8_0\|f16\|fp8\|f32` (dflt `q8_0`) | `--kv q8_0\|fp16\|f32\|q4_0` (use `q8_0` + `--kv-ram` at 262K on 12 GB) | `--kv` / `--inkling-kv q8_0\|q4_0\|f32` (dflt `q8_0`) | Fixed internal KV (`--kv` unused) |
| **Sparse / Paged KV** | `--kv-resident N`, `--kv-grow` (lazy 16K-chunked host KV on 4 GB) | Native SWA + full attention (`--kv-keys` keeps derived key cache) | `--kv-ram` (`SLENDER_Q36_KV_RAM=1`) for host-paged 262K KV | `--sparse-kv`, `--sparse-topk <tokens>` (dflt `16384` tokens = 256 pages of 64; `all`/`0` for exact), `--inkling-sparse-kv-fmt q8_q4\|q8_q8\|q4_q4\|nvfp4\|f32` | — |
| **VRAM / RAM Control** | `--expert-cache auto\|N`, `--vram-reserve-mib M`, `--resident-experts`, `--ram-keep-gib N`, `--ple-io direct\|mmap\|ram`, `--ssd-stripe D1,D2` | `--reserve-mib M` (dflt `1024`), `--host-cap GiB` (auto), `--tier`/`--no-tier`, `--slru`/`--no-slru`, `--tier-h H`, `--profile PATH\|none` | `--vram-budget auto\|GiB` / `--expert-vram` | `--vram-budget auto\|GiB` / `--expert-vram` | `--vram-budget auto\|GiB` (total VRAM), `--expert-vram GiB` (experts only), `--max-cols N` |
| **Speculative Drafter** | **MTP:** `--mtp <shard1> --mtp-q4 all\|proj\|head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5`<br>**DFlash2:** `--draft dflash2 --draft-pack <pack> --draft-fallback none --spec 6 --draft-conf 0.5` | `--mtp <assistant-Q8_0.gguf> --draft-n 4 --draft-pmin 0.25` | `--mtp <0..7>` (or `--drafter auto\|none`), `--draft-vocab N` | `--drafter auto\|dspark\|none\|<path>`, `--spec <2..8>`, `--mtp <path>` | `--drafter auto\|dspark\|none\|<path>`, `--spec <2..8>`, `--dspark <path>`, `--mtp <N\|path>` |
| **In-Process Vision** | `--mmproj PATH`, `--vision [PATH]`, `--no-vision`, `--vision-max-tokens N` (dflt `4096`), `--image PATH`, `--emb PATH` | `--mmproj PATH`, `--vision [PATH]`, `--no-vision`, `--vision-budget N` (dflt `280`), `--image PATH`, `--emb PATH` | External `strata-vision` (`--vision`, `--emb`) | — | — |
| **Concurrency** | `--batch N` / `--slots N`, `--batch-mtp`, `--batch-groups G`, `--gpu 0,1[,2,3]`, `--layer-split auto` | Single-slot (`max_slots=1`) | `--batch N` / `--slots N`, `--batch-mtp` | Single-slot | Single-slot |
| **Benchmark / CLI** | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--tokens-file PATH`, `--max-new N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` | `--bench-pp N --bench-tg N`, `--tokens IDS`, `--max-new N` / `--n N` |

> **Gemma 4 note:** Do **not** pass `--fast`. Full speed (coalesced FP32 dense GEMV, CUDA Graphs, FlashDecoding, SLRU, chunked TC prefill, bit-plane LM head, MTP) is already **ON by default**; `--fast` is deprecated and ignored with a warning (pass `--exact` only if you want the slow FP32 reference oracle).

---

## In-Process Vision (0 MiB VRAM at Rest — Qwen4 & Gemma 4)

Both **Qwen4-35B-A3B** and **Gemma 4 26B-A4B** include a built-in, 2-slot layer-streaming CUDA vision encoder (`strata_vision`) staged in pinned host RAM:

- **Zero VRAM overhead at rest:** Vision weights stay in pinned host RAM and stream layer-by-layer only while an image is being encoded.
- **Sibling auto-discovery:** Place `mmproj-F16.gguf` or `mmproj-BF16.gguf` in the same folder as your model GGUF and pass `--vision` (or pass `--mmproj path/to/mmproj-F16.gguf` explicitly). Pass `--no-vision` to disable auto-discovery.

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
| **Qwen4-35B-A3B** | `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K` (`UD-Q4_K_M`, `UD-Q4_K_XL`), `Q3_K`, `Q2_K`, `Q2_0`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ1_S`, `IQ1_M`, `NVFP4`, `FP8`, plus **v6 Mixed Per-Expert** (`40% Hot Q4 + 60% Cold IQ2_S`) | **12–16 GB:** `UD-Q4_K_M` or `Q8_0`<br>**8 GB:** `UD-Q4_K_M`<br>**4 GB / 16 GB:** Mixed 40/60 v6 or `GSQ-RCO IQ2_S` |
| **Gemma 4 26B-A4B** | Standard GGML K-quants & I-quants (`UD-Q4_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`) + `Q8_0` Assistant MTP GGUF | **12–16 GB:** `UD-Q4_K_M` + `Q8_0` MTP |
| **Qwen3.6-35B-A3B** | Standard GGML K-quants & I-quants (`UD-Q4_K_M`, `Q4_K_M`, `IQ4_XS`, `Q8_0`) | **12 GB+ / 32 GB RAM:** `UD-Q4_K_M` |
| **Inkling-2-Mini** | Native **NVFP4 `safetensors`** directory **AND 24 GGML GGUF quants** (`Q2_0`..`Q8_0`, `Q2_K`..`Q6_K`, `IQ1`..`IQ4`, `MXFP4`, `NVFP4`) on GPU, CPU, and DSpark | **RTX 50 (`sm_120`):** Native NVFP4 `safetensors`<br>**RTX 20/30/40:** `Q4_K_M`, `IQ4_XS`, or `Q8_0` GGUF |
| **MiniCPM5-15B-A2.5B** | **All 25 GGML quant types** (`Q2_0`..`Q8_0`, `Q2_K`..`Q6_K`, `IQ1_S`..`IQ4_XS`, `MXFP4`, `NVFP4`) on GPU, CPU, and DSpark (incl. 4 GB GTX 1650 non-TC path) | **12–16 GB:** Pure `Q8_0`<br>**4–8 GB:** `Q4_K_M` or `IQ4_XS` |
| **Qwen3.8-Flash-Next** | `IQ3_S`, `IQ3_XXS`, `IQ2_XS`, `Q2_0`, `UD-Q4_K_XL` (SSD-streamed native packs) | **12 GB+ / 32 GB RAM:** `IQ3_S` |
