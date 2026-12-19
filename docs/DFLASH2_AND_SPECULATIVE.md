# DFlash2, Speculative Decoding & Mixed Per-Expert Quantization

SlenderEngine supports three lossless speculative decoding engines (**MTP**, **DFlash2**, and **DSpark**) plus single-pack **Mixed Per-Expert Quantization (v6)** for running 35B MoE models on 4 GB VRAM / 16 GB RAM PCs.

Every speculative drafter is verified token-for-token against the target model — accepted tokens match plain decoding with zero accuracy degradation.

---

## Choosing a Drafter: MTP vs DFlash2 vs DSpark

| Drafter | Supported Models | Approximate Extra VRAM | Best Choice When… |
|---|---|---|---|
| **MTP** | Qwen4-35B-A3B, Gemma 4 26B-A4B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next | `~0.9–1.5 GiB` (Q4/Q8) | You have **8–16 GB+ VRAM** (or multi-GPU) and want maximum throughput or batched `--batch-mtp` serving. |
| **DFlash2** | **Qwen4-35B-A3B**, Qwen3.8-Flash-Next | **`~380 MiB`** (`--q4_0 --q4_0-selector`) to `~0.8 GiB` (`Q8_0`) | You have **4 GB VRAM** (GTX 1650 / RTX 3050 4 GB), want ultra-compact drafting with 7-token parallel block proposals, or are decoding long-context / structured code & JSON. |
| **DSpark** | **Inkling-2-Mini**, **MiniCPM5-15B-A2.5B** | Built-in / tiny sibling pack | Always recommended on Inkling-2-Mini and MiniCPM5-15B (`--drafter auto --spec 8` gives 1.3×–2.1× speedup). |

---

## Packing a DFlash2 Drafter (`tools/dflash2_pack.py`)

`tools/dflash2_pack.py` converts a HuggingFace DFlash2 `.safetensors` checkpoint into the engine's `DF2P` runtime pack (pure Python + `numpy` — no `torch` or `safetensors` package required).

### 1. Packing `RadixArk/Qwen4-35B-A3B-Dflash2` (Even Without `config.json`)

Some checkpoints (such as `RadixArk/Qwen4-35B-A3B-Dflash2`) ship only `model.safetensors` with no `config.json`. `tools/dflash2_pack.py` automatically derives `num_hidden_layers`, `hidden_size`, `head_dim`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, `conv_group_size`, `selector_rank`, and `vocab_size` directly from the safetensors header, infers Qwen4-35B-A3B defaults (`taps=1,10,19,28,37`, `causal=true`, `rope_theta=1e7`), and logs every inferred value clearly:

```bash
# Compact Q4_0 matrices + Q4_0 selector codebooks (~380 MiB VRAM — ideal for 4 GB to 16 GB GPUs)
python3 tools/dflash2_pack.py \
  models/RadixArk/Qwen4-35B-A3B-Dflash2 \
  pack/qwen4-dflash2-q4_0.pack \
  --q4_0 --q4_0-selector

# Higher-precision Q8_0 matrices (~0.8 GiB VRAM)
python3 tools/dflash2_pack.py \
  models/RadixArk/Qwen4-35B-A3B-Dflash2 \
  pack/qwen4-dflash2-q8_0.pack
```

### 2. Explicit `--config`, `--target-layers`, and `--source` Overrides

```bash
# Supply a local config.json and/or override target layers & source label
python3 tools/dflash2_pack.py \
  models/RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors \
  pack/qwen4-dflash2-q4_0.pack \
  --config path/to/config.json \
  --target-layers "1,10,19,28,37" \
  --source "RadixArk/Qwen4-35B-A3B-Dflash2" \
  --q4_0 --q4_0-selector

# Dry-run header & config check without writing the output pack
python3 tools/dflash2_pack.py \
  models/RadixArk/Qwen4-35B-A3B-Dflash2 \
  pack/qwen4-dflash2-q4_0.pack --dry-run

# Legacy 3-argument form (Flash-Next / checkpoints with sibling config.json)
python3 tools/dflash2_pack.py \
  models/dflash2/model.safetensors \
  models/dflash2/config.json \
  pack/flashnext-dflash2-q4_0.pack \
  --q4_0 --q4_0-selector

# Convert an existing Q4_0 pack's BF16 selector codebooks to Q4_0 in-place (<300 MB RAM)
python3 tools/dflash2_pack.py --convert-selector in.pack out-selq4.pack
```

> If `config.json` is missing and the checkpoint does not match Qwen4-35B-A3B geometry, `dflash2_pack.py` stops with a clear error naming the missing `config.json` path and the tensor geometry it read so you can pass `--config` or `--target-layers`.

---

## Verified DFlash2 & Speculative CLI Flags

### Qwen4-35B-A3B & Qwen3.8-Flash-Next (`slenderengine`)

| Flag | Values / Default | What It Does |
|---|---|---|
| `--draft` | `mtp` (default), `dflash2`, `auto`, or `<path>` | Selects the drafter. Passing a `.pack` / `.gguf` path directly (e.g. `--draft pack/qwen4-dflash2-q4_0.pack`) is shorthand for `--draft dflash2 --draft-pack <path>` (saving ~0.9 GiB MTP VRAM); `auto` keeps both loaded in `--serve` mode. |
| `--draft-pack` / `--draft-model` | `<path>` | Path to the DF2P `.pack` file (from `tools/dflash2_pack.py`), a DFlash2 `.gguf`, or a HuggingFace safetensors dir. |
| `--draft-fallback` | `none` (default for `dflash2`), `mtp` | `none`: never load the MTP layer (error if DFlash2 fails). `mtp`: also load MTP as fallback. |
| `--spec` | `N` (e.g. `4` on 4 GB, `6` on 8–16 GB) | Maximum verify window width (draft tokens proposed per round). |
| `--draft-conf` | `P` in `0.0..1.0` (default `0` = `--spec-min-p`) | Ends the DFlash2 window where the cumulative selector probability falls below `P` (typical: `0.5`–`0.8`). |
| `--draft-cap` | `N` (default: `--spec`) | Caps the widest verify window used by DFlash2. |
| `--draft-tap` | `output`, `block-input` | Hidden-state tap style. **Auto-selected by default:** `block-input` when the pack has `causal=true` (Qwen4), `output` for non-causal Flash-Next. |
| `--draft-rule` | `df2`, `mtp`, `learn` | Per-request drafter selection rule when `--draft auto` is used in `--serve` mode. |
| `--mtp` | `<shard1.gguf>` | Loads Qwen4's built-in `blk.40` MTP layer (required for MTP mode). |
| `--mtp-q4` | `all`, `proj`, `head` | Quantizes MTP projections and/or draft head to 4-bit to save VRAM and boost draft speed. |
| `--mtp-draft-vocab` | `en` or `<file.bin>` | Prunes the draft head vocabulary (e.g. English subset `data/draft_vocab_en.bin`). |
| `--spec-min-p` | `P` (typical `0.5`) | Confidence cutoff for MTP draft extension. |

**Copy-paste Qwen4 + DFlash2 run (zero-config shorthand):**

```bash
# Zero-config serve worker (auto-sizes KV streaming, expert residency, and prefill)
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Explicit CLI benchmark form
slenderengine \
  --pack pack/qwen4-ud-q4km \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack \
  --draft-fallback none \
  --spec 6 --draft-conf 0.5 \
  --kv int8 --resident-experts --ram-keep-gib 4 \
  --expert-profile data/expert-profile-qwen4-40x256.bin \
  -c 32k --bench-pp 512 --bench-tg 128
```

Run `slenderengine --help-env` to inspect canonical `SLENDER_DF2_*` tuning variables (e.g. `SLENDER_DF2_OVERLAP`, `SLENDER_DF2_CONF`, `SLENDER_DF2_SCREEN_VOCAB`; legacy `SLENDER_DF2_*` aliases remain accepted).

### Multi-GPU DFlash2 (Wave 3C Shared Sharded Screen & LoRA)

In multi-GPU tensor-parallel runs (`--tp 2`, `--tp 4`, or `--tp auto` with `slenderengine-split-qwen4-{2,4}`):

- **`SLENDER_HEAD_SCREEN=1` & `SLENDER_DF2_SHARD_HEAD=1` (both ON by default; `0` opts out):** Share a single per-card sharded 2-bit `Q8S` vocab screener across both the target LM head (`T <= 8`) and the CUDA-graph-captured full-vocab DFlash2 head. This frees **~600 MiB on Card 0** (`+596 MiB` TP2 / `+634 MiB` TP4) and cuts draft/verify round latency by ~8–11% with 0-ULP bit-exact parity.
- **Multi-GPU LoRA compatibility:** DFlash2 (`--spec 6`) works seamlessly with TP-sharded Multi-GPU LoRA (`--lora FILE[:SCALE]`), matching non-speculative LoRA greedy output bit-for-bit.
- **4-card PIX-first all-reduce (`SLENDER_TP4_HIER_AR`):** Optional `0` (flat), `1` (2-phase -50% PXB), `2` (3-phase -75% PXB), or `auto` (default, selects flat when flat wins decode). See [SPLIT_ENGINE.md](SPLIT_ENGINE.md).

### Gemma 4, Qwen3.6, Inkling-2 & MiniCPM-5 Speculative Flags

- **Gemma 4 26B-A4B:** `--mtp <mtp-gemma-4-26B-A4B-it-Q8_0.gguf> --draft-n 4 --draft-pmin 0.25`
- **Qwen3.6-35B-A3B:** `--mtp 2` (integer `0..7` built-in MTP drafts) + optional `--draft-vocab N`
- **Inkling-2-Mini:** `--drafter auto --spec 8` (or `--drafter <path>` / `--mtp <path>`)
- **MiniCPM5-15B-A2.5B:** `--drafter auto --spec 8` (or `--dspark <path>` / `--mtp <N|path>`)

---

## Mixed Per-Expert Quantization v6 (`tools/iq_pack.py --cold-gguf`)

On **4 GB VRAM / 16 GB RAM** systems, a full `UD-Q4_K_M` Qwen4 model exceeds 16 GB RAM, while pure `IQ2_S` leaves quality on the table for the hottest experts that handle the majority of routed tokens.

`tools/iq_pack.py` builds a single **v6 mixed-quant pack** that stores the top `--hot-frac` most frequently routed `(layer, expert)` pairs at high precision (e.g. `UD-Q4_K_M`) and the remaining cold tail at compact precision (e.g. `GSQ-RCO IQ2_S`):

```bash
python3 tools/iq_pack.py \
  --gguf models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --cold-gguf models/Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf \
  --hot-profile data/expert-profile-qwen4-40x256.bin \
  --hot-frac 0.40 \
  --out pack/qwen4-4gb-mixed \
  --compat-bf16
```

**Options:**
- `--gguf`: Hot-class GGUF (shard 1) — supplies dense weights, `output.weight`, tokenizer (unless `--dense-from-cold` is passed), and the top `--hot-frac` experts.
- `--cold-gguf`: Cold-class GGUF (shard 1) — supplies the remaining `1 - hot_frac` cold experts.
- `--hot-profile`: STRP v1 expert routing profile (e.g. `data/expert-profile-qwen4-40x256.bin`).
- `--hot-frac`: Fraction of `(layer, expert)` pairs kept in the hot quant (`0.40` default = 40% hot / 60% cold).
- `--dense-from-cold`: Optional flag to source dense weights and `output.weight` from `--cold-gguf` instead of `--gguf`.

**Measured impact (262K `--kv int8 --kv-resident 4096` + `DFlash2 Q4_0`, 4 GB / 16 GB tier):**
- **Pure GSQ-RCO `IQ2_S`:** `2.21 GiB` VRAM, `9.39 GiB` RAM, `67.13 tok/s @ 50K`, TF-KL `0.0556` vs `UD-Q4_K_M`.
- **Mixed 40% `UD-Q4_K_M` + 60% `IQ2_S`:** `2.21–2.23 GiB` VRAM, `9.5 GiB` RAM, `61.62 tok/s @ 50K` / `64.47 tok/s @ 100K`, **TF-KL `0.0150` (3.7× lower KL)**, TF Top-1 `95.8%`, Top-5 `100%`.

Use the ready-made preset [`examples/config.qwen4-4gb-16gb-mixed.json`](../examples/config.qwen4-4gb-16gb-mixed.json) to launch it directly.
