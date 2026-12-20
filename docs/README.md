# SlenderEngine Documentation

Start with the curated SlenderEngine guides below. Every flag, CMake preset, and recipe is verified directly against this repository's source tree.

## Zero-Config CLI & Core Features

SlenderEngine auto-detects your GPU, VRAM/RAM tier, model family, sibling `*mmproj*.gguf` vision projector, and optimal KV/expert defaults with a single command:

```bash
# Zero-config HTTP server + Web UI (`web/` + OpenAI / Anthropic / Codex APIs)
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack --max-context 262144 --port 8080

# Or headless engine worker directly (`READY` / `GEN` / `GENI` stdin/stdout protocol)
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k
```

- **Setup-first UX:** `START.bat` (Windows) / `./start.sh` (Linux/macOS) open the Textual wizard (or the numbered-prompt `--plain` fallback), and `python tools/slender_setup.py --check` prints GPU/VRAM/RAM/disk, build status and the five-family fit readout. Qwen4 / Flash-Next load directly from the GGUF by default; `iq_pack` / `experts.bin` is opt-in for SSD streaming or DFlash2. Inkling 2 Mini, MiniCPM5 and Gemma 4 need no pack. NemoChonk's required `nc_experts.bank` (`47,915,728,896` B = 44.625 GiB on the real 95B) is still checked and built with `nc_pack_bank` when missing. Setup writes the preset, config and launchers (`run-<model>-web` / `run-<model>-cli`).
- **Always-visible 1-line startup summary:** Every run prints `slenderengine: auto: ctx=... kv=... kv_res=... spec=... prefill=... experts=... cache=... adapt_fetch=... [exact|approx: ...]` showing the exact resolved configuration at a glance. Pass `--verbose` (or `SLENDER_VERBOSE=1`) for detailed per-kernel diagnostics.
- **LoRA adapters (`--lora`):** Pass `--lora <file.gguf>[:scale]` (or `--lora-scaled <file.gguf> <scale>`, repeatable) to stack canonical GGUF LoRAs across both **2D dense projections** and **3D MoE routed experts** — with **0.00 ms overhead when unused**.
- **In-process Vision (`libslender_vision`):** **0 MiB VRAM at rest** via pinned host RAM streaming. Works everywhere on CUDA — auto-discovers sibling `*mmproj*.gguf` files (or pass `--mmproj <path>` / opt out with `--no-mmproj`) and runs in-process under `python -m server` over `GENI`/`BGENI` with no external `slender-vision` binary or 2 GiB VRAM reserve. See [VISION.md](VISION.md).
- **Canonical `SLENDER_*` environment variables (`--help-env`):** Run `slenderengine --help-env` to print every public `SLENDER_*` variable, default, scope, and exact/approx mode.

## Core SlenderEngine Guides

| Guide | What It Covers |
|---|---|
| **[Hardware Guides](HARDWARE_GUIDES.md)** | Copy-paste build, pack, and run recipes for **4 GB VRAM / 16 GB RAM** (GTX 1650, RTX 3050 4 GB), **8–10 GB**, **12–16 GB**, **RTX 20 / GTX 16xx (`sm_75`)**, **Tesla V100 (`sm_70` + CUDA 12.8)**, and **2× / 4× Multi-GPU**. |
| **[DFlash2, MTP, DSpark & Mixed Quant](DFLASH2_AND_SPECULATIVE.md)** | Speculative decoding comparison, verified `--draft <pack>` / DFlash2 CLI flags, `tools/dflash2_pack.py` (`--q4_0 --q4_0-selector`, RadixArk auto-header inference, `--config`, `--target-layers`), and `tools/iq_pack.py` mixed per-expert quant v6 (`--cold-gguf`). |
| **[In-Process Vision](VISION.md)** | Built-in `libslender_vision` (0 MiB VRAM at rest) everywhere on CUDA, automatic `*mmproj*.gguf` sibling discovery, `--mmproj` / `--no-mmproj`, `python -m server` (`GENI`/`BGENI`), and direct `--image` CLI examples. |
| **[Serving, Web UI & APIs](SERVING_AND_WEBUI.md)** | Running `python -m server` (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, Codex `/v1/responses`, Model Switcher / Presets / Split Settings Web UI at `web/`, `--lora`, `--tp`, `--batch`, in-process vision) vs `slenderengine --serve`. |
| **[Models & CLI Quick Reference](MODELS_QUICKREF.md)** | All 5 model families (Qwen4-35B-A3B / Qwen3.8-Flash-Next, NemoChonk-Nano-95B-A7B, Inkling-2-Mini, MiniCPM5-15B-A2.5B and Gemma 4 26B-A4B), zero-config CLI flags, `--lora`, `--help-env` / `SLENDER_*` env vars, in-process Vision, and the quantization compatibility matrix. |
| **[Benchmarks, Verification & Baselines](BENCHMARKS.md)** | **Authoritative source for all current measured numbers**, mandatory benchmarking rules, pre-push CTest / `--deterministic` / `--serve` park-restore / CUDA register-spill checklist, depth-ladder (`2K`→`225K`) & hardware-tier recipes, and Q-STD quality gates. |

## SlenderEngine Technical & Benchmark Notes

- [Quality Standard (Q-STD)](models/QUALITY.md) — numerical accuracy gates and parity checks
- [Paged Experts](PAGED_EXPERTS.md) — PCIe overlap, lookahead pre-copy, and SLRU cache design
- ~~[Qwen3.6-35B-A3B on 12 GB VRAM](archive/QWEN36-12GB.md)~~ and ~~[Qwen3.6 tuning notes](archive/QWEN36.md)~~ — retired in UX Pass 1 (the Qwen3.6-35B-A3B engine path was removed; both pages are [historical snapshots](archive/README.md)).
- [NemoChonk-Nano-95B-A7B Day-0 on 12 GB VRAM](models/NEMOCHONK.md) — expert-bank pack, CLI flags and OOM-safe auto defaults, dual-SSD, Tekken v15 tokenizer/chat, and first live numbers
- [Laptop RTX 4060 Notes](models/LAPTOP-RTX4060.md) — 8 GB mobile GPU tuning
- [Prompt Room Lending](models/PROMPT-ROOM.md) — DFlash2 & expert-cache temporary prompt room sharing
- [Performance History](models/PERFORMANCE.md) & [Fork Architecture](../FORK.md)
- [AMD Radeon / HIP Backend](AMD_HIP.md)

---

## Upstream Reference Docs

Other files in `docs/` (such as `INSTALL.md`, `SOURCE_INSTALL.md`, `MODELS.md`, `COMMUNITY_BENCHMARKS.md`) are inherited from the upstream project and kept as low-level engineering reference — **never** treat legacy `slender-vision` subprocess notes or 0.1.x Flash-Next numbers as current SlenderEngine guidance:

- **Current measured benchmarks:** Always use [BENCHMARKS.md](BENCHMARKS.md).
- **Building from source & hardware recipes:** Use `CMakePresets.json` and [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md) (for Tesla V100 `sm_70`, use `cmake --preset cuda-sm70-volta` with **CUDA 12.8** — `-DSLENDER_EXPERIMENTAL_SM60=ON` is no longer needed; see [NVIDIA_V100.md](NVIDIA_V100.md)).
- **Vision:** Use in-process `libslender_vision` ([VISION.md](VISION.md)), not the retired `slender-vision` subprocess.
- **Environment variables:** Use `SLENDER_*` (`slenderengine --help-env`).
- **Low-level internals:** See [DETAILS.md](DETAILS.md), [BATCHING.md](BATCHING.md), [MULTI_GPU.md](MULTI_GPU.md), [OLDER_GPUS.md](OLDER_GPUS.md), and [SPLIT_SERVE.md](SPLIT_SERVE.md).
