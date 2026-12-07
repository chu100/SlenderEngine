# SlenderEngine Documentation

Start with the curated SlenderEngine guides below. Every flag, CMake preset, and recipe is verified directly against this repository's source tree.

## Core SlenderEngine Guides

| Guide | What It Covers |
|---|---|
| **[Hardware Guides](HARDWARE_GUIDES.md)** | Copy-paste build, pack, and run recipes for **4 GB VRAM / 16 GB RAM** (GTX 1650, RTX 3050 4 GB), **8–10 GB**, **12–16 GB**, **RTX 20 / GTX 16xx (`sm_75`)**, **Tesla V100 (`sm_70` + CUDA 12.8)**, and **2× / 4× Multi-GPU**. |
| **[DFlash2, MTP, DSpark & Mixed Quant](DFLASH2_AND_SPECULATIVE.md)** | Speculative decoding comparison, exact verified DFlash2 CLI flags, `tools/dflash2_pack.py` (`--q4_0 --q4_0-selector`, RadixArk auto-header inference, `--config`, `--target-layers`), and `tools/iq_pack.py` mixed per-expert quant v6 (`--cold-gguf`). |
| **[Serving, Web UI & OpenAI API](SERVING_AND_WEBUI.md)** | Running `python3 -m serve.server` (default port `8095`) vs `slenderengine --serve` (stdin/stdout worker), concurrency (`--batch`, `--batch-mtp`, `--parallel`), tokenizer extraction, and `config.json` vs `server.json` schemas. |
| **[Models & CLI Quick Reference](MODELS_QUICKREF.md)** | All 5 model families (+ Qwen3.8-Flash-Next), verified CLI flags & defaults, Gemma 4 & Qwen4 in-process 0-MiB-at-rest Vision (`--mmproj`, `--image`), and the quantization compatibility matrix. |
| **[Benchmarks, Verification & Baselines](BENCHMARKS.md)** | Mandatory benchmarking rules, pre-push CTest / `--deterministic` / `--serve` park-restore / CUDA register-spill checklist, copy-paste depth-ladder (`2K`→`225K`) & hardware-tier recipes, Q-STD quality gates, and verified reference baselines. |

## SlenderEngine Technical & Benchmark Notes

- [Quality Standard (Q-STD)](fork/QUALITY.md) — numerical accuracy gates and parity checks
- [Paged Experts](PAGED_EXPERTS.md) — PCIe overlap, lookahead pre-copy, and SLRU cache design
- [Qwen3.6-35B-A3B on 12 GB VRAM](fork/QWEN36-12GB.md) — 262K RAM-paged KV setup and measurements
- [Laptop RTX 4060 Notes](fork/LAPTOP-RTX4060.md) — 8 GB mobile GPU tuning
- [Prompt Room Lending](fork/PROMPT-ROOM.md) — DFlash2 & expert-cache temporary prompt room sharing
- [Performance History](fork/PERFORMANCE.md) & [Fork Architecture](../FORK.md)
- [AMD Radeon / HIP Backend](AMD_HIP.md) · [Strix Halo](STRIX_HALO.md) · [Intel Arc (Experimental SYCL)](INTEL_ARC.md) · [Apple Silicon (Metal)](MAC.md)

---

## Legacy Upstream Strata Reference Docs

The remaining files in `docs/` (such as `INSTALL.md`, `TERMINAL_LAUNCH.md`, `TERMINAL.md`, `SOURCE_INSTALL.md`, `MODELS.md`, `NVIDIA_V100.md`, `OLDER_GPUS.md`, `release-notes-*.md`) are inherited from upstream `Niko1221/Strata` (v0.2.x desktop installer / release feed). They remain available as historical and low-level engineering reference, **not** as primary SlenderEngine source-build instructions:

- For building SlenderEngine from source, use `CMakePresets.json` and [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md).
- For Tesla V100 (`sm_70`), note that `STRATA_EXPERIMENTAL_SM60=ON` is **no longer needed** — use `cmake --preset cuda-sm70-volta` with **CUDA 12.8** (see [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#tesla-v100-sm_70-volta--cuda-128-required)).
- For low-level internals and batching design, see [DETAILS.md](DETAILS.md), [BATCHING.md](BATCHING.md), [MULTI_GPU.md](MULTI_GPU.md), [SPLIT_SERVE.md](SPLIT_SERVE.md), and [DOCKER.md](DOCKER.md).
