# SlenderEngine

Run large open-weight MoE and hybrid-attention LLMs on consumer and workstation GPUs — from 4 GB laptops to 16 GB desktops, RTX 20 / Tesla V100 cards, AMD Radeon, and 2×–4× multi-GPU rigs.

One `slenderengine` binary auto-detects **5 model families** directly from GGUF, `safetensors`, or snapshot directories, with overlapped GPU/RAM/NVMe expert streaming, lossless speculative decoding (**MTP**, **DFlash2**, **DSpark**), native **`--kv nvfp4`**, and a built-in Web UI + OpenAI / Anthropic / Codex API.

[Quick Start](#quick-start) · [Models](#supported-models) · [Usage](#usage) · [Speculative Decoding](#speculative-decoding) · [Troubleshooting](#troubleshooting) · [Docs](docs/README.md)

---

## Quick Start

- **Windows:** double-click [`START.bat`](START.bat)
- **Linux / macOS:** run `./start.sh`
- **Hardware check only:** `python tools/slender_setup.py --check`

The setup wizard checks your GPU, RAM, and drives, tells you which models fit, builds `slenderengine` (asking before installing any missing tools), handles optional packing or dual-SSD copying, and writes ready-to-run launchers (`run-<model>-web` and `run-<model>-cli`). Progress is saved in `slender_setup_state.json`, so closing mid-run resumes cleanly. If the full-screen TUI isn't supported in your terminal, it drops to a plain numbered menu (`--plain`).

### Do I need a pack?

| Model Family | Pack Needed? | Notes |
|---|---|---|
| **Inkling-2-Mini**, **MiniCPM5-15B-A2.5B**, **Gemma 4 26B-A4B** | **No** | Runs straight from the `.gguf` file or native checkpoint folder. |
| **Qwen4-35B-A3B** / **Qwen3.8-Flash-Next** | **Opt-in** | Direct GGUF load is default when it fits in VRAM + RAM. Setup runs `iq_pack.py` only when you choose SSD offload (`--ssd` / `--ssd2`) or DFlash2. |
| **NemoChonk-Nano-95B-A7B** | **Yes** | Packs `nc_experts.bank` (`44.625 GiB` / `47,915,728,896` B) once for 4K-aligned NVMe streaming. Setup checks free space and runs `nc_pack_bank` automatically when missing. |

### Run immediately (if already built)

```bash
# Web UI + HTTP API at [http://127.0.0.1:8080](http://127.0.0.1:8080) (auto-discovers build/<preset>/slenderengine)
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --port 8080

# NemoChonk-Nano-95B-A7B (pack once, then launch)
build/<preset>/nc_pack_bank "<snapshot_dir>" "<bank_dir>/nc_experts.bank"
python -m server -m "<snapshot_dir>" --ssd "<bank_dir>/nc_experts.bank" --port 8080
```

<details>
<summary><strong>Manual build, CMake presets &amp; packing commands</strong></summary>

<br>

**Requirements:** CMake 3.24+, Ninja, Python 3, and CUDA Toolkit matching your GPU (or ROCm/HIP — see [docs/AMD_HIP.md](docs/AMD_HIP.md)). On Windows, run manual builds from **x64 Native Tools Command Prompt for VS 2022**.

```bash
git clone [https://github.com/rafid-dev/SlenderEngine.git](https://github.com/rafid-dev/SlenderEngine.git) && cd SlenderEngine

# Configure and build (default: SLENDER_BUILD_TESTS=OFF, SLENDER_BUILD_SPLIT=OFF, SLENDER_FAST_BUILD=ON)
cmake --preset cuda-native
cmake --build --preset cuda-native --target slender nc_pack_bank
# Windows: cmake --preset win-msvc-cuda-native && cmake --build --preset win-msvc-cuda-native --target slender nc_pack_bank

# Multi-GPU tensor parallelism (--tp 2 / 4 / auto, Qwen4 / Flash-Next only) is opt-in at build time:
cmake --preset cuda-native -DSLENDER_BUILD_SPLIT=ON
# Mismatched GPUs (e.g., RTX 5060 Ti + RTX 3060):
#   -DCMAKE_CUDA_ARCHITECTURES="86;120a" -DSLENDER_SPLIT_ARCHS="86;120" -DSLENDER_BUILD_SPLIT=ON

# Pack NemoChonk experts once (takes a few minutes; needs 44.625 GiB free)
build/cuda-native/nc_pack_bank "<snapshot_dir>" "<bank_dir>/nc_experts.bank"

# Optional Qwen4 / Flash-Next pack (only for SSD offload or DFlash2)
python tools/iq_pack.py --gguf <shard1.gguf> --out pack/qwen4 --compat-bf16

# Optional DFlash2 drafter (~380 MiB VRAM)
python tools/dflash2_pack.py models/RadixArk/Qwen4-35B-A3B-Dflash2 pack/qwen4-dflash2-q4_0.pack --q4_0 --q4_0-selector
```

| Preset | Platform | CUDA Arch | Notes |
|---|---|---|---|
| `cuda-native` | Linux / Windows | `native` | Auto-detects the installed GPU |
| `cuda-sm70-volta` | Linux / Windows | `70` | Tesla V100 / Titan V — **requires CUDA 12.8** (CUDA 13 dropped `sm_70`) |
| `cuda-sm75` | Linux / Windows | `75` | RTX 20 series, GTX 1650/1660, T4 |
| `cuda-sm86` | Linux / Windows | `86` | RTX 30 series |
| `cuda-sm89` | Linux / Windows | `89` | RTX 40 series |
| `cuda-sm120` | Linux / Windows | `120a` | RTX 50 series (CUDA 13.0+) |
| `win-msvc-cuda-native` | Windows | `native` | MSVC + Ninja |
| `win-msvc-cuda-sm75` | Windows | `75` | Windows RTX 20 / GTX 1650 4 GB |
| `win-msvc-cuda-sm89` | Windows | `89` | Windows RTX 40 series (alias: `win-sm89`) |
| `multi-arch` | Linux / Windows | `89;120a` | Single binary for Ada + Blackwell (CUDA 13.0+) |

- Binaries land in `build/<preset>/slenderengine` and `build/<preset>/nc_pack_bank`. `python -m server` auto-discovers `build/<preset>/` (and `build/<preset>/Release/`).
- If configuring without a preset, pass `-DSLENDER_ENABLE_CUDA=ON`. Pass `-DSLENDER_BUILD_TESTS=ON` to build the `ctest` suite (`nc_pack_bank` builds without it).
- Setup flags for scripting/CI: `python tools/slender_setup.py --model <qwen4|flashnext|nemochonk|inkling2|minicpm5|gemma4|build-only> [--no-build] [--no-pack] [--dry-run] [--check] [--tui|--plain] [--no-install]`.

</details>

---

## Supported Models

| Model Family | Formats & Quants | Vision / Drafter | Supported Context |
|---|---|---|---|
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** / **Qwen3.8-Flash-Next** (`qwen4exp`) | `Q8_0`, `UD-Q4_K_M`, `Q4_K_M`–`Q6_K`, `IQ1_S`–`IQ4_XS`, `NVFP4`, 40/60 Mixed; Flash-Next `IQ3_S`, `Q2_0`, `IQ2_XS` | Vision (`--mmproj`), MTP, DFlash2, `--kv nvfp4` | Up to **1M** (TP4) / **262K** (1× GPU) |
| **[NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`nemochonk`) | HF snapshot (`params.json`, `tekken.json`, 4 safetensors shards) + `nc_experts.bank` (44.625 GiB) | Text-only, greedy (**Day-0** — no vision/MTP yet) | **4,096** verified (FP8 KV) |
| **Inkling-2-Mini** (`inkling2`) | Native `NVFP4` safetensors + 24 GGUF quants | DSpark (`--drafter auto --spec 8`) | Up to **262K** (`--sparse-kv`) |
| **MiniCPM5-15B-A2.5B** (`minicpm5_moe`) | All 25 GGML quants (`Q2_0`–`Q8_0`, `IQ1`–`IQ4`, `MXFP4`, `NVFP4`) | DSpark (`--drafter auto --spec 8`) | **32K** (512K extended) |
| **Gemma 4 26B-A4B** (`gemma4`) | `UD-Q4_K_M`, `Q4_K`–`Q8_0` GGUF | Vision (`--mmproj`), MTP (`--mtp`) | **64K–256K** |

**Supported GPUs:**
- **NVIDIA CUDA (Linux & Windows):** RTX 50 (`sm_120a`, CUDA 13.0+), RTX 40 (`sm_89`), RTX 30 (`sm_86`), RTX 20 & GTX 16xx (`sm_75`, incl. 4 GB GTX 1650), Tesla V100 (`sm_70`, CUDA 12.8 required), and 2×–4× multi-GPU (Qwen4 / Flash-Next with `-DSLENDER_BUILD_SPLIT=ON`).
- **AMD Radeon (ROCm/HIP — Linux & Windows 11):** RDNA4 (`gfx1200/1201`), RDNA3 (`gfx1100/1101/1102`), RDNA2 (`gfx1030/1031/1032`, incl. RX 6600), Strix Halo (`gfx1151`), and MI50 (`gfx906`), plus opt-in HIP builds for Inkling-2, MiniCPM5, Gemma 4, and Vision. See [docs/AMD_HIP.md](docs/AMD_HIP.md).

### Hardware Tier Cheat Sheet

| Hardware | Good Starting Models & Presets |
|---|---|
| **4 GB VRAM / 16 GB RAM** | Qwen4 `IQ2_S` or 40/60 Mixed + DFlash2 (`examples/config.qwen4-4gb-16gb-iq2s.json`, `examples/config.qwen4-4gb-16gb-mixed.json`), MiniCPM5 `Q4_K_M` / `IQ4_XS` |
| **8–10 GB VRAM** | Qwen4 `UD-Q4_K_M` (`examples/config.qwen4-8gb-128k.json`), Inkling-2-Mini (`--vram-budget 5.0`/`7.0`), MiniCPM5 `Q4_K_M` / `Q6_K` |
| **12–16 GB VRAM** | Any of the 5 families (`examples/config.qwen4-12gb-16gb.json`, `examples/config.qwen4.json`); NemoChonk expects ~32 GB RAM and runs Day-0 NVMe streaming ([docs/models/NEMOCHONK.md](docs/models/NEMOCHONK.md)) |
| **RTX 20 / GTX 16 / V100** | `examples/config.qwen4-rtx20.json` (`cuda-sm75`) · `examples/config.qwen4-v100.json` (`cuda-sm70-volta`, CUDA 12.8) |
| **2×–4× Multi-GPU** | Qwen4 / Flash-Next with `-DSLENDER_BUILD_SPLIT=ON` (`examples/config.qwen4-2gpu.json`, `examples/config.qwen4-4gpu.json`, [docs/MULTI_GPU.md](docs/MULTI_GPU.md)) |

Full per-family flag matrices and preset guides: [docs/MODELS_QUICKREF.md](docs/MODELS_QUICKREF.md) · [docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md).

---

## Usage

> **`python -m server`** starts the browser Web UI and HTTP API (default port **`8080`**).
> **`slenderengine --serve`** is only the internal stdin/stdout worker spawned by the server — it has no HTTP listener or `--port`.

### The 5 common flags

The server warns once and ignores any flag that does not apply to the loaded family.

| Flag | What It Does |
|---|---|
| `--model` / `-m` | Path to a `.gguf` file, native `config.json` + `.safetensors` folder, or NemoChonk `params.json` folder. |
| `--ctx` | Context length (alias of `--max-context`; CLI also accepts shorthands like `-c 262k`). |
| `--ram` / `--vram-budget` | `--ram` / `--ram-cache-gib` sets NemoChonk's pinned RAM cache (`0` = pure SSD; auto-sized if omitted). `--vram-budget` / `--expert-vram` sets Inkling-2 / MiniCPM5 VRAM. Gemma 4 uses `--reserve-mib` / `--host-cap`; Qwen4 uses `--resident-budget-gib`, `--ram-keep-gib`, `--vram-reserve-mib`. |
| `--ssd` / `--ssd2` | NemoChonk: `nc_experts.bank` file (plus optional full copy on a second SSD). Qwen4 / Flash-Next: two expert **directories** holding matching `experts.bin` or shard files (mapped to `--ssd-stripe <dir1>,<dir2>`). |
| `--port` | HTTP port for `python -m server` (default `8080`). |

### Common commands

```bash
# NemoChonk-Nano-95B-A7B (Web UI + API)
python -m server -m "<snapshot_dir>" --ssd "<bank_dir>/nc_experts.bank" --ctx 4096 --port 8080

# Qwen4 / Flash-Next direct GGUF load
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --kv nvfp4 --ctx 262144 --port 8080

# Qwen4 / Flash-Next with dual-SSD striping
python -m server -m <shard1.gguf> --pack pack/qwen4 --ssd D:\ssd1 --ssd2 E:\ssd2 --ctx 262144 --port 8080

# Gemma 4 26B-A4B (auto-discovers sibling *mmproj*.gguf for vision)
python -m server -m models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --ctx 65536 --kv q8_0 --port 8080

# Inkling-2-Mini & MiniCPM5-15B-A2.5B
python -m server -m models/inkling2-mini-native --ctx 262144 --vram-budget 9.0 --port 8080
python -m server -m models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --ctx 32768 --vram-budget auto --port 8080

# Multi-model switcher directory (scans GGUF + native checkpoints + NemoChonk snapshots)
python -m server --model-dir models/ --port 8080

# Saved preset generated by setup
python -m server --presets-file server-qwen4.json --preset qwen4 --port 8080

# Multi-GPU Qwen4 / Flash-Next (requires -DSLENDER_BUILD_SPLIT=ON)
python -m server --model-dir models/ --gpu 0,1 --tp auto --tp-weights auto --lora adapters/style.gguf:0.8 --port 8080

# Direct engine CLI
slenderengine --model <model.gguf> --ctx 65536 --bench-pp 512 --bench-tg 128
slenderengine --help        # common flags
slenderengine --help-all    # full flag reference
slenderengine --help-env    # SLENDER_* environment variables
```

### Notable features

- **Web UI & APIs:** OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), Codex (`/v1/responses`), plus `/health`, `/metrics`, `/props`, `/slots`, and `/v1/status`. Includes a Model Switcher, Presets, live decode speed & context ring, reasoning effort selector, and drag-and-drop image upload. See [docs/SERVING_AND_WEBUI.md](docs/SERVING_AND_WEBUI.md).
- **Native `--kv nvfp4` (alias `--kv fp4`):** Cuts Qwen4 / Flash-Next KV VRAM by roughly ~45% vs `int8` (`1.41 GiB` for 256K single-GPU, `0.95 GiB/card` TP2 256K, `2.23 GiB/card` TP4 1M) across CUDA and HIP.
- **In-process Vision:** Auto-discovers sibling `*mmproj*.gguf` files on Qwen4 and Gemma 4 (`--mmproj <path>` to pick one, `--no-mmproj` to disable), loading on demand with no separate vision binary or idle VRAM reserve. See [docs/VISION.md](docs/VISION.md).
- **LoRA Adapters:** Repeatable `--lora adapter.gguf:0.8` on Qwen4 / Flash-Next (single-GPU and TP2/TP4).
- **Flat JSON Configs:** `--config file.json` accepts CLI flag names without `--` (comments start with `//` or `_`), including NemoChonk's `ssd`, `ssd2`, `bank`, `bank2`, `ram-cache-gib`, `ram`, `host-embed`, `no-host-embed`, and `vram-slots`. Flags passed on the command line override the file.
- **Safe memory defaults:** When `--conversation-cache-mib` isn't set on Qwen4 / Flash-Next, the server caps conversation parking from free host RAM (0 below 12 GiB, 2 GiB on 16–24 GB rigs, 4 GiB on 32 GB+) instead of claiming up to 8 GiB. On NemoChonk, `host_embed` turns on automatically when free VRAM is under 10.5 GiB (freeing ~1.5 GiB VRAM).

---

## Speculative Decoding

Every accepted draft token is verified against the target model so output stays lossless.

| Drafter | Families | Best For | Typical Flags |
|---|---|---|---|
| **MTP** | Qwen4, Flash-Next, Gemma 4 | 8–16 GB+ VRAM, multi-user `--batch-mtp` | Qwen4: `--mtp <shard1.gguf> --mtp-q4 head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5`<br>Gemma 4: `--mtp <assistant-Q8_0.gguf> --draft-n 4 --draft-pmin 0.25` |
| **DFlash2** | Qwen4, Flash-Next | 4 GB VRAM (`Q4_0` uses ~380 MiB), long-context / structured text | `--draft dflash2 --draft-pack <file.pack> --draft-fallback none --spec 6 --draft-conf 0.5` |
| **DSpark** | Inkling-2-Mini, MiniCPM5-15B | Default speedup on Inkling-2 and MiniCPM5 | `--drafter auto --spec 8` |

*(On `python -m server`, `--draft <pack>` selects DFlash2 for Qwen4 / Flash-Next and maps to `--drafter` for Inkling-2 / MiniCPM5. NemoChonk has no drafter on Day-0.)*

See [docs/DFLASH2_AND_SPECULATIVE.md](docs/DFLASH2_AND_SPECULATIVE.md) for packing and mixed per-expert quant instructions.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ERR_CONNECTION_REFUSED` on `:8080` | `slenderengine --serve` is only the internal worker. Start the HTTP server with `python -m server -m <model> --port 8080` (or `run-<model>-web`). |
| `SlenderEngine binary not found` | Run `cmake --preset ...` so the binary lands in `build/<preset>/slenderengine`, or pass `--bin-dir <dir>`. |
| `no kernel image available` / `compute_70` error | Match your preset to your GPU (`cuda-sm70-volta` needs **CUDA 12.8**; CUDA 13 dropped `sm_70`). |
| `--tp` fails on a model | Multi-GPU TP works only on **Qwen4 / Flash-Next** and requires building with **`-DSLENDER_BUILD_SPLIT=ON`**. For other families, drop `--tp` and pick one GPU with `--gpu <id>`. |
| NemoChonk `bank open failed` or `size mismatch` | `--ssd` (and optional `--ssd2` copy) must point to a complete `nc_experts.bank` (`47,915,728,896` B). Re-run `nc_pack_bank` if truncated. |
| `--ssd alone has no effect` on Qwen4 / Flash-Next | Dual-SSD striping needs both `--ssd <dir1> --ssd2 <dir2>` containing matching `experts.bin` or shard files. Drop `--ssd` for single-drive use. |
| `[warn] --xxx is not supported for <family>` | That flag belongs to a different model family and was skipped. Check `--help` or [docs/MODELS_QUICKREF.md](docs/MODELS_QUICKREF.md). |
| Missing Qwen4 shard 2 (Unsloth split) | Pass `--ple-gguf path/to/engram.gguf` directly, or stamp shard 2 with `python3 tools/stamp_gguf_split.py`. |
| Windows manual build can't find `cl.exe` | Open **x64 Native Tools Command Prompt for VS 2022** (or let `START.bat` locate it). |
| Upgrade note: old environment variable prefix ignored | Legacy prefixes were removed — rename environment variables to `SLENDER_*`. |

---

## Documentation & License

- **Guides:** [Docs Index](docs/README.md) · [Hardware Guides](docs/HARDWARE_GUIDES.md) · [Serving & Web UI](docs/SERVING_AND_WEBUI.md) · [Models Quick Reference](docs/MODELS_QUICKREF.md) · [Speculative Decoding](docs/DFLASH2_AND_SPECULATIVE.md) · [Vision](docs/VISION.md) · [Paged Experts](docs/PAGED_EXPERTS.md) · [Multi-GPU](docs/MULTI_GPU.md) · [AMD HIP](docs/AMD_HIP.md) · [Benchmarks](docs/BENCHMARKS.md) · [Source Install](docs/SOURCE_INSTALL.md)
- **Notes:** [NemoChonk Day-0](docs/models/NEMOCHONK.md) · [Quality Testing](docs/models/QUALITY.md) · [Fork History](FORK.md) · [Changelog](CHANGELOG.md)
- **Credits:** Originally forked from the upstream project (`c62d5e3`, see [LICENSE](LICENSE)). Multi-GPU split execution (`src/split/`) builds on **sFNX** (`third_party/sfnx/`); GGUF & quant formats follow [llama.cpp](https://github.com/ggml-org/llama.cpp); paged-expert overlap and SLRU designs draw inspiration from [SGLang](https://github.com/sgl-project/sglang).
- **License:** [MIT](LICENSE). Model weights carry their own licenses.