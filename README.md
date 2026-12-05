# SlenderEngine

**Run big local AI models fast on a normal NVIDIA graphics card — 8–16 GB single GPU or 2×–4× multi-GPU.**

SlenderEngine runs large open-weight Mixture-of-Experts and hybrid-attention models directly on your own PC across **NVIDIA RTX 30 / 40 / 50 series** (`sm_86`, `sm_89`, `sm_120`) on Windows and Linux. One `slenderengine` binary loads standard GGUF and `safetensors` checkpoints directly without re-encoding your weights, pairs fast speculative drafting with overlapped expert streaming, and preserves answer quality by default.

[Supported Models](#supported-models) · [Quick Start](#quick-start) · [Web UI & Analytics](#web-ui--live-analytics) · [Speed & Benchmarks](#speed--benchmarks) · [Answer Quality](#answer-quality) · [Configuration & CLI](#configuration--cli) · [Troubleshooting](#troubleshooting)

---

## Supported Models

One program (`slenderengine`) auto-detects the model family from your checkpoint metadata and configures the right backend automatically:

| Model | Recommended PC | Max Tested Context | Top Measured Speed |
|---|---|---|---|
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | 8–16 GB GPU (or 2×/4× multi-GPU) · 32 GB RAM · SSD · Vision | **1M tokens** (256K in 16 GB VRAM · 128K on 8 GB) | **135.7–147 tok/s** (Q4) · **75.3 tok/s** (Q8) · **245.6 tok/s** (2× TP2) · **320.4 tok/s** (4× TP4) |
| <img src="docs/media/models/gemma4.png" width="16" height="16" align="absmiddle" alt=""> **Gemma 4 26B-A4B** | 12–16 GB GPU · optional Q8_0 MTP drafter | **64K tokens** (256K CUDA Graphs) | **96.7 tok/s** plain · **127.5 tok/s** w/ MTP · **3,260 tok/s** prefill (RTX 5060 Ti 16 GB) |
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** | 12 GB+ GPU · 32 GB RAM | **262K tokens** | **134 tok/s** · **~4,500 tok/s** 50K read (RTX 4070 Ti 12 GB) |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="docs/media/models/inkling-light.png"><img src="docs/media/models/inkling-light.png" width="16" height="16" align="absmiddle" alt=""></picture> **Inkling-2-Mini** | 8–16 GB GPU (Native NVFP4 / GGUF) | **262K tokens** (PagedSparseKV) | **156.9 tok/s** · **5,514 tok/s** 4K read (RTX 5060 Ti 16 GB) |
| <img src="docs/media/models/minicpm.png" width="16" height="16" align="absmiddle" alt=""> **MiniCPM5-15B-A2.5B** | 12–16 GB GPU (Pure `Q8_0`) | **32K** (512K extended) | **145.7 tok/s** · **7,351 tok/s** 4K read (RTX 5060 Ti 16 GB) |
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **Qwen3.8-Flash-Next** | 12 GB+ GPU · 32 GB RAM · SSD | **262K tokens** | **44.1 tok/s** · **2,881 tok/s** 50K read (RTX 4070 Ti 12 GB) |

---

## Quick Start

Requires an **NVIDIA RTX 30 / 40 / 50 GPU (8–16 GB+)** and [Git](https://git-scm.com/downloads). Run the interactive setup wizard — it detects your GPU(s) and RAM, lets you pick any model above, builds `slenderengine` if needed, and writes a ready-to-run config and launcher:

```bash
git clone https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

python3 tools/slender_setup.py   # Linux & Windows (Python 3)
# .\SETUP.bat                    # Windows guided setup
```

Start the launcher it creates (for example `./run-qwen4.sh` or `.\run-qwen36.bat`) and open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser to chat.

**Picking settings for your GPU:**
- **16 GB GPU** (RTX 5060 Ti, 4080, etc.): Leave `--vram-budget auto` — Inkling-2-Mini and MiniCPM5-15B fit completely in VRAM, and Qwen4-35B-A3B holds up to 256K `int8` context in VRAM.
- **12 GB GPU** (RTX 4070 Ti, 4070, 3060 12 GB): Leave `--vram-budget auto` (or `9.0` for Inkling-2-Mini so Windows stays smooth) with `--kv q8_0` / `--kv int8`. Use [`examples/config.qwen4-12gb-16gb.json`](examples/config.qwen4-12gb-16gb.json) for Qwen4.
- **8–10 GB GPU** (RTX 4060, 3080 10 GB, etc.): Use `--vram-budget 7.0` (10 GB) or `5.0` (8 GB) with `--kv q8_0` and `4K–32K` context, or [`examples/config.qwen4-8gb-128k.json`](examples/config.qwen4-8gb-128k.json) for Qwen4.
- **2× / 4× Multi-GPU:** Pass `--gpu 0,1` or `--gpu 0,1,2,3` (see [`examples/config.qwen4-2gpu.json`](examples/config.qwen4-2gpu.json) and [`examples/config.qwen4-4gpu.json`](examples/config.qwen4-4gpu.json)). SlenderEngine auto-detects CUDA P2P (including PLX switches) and seamlessly falls back to host-staged transfers on non-P2P motherboards.

<details>
<summary><strong>Manual build from source (CMake presets for Windows & Linux)</strong></summary>

<br>

Requires **CMake 3.24+**, **Ninja**, **CUDA Toolkit** (13.0+ for RTX 50 / `sm_120a`), and a C++20 compiler (Visual Studio 2022 Build Tools on Windows, GCC/Clang on Linux).

| Preset | OS | CUDA Arch | Best For |
|---|---|---|---|
| `win-sm89` | Windows | `89` | RTX 40 series (open **x64 Native Tools Command Prompt for VS 2022** first) |
| `linux-sm120` | Linux | `120a` | RTX 50 series (Blackwell, native NVFP4 Tensor Cores) |
| `multi-arch` | Windows / Linux | `89;120a` | Single binary supporting both RTX 40 and RTX 50 GPUs |

```bash
# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89 && cmake --build --preset win-sm89

# Linux (RTX 50 series)
cmake --preset linux-sm120 && cmake --build --preset linux-sm120

# RTX 30 series (Ampere, sm_86 — Windows or Linux)
cmake -S . -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/sm86
```

The compiled binary is at `build/<preset-name>/slenderengine` (with a backwards-compatible `strata` copy alongside it). Run unit tests with `ctest --test-dir build/<preset-name> --output-on-failure`.

</details>

---

## Web UI & Live Analytics

Starting with `--serve` launches a local browser chat app at **[http://127.0.0.1:8080](http://127.0.0.1:8080)** alongside OpenAI- and Anthropic-compatible API endpoints:

- **Live decode speedometer & context ring:** The chat dock displays real-time generation speed (`tok/s`, updating live during both thinking and answering even in batched mode) alongside a live context-usage ring (`%`) that warns before compaction.
- **Model-aware reasoning effort selector:** Automatically probes the loaded model's chat template and exposes its true effort levels — for example **`Off`**, **`Low`**, **`High`**, and **`XHigh`** for Qwen4-35B-A3B.
- **Built-in `/analytics` dashboard:** Live Decode and Prefill speedometers with 60-second sparklines and exact fresh-token prefill reporting, plus an active and recent-requests tracker (last 25 turns) with one-click request cancellation.
- **Multimodal vision:** Drop images directly into chat when running vision-capable models like Qwen4-35B-A3B (`mmproj-F16.gguf` / `mmproj-BF16.gguf`).

---

## Speed & Benchmarks

All numbers below were **measured on real consumer hardware** (no estimates mixed in). *Higher `tok/s` (tokens per second) means faster reading and writing — ~15–20 tok/s is already faster than most people read.* Click any model to expand its full results.

<details>
<summary><img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> <strong>Qwen4-35B-A3B (1M Context · Vision · 1–4 GPUs)</strong> — up to 147 tok/s (1× Q4) · 75.3 tok/s (1× Q8) · 245.6 tok/s (2× TP2) · 320.4 tok/s (4× TP4)</summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux)** with strictly `--kv int8`, fast direct-I/O NVMe Engram streaming (`5.3 s` load vs `185 s`), overlapped paged-expert fetching, zero-VRAM 6+2 bit-plane `Q8_0` LM head, Blackwell/Ada fused decode & L2 GDN state pinning, and built-in GPU vision:

#### Single-GPU Results (1× RTX 5060 Ti 16 GB)

| Workload | Quant | Measured Speed | Notes / Quality |
|---|---|---:|---|
| Single user, plain (`c=1`) | `UD-Q4_K_M` | **81.8 tok/s** | 3.35× llama.cpp (`24.4 tok/s`) · Bit-exact |
| Single user + MTP draft (`c=1`) | `UD-Q4_K_M` | **135.7–147.1 tok/s** | 5.56–6.02× llama.cpp · `135.7 tok/s` after `pp4080` (`65%` accept, `2.50 tok/round`) · Bit-exact final output |
| 12 GB / 8 GB GPU budget + MTP (`c=1`) | `UD-Q4_K_M` | **120.2 / 86.4 tok/s** | 32 GB RAM budget · zero OOM · Bit-exact final output |
| Prompt read (`4K` tokens, `pp4080`) | `UD-Q4_K_M` | **3,519–3,875 tok/s** | 1× RTX 5060 Ti `4K` chunk (**3,652** pure / **3,518.5** wall w/ `16K` ctx; short `pp512` is smaller-batch expert-stream bound) |
| Multi-user server (`12` chats, 16 GB / 12 GB) | `UD-Q4_K_M` | **286.8 / 196.3 tok/s** | Continuous batching · Bit-exact |
| Single user, plain (`c=1`, `4K` ctx) | `Q8_0` | **43.4 tok/s** | 1.49× llama.cpp (`29.2 tok/s`) · Bit-exact |
| Single user + MTP (`Q8` / compact `Q4` draft) | `Q8_0` | **58.6 / 75.3 tok/s** | Up to 2.58× llama.cpp · cold first turn **86.8 tok/s** · Bit-exact final output |
| 12 GB GPU budget + MTP (`c=1`) | `Q8_0` | **53.0 tok/s** | Simulated 12 GB VRAM budget on 5060 Ti · Bit-exact final output |
| Prompt read (`4K` tokens, `pp4080`) | `Q8_0` | **2,415.5 tok/s** | Up +13.5% vs prior `2,129 tok/s` (Q8 HC TC + compact PLE) · Bit-exact |
| Multi-user server (`4` / `8` / `12` diverse chats) | `Q8_0` | **95.0 / 178.3 / 187.4 tok/s** | **219+ tok/s** shared prefix · Bit-exact |
| Image encoding (`mmproj-F16` on GPU) | `F16` | **23 ms** (256 px) / **216 ms** (1024 px) | Verified end-to-end |

#### Multi-GPU Results (2× & 4× RTX 5060 Ti 16 GB, `--kv int8`)

| Setup | Quant | `c=1` + MTP | `4K` Prompt Read (`pp4080`) | Multi-User Throughput | Notes |
|---|---|---:|---:|---:|---|
| **2× GPUs (TP2, PLX P2P)** | `UD-Q4_K_M` | **245.6 tok/s** | **4,666 tok/s** (4,709 pure) | — | Auto non-P2P fallback: `217.7 tok/s` |
| **4× GPUs (TP4, PLX P2P)** | `Q8_0` | **287.3 tok/s** | **4,870 tok/s** (4,909 pure) | **400.4 tok/s** (`c=8`) | `33.0 ms` TTFT · 3.97× 1-GPU · non-P2P: `212.9` / `310.8` |
| **4× GPUs (TP4, PLX P2P)** | `UD-Q4_K_M` | **320.4 tok/s** | **5,005 tok/s** (5,041 pure) | **501.0 tok/s** (`c=8`) | `30.9 ms` TTFT · Bit-exact |
| **4× GPUs (PP4, 100% VRAM)** | `Q8_0` | **141.5–143.0 tok/s** | **3,393 tok/s** | **703.4 tok/s** (`c=12`) | 256K full-VRAM residency · Bit-exact |

- **All quantization formats & architectures:** Full fast paths across `Q8_0`, `UD-Q4_K_M`, `IQ4_XS`, `Q2–Q8`, `IQ1–IQ4`, `NVFP4`, and `FP8` on RTX 30 (`sm_86`), RTX 40 (`sm_89`), and RTX 50 (`sm_120`).
- **1M context with strict `int8` memory:** Up to **256K tokens** fits completely in 16 GB VRAM; full **1M (`1,048,576`)** native context runs cleanly with host-paged KV while keeping ~3,000 VRAM expert slots.
- **Separate Unsloth engram (`engram/*.gguf_file`):** Pass `--ple-gguf path/to/engram.gguf_file` directly — it works even when shard 2 is absent. If you prefer an in-place shard-2 swap, run `python3 tools/stamp_gguf_split.py shard2.gguf --from-shard1 shard1.gguf`.
- **Dual-SSD striping & ready-to-run presets:** Stripe cold experts across two NVMe drives with `--ssd-stripe DIR1,DIR2`. Start immediately with [`config.qwen4-8gb-128k.json`](examples/config.qwen4-8gb-128k.json), [`config.qwen4-12gb-16gb.json`](examples/config.qwen4-12gb-16gb.json), [`config.qwen4-2gpu.json`](examples/config.qwen4-2gpu.json), or [`config.qwen4-4gpu.json`](examples/config.qwen4-4gpu.json).

</details>

<details>
<summary><img src="docs/media/models/gemma4.png" width="16" height="16" align="absmiddle" alt=""> <strong>Gemma 4 26B-A4B (64K Context · Chunked TC Prefill · Q8_0 MTP)</strong> — 96.7 tok/s plain · 127.5 tok/s w/ MTP · 3,260 tok/s prefill</summary>

<br>

Fully overhauled with coalesced FP32-activation GEMV, bucketed full-step CUDA Graphs (up to 256K), coalesced GQA Split-K FlashDecoding (fused in-register `k_eq_v`), dynamic SLRU expert tail with 2-stream PCIe overlap and auto-loaded `data/gemma4-30x128.prof`, chunked Tensor-Core prefill (FA2 `HD=256/512` + ping-pong MoE), and optional lossless Q8_0 Assistant MTP drafting (`--mtp`).

Measured on **1× RTX 5060 Ti 16 GB (`sm_120`, Linux)**, `UD-Q4_K_M`, `--kv q8_0` (always preserving `>= 1,024 MiB` free VRAM):

| Mode | `1K–2K` Decode | `64K` Decode | Prefill (`pp512` / `pp2048` / `pp8192` / `pp16384`) | Free VRAM | Parity / Quality |
|---|---:|---:|---:|---:|---|
| Previous baseline | 21.2 tok/s | ~14–16 tok/s | 19.5–23.2 tok/s | 1,107 MiB | Baseline |
| **Default (CUDA Graphs + FlashDecoding + SLRU + TC Prefill)** | **96.7 tok/s** (88.3 OOD) | **94.0 tok/s** | **3,084–3,260 / 3,021 / 2,822 / 2,593 tok/s** | 1,099–1,103 MiB | **Q-STD PASS** (`top-1 1.000`, 66/66) |
| **Default + Q8_0 Assistant MTP (`--mtp`)** | **127.5 tok/s** (`avg_len 3.43`) | **113.9 tok/s** (`avg_len 3.31`) | **3,084–3,260 tok/s** | 1,097–1,099 MiB | **Lossless 65/65 greedy parity** (64/64 bit-exact) |
| Simulated 12 GB VRAM budget (`--reserve-mib 5120`, PCIe x8) | **51.5 tok/s** plain · **55.7 tok/s** MTP | — | **1,737 tok/s** (`pp2048`) | ≥ 5,167 MiB | Lossless |

> *Quality note:* Opt-in `--fast` mode remains **off by default** because it degrades output quality on Gemma 4's tied 262K LM head (see [docs/fork/QUALITY.md](docs/fork/QUALITY.md)).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> <strong>Qwen3.6-35B-A3B (262K Context)</strong> — RTX 4070 Ti 12 GB (134 tok/s · ~4,500 tok/s 50K read)</summary>

<br>

Measured on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5)** with thinking on and 262K context (`q8_0` RAM-resident KV). Full details in [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md):

| Task | SlenderEngine (`--mtp 2`) | SlenderEngine (Plain) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Writing after a 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up prompt read (after 50K) | **~0.2 s** (new tokens only) | **~0.2 s** (new tokens only) | Re-reads or 42 tok/s gen |
| Disk paging | 0.00 GB/h | 0.00–0.01 GB/h | 0.5–4.2 GB/h |

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="docs/media/models/inkling-light.png"><img src="docs/media/models/inkling-light.png" width="16" height="16" align="absmiddle" alt=""></picture> <strong>Inkling-2-Mini (262K Context)</strong> — RTX 5060 Ti 16 GB & 8 / 10 / 12 GB GPUs (up to 156.9 tok/s · 5,514 tok/s prompt read)</summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux)** using native NVFP4 `safetensors` (12/12 bit-exact `PASS-EXACT`):

| Task | Prompt Length | Prompt Read | Plain (`--spec 1`) | DSpark (`--spec 8`) | Answer Quality |
|---|---:|---:|---:|---:|---|
| Reasoning | 29 | 185.0 tok/s | 73.7 tok/s | **114.8 tok/s** | Bit-exact |
| Coding | 35 | 424.4 tok/s | 74.8 tok/s | **130.4 tok/s** | Bit-exact |
| JSON / Structured | 39 | 468.8 tok/s | 74.8 tok/s | **156.9 tok/s** | Bit-exact |
| Writing | 26 | 176.1 tok/s | 75.1 tok/s | **107.9 tok/s** | Bit-exact |
| `1.5K` Context | 1,455 | **5,329.3 tok/s** | 68.0 tok/s | **80.4 tok/s** | Bit-exact |
| `4K` Context | 4,096 | **5,513.6 tok/s** | 67.5 tok/s | **126.4 tok/s** | Bit-exact |
| `50K` Copy | 49,500 | **3,943.3 tok/s** | 52.8 tok/s | **62.3 tok/s** | Bit-exact |
| `50K` Reasoning | 49,452 | **3,900.2 tok/s** | 52.8 tok/s | **51.1 tok/s** | Bit-exact |

**Smaller GPUs (8 / 10 / 12 GB VRAM)** — strict memory limits, zero OOM, bit-exact:

| GPU Limit | VRAM Used | Task | Plain (`--spec 1`) | DSpark (`--spec 8`) | Answer Quality |
|---|---:|---|---:|---:|---|
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`4K`) | 27.8 tok/s | **40.3 tok/s** | Bit-exact |
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`32K`) | — | **35.2 tok/s** | Bit-exact |
| **10 GB** (`--vram-budget 7.0`) | 8.33 GiB | Coding (`4K`) | 19.1 tok/s | **28.7 tok/s** | Bit-exact |
| **8 GB** (`--vram-budget 5.0`) | 6.33 GiB | Coding (`4K`) | 10.4 tok/s | **14.9 tok/s** | Bit-exact |

</details>

<details>
<summary><img src="docs/media/models/minicpm.png" width="16" height="16" align="absmiddle" alt=""> <strong>MiniCPM5-15B-A2.5B (Pure Q8_0)</strong> — RTX 5060 Ti 16 GB (up to 145.7 tok/s · 7,351 tok/s prompt read)</summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux)** using Pure `Q8_0` GGUF (zero lossy on-load requantization, 5/5 bit-exact):

| Task | Plain (`--spec 1`) | DSpark (`--spec 8`) | Answer Quality |
|---|---:|---:|---|
| Reasoning | 109.7 tok/s | **142.8 tok/s** | Bit-exact |
| Coding | 109.5 tok/s | **145.7 tok/s** | Bit-exact |
| `4K` Context | — | **92.6 tok/s** | Bit-exact |
| `12 GB` GPU limit | 12.9 tok/s | **32.0 tok/s** | Bit-exact |
| Prompt Read (`4K` tokens) | **7,351.5 tok/s** (0.55 s) | — | Bit-exact |

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> <strong>Qwen3.8-Flash-Next (262K Context, SSD-Streamed)</strong> — RTX 4070 Ti 12 GB (43–44 tok/s · 2,881 tok/s 50K read)</summary>

<br>

Measured on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)**, `IQ3_S`, `--kv int8`, 10 GiB RAM cache, thinking on (more in [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md)):

| Task | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| Writing after a 50K prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (`2,064–2,145` with defaults) |
| Disk paging / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |

</details>

---

## Answer Quality

- **Bit-exact by default (`0-ULP`):** Speculative draft speedups (MTP and DSpark) and overlapped expert streaming are verified token-for-token so every accepted token is bit-identical to plain decoding.
- **Verified numerical gates:** Where Tensor-Core prompt paths or `int8`/`q8_0` KV compression alter floating-point reduction order, they are gated under [Q-STD](docs/fork/QUALITY.md) (mean KL, worst-1% KL, and zero top-1 flips on confident tokens).
- **No silent shortcuts:** Quality-moving options (such as Gemma 4's `--fast` mode) are kept **off by default** and clearly marked.

---

## Configuration & CLI

Save your preferred settings in a JSON file (see [`examples/config.example.json`](examples/config.example.json)) and launch with:

```bash
slenderengine --config config.json
```

Any flag passed on the command line overrides `config.json`, and unknown keys are caught and reported immediately instead of being silently ignored.

<details>
<summary><strong>Full CLI flags, <code>config.json</code> example & per-model launch commands</strong></summary>

<br>

### Example `config.json`

```json
{
  "//": "Keys are CLI flags without leading '--'. Keys starting with '//' or '_' are comments.",
  "model": "models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
  "max-context": 32768,
  "kv": "q8_0",
  "drafter": "auto",
  "vram-budget": "auto",
  "serve": true,
  "gpu": "0"
}
```

### Common Flags

| Flag | What it does |
|---|---|
| `--model <path>` / `--native <path>` | Path to your `.gguf` file or `safetensors` model folder |
| `--config <file.json>` | Load saved settings from a JSON file (CLI flags override) |
| `--serve` | Start the local Web UI & OpenAI/Anthropic API server (`[server]` logs) |
| `--gpu <ids>` | GPU selection: `0` for single GPU, or `0,1` / `0,1,2,3` for automatic multi-GPU split |
| `--max-context <N>` / `--ctx <N>` | Conversation context size (e.g. `32768`, `65536`, `131072`, `262144`, `1048576`) |
| `--kv <fmt>` | KV cache format (`int8` / `q8_0` recommended; never drops below `int8` on Qwen4 presets) |
| `--ple-gguf <path>` | Point Qwen4 at a separate Unsloth `engram/*.gguf_file` (works even without shard 2) |
| `--ple-io <direct\|mmap\|ram>` | How Qwen4 reads the PLE/engram table (`direct` keeps it off RAM on 32 GB systems) |
| `--resident-experts`, `--ram-keep-gib <N>` | Pin non-GPU Qwen4 experts in RAM while leaving `N` GiB free (eliminates SSD spill on 32 GB Windows PCs) |
| `--ssd-stripe <dir1,dir2>` | Stripe cold Qwen4 experts across two NVMe SSDs for faster cold streaming |
| `--sparse-kv`, `--sparse-topk <N>` | Long-context PagedSparseKV mode for Inkling-2-Mini (keeps 262K fast on 8–16 GB GPUs) |
| `--drafter <auto\|none\|path>` / `--mtp <path\|N>` | Enable speculative drafting (DSpark or MTP drafter; on Qwen4, pass `--mtp <shard1.gguf>` to load `blk.40` MTP) |
| `--vram-budget <auto\|GiB>` | Limit GPU memory used by the model (`auto` sizes safely for your card) |
| `--bench-pp <N> --bench-tg <N>` | Run a quick synthetic prefill/decode benchmark without `--tokens` or starting the server |
| `--families` / `--version` | Show compiled model architectures / engine version |

### Per-Model Launch Examples

```bash
# Qwen4-35B-A3B: first build the lightweight native pack (~772 MB dense/metadata; experts stay in-place in the GGUF)
# Requires `pip install gguf` (or `STRATA_GGUF_PY=/path/to/llama.cpp/gguf-py`).
# Note: `--compat-bf16` is expected for Unsloth UD-Q4_K_M (converts ~302 small Q8_0 control/SSM/HC tensors to BF16; max |err| <= 0.00781).
python3 tools/iq_pack.py \
  --gguf models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --out pack/qwen4-ud-q4km --compat-bf16

# Qwen4-35B-A3B (12–16 GB GPU preset; use config.qwen4-8gb-128k.json on 8 GB GPUs)
slenderengine --config examples/config.qwen4-12gb-16gb.json \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Qwen4-35B-A3B quick benchmark on a 12 GB GPU + 32 GB Windows PC (no SSD spill, built-in blk.40 MTP active)
# Note: `--mtp <shard1.gguf>` is REQUIRED to activate MTP drafting (`--mtp-q4 head` alone does not load MTP).
# Add `--ple-gguf <engram.gguf_file>` if you downloaded a separate Unsloth engram instead of shard 2.
# Native packs require `--spec >= 2` (set automatically by `--bench-pp`/`--bench-tg`); when passing real `--tokens`,
# also pass `--prefill auto` (use `python3 tools/strata_tokenizer.py` or `Tokenizer.from_gguf()` to encode/decode IDs).
# Cold startup includes ~10–18 s of graph capture & expert cache warmup.
slenderengine --pack pack/qwen4-ud-q4km \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple-gguf models/engram/Qwen4-35B-A3B-Q8_0-engram.gguf_file \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp-q4 head --mtp-draft-vocab en --spec 4 --kv int8 \
  --ple-io direct --resident-experts --ram-keep-gib 4 \
  --expert-profile data/expert-profile-qwen4-40x256.bin \
  --ctx 16384 --bench-pp 512 --bench-tg 128

# Qwen4-35B-A3B with a separate Unsloth engram file (no shard 2 needed)
slenderengine --config examples/config.qwen4-12gb-16gb.json \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --ple-gguf models/engram/Qwen4-35B-A3B-Q8_0-engram.gguf_file

# Or stamp a separate engram file in-place as shard 2
python3 tools/stamp_gguf_split.py \
  models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --from-shard1 models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Qwen4-35B-A3B on 2 GPUs or 4 GPUs (auto P2P + non-P2P fallback)
slenderengine --config examples/config.qwen4-2gpu.json --gpu 0,1 \
  --native models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
slenderengine --config examples/config.qwen4-4gpu.json --gpu 0,1,2,3 \
  --native models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

# Gemma 4 26B-A4B (64K context + optional Q8_0 Assistant MTP drafter)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mtp models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --max-context 65536 --kv q8_0 --serve

# Qwen3.6-35B-A3B (262K context on 12 GB GPU + 32 GB RAM)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --kv q8_0 --mtp 2 --serve

# Inkling-2-Mini (Native NVFP4 + DSpark + 262K PagedSparseKV)
slenderengine --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --spec 8 --serve

# MiniCPM5-15B-A2.5B (Pure Q8_0 + DSpark)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf --drafter auto --spec 8 --serve
```

</details>

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Setup / CMake says compiler not found on Windows | Open **x64 Native Tools Command Prompt for VS 2022** and run setup or `cmake --preset win-sm89` from there. |
| `slenderengine` rejects a key in `config.json` | Check the spelling shown in the error — only valid CLI flag names (without `--`) are accepted, and comments must start with `//` or `_`. |
| Missing shard 2 on Unsloth Qwen4 split | Pass `--ple-gguf path/to/engram.gguf_file` directly, or stamp your engram file with `python3 tools/stamp_gguf_split.py`. |
| Model architecture not recognized | Run `slenderengine --families` to confirm the model family is included in your build. |
| Port `8080` is already in use | Add `--port 8081` when launching `slenderengine` or your generated launcher script. |
| PC feels sluggish or Qwen4 streams experts from SSD on 32 GB RAM | Close heavy apps (browsers/games), run `tools/windows/prep_ram.ps1` on Windows, and pass `--ple-io direct --resident-experts --ram-keep-gib 4` so non-GPU experts stay in RAM instead of spilling to SSD. |
| Qwen4 MTP shows ~0–2% draft acceptance | Make sure you passed `--mtp <shard1.gguf>` in addition to `--spec 4` and `--mtp-q4 head`. Without `--mtp`, Qwen4's built-in `blk.40` drafter is not loaded (the engine logs a warning). |
| First Qwen4 CLI run takes ~10–18 s before first token | Cold startup captures CUDA verify graphs and warms the VRAM expert cache once at launch (~10–18 s on 12 GB Windows). Subsequent turns in `--serve` mode reuse both and skip this setup. |

---

## Deep-Dive Docs & Credits

- **Technical Docs:** [Architecture & Changes](FORK.md) · [Quality Testing (Q-STD)](docs/fork/QUALITY.md) · [Paged Experts](docs/PAGED_EXPERTS.md) · [Qwen3.6 12 GB Tuning](docs/fork/QWEN36-12GB.md) · [Performance History](docs/fork/PERFORMANCE.md) · [Model Backends](docs/fork/MODEL-BACKENDS.md) · [Web App](docs/WEB_APP.md) · [Manual Build Guide](docs/SOURCE_INSTALL.md)
- **Credits:** SlenderEngine originally forked from [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (`c62d5e3`) and has since grown into an independent multi-model engine. Multi-GPU tensor-parallel split execution (`src/split/`) builds on **sFNX**; GGUF format, quantization definitions, and reference parity follow [llama.cpp](https://github.com/ggml-org/llama.cpp); paged-expert overlap and SLRU cache designs are inspired by [SGLang](https://github.com/sgl-project/sglang) (see [docs/PAGED_EXPERTS.md](docs/PAGED_EXPERTS.md)). Model weights belong to their respective creators (Qwen, Thinking Machines, OpenBMB, Google) and quantizers ([Unsloth](https://huggingface.co/unsloth)).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
