# Tensor-Parallel Split Engine (Embedded in `slenderengine` / `src/split/`)

Multi-GPU tensor parallelism (`--tp 2`, `--tp 4`, `--tp auto`, `--tp-weights auto`) is **built directly into the single unified `slenderengine` / `slenderengine.exe` binary** by default on CUDA (**both Linux and Windows MSVC + WDDM**; Linux HIP `gfx11`/`gfx12` also supported). No separate `slenderengine-split-*` executables are required: passing `--tp 2`, `--tp 4`, or `--tp auto` dispatches in-process (`embedded:qwen4-2`, `embedded:qwen4-4`, `embedded:fnx-2`) with `CUDA_MODULE_LOADING=LAZY` enabled by default (`~412 MiB/card` VRAM saved).

Every card receives a slice of **every** layer instead of partitioning layers across cards, and exchanges layer reductions through page-locked host memory (with zero CUDA peer API calls required on GeForce cards; CUDA PLX P2P peer push is used automatically on Qwen4 when supported, with seamless host-ring fallback). It builds on [sFNX](https://github.com/johnfink8/sfnx) by John Fink (MIT; license and credit travel with the code in `third_party/sfnx`).

## Unified Single-Binary `--tp [N|auto]` Entrypoint (Linux & Windows)

Invoke `slenderengine` (or `slenderengine.exe` on Windows, or `python -m server`) directly with `--tp`:

```bash
# Auto-route matched or mismatched GPUs between Weighted Asymmetric TP and Smart Layer-Split
slenderengine --gpu 0,1 --tp auto \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 262k --kv nvfp4

# Explicit TP2 with weighted asymmetric sharding (e.g. RTX 5060 Ti 16 GB + RTX 3060 12 GB -> auto 56:44)
slenderengine --gpu 0,1 --tp 2 --tp-weights auto --kv nvfp4 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Explicit TP4 1M context in 2.23 GiB/card KV (--kv nvfp4)
slenderengine --gpu 0,1,2,3 --tp 4 --kv nvfp4 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 1048576

# Explicit manual weights + stacked Multi-GPU LoRA Phase 2b (zero extra cross-card communication)
slenderengine --gpu 0,1 --tp 2 --tp-weights 56,44 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --lora adapters/domain.gguf:1.0 --draft pack/qwen4-dflash2-q4_0.pack -c 131k

# Via python -m server (Web UI + OpenAI / Anthropic / Codex API on port 8080; invokes unified slenderengine --serve --tp 2)
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --gpu 0,1 --tp 2 --kv nvfp4 --lora adapters/domain.gguf:1.0 --batch 4 --max-context 262144 --port 8080
```

### How `--tp auto`, `--tp-weights`, `--kv nvfp4`, and Mixed GGUFs Work

- **In-process embedded dispatch (`src/split/include/slender/split/split_entry.hpp`):** `slenderengine` links `slender_split_qwen4_{2,4}_lib` and `slender_split_fnx_2_lib` directly (controlled by `SLENDER_BUILD_SPLIT=ON` and `SLENDER_BUILD_SPLIT_EMBEDDED=ON`, both default ON on CUDA Linux & Windows). Optional standalone `slenderengine-split-*` executables are `EXCLUDE_FROM_ALL` unless you pass `-DSLENDER_BUILD_SPLIT_STANDALONE=ON`.
- **Router (`include/slender/program/multi_gpu_router.hpp`):** Probes each visible GPU's compute capability (`min_cc_for_tp = 75`), memory bandwidth (`max_bw_ratio = 2.2`), and free VRAM (with safety margin), checks for embedded (or sibling standalone) split support and supported quant/card count (`{2, 4}` for Qwen4, `{2, 3, 4}` for Flash-Next), and selects **Weighted Asymmetric TP** when all checks pass or **Smart Asymmetric Layer-Split** otherwise (e.g. `RTX 3060 Ti 8 GB + RTX 4060 8 GB` falls back cleanly to bandwidth-weighted layer-split with the fastest/largest card on `last_st`).
- **Weighted Asymmetric TP (`--tp-weights auto | w0,w1,...`, env `SLENDER_TP_WEIGHTS`):** Uses water-filling bandwidth & VRAM simplex projection (`src/split/src/card_split.hpp`) with a **`1.05` symmetry deadband** (cards within 5% stay evenly split) and 32-aligned `ff` / `gdn` / `vocab` partitioners — e.g. `5060 Ti 16 GB + 3060 12 GB` automatically partitions `56:44` with 128/128 bit-exact parity vs uniform TP4.
- **Native `--kv nvfp4` (alias `--kv fp4`, env `FNX_KV_FMT=nvfp4`):** Cuts KV VRAM **`-45%` vs `int8`** with better KL than `int8` (`9.42e-3` vs `1.16e-2` on Qwen4-35B-A3B), zero Hadamard rotation, and fused sigmoid gate ON. Verified live through unified `slenderengine`:
  - **TP4 1M context (`--max-context 1048576`):** `2.23 GiB/card` KV (`-5.50 GiB` total vs `3.61 GiB/card` `int8`), `4.8–4.9 GiB/card` free, `391.7 tok/s`.
  - **TP2 256K context (`--tp-weights 56,44 --max-context 262144`):** `0.95 GiB/card` KV, `217.6 tok/s`.
- **Standard mixed `gate != up` GGUFs:** Standard `llama.cpp` mixed-quant GGUFs (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ3_M`, including `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`) work out of the box in TP2/TP4 and `--tp auto` via load-time `pack_mixed_expert_rows2_q8_0`.
- **Multi-arch fatbins (`-DSLENDER_SPLIT_ARCHS`):** Compile one unified `slenderengine` / `slenderengine.exe` binary for mixed GPU generations with `-DCMAKE_CUDA_ARCHITECTURES="86;120a" -DSLENDER_SPLIT_ARCHS="86;120"` (or include `75`/`89`). Per-card runtime SM dispatch (`CardCap`) ensures every card runs its native kernels with 0 register spills.

### Windows MSVC + WDDM Multi-GPU Support

Multi-GPU TP runs natively on **Windows 10/11 (MSVC + CUDA + WDDM)** inside `slenderengine.exe` — no WSL2 or Linux required:

- **Automatic WDDM stream-memop fallback (`FNX_CUDA_MEMOP=auto|native|kernel`):** WDDM drivers may not support CUDA `cuStreamWriteValue32` / `cuStreamWaitValue32` natively. Under the default `FNX_CUDA_MEMOP=auto`, the engine runs a live startup probe and automatically falls back to a lightweight kernel `write_u32`/`wait_u32` path (with WDDM `cudaStreamQuery` flushes before multi-card waits) when native stream-memops are unavailable. Set `FNX_CUDA_MEMOP=kernel` to force the kernel fallback or `FNX_CUDA_MEMOP=native` to require native driver memops (verified 64/64 bit-exact between `kernel` and `native`).
- **>4 GiB-safe Win32 memory mapping:** Uses native `CreateFileMappingA`/`MapViewOfFile` and UTF-8 manifest support with no admin symlinks required.

## Multi-GPU LoRA Phase 2b (Zero Extra Communication)

Both Qwen4 TP2/TP4 and Flash-Next TP2/TP3/TP4 support stacked GGUF LoRA adapters via `--lora FILE[:SCALE]` and `--lora-scaled FILE SCALE` (repeatable, forwarded automatically by `slenderengine --tp` and `python -m server`):

- **Zero extra cross-card communication:** Dense projections (`q/k/v/o`, `ssm_*`, `idx_*`, `router`, `hc_*`, `shexp`), **3D MoE `ffn_down_exps`**, and host `token_embd` are sharded across TP cards following each card's exact (symmetric or asymmetric) partition, folding directly into the existing all-reduce with **0% overhead when no adapter is loaded**.
- **CUDA-graph-safe & exact parity:** Uses 0-spill `k_lora_moe_jobs_add` decode/prefill kernels, folds an FNV-1a `lora_digest` into session/checkpoint cache keys so adapter changes never collide in cache, achieves exact **TP1 = TP2 = TP4** greedy parity, and works seamlessly with **DFlash2** (`--spec 6`).

## Multi-GPU Wave 3C & NUMA Environment Switches

Canonical `SLENDER_*` environment variables for `src/split/` (legacy `SLENDER_*` / `FNX_*` aliases remain accepted):

| Environment Variable | Values / Default | What It Does |
|---|---|---|
| `SLENDER_TP_WEIGHTS` | `auto` (default) or `w0,w1,...` | Per-card TP sharding weights for mismatched GPUs (overridden by `--tp-weights`). |
| `SLENDER_HEAD_SCREEN` | `1` (default), `0` | 2-bit proxy `Q8S` LM-head screener for `T <= 8` in Qwen4 split (`0` opts out). |
| `SLENDER_DF2_SHARD_HEAD` | `1` (default), `0` | Shares one per-card sharded 2-bit `Q8S` screen + weights across GPUs for full-vocab CUDA-graph-captured DFlash2 drafting, freeing **~600 MiB on Card 0** (`+596 MiB` TP2 / `+634 MiB` TP4) and reducing draft/verify latency (`0` opts out). |
| `SLENDER_TP4_HIER_AR` | `auto` (default), `0`, `1`, `2` | 4-card PIX-first hierarchical all-reduce (auto-detects 2×2 PIX/PXB topology, 0 extra VRAM): `0` = flat, `1` = 2-phase PIX-first pairwise (-50% PXB traffic), `2` = 3-phase PIX-RS / PXB-exch / PIX-AG (-75% PXB traffic). `auto` selects flat where flat wins decode; `1` and `2` are opt-in. |
| `SLENDER_HIER_NUMA` | `1` (default), `0` | 3-card NUMA-aware socket-local hierarchical all-reduce (`k_ring_hier3`, 0 spills, zero peer APIs) when 2 cards share a socket and 1 sits across UPI (`0` opts out). |
| `FNX_CUDA_MEMOP` | `auto` (default), `native`, `kernel` | Stream write/wait memop mode for cross-card barriers. `auto` probes the driver at startup and automatically uses the bit-exact kernel `write_u32`/`wait_u32` fallback on Windows WDDM drivers that lack native stream memops. |
| `FNX_KV_FMT` | `int8` (default), `nvfp4` (`fp4`), `f16` | KV cache format for TP runs (set automatically by `--kv nvfp4\|int8\|f16`). |

---

## What It Is For & Verified Benchmarks

With pipeline layer-split one card works while the others wait; with tensor parallelism every card reads its weight slice simultaneously, multiplying memory bandwidth during decode and prefill. For current verified SlenderEngine **Qwen4-35B-A3B** TP2 and TP4 measurements (including Wave 3C and 50K/150K context), see **[BENCHMARKS.md](BENCHMARKS.md)**.

## No Card Writes Into Another Card's Memory (NVIDIA, and AMD Fallback)

sFNX as originally published required CUDA peer-to-peer writes, which GeForce drivers refuse and which depend on IOMMU identity mode. SlenderEngine exchanges reductions through page-locked host memory that all cards read and write with ordinary loads and stores — **no CUDA peer-memory API is called anywhere on NVIDIA**, pinned by `tests/split/test_split_engine.py`.

## AMD HIP Split Builds (`gfx1201` & Opt-In `gfx11xx`/`gfx1200`)

The same `src/split/` sources build for HIP (`-DSLENDER_ENABLE_HIP=ON -DSLENDER_BUILD_SPLIT=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201`): gfx12 WMMA tiles, wave32, and the HIP runtime through `include/slender/platform/hip_compat/`.

- **Self-test on unvalidated AMD targets (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1200`):** Runs `src/split/src/hip/selftest_policy.hpp` (expert + attention WMMA shapes) before loading weights (`FNX_SELFTEST=1` runs it on `gfx1201` too).
- **Peer push vs host exchange:** By default (`FNX_PEER` unset), probes each directed card pair at startup and uses kernel stores into peer memory if all pass, falling back to host-memory exchange (`FNX_PEER=0`) on any failure. `FNX_PF_RCCL=1` (opt-in) sums prompt chunks via `dlopen`'d `librccl.so.1`.

## DFlash2 in the Split Engine

Pass `--draft dflash2 --draft-pack <file.pack>` (or shorthand `--draft <file.pack>`, plus optional `--draft-vocab <file>`) with `--tp 2` or `--tp 4`. With Wave 3C (`SLENDER_HEAD_SCREEN=1` + `SLENDER_DF2_SHARD_HEAD=1`, both ON by default), DFlash2 shares the per-card sharded 2-bit `Q8S` screen and runs its sharded head inside the captured CUDA graph — freeing ~600 MiB on Card 0 while matching non-speculative greedy tokens bit-for-bit (including with Multi-GPU LoRA). Optional tuning switches: `FNX_DF2_CONF`, `FNX_DF2_DEFER`, `FNX_DF2_REFRESH`, `FNX_DF2_CALL_MS`, `FNX_DF2_TRACE`, `FNX_SPECULATE=0`.

## Build (Linux & Windows MSVC + CUDA)

Multi-GPU TP is **embedded directly into `slenderengine` / `slenderengine.exe` by default** on CUDA (`SLENDER_BUILD_SPLIT=ON`, `SLENDER_BUILD_SPLIT_EMBEDDED=ON`, `SLENDER_SPLIT_QWEN4_CARDS="2;4"`, `SLENDER_SPLIT_CARDS="2"`). With the Build-Speed Pack, NCARD-independent split kernels are compiled **once** per model family into shared static libraries (cutting per-card kernel TUs from 10 to 2), `FNX_KPART=2` is 4-way split for parallel `nvcc`, and `SLENDER_BUILD_TESTS=OFF` by default so plain `cmake --build` finishes quickly.

```bash
# Linux — standard single-arch or native unified build (includes embedded TP2/TP4!)
cmake --preset cuda-native
cmake --build --preset cuda-native --target slender

# Linux — mismatched multi-GPU rig (e.g. RTX 5060 Ti 16 GB + RTX 3060 12 GB)
cmake -S . -B build/multi-arch-tp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;120a" \
  -DSLENDER_SPLIT_ARCHS="86;120"
cmake --build build/multi-arch-tp --target slender -j
```

```bat
:: Windows (inside "x64 Native Tools Command Prompt for VS 2022")
:: Single-arch / native unified build (includes embedded TP2/TP4 in slenderengine.exe!)
cmake --preset win-msvc-cuda-native
cmake --build --preset win-msvc-cuda-native --target slender

:: Windows — mismatched multi-GPU rig (e.g. RTX 5060 Ti 16 GB + RTX 3060 12 GB)
cmake -S . -B build\win-multi-tp -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSLENDER_ENABLE_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES="86;120a" ^
  -DSLENDER_SPLIT_ARCHS="86;120"
cmake --build build\win-multi-tp --target slender
```

- **Build options:**
  - `-DSLENDER_SPLIT_ARCHS="86;89;120"`: Multi-arch CUDA fatbin list for `src/split/` (inherits `CMAKE_CUDA_ARCHITECTURES` when omitted; legacy single-arch `-DSLENDER_SPLIT_ARCH=89` still works).
  - `-DSLENDER_BUILD_TESTS=OFF` (default): Fast engine-only build; pass `-DSLENDER_BUILD_TESTS=ON` when running `ctest`.
  - `-DSLENDER_BUILD_SPLIT_STANDALONE=ON` (default `OFF`): Opt-in to also build legacy standalone `slenderengine-split-qwen4-{2,4}` and `slenderengine-split-{2,3,4}` executables alongside `slenderengine`.
  - `-DSLENDER_BUILD_SPLIT=OFF`: Disable split TP embedding completely if you only want single-GPU `slenderengine`.
  - `-DSLENDER_GGML_DIR=<path>`: Point at a local pinned `llama.cpp` checkout for offline builds.
