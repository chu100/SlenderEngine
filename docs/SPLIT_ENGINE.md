# Tensor-Parallel Split Engine (`slenderengine-split-*` / `src/split/`)

The tensor-parallel split engine (`slenderengine-split-qwen4-{2,4}` for Qwen4-35B-A3B and `slenderengine-split-{2,3,4}` for Qwen3.8-Flash-Next; legacy `strata-split-*` aliases are still installed beside them) gives every card a slice of **every** layer instead of partitioning layers across cards, and exchanges layer reductions through page-locked host memory (with zero CUDA peer API calls required on GeForce cards). It builds on [sFNX](https://github.com/johnfink8/sfnx) by John Fink (MIT; license and credit travel with the code in `third_party/sfnx`).

## Unified `--tp [N|auto]` Entrypoint & Mismatched GPUs

You do not need to invoke the split binary by hand — pass `--tp` directly to `slenderengine` (or `python -m server`):

```bash
# Auto-route matched or mismatched GPUs between Weighted Asymmetric TP and Smart Layer-Split
slenderengine --gpu 0,1 --tp auto \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 131k

# Explicit TP2 or TP4 with weighted asymmetric sharding (e.g. 5060 Ti 16 GB + 3060 12 GB -> auto 56:44)
slenderengine --gpu 0,1 --tp 2 --tp-weights auto \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 131k

# Explicit manual weights + stacked Multi-GPU LoRA Phase 2b (zero extra cross-card communication)
slenderengine --gpu 0,1 --tp 2 --tp-weights 56,44 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --lora adapters/domain.gguf:1.0 --draft pack/qwen4-dflash2-q4_0.pack -c 131k

# Via python -m server (Web UI + OpenAI / Anthropic / Codex API on port 8080)
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --gpu 0,1 --tp 2 --lora adapters/domain.gguf:1.0 --batch 4 --max-context 131072 --port 8080
```

### How `--tp auto` & `--tp-weights` Work

- **Router (`include/strata/program/multi_gpu_router.hpp`):** Probes each visible GPU's compute capability (`min_cc_for_tp = 75`), memory bandwidth (`max_bw_ratio = 2.2`), and free VRAM (with safety margin), checks for a sibling `slenderengine-split-*` binary and supported quant/card count (`{2, 4}` for Qwen4, `{2, 3, 4}` for Flash-Next), and selects **Weighted Asymmetric TP** when all checks pass or **Smart Asymmetric Layer-Split** otherwise (e.g. `RTX 3060 Ti 8 GB + RTX 4060 8 GB` falls back cleanly to bandwidth-weighted layer-split with the fastest/largest card on `last_st`).
- **Weighted Asymmetric TP (`--tp-weights auto | w0,w1,...`, env `SLENDER_TP_WEIGHTS`):** Uses water-filling bandwidth & VRAM simplex projection (`src/split/src/card_split.hpp`) with a **`1.05` symmetry deadband** (cards within 5% stay evenly split) and 32-aligned `ff` / `gdn` / `vocab` partitioners — e.g. `5060 Ti 16 GB + 3060 12 GB` automatically partitions `56:44` with 128/128 bit-exact parity vs uniform TP4.
- **Multi-arch fatbins (`-DSTRATA_SPLIT_ARCHS`):** Compile a single split binary for mixed GPU generations with `-DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_ARCHS="86;89;120"` (or include `75` for Turing). Per-card runtime SM dispatch (`CardCap`) ensures every card runs its native kernels with 0 register spills.

## Multi-GPU LoRA Phase 2b (Zero Extra Communication)

Both `slenderengine-split-qwen4-{2,4}` and `slenderengine-split-{2,3,4}` support stacked GGUF LoRA adapters via `--lora FILE[:SCALE]` and `--lora-scaled FILE SCALE` (repeatable, forwarded automatically by `slenderengine --tp` and `python -m server`):

- **Zero extra cross-card communication:** Dense projections (`q/k/v/o`, `ssm_*`, `idx_*`, `router`, `hc_*`, `shexp`), **3D MoE `ffn_down_exps`**, and host `token_embd` are sharded across TP cards following each card's exact (symmetric or asymmetric) partition, folding directly into the existing all-reduce with **0% overhead when no adapter is loaded**.
- **CUDA-graph-safe & exact parity:** Uses 0-spill `k_lora_moe_jobs_add` decode/prefill kernels, folds an FNV-1a `lora_digest` into session/checkpoint cache keys so adapter changes never collide in cache, achieves exact **TP1 = TP2 = TP4** greedy parity, and works seamlessly with **DFlash2** (`--spec 6`).

## Multi-GPU Wave 3C & NUMA Environment Switches

Canonical `SLENDER_*` environment variables for `src/split/` (legacy `STRATA_*` / `FNX_*` aliases remain accepted):

| Environment Variable | Values / Default | What It Does |
|---|---|---|
| `SLENDER_TP_WEIGHTS` | `auto` (default) or `w0,w1,...` | Per-card TP sharding weights for mismatched GPUs (overridden by `--tp-weights`). |
| `SLENDER_HEAD_SCREEN` | `1` (default), `0` | 2-bit proxy `Q8S` LM-head screener for `T <= 8` in Qwen4 split (`0` opts out). |
| `SLENDER_DF2_SHARD_HEAD` | `1` (default), `0` | Shares one per-card sharded 2-bit `Q8S` screen + weights across GPUs for full-vocab CUDA-graph-captured DFlash2 drafting, freeing **~600 MiB on Card 0** (`+596 MiB` TP2 / `+634 MiB` TP4) and reducing draft/verify latency (`0` opts out). |
| `SLENDER_TP4_HIER_AR` | `auto` (default), `0`, `1`, `2` | 4-card PIX-first hierarchical all-reduce (auto-detects 2×2 PIX/PXB topology, 0 extra VRAM): `0` = flat, `1` = 2-phase PIX-first pairwise (-50% PXB traffic), `2` = 3-phase PIX-RS / PXB-exch / PIX-AG (-75% PXB traffic). `auto` selects flat where flat wins decode; `1` and `2` are opt-in. |
| `SLENDER_HIER_NUMA` | `1` (default), `0` | 3-card NUMA-aware socket-local hierarchical all-reduce (`k_ring_hier3`, 0 spills, zero peer APIs) when 2 cards share a socket and 1 sits across UPI (`0` opts out). |

---

## What It Is For & Verified Benchmarks

With pipeline layer-split one card works while the others wait; with tensor parallelism every card reads its weight slice simultaneously, multiplying memory bandwidth during decode and prefill. For current verified SlenderEngine **Qwen4-35B-A3B** TP2 and TP4 measurements (including Wave 3C and 50K/150K context), see **[BENCHMARKS.md](BENCHMARKS.md)**.

## No Card Writes Into Another Card's Memory (NVIDIA, and AMD Fallback)

sFNX as originally published required CUDA peer-to-peer writes, which GeForce drivers refuse and which depend on IOMMU identity mode. SlenderEngine exchanges reductions through page-locked host memory that all cards read and write with ordinary loads and stores — **no CUDA peer-memory API is called anywhere on NVIDIA**, pinned by `tests/split/test_split_engine.py`.

## AMD HIP Split Builds (`gfx1201` & Opt-In `gfx11xx`/`gfx1200`)

The same `src/split/` sources build for HIP (`-DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_SPLIT=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201`): gfx12 WMMA tiles, wave32, and the HIP runtime through `include/strata/platform/hip_compat/`.

- **Self-test on unvalidated AMD targets (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1200`):** Runs `src/split/src/hip/selftest_policy.hpp` (expert + attention WMMA shapes) before loading weights (`FNX_SELFTEST=1` runs it on `gfx1201` too).
- **Peer push vs host exchange:** By default (`FNX_PEER` unset), probes each directed card pair at startup and uses kernel stores into peer memory if all pass, falling back to host-memory exchange (`FNX_PEER=0`) on any failure. `FNX_PF_RCCL=1` (opt-in) sums prompt chunks via `dlopen`'d `librccl.so.1`.

## DFlash2 in the Split Engine

Pass `--draft dflash2 --draft-pack <file.pack>` (or shorthand `--draft <file.pack>`, plus optional `--draft-vocab <file>`) with `--tp 2` or `--tp 4`. With Wave 3C (`SLENDER_HEAD_SCREEN=1` + `SLENDER_DF2_SHARD_HEAD=1`, both ON by default), DFlash2 shares the per-card sharded 2-bit `Q8S` screen and runs its sharded head inside the captured CUDA graph — freeing ~600 MiB on Card 0 while matching non-speculative greedy tokens bit-for-bit (including with Multi-GPU LoRA). Optional tuning switches: `FNX_DF2_CONF`, `FNX_DF2_DEFER`, `FNX_DF2_REFRESH`, `FNX_DF2_CALL_MS`, `FNX_DF2_TRACE`, `FNX_SPECULATE=0`.

## Build

```bash
# Multi-arch CUDA split fatbin (e.g. Ampere + Ada + Blackwell) for TP2 & TP4
cmake -S . -B build/split -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_SPLIT_CARDS="2;4" \
  -DSTRATA_SPLIT_ARCHS="86;89;120"
cmake --build build/split --target strata slenderengine-split-qwen4-2 slenderengine-split-qwen4-4 -j
```

- Single-architecture builds can pass `-DSTRATA_SPLIT_ARCH=89` (or omit both to inherit `CMAKE_CUDA_ARCHITECTURES`).
- Target names: `slenderengine-split-qwen4-{2,4}` (Qwen4) and `slenderengine-split-{2,3,4}` (Flash-Next), with backwards-compatible `strata-split-*` aliases created beside them.
- For offline builds without fetching llama.cpp, add `-DSTRATA_GGML_DIR=<path to pinned llama.cpp checkout>`.
