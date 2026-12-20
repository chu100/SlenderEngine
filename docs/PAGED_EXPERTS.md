# Paged Experts: PCIe Overlap, Lookahead Pre-Copy & Segmented SLRU

This guide documents SlenderEngine's paged-expert overlap, lookahead pre-copy, GPU hit planning, zero-doorbell device-paged routing, and Segmented SLRU recency-tail subsystem for hybrid CPU+GPU MoE decoding. It is for developers and power users tuning decode throughput on PCIe-offloaded MoE models such as `Qwen4-35B-A3B` and `Qwen3.8 Flash-Next`.

## Credit and attribution

The GPU-side PCIe overlap and lookahead paging architecture in SlenderEngine is directly inspired by **SGLang's Paged Experts** (`paged_experts.cuh` and `precopy.py`, [SGLang project](https://github.com/sgl-project/sglang)):

- **Narrow-grid side-stream UVA overlap (`SLENDER_PCIE_OVERLAP`, Item 9.1):** Inspired by SGLang's low-SM-footprint UVA copy kernels running concurrently with compute on a side CUDA stream so PCIe expert fetches hide behind VRAM-resident expert math without starving compute SMs.
- **GPU-side layer-pipelined `L -> L+1` lookahead pre-copy (`SLENDER_EXPERT_LOOKAHEAD`, Item 9.2 + Wave 2D):** Inspired by SGLang's `precopy.py` layer-ahead expert pre-staging, where layer `L`'s residual stream feeds a lightweight multi-CTA router GEMV + Top-K voting lookahead for layer `L+1` to pre-stage predicted misses over PCIe while layer `L` finishes.
- **Zero-doorbell device-paged GPU routing (`SLENDER_ZERO_DOORBELL`, Item 9.5):** Inspired by SGLang's fully device-resident paged-expert dispatch (`paged_experts.cuh`), eliminating host-CPU doorbell stalls when a layer's misses are handled entirely by the GPU over PCIe (`pcie_frac == 1.0`) or when all routed experts are VRAM-resident.

SlenderEngine extends and combines these SGLang Paged Experts techniques with its own hybrid CPU+GPU MoE architecture:

- **Hybrid CPU+GPU expert pool** (splitting misses dynamically between the multi-threaded CPU pool and GPU PCIe staging via `--pcie-frac` / `PcieModel`),
- **Segmented SLRU write-through recency tail (`SLENDER_CACHE_RECENCY_FRAC`, Item 9.3)** pairing a protected LFU-decay core (~90%) with an on-demand LRU recency tail (~10%) and zero-copy metadata graduation,
- **GPU-side partial-hit planning (`SLENDER_GPU_HIT_PLAN`, Item 9.4)** allowing the GPU to launch VRAM-resident expert hits directly from `d_res` without waiting for the host pool's plan,
- **CUDA VMM elastic KV (`--kv-grow`)** and strictly **`--kv int8` paged sparse KV** (zero-overflow quantized KV pages),
- **MTP / DFlash2 speculative decoding** for `Qwen4-35B-A3B` and `Qwen3.8 Flash-Next` verify windows.

## Quick start

Safe, universally positive switches (`SLENDER_PCIE_OVERLAP=1` and auto `SLENDER_ZERO_DOORBELL` when `pcie_frac >= 0.85 && T <= 4`) enable automatically on NVIDIA CUDA GPUs. Situational switches for PCIe Gen5 x16 / high-locality / high-doorbell-latency hosts are opt-in (legacy `SLENDER_*` aliases remain accepted transparently; run `slenderengine --help-env` for all public env vars):

```bash
# Default (SLENDER_PCIE_OVERLAP=1 + auto SLENDER_ZERO_DOORBELL at pcie_frac >= 0.85)
./build/slenderengine --serve -m <gguf> --draft <dflash2.pack> -c 262k

# Enable all five Queue 9 / Wave 2D knobs explicitly on a high-BW PCIe x16 / Gen5 host
SLENDER_PCIE_OVERLAP=1 \
SLENDER_EXPERT_LOOKAHEAD=2 \
SLENDER_CACHE_RECENCY_FRAC=0.10 \
SLENDER_GPU_HIT_PLAN=0 \
SLENDER_ZERO_DOORBELL=1 \
./build/slenderengine --pack <pack> -m <gguf> --kv int8 --spec 4 --pcie-frac 1.0
```

To compare against the pre-Queue 9 baseline, set all five environment variables to `0`.

## Configuration switches

| Environment variable | Subsystem | Range / values | Default | 0-ULP / numeric safety |
| --- | --- | --- | --- | --- |
| `SLENDER_PCIE_OVERLAP` | Narrow-grid side-stream UVA copy overlapped with VRAM-hit MoE compute (`pcie_mode == 2`, Item 9.1) | `0`, `1` | **`1` on CUDA** (`0` on HIP/Metal) | **0-ULP bit-exact.** Fork/join CUDA graph events strictly synchronize the side-stream UVA staging copy before the PCIe MoE kernel reads the staged buffer. Measured **`+7.5%` on `Q8_0`** (`60.61 -> 65.13 tok/s`, identical 69 windows / 2,280 PCIe reads) and **`+6.9%` per window on `UD-Q4_K_M`** (`26.70 -> 24.98 ms/win`) on RTX 5060 Ti 16 GB. |
| `SLENDER_EXPERT_LOOKAHEAD` | Layer-pipelined `L -> L+1` router lookahead pre-copy into a 2-buffer ping-pong VRAM staging region on `pcie_cs_` (Item 9.2 + Wave 2D; legacy alias `SLENDER_LOOKAHEAD_PRECOPY` / `SLENDER_LOOKAHEAD_PRECOPY` maps non-zero -> `2`) | `0` (off), `1` (post-MoE pre-attn), `2` (post-attn) | **`0` (opt-in)**; try **`2`** on PCIe x16 / Gen5 hosts | **0-ULP bit-exact** (0 spills, 64/64 greedy parity). Supports speculative verify (`T=1..8`), `SLENDER_GPU_HIT_OVERLAP=1`, `ADAPT_FETCH=2` (VRAM D2D admit hits), and `--resident-experts` dynamic complement pointer patching. Pre-copy tags each entry with its exact 64-bit UVA pointer; layer `L+1` validates exact pointer equality and falls back cleanly on misprediction. Kept opt-in (`0`) because ~38–41% hit precision wastes x8 bus bandwidth on PCIe 4.0 x8 hosts. |
| `SLENDER_EXPERT_LOOKAHEAD_CAP` | Max predicted miss experts pre-copied per layer under `SLENDER_EXPERT_LOOKAHEAD` | Integer in `[1, 8]` | **`4`** | Caps speculative PCIe copy volume per layer. |
| `SLENDER_EXPERT_LOOKAHEAD_MIN_VOTES` | Minimum multi-token verify votes required before pre-copying a predicted expert (`T > 1`) | Integer `>= 1` | **`1`** | Higher values trade recall for higher precision when verifying wide draft windows (`T=4..8`). |
| `SLENDER_EXPERT_LOOKAHEAD_STATS` | Log lookahead pre-copy hit / precision diagnostics | `0`, `1` | **`0`** | Diagnostic logging only; no numeric effect. |
| `SLENDER_CACHE_RECENCY_FRAC` | Segmented SLRU recency tail fraction of active cache slots (`[0, usable_slots)`, Item 9.3) | Float in `[0.0, 0.30]` | **`0.0` (opt-in)**; recommended `0.10` on fast PCIe x16 / high-locality workloads | **0-ULP weight-exact; `--adapt-async 0` deterministic.** Changes *which* experts are resident in VRAM vs CPU (never alters weights or math). Opt-in so eager tail churn does not slow down `--adapt-async 1` LFU convergence on PCIe x8. |
| `SLENDER_GPU_HIT_PLAN` | GPU-side partial-hit planning directly from `d_res` before the host plan arrives (Item 9.4) | `0`, `1` | **`0` (opt-in)** on CUDA (recommended when `pcie_frac == 0` on high-doorbell-latency hosts) | **0-ULP bit-exact.** Computes the exact same VRAM-resident expert set (`d_res[l * n_expert + e] >= 0`) and scatter destinations (`dst = t * k + j`) as the host planner. Kept opt-in so `SLENDER_PCIE_OVERLAP=1` can overlap `fetch_blobs_narrow` with VRAM hits. |
| `SLENDER_ZERO_DOORBELL` | Zero-doorbell device-paged GPU routing when all misses are handled by the GPU over PCIe (Item 9.5) | unset (auto), `0`, `1` | **Auto on CUDA** (`1` when `pcie_frac >= 0.85`, `T <= 4`, and immutable `stable_device_aliases()` holds; `0` on HIP/Metal) | **0-ULP bit-exact.** Device kernel builds VRAM-hit and UVA-PCIe groups directly from `d_res` and `d_host_ptrs_`, setting `h_gpu_handled_[k]` so the host skips CPU pool dispatch for GPU-paged layers. |

Additional related switch:

- `SLENDER_WRITE_THROUGH_TAIL` (`0` or `1`, default `1` when the SLRU recency tail is active): prioritizes experts just fetched over PCIe (`pcie_mode == 2` misses) at the front of the recency-tail admission queue so they stick in VRAM immediately for `t+1` reuse while keeping `d_res` and `h_res` strictly consistent.

## How each piece works

### 1. Narrow-grid side-stream UVA overlap (`SLENDER_PCIE_OVERLAP`)

In `pcie_mode == 2` (`kernel`), the GPU stages PCIe-assigned expert blobs from pinned host UVA memory into a VRAM staging buffer via a copy kernel inside the captured CUDA graph. With `SLENDER_PCIE_OVERLAP=1`, the graph forks that staging copy onto a dedicated side stream with a narrow grid (few CTAs so SMs remain free) while the main stream computes VRAM-resident expert hits concurrently, joining via a graph event right before the PCIe-group MoE kernel runs.

### 2. Layer-pipelined `L -> L+1` lookahead pre-copy (`SLENDER_EXPERT_LOOKAHEAD`)

While layer `L` executes, a two-phase device predictor (`lookahead_gemv_kernel` multi-CTA router GEMV + 1-CTA `lookahead_plan_kernel` Top-K_eff voter, ~7 µs/layer, 0 register spills) projects layer `L`'s residual state through layer `L+1`'s router weights and initiates side-stream UVA pre-staging for up to `SLENDER_EXPERT_LOOKAHEAD_CAP` (default `4`) predicted misses that meet `SLENDER_EXPERT_LOOKAHEAD_MIN_VOTES` (default `1`):

- **`SLENDER_EXPERT_LOOKAHEAD=0` (default):** Disabled so speculative copies do not contend with PCIe 4.0 x8 or DDR4 buses.
- **`SLENDER_EXPERT_LOOKAHEAD=1` (post-MoE, pre-attn):** Forks in `pre(l)` right after `gr_read_group(0)` to overlap with layer `L` attention/GDN.
- **`SLENDER_EXPERT_LOOKAHEAD=2` (post-attn, recommended opt-in on PCIe x16 / Gen5):** Forks in `post(l)` right after `ev_pcie_join_` to overlap with layer `L` combine + layer `L+1` attention/GDN. (Legacy `SLENDER_LOOKAHEAD_PRECOPY!=0` / `SLENDER_LOOKAHEAD_PRECOPY!=0` aliases to mode `2`.)

When layer `L+1` reaches its own MoE dispatch, `lookahead_match_kernel` matches actual PCIe miss UVA pointers against the ping-pong staging buffer by exact 64-bit pointer equality (including `ADAPT_FETCH=2` VRAM D2D admit rewrites), avoiding any PCIe wait on hits and falling back bit-identically on mispredictions. Enable `SLENDER_EXPERT_LOOKAHEAD_STATS=1` to inspect per-run precision and hit counts.

### 3. Segmented SLRU write-through recency tail (`SLENDER_CACHE_RECENCY_FRAC`)

Standard LFU-decay eviction requires a newly missed expert to accumulate hits over several adaptive rounds before beating the `1.5x` `adapt_min_gain` bar against long-lived hot experts. Segmented SLRU partitions the active cache prefix `[0, usable_slots)` into:

- **Protected LFU-decay core `[0, core_slots)` (~90%):** Protected by the full `eff_min_gain` threshold; a newly missed expert can never evict a protected LFU-core slot directly.
- **On-demand LRU recency tail `[core_slots, core_slots + tail_slots)` (~10%):** Newly missed experts (with PCIe-fetched misses prioritized first when `SLENDER_WRITE_THROUGH_TAIL=1`) admit on the very next adaptive round with `min_gain_tail = 1.0`, evicting only the least-recently-used slot within the recency tail.
- **Zero-copy graduation:** When an expert sitting in a recency-tail slot is re-hit across `>= 2` distinct decode windows and is at least as warm as the coldest LFU-core slot of the **exact same size class** (`slot_room(s_tail) == slot_room(s_core)`), the two slots swap segment tags in host metadata with **zero PCIe copy cost**.

Safety invariants:

- **Prompt-lend & VMM elastic safety:** `usable_slots` is clamped strictly below both the prompt-lend tail (`lend_first`) and any VMM `--kv-grow` / `--vram-elastic` unmapped range, so recency-tail slots never overlap borrowed or unmapped slots.
- **Sized native pack safety:** All cross-layer swaps and graduations enforce exact `slot_room >= blob_bytes + slot_guard` (and exact `slot_room` equality for metadata tag swaps), protecting mixed-quant packs (`UD-Q4_K_M`, `Q5_K`, `Q6_K`).
- **Tiny-cache / batch / sealed protection:** Defaults to `0.0` when `usable_slots < 512` (protecting 8 GB VRAM cards), when `--batch` or `--expert-cache-per-layer` is active, or when the cache is sealed (`SLENDER_EXPERT_NIBBLE`).

### 4. GPU-side partial-hit planning (`SLENDER_GPU_HIT_PLAN`)

Instead of waiting for the host CPU thread to deduplicate routed experts and publish `P.ptr` / `P.start` for VRAM-resident hits before the GPU can start MoE compute, a lightweight device kernel scans the routed `ids` against `d_res` directly on the GPU and launches the VRAM-hit grouped kernel immediately, overlapping VRAM MoE execution with the host's miss planning and CPU expert dispatch.

### 5. Zero-doorbell device-paged routing (`SLENDER_ZERO_DOORBELL`)

When the configured PCIe share is high (`pcie_frac >= 0.85` with `T <= 4` in auto mode, or forced with `SLENDER_ZERO_DOORBELL=1`) and the host expert source provides immutable UVA addresses (`ExpertSource::stable_device_aliases() == true`), the captured CUDA graph plans both VRAM hits (`d_res`) and PCIe misses (`d_host_ptrs_`) entirely on the GPU and marks the layer GPU-handled (`h_gpu_handled_`), eliminating host doorbell spin-waits and CPU pool work.

## Pointer-stability contract (`stable_device_aliases` & dynamic alias patching)

CUDA graphs captured by `SLENDER_ZERO_DOORBELL` (Item `9.5`) dereference `d_host_ptrs_[layer * n_expert + expert]` directly on the device across many decode windows, so `Verifier::set_host_expert_ptrs()` for zero-doorbell routing requires immutable UVA addresses (`ExpertSource::stable_device_aliases() == true`):

- **`ArenaExpertSource` (pinned host arena):** Returns `true` when mapped and CUDA-registered (`cudaHostRegisterPortable | cudaHostRegisterMapped`), because every expert's UVA device alias is fixed for the lifetime of the run across all GPUs.
- **`FileExpertSource` (dynamic resident-RAM complement / mmap):** Returns `false` for `stable_device_aliases()` because adaptive exchanges (`exchange_cache_complement`, `replace_resident`, `kv_lend_set`, `balance_resident`) can relocate resident-RAM offsets. For `SLENDER_ZERO_DOORBELL`, `d_host_ptrs_` stays null and the engine uses the host-planned PCIe path (`pcie_mode == 2` with `P.ptr2`). For Wave 2D `SLENDER_EXPERT_LOOKAHEAD`, `FileExpertSource::lookahead_device_aliases()` exposes the live complement pointers and patches the device alias table via a pre-launch `u64_patch_kernel` whenever `take_alias_dirty()` fires, keeping `--resident-experts` 0-ULP bit-exact.
