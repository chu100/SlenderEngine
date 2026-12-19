# Older GPUs (Pascal, Maxwell & Legacy AMD)

This page covers **experimental** NVIDIA GPUs older than Volta (Pascal `sm_60`/`sm_61` and Maxwell `sm_52`) plus older AMD architectures (`gfx906`, `gfx101x`).

> [!NOTE]
> **First-class hardware (not experimental):**
> - **RTX 20-series & GTX 16xx (`sm_75`, including 4 GB GTX 1650):** First-class in SlenderEngine — build with `cmake --preset cuda-sm75` (see [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#rtx-20-series--gtx-16xx-sm_75-turing)).
> - **Tesla V100 / Titan V (`sm_70`, Volta):** First-class in SlenderEngine — build with `cmake --preset cuda-sm70-volta` using **CUDA Toolkit 12.8** (`-DSLENDER_EXPERIMENTAL_SM60=ON` is no longer needed; see [NVIDIA_V100.md](NVIDIA_V100.md)).
> - **Current benchmarks:** Legacy Slender 0.1.x Flash-Next numbers have been removed from this page. See [BENCHMARKS.md](BENCHMARKS.md) for current SlenderEngine measurements.
> - **Environment variables:** Canonical prefix is `SLENDER_*` (run `slenderengine --help-env`); legacy `SLENDER_*` names remain accepted transparently as aliases.

> **On this page:** [Support matrix](#support-matrix) · [CUDA 12 builds](#nvidia-building-with-cuda-12) ·
> [Tesla P100](#tesla-p100-sm_60) · [GP100 Q8_0 kernel](#pascal-gp100-a-q8_0-decode-kernel-opt-in) ·
> [Tesla P40](#tesla-p40-sm_61-what-was-measured-and-changed) · [Turing switches](#quadro-rtx-8000-and-other-turing-cards) ·
> [AMD](#amd-building-gfx906-and-gfx1012)

## Support matrix

### NVIDIA

| Cards | Compute capability | How it runs | What is different on it |
| --- | --- | --- | --- |
| Quadro M6000, GTX 900 series (Maxwell) | 5.2 | experimental source build with CUDA 12.x (`-DSLENDER_EXPERIMENTAL_SM60=ON`) | No native half-precision arithmetic. Community-tested only. |
| Tesla P100 | 6.0 | experimental source build with CUDA 12.x (`-DSLENDER_EXPERIMENTAL_SM60=ON`) | `__dp4a` emulated (bit-exact); BF16 projections through fp32; seven scheduling switches on by default ([below](#tesla-p100-sm_60)); opt-in `SLENDER_Q8_SM60=1` ([below](#pascal-gp100-a-q8_0-decode-kernel-opt-in)) |
| Tesla P40 / P4, GTX 10 series | 6.1 | experimental source build with CUDA 12.x (`-DSLENDER_EXPERIMENTAL_SM60=ON`) | BF16 projections through fp32 (cuBLAS has no BF16 GEMM there); dense weights dequantized by a wide kernel; expert mode 8 and its own interleaved-matvec table; opt-in `SLENDER_DENSE_F32=1` ([below](#tesla-p40-sm_61-what-was-measured-and-changed)) |
| Tesla V100, Titan V (Volta) | 7.0 | **first-class** (`cmake --preset cuda-sm70-volta`, CUDA 12.8 required) | All 19 Volta optimizations default-ON (WMMA MoE/GDN, `mma.m8n8k4` QSA prompt attention, fused decode). See [NVIDIA_V100.md](NVIDIA_V100.md) |
| RTX 20 & GTX 16xx (Turing) | 7.5 | **first-class** (`cmake --preset cuda-sm75`) | RTX 20 uses FP16 Tensor Cores; GTX 16xx (incl. 4 GB GTX 1650) auto-guards TC kernels and runs SIMT safely. See [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#rtx-20-series--gtx-16xx-sm_75-turing) |

SlenderEngine runs down to **4 GB VRAM / 16 GB RAM** via automatic `low_vram_profile` + lazy 16K host KV + DFlash2 Q4_0 (see [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#4-gb-vram--16-gb-ram-gtx-1650--rtx-3050-4-gb)); cards with 2 GB VRAM or less cannot hold a model.

### AMD

| Cards | Architecture | How it runs |
| --- | --- | --- |
| RX 6600 / 6700 / 6800 / 6900 series (RDNA2) | `gfx1030` / `gfx1031` / `gfx1032` | `-DSLENDER_ENABLE_HIP=ON`. The #540 attention kernel is default (`SLENDER_ATTN_PRE75=0` runs the standard kernel). See [AMD_HIP.md](AMD_HIP.md) |
| RX 5500 XT / 5600 / 5700 XT / PRO V520 (RDNA1) | `gfx1010` / `gfx1011` / `gfx1012` | built by hand: `-DSLENDER_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx101x` |
| Instinct MI50 / MI60, Radeon VII | `gfx906` (wave64) | built by hand: `-DSLENDER_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906` |

### Maxwell (`sm_52`)

Maxwell has no native half-precision arithmetic and is experimental. Build from source with a CUDA 12.x toolkit (CUDA 13 dropped Maxwell and Pascal):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSLENDER_ENABLE_CUDA=ON -DSLENDER_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=52
cmake --build build --target slender -j
```

## NVIDIA: building with CUDA 12

CUDA 13 dropped Maxwell (`sm_52`), Pascal (`sm_60`/`sm_61`), and Volta (`sm_70`).

- For **Volta (`sm_70`)**, use `cmake --preset cuda-sm70-volta` with CUDA 12.8 ([NVIDIA_V100.md](NVIDIA_V100.md)).
- For **Pascal (`sm_60`/`sm_61`)**, build from source with CUDA 12.x and `-DSLENDER_EXPERIMENTAL_SM60=ON`:

```sh
cmake -S . -B build-cuda12 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSLENDER_ENABLE_CUDA=ON -DSLENDER_BUILD_TESTS=OFF -DSLENDER_EXPERIMENTAL_SM60=ON \
      -DCMAKE_CUDA_ARCHITECTURES="60;61" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build-cuda12 --target slender -j
```

### Mixed cards

Do not mix RTX 50 (`sm_120`, which requires CUDA 13.0+) with Pascal/Volta in a single CUDA 12 build — keep RTX 50 cards on a CUDA 13.0+ build (`cmake --preset cuda-sm120` or `cuda-native`).

### What `-DSLENDER_EXPERIMENTAL_SM60=ON` changes

`-DSLENDER_EXPERIMENTAL_SM60=ON` lowers the CMake and runtime compute-capability floor to `sm_60` and compiles the Pascal (`sm_60`/`sm_61`) code paths (emulated `__dp4a`, Pascal BF16→FP32 path, optional GP100 kernels).

### Switches by card

Canonical names use `SLENDER_*` (legacy `SLENDER_*` aliases remain accepted transparently):

| Variable | Card | Default | What it does |
| --- | --- | --- | --- |
| `SLENDER_SM60_PERF=0` | P100 | set of 7 on | Turns off the seven scheduling switches below. |
| `SLENDER_Q8_SM60=1` | GP100 | off | Q8_0 dense projections and head on a GP100 kernel. |
| `SLENDER_IQ_STAGE_TABLES=1` | Pascal | off | IQ3_XXS / IQ3_S tables staged in shared memory (bitwise the same output). |
| `SLENDER_DEQUANT_WIDE=0` | `sm_61` | on | Back to the old dequantization. |
| `SLENDER_SM61_TABLE=0` | `sm_61` | on | Back to the CUDA expert layout and `native_mmvq`. |
| `SLENDER_DENSE_F32=1` | Pascal | off | Large dense GEMMs as `cublasSgemm`. |
| `SLENDER_BF16_TC=0\|1` | `sm_7x` | on on `sm_70` | BF16 projections on FP16 tensor cores. |
| `SLENDER_PROMPT_ATTN_OLD=1` | Volta | off | The decode kernel for prompts instead of the Volta kernel. |
| `SLENDER_ATTN_PRE75=0` | `sm_70`, `gfx103x` | on | Turns the #540 attention kernel off. `=1` turns it on for another wave32 AMD card. |

[NVIDIA_V100.md](NVIDIA_V100.md) has the full V100 build and Volta default-ON stack.

## Tesla P100 (sm_60)

On a Tesla P100 the engine turns on seven switches that change only how the work is scheduled, so answers stay bit for bit the
same: `SLENDER_ADAPT_NOWAIT=1`, `SLENDER_ADAPT_LAG=2`, `SLENDER_SIDE_MIXER=2`, `SLENDER_FUSE_WAIT=2`, `SLENDER_B6_MMVQ_ROWS=1`,
`SLENDER_FUSE_DECODE=1` and `SLENDER_GR_UP75=1`. `SLENDER_SM60_PERF=0` turns the whole set off, and a switch you set yourself, to
any value, is kept. The set is used when every visible card has compute capability 6.0. The full list and per-switch results are
in [DETAILS.md](DETAILS.md#rtx-30-series-sm_86-and-tesla-p100-sm_60-bitwise-decode-switches-on-by-default).

## Pascal GP100: a Q8_0 decode kernel (opt-in)

GP100 (P100, PH402) is the one Pascal chip without `__dp4a`. Its dense projections read their weights at 40-80 GB/s of about
730, decoding K- and i-quant blocks one int at a time. Six opt-in changes, all measured on a PH402 only:

- **`SLENDER_Q8_SM60=1`** packs every Q8_0 dense matrix and the head into the planes of `SLENDER_Q8_PACKED` and runs them on
  `src/kernels/cuda/q8_sm60.cuh`: a warp per row, 16-byte weight loads, activations copied once per workgroup into shared memory,
  the dot on `SLENDER_DP4A`, no barrier per row. Shapes it declines keep the usual kernel. It is not bitwise the exact kernels.
  The packed copies cost their size in VRAM (Flash-Next: 2.9 GiB of dense projections over the stages and 0.6 GiB for the head).
- The GSQ-RCO packs have no Q8_0 dense matrices, so the kernel needs a copy whose dense projections and head are Q8_0:
  `python tools/q8_dense_gguf.py <model>-00001-of-00002.gguf <new folder>` writes one (+3.5 GiB; experts keep their offsets,
  so the native pack is reused). Point `--native` and `--ple-gguf` at the new folder.
- **`SLENDER_IQ_STAGE_TABLES=1`** stages IQ3_XXS and IQ3_S codebooks in shared memory in the grouped expert kernels. Bitwise the
  same output. Interleaved A/Bs on a Tesla P100 showed no end-to-end change, so it is off by default. On an RTX 3090 Ti, forced on,
  the same layers took 3-13% longer.
- **`SLENDER_DOWN_WS=1`** (compute capability 6.0 only, CUDA build with `SLENDER_EXPERIMENTAL_SM60`): the verify window's IQ4_NL / Q2_0
  expert down rows (n_ff 640) take `native_down_ws_kernel`. It stages a block's rows in shared memory with 16-byte loads and then
  runs expert mode 0's row dots on them, so the output is bit for bit mode 0's (and mode 8's, which equals it). The author's numbers
  on one PH402 die, Swift 1.5 IQ3_S, one-token window: IQ4_NL 72.6 us (mode 8, the cc 6.0 default) and 54.5 us (mode 0) become
  42.3 us; Q2_0 53.5 / 65.4 us become 38.6 us. It replaces the down step in either expert mode. Not measured end to end on a
  single card here.
- **`SLENDER_PATTN_SM60=1`** (prompt reading with int8 K/V, CUDA build with `SLENDER_EXPERIMENTAL_SM60`, compute capability 6.x): below
  sm_70 the prompt reads each QSA layer's attention through the decode kernels, 32 queries a call, with 817 KB of partial results a
  query and a merge kernel. The switch runs a score kernel and a value kernel that merges as it folds
  (`src/kernels/cuda/qsa_pattn.cu`), in the same scratch and with the same arithmetic in the same order, so the output matches the
  decode kernels bit for bit. If a launch fails or the shape does not fit, the usual loop runs. The author measured a 1,536-query
  chunk's attention at 43.3 -> 30.8 ms per QSA layer at 26K context on one GP100 die, and 2-3% less time on 8K-150K token prompts
  on four dies; we have not measured it here, and nobody has measured compute capability 6.1. `qsa_pattn_parity` (built with the
  tests in this build) checks the bytes on random data.
- **`SLENDER_SELECT_LONG=1`** (decode, CUDA build with `SLENDER_EXPERIMENTAL_SM60`, compute capability 6.x by default): past
  `SLENDER_SELECT_LONG_AT` cells (default 65,536) a decode window's QSA select runs a top-k over several CTAs a query (six kernels)
  and a decode block scorer without warp shuffles, in place of one CTA a query. They return the same ids and the same score bits
  (`qsa_select_long_parity` checks this on random data). Each costs a few more kernels a call, which only a long context pays
  back, so the verifier keeps a second set of window graphs for it: expect some more VRAM for graphs, and nothing changes below
  the threshold. `SLENDER_TOPK_MULTI=0` and `SLENDER_SCORES_DX=0` turn one half off. The author measured, on four GP100 dies with
  every expert resident and `--pipeline-windows 3`, 51.0 -> 52.5 tok/s (+2.9%) decoding 400 tokens at 115K context, and no change
  below 64K; we have not measured it. A build without the sm_6x kernels ignores the switch with a warning.
- **`SLENDER_MMQ_WS=1`** (prompt reading, CUDA build with `SLENDER_EXPERIMENTAL_SM60`, every visible card compute capability 6.0): a
  layer whose routed experts are all resident in VRAM, on this GPU alone (no peer, CPU or streamed share), runs its gate/up as one
  weight-stationary launch over all its experts, one `swiglu_quant` over all its rows and its down as one launch, in place of a
  gate/up, swiglu and down MMQ launch per 16-expert group. A CTA holds 128 or 256 weight rows of one expert and runs them against
  up to 64 of that expert's rows, so each weight block is decoded once per pass. Gate/up for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and
  IQ3_S, down for Q2_0 and IQ4_NL; the products keep MMQ's int8 values, scales and per-32-value epilogue order, so the results are
  MMQ's bits. Every other layer keeps its path. `SLENDER_WS_FAST=1` adds a down kernel for the IQ4_NL 32-token tier with fewer
  instructions per pass (the same bits). The author measured, on four GP100 dies with every expert resident, prompt reads 31-37%
  shorter (240 tokens 2,156 -> 1,364 ms; a fresh 26K read 41,231 -> 28,555 ms; one run per arm) and decode unchanged; we have not
  measured it. A single 16 GB card that keeps experts in RAM takes the per-group path. `prefill_ws_parity_test` compares the
  products with MMQ on random experts; its verdict needs a GP100.

None of these changes is measured on compute capability 6.1, which has `__dp4a`. Two practical notes for GP100 cards: the default
application clock is 759 MHz and a layer split leaves each die idle most of a window, so lock the clocks
(`nvidia-smi -i <dies> -ac 715,1050` as administrator). And a second engine pinned to the same logical CPUs halves this one's
decode; keep two engines on different logical CPUs.

`tools/q8_sm60_check.cu` checks the kernel against a CPU reference on these shapes (1-8 columns).

### Pascal GP100: 4-bit gate/up expert slots (opt-in, `SLENDER_EXPERT_NIBBLE=1`)

On a GP100 die the verify window's gate/up expert kernels wait on each block's serial chain (the weights, two codebook
lookups per four weights, the emulated dp4a, the reduction), not on memory bandwidth. IQ2_S, IQ3_XXS and IQ3_S have
only 3 or 8 magnitudes in their grids, so every weight is one of at most 16 signed values: `SLENDER_EXPERT_NIBBLE=1`
keeps those layers' gate/up experts in VRAM as 16 bytes of 4-bit codes per 32 weights (one 16-byte load), with the
integer scale and the fp16 `d` of each block kept as they are, and decodes four weights in 1-4 integer instructions. The
down rows stay GGUF blocks. The host copy, the pack and its tools do not change: the conversion runs on the GPU while
the slots are filled. Only the CUDA build with `SLENDER_EXPERIMENTAL_SM60` has the kernels.

- **The answers are meant to be bit for bit the default's.** The 4-bit kernels run the production integer chain and float tail in
  the production order (`native_gu_multi_kernel`'s sub-16 rows), and SwiGLU, the q8_1 step and the down projection are
  the layout's own (mode 8 on a GP100). At every start each item is decoded with the production loader, encoded,
  decoded from the written code and compared, and the GGUF blocks are rebuilt from every slot and compared with the
  blob byte for byte; any difference refuses the start and names the layer. The prompt path's MMQ gathers the GGUF
  blocks rebuilt from the slots (the copy it makes today, with the 4-bit codes read instead): the same bytes. The kernels that
  existed before this change have the same SASS in the sm_60 build with and without it (446 kernels in `iq_kernels.cu` compared).
  `iq_nibble_parity --synthetic-only` checks the codec, the rebuilt blocks and the expert step on random experts of every format
  pair with no model file; `iq_nibble_parity <model shard>` does the same on a model's layers, against the GGUF blobs in mode 8 and
  in the CUDA layout (`SLENDER_SM60_TABLE=0`). Both need a GP100.
- **It needs every expert in VRAM** on the card that runs its layer: a profile that ranks every pair, room for the
  larger slots (per layer of 512 experts: +175 MiB for IQ3_S, +250 MiB for IQ3_XXS, +350 MiB for IQ2_S), and a prompt
  path with its own buffers, no loan of cache slots (`--no-prefill-borrow` on one GPU; a layer split's stages keep
  their own when their cards have room, #340). `SLENDER_EXPERT_NIBBLE_SKIP=<layers>` keeps layers in their GGUF slots;
  `SLENDER_EXPERT_NIBBLE_FMTS=22,18,21` picks the formats.
- **It does not start with what it cannot serve.** With the switch set, a build without `SLENDER_EXPERIMENTAL_SM60`, a card other
  than compute capability 6.0, `--peer-device`, `--expert-cache-device1..3`, `--kv-grow`, `--vram-elastic`, no `--expert-profile`,
  `--expert-cache 0`, `SLENDER_MMQ_DIRECT`, `SLENDER_PREFILL_MMQ=0`, `SLENDER_PF_FUSED=1`, `SLENDER_FS_SLOTS`, `SLENDER_EXPERT_V2=1` or
  `SLENDER_EXP_MODE` other than 0 or 8 make the engine say so in a warning and start with the usual GGUF slots. What is only known
  later (a layer with an expert out of VRAM, a loan of cache slots, a prompt chunk other than the one the run without the switch
  reads) still refuses the start with the reason. The adaptive tier is off with the switch. `SLENDER_EXPERT_NIBBLE_RECHECK=1` (debug)
  hashes every 4-bit slot again after each request.
- **Opt-in `SLENDER_NIB_GU_PROTO=1`** (with `SLENDER_EXPERT_NIBBLE=1`): the 4-bit gate/up runs `nibx_gu_kernel`
  (`nib_gu_proto.cuh`), the same row dot with the group's activations staged once per two row blocks by 16-byte
  loads. The author measured, on one GP100 die, a layer's gate/up at 54-57 us instead of 67-72 us at one token (x1.24-1.27) and
  x1.22-1.39 at two to four tokens.
- The author measured the switch on a PH402 SKU 200 (two boards, four GP100 dies of 48 SMs and 32 GB each, clocks locked at 715 /
  1050 MHz), Windows 11, CUDA 12.9, engine 0.1.45.3, Swift 1.5 IQ3_S (abliterated) pack, layer split 12,24,36,
  `--trim-stage-weights`, MTP with `--spec-min-p 0.85`, `--pipeline-windows 2`, 1M context, every expert resident: 47 of 48 layers
  converted (+12.7 GiB of VRAM over the four dies, +3.1 s of start-up). Decode of eight prompts (8K, 26K and 88K-token contexts),
  token-weighted: 47.3 -> 51.9 tok/s (+9.7%; each prompt +9.5..+10.9%). Prompt reading 2.3..3.0% slower (the gather rebuilds the
  GGUF blocks). The replies of 15 requests, including a 260K-token read, matched the engine without the switch. We have not
  measured it on this code.

## Tesla P40 (sm_61): what was measured and changed

Three things run differently on compute capability 6.1 by default and a fourth is opt-in. Each gives the same bits as what it
replaces.

| Change | What it replaces | Switch |
| --- | --- | --- |
| Wide dequantization (a thread per 8 values, 16-bit loads, 16-byte stores) for Q4_K / Q5_K / Q6_K / IQ4_XS | a thread per 32 values with byte loads | on; `SLENDER_DEQUANT_WIDE=0` |
| Expert mode 8 for the experts in VRAM (decode and verify windows) | the CUDA layout | on; `SLENDER_SM61_TABLE=0` (or `SLENDER_EXP_MODE=0`) |
| The interleaved small-batch matvec with a P40 table (`kIlRows_61`) | `native_mmvq` | on; `SLENDER_SM61_TABLE=0` (or `SLENDER_MMVQ_IL=0`) |
| The large dense GEMMs as `cublasSgemm` on FP32 copies of the FP16 operands | cuBLAS's FP16-operand kernels (4.3 TFLOPS instead of 7.6 for most chunk sizes) | **opt-in**, `SLENDER_DENSE_F32=1` |

The GEMM route is opt-in because its equality is a property of the cuBLAS build, not of the code. It was measured with cuBLAS
12.4.5.8 only. Run `gemm_f32_parity` (a build with `-DSLENDER_BUILD_TESTS=ON`; exit 0 = every size bitwise) with your toolkit's
library before you set it.

`SLENDER_GR_FAST=1` is slower on the P40 below 5 tokens, and `SLENDER_PREFILL_CPU_SHARE=auto` and `SLENDER_ADAPT_OVERLAP=1` gave
nothing there.

Two things to know when measuring on such a card:

- **Temperature.** A P40 has no fan of its own. At 89 C the driver reports `SW Thermal Slowdown: Active` and the clock falls from
  1,531 to about 1,300 MHz (`nvidia-smi -q -d PERFORMANCE`). Start every arm of an A/B at the same temperature, or the later arm loses.
- **Greedy answers are not identical run to run on a CPU without AVX-512**, even with `--prompt-cache 0 --adapt-swaps 0
  --pcie-frac 0`. Add `SLENDER_IQ_MT_MIN=1` (and `SLENDER_PREFILL_CPU_SHARE=0`, `SLENDER_ROUTE_TAIL_SKIP=0`) to compare two builds'
  answers byte for byte.

Profiling switches: `SLENDER_PREFILL_TIMING=1`, `SLENDER_DECODE_TIMING=1`, `SLENDER_VERIFY_PROFILE=1`.

## Quadro RTX 8000 and other Turing cards

Turing (sm_75) has FP16 tensor cores but no native BF16 or TF32 tensor cores. Two existing, opt-in switches are worth comparing
on your own workload:

- `SLENDER_BF16_TC=1` converts BF16 projection operands to FP16 and uses FP16 tensor cores with FP32 accumulation. Default on sm_75
  is off; `=0` restores the cuBLAS BF16 path. Values outside FP16 range clamp to +-65504, and differently ordered sums can round
  differently.
- `SLENDER_SELECT_SIMT=1` uses the tiled FP32 QSA block scorer on the pre-sm_80 CUDA path instead of the warp scorer. `=0` keeps
  the warp scorer. It does not enable TF32 and its summation order differs.

Set the variables before starting the engine, or in the model config's `env` object, then restart. Merge these fields into the
existing config; this is not a complete run config:

```json
{
  "env": {
    "SLENDER_BF16_TC": "1",
    "SLENDER_SELECT_SIMT": "1"
  }
}
```

`SLENDER_BF16_TC=1` improved prompt throughput by 20-34% on one Quadro RTX 8000 and changed replies in 3 of 9 paired requests, so
use it only if different rounding is acceptable. It did not improve decode. Numbers are in the history section. These switches are
existing code ([gemm.cu](../src/prefill/gemm.cu), [qsa_select.cu](../src/kernels/cuda/qsa_select.cu)), not new kernels.

## AMD: building gfx906 and gfx1012

Build by hand with `cmake` and run `python -m server --bin-dir <build-dir>` as on any other card.

- **gfx906** (MI50 / MI60 / Radeon VII, wave64): a separate opt-in build, `-DSLENDER_HIP_GFX906=ON
  -DCMAKE_HIP_ARCHITECTURES=gfx906` (not `SLENDER_ENABLE_HIP`). Current ROCm no longer ships gfx906 libraries; the reporter used a
  community ROCm 7.14 image. Recipe, kernels and measurements:
  [AMD_HIP.md](AMD_HIP.md#gfx906-instinct-mi50--mi60-radeon-vii-wave64-built-from-source).
- **gfx1012** (RX 5500 XT): the wave32 backend, `-DSLENDER_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1012`. HIP 5.7 (Ubuntu's
  packages) works: older hipBLAS is used through rocBLAS, legacy HIP names and the missing `__syncwarp` are version-gated, and
  RDNA1's missing signed dot4 uses llama.cpp's SDWA sequence (`-DSLENDER_GFX1012_PORTABLE_DOT=ON`: the portable one).

## Reports & Current Benchmarks

For current SlenderEngine measured benchmarks across supported GPUs, see [BENCHMARKS.md](BENCHMARKS.md). Legacy upstream Slender 0.1.x Flash-Next tables previously listed here have been removed so they are not confused with current SlenderEngine performance.
