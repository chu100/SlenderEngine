# AMD Radeon: the HIP backend

Slender runs on AMD Radeon cards through its HIP backend, the same engine as on NVIDIA compiled for AMD. This page is for
people with an RX 6000, 7000 or 9000 card or a Radeon AI PRO R9700, and for anyone building the engine from source.
The Ryzen AI Max "Strix Halo" APU has its own guide: [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#strix-halo-gfx1151). Integrated Radeon chips in mini PCs are
covered under [Integrated GPUs](#integrated-gpus-mini-pcs).

## Quick start

Build SlenderEngine with ROCm/HIP via `cmake` (with **`SLENDER_USE_HIPBLASLT=OFF`** and **`SLENDER_BUILD_TESTS=OFF`** as fast, zero-`libhipblaslt` defaults), generate presets/launchers with `tools/slender_setup.py`, and serve via `python -m server` (default port `8080`):

```sh
# 1. Build for your AMD Radeon GPU (e.g. gfx1032 RX 6600, gfx1030 RX 6800/6900, gfx1100, gfx1151, gfx1201)
#    Optional: enable Inkling-2, MiniCPM5, Gemma 4, and in-process Vision on HIP
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1032 \
  -DSLENDER_HIP_INKLING2=ON -DSLENDER_HIP_MINICPM5=ON \
  -DSLENDER_HIP_GEMMA4=ON -DSLENDER_HIP_VISION=ON
cmake --build build-hip --target slender -j

# 2. Generate configs/launchers or start the HTTP server + Web UI directly (supports --kv nvfp4 too!)
python3 tools/slender_setup.py
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --kv nvfp4 --bin-dir build-hip --port 8080
```

> [!IMPORTANT]
> - **Zero `libhipblaslt` dependency by default:** `SLENDER_USE_HIPBLASLT=OFF` is the default (`rocBLAS` + Wave 1–4 native RDNA2/3/4 HIP kernels active). Pass `-DSLENDER_USE_HIPBLASLT=ON` only if you want opt-in hipBLASLt solution tables.
> - **Windows 11 RX 6600 (`gfx1032`) vs Linux ROCm:** `HSA_OVERRIDE_GFX_VERSION` is **Linux ROCr-only** — never set it on Windows! On Windows 11 PAL/WDDM, build and run `gfx1032` natively (`-DCMAKE_HIP_ARCHITECTURES="gfx1032"`).

Other AMD architectures and mixed AMD/NVIDIA runs are not supported in one engine process. Use the [Build](#build), [All 5 Model Families + Vision on HIP](#all-5-model-families--vision-on-hip), and [Supported cards](#supported-cards) sections below to match your card.

## Supported cards

| Card | Architecture | Status |
| --- | --- | --- |
| RX 6600 / 6600M / 6600 XT | `gfx1032` | **Validated** (Linux & Windows 11 WDDM — [RDNA2 & RX 6600](#rdna2-gfx1030--rx-6600-gfx1032)) |
| RX 6800 / 6800 XT / 6900 XT / 6950 XT | `gfx1030` | **Validated** ([RDNA2 & RX 6600](#rdna2-gfx1030--rx-6600-gfx1032)) |
| RX 6700 XT | `gfx1031` | Community-validated ([RDNA2 & RX 6600](#rdna2-gfx1030--rx-6600-gfx1032)) |
| RX 7900 XT / XTX | `gfx1100` | Maintainer-tested |
| RX 9070 / 9070 XT, Radeon AI PRO R9700 | `gfx1201` | Maintainer-tested ([RDNA4](#rdna4-gfx1201)) |
| RX 9060 XT | `gfx1200` | Community-validated |
| RX 7800 XT / 7700 XT | `gfx1101` | Community-validated |
| RX 7600 XT | `gfx1102` | Reported working, not validated |
| Ryzen AI Max (Strix Halo) | `gfx1151` | [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#strix-halo-gfx1151) |
| Radeon 780M / 760M | `gfx1103` | Linux, opt-in build: [RADEON_780M.md](RADEON_780M.md) |
| Instinct MI50 / MI60, Radeon VII | `gfx906` | Source build, community-tested ([gfx906](#gfx906-instinct-mi50--mi60-radeon-vii-wave64-built-from-source)) |

Strix Point (890M / 880M, gfx1150) and Krackan (860M / 840M, gfx1152) are named and not supported by setup. RDNA1
(gfx1012) builds by hand: [OLDER_GPUS.md](OLDER_GPUS.md#amd-building-gfx906-and-gfx1012).

DeepSeek V4.1-Flash runs on the Radeon AI PRO R9700 on Linux, in the app and in the Terminal. The RX 9070 (gfx1200) engine package
carries it but it is untested. Details: [MODELS.md](MODELS.md#deepseek-v41-flash).

<a id="ready-made-packages-023"></a>
## Ready-made packages

The Terminal one-liner and `slender update` pick the package whose GPU code covers the card. The app installer
(`Strata-0.2.9-windows-x64-setup.exe`, `Strata-0.2.9-linux-x86_64.AppImage`) has no engine inside: on its first start the app
downloads the matching package for the card. You can also press **Update engine** in Settings (or run `slender update`).

| Package (variant) | OS | GPU code inside | ROCm |
| --- | --- | --- | --- |
| `rx9070` | Windows | gfx1200, gfx1201 | 10.2.0a20260930 (TheRock) |
| `rdna3` | Windows | gfx1100, gfx1101, gfx1102, gfx1151 | 10.2.0a20260930 |
| `rdna2` | Windows | gfx1030, gfx1031 | 10.2.0a20260930 |
| `rx9070` | Linux | gfx1200, gfx1201 | 7.10.0a20251120 (`gfx120X-all` wheels) |
| `rx7900` | Linux | gfx1100, gfx1101, gfx1102 | 7.10.0a20251120 (`gfx110X-dgpu` wheels) |
| `halo` | Linux | gfx1151 | 7.14.1 (TheRock) |
| `rx6000` | Linux | gfx1030, gfx1031 | 7.13.0a20260515 (`gfx103X-all` wheels) |

Each package carries the engine, the CPU and GPU picture readers for its architectures, and the rocBLAS and hipBLASLt kernel
data for them only. A package whose GPU code does not cover the card is refused with one line that names the card family.
The RX 6000 packages are offered only to a PC whose card reports gfx1030 or gfx1031. They run the plain kernels: RDNA2 has no
matrix cores, and hipBLASLt ships no gfx1030 kernels, so there is no tuning table.

**Automatic card.** With no card named in the model's settings, the engine start asks the package's
`slender-device --list-devices` and skips cards the package has no code for and integrated chips, while a card of its own can
run. `HIP_VISIBLE_DEVICES`, a `"gpu"` in the settings file or `hip_ordinal` is never overridden.

**Tuning tables.** Each package carries the hipBLASLt tuning tables of `tools/hip` that match the hipBLASLt it bundles, as
`tuning/<arch>-hipblaslt-<version>.txt`:

| Package | Table |
| --- | --- |
| Windows `rx9070` | gfx1201 (hipBLASLt 1.5.0) |
| Windows `rdna3` | gfx1100, gfx1151 (1.5.0) |
| Linux `rx7900` | gfx1100 (1.2.0) |
| Linux `halo` | gfx1151 (1.4.1) |
| Linux `rx9070`, `rx6000`, Windows `rdna2` | none |

A table changes which GEMM algorithm runs the prompt, so rounding differs and answers are not bit-identical to plain
hipBLAS. Packaged engines therefore use the table by default only on Strix Halo (gfx1151). On every other card it is off
until you ask:

| Setting | Effect |
| --- | --- |
| `SLENDER_HIPBLASLT_TABLE=on` (or `"hipblaslt_table": true` in the run config) | Use the packaged table when it matches |
| `SLENDER_HIPBLASLT_TABLE=off` | Never use it, also on Strix Halo |
| `SLENDER_HIPBLASLT_TUNING=<file>` | Use this table file; always kept |

The start log says which table was taken or why none was (`hipBLASLt tuning table: ...`). Please send that line and a
prompt-speed run with `on` and `off` from an RX 7000 or Strix Halo card.

## Setup from Source (Linux)

Build with `cmake -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=<gfx>` (see [Build](#build) below), then run `python3 tools/slender_setup.py` to generate configs and `run-<model>-web.sh` launchers (or launch `python -m server` directly):

| Step | What setup does |
| --- | --- |
| Detection | Finds the card through the kernel's KFD topology. Integrated Radeon GPUs are listed as not supported (Strix Halo has its own page). |
| ROCm | Uses a system ROCm 7 in `/opt/rocm` (or `$ROCM_PATH`) with hipcc and hipBLAS when present. Otherwise, or when it is older than 7.0, installs ROCm into `.venv` from AMD's TheRock wheels (about 10 GB, no sudo). |
| Engine | Compiles it for the card's architecture (10-20 minutes, once; again when you pick another architecture). Needs a C++ compiler and git (`sudo apt install build-essential git`). |
| Tuning table | Uses `tools/hip/<arch>-hipblaslt-<version>.txt` only when it matches both the architecture and the installed hipBLASLt version. Otherwise it says so and uses plain hipBLAS. On gfx103x the same role falls to a rocBLAS table. |
| Pictures | On by default. CPU reader under 24 GB of VRAM, GPU reader from 24 GB; `--vision gpu` / `--vision cpu` switch it. If the GPU reader cannot start, the CPU reader is used. |

TheRock wheel index per family: `gfx110X-dgpu` (gfx1100, gfx1101), `gfx120X-all` (gfx1200, gfx1201), `gfx103X-all`
(gfx1030), `gfx1151` (Strix Halo). Default versions: 7.10.0a20251120, 7.13.0a20260515 for `gfx103X-all`, 7.14.0a20260608 for
`gfx1151`. When the index no longer offers the version, setup warns and takes the newest of the same line.
`SLENDER_ROCM_VERSION` and `SLENDER_ROCM_INDEX` override them. The gfx1030 wheels are unvalidated; a system ROCm 7 is the
tested path there.

**Several cards.** Setup takes one card (the one with the most VRAM, or `--gpu N`) unless you name more.

| Option | Effect |
| --- | --- |
| `--gpus 1,0` | Split the layers across these cards (numbers as setup lists them). The faster card goes last and is the Main card. |
| `--gpus all` | Every supported card, most VRAM first |
| `--gpu-roles 1=main,0=helper` | Say the roles yourself ([MULTI_GPU.md](MULTI_GPU.md)) |

Every chosen card must be one of the supported architectures. Cards of two families (for example gfx1100 and gfx1201) need
a system ROCm 7, because AMD's wheels hold one family. A split pays only when no single card holds the model's experts.

Calibration/tuning on AMD can be saved per card and reused (see [Tuning table](#tuning-table)). System monitoring reads the card's load, VRAM, temperature and power from Linux sysfs.

## Windows

On Windows 10 or 11 (64-bit) with a supported AMD Radeon card (including **RX 6600 `gfx1032`**, RX 6700–6950 XT, RX 7000, RX 9000, and Strix Halo) and current AMD Adrenalin driver, build from source using the AMD HIP SDK / `cmake` or `tools\hip\build_windows.bat`, then run `python tools\slender_setup.py` and `python -m server --port 8080`.

### Windows 11 + AMD HIP SDK + RX 6600 (`gfx1032`)

- **Do NOT set `HSA_OVERRIDE_GFX_VERSION` on Windows:** `HSA_OVERRIDE_GFX_VERSION` is **Linux ROCr-only** and has no effect on Windows PAL/WDDM. Build and run `gfx1032` **natively** with `-DCMAKE_HIP_ARCHITECTURES="gfx1032"` (uniform `gfx1030..1036` runtime & kernel guards treat `gfx1032` as a first-class validated RDNA2 target).
- **Zero `libhipblaslt` DLL headaches:** `SLENDER_USE_HIPBLASLT=OFF` is the default — SlenderEngine links `roc::hipblas` / `roc::rocblas` only and does not require `libhipblaslt.dll` or `hipblaslt-version.h` (optional when packaging via `tools/hip/package_windows.py`).
- **Why SlenderEngine is fast on Windows `gfx1032`:** Windows rocBLAS ships sparse/generic Tensile tables for `gfx1032`. SlenderEngine's **Wave 1–4 native RDNA2 HIP kernels** (decode & prefill MoE, QSA prompt attention, dense prefill GEMM, dense decode GEMV, and Q8_0 Hyper-Connections) bypass rocBLAS on the hot paths completely.
- **Automatic 8 GB WDDM safety guards:**
  - **800 MiB WDDM compositor reserve:** On `<= 9.5 GiB` discrete Windows HIP GPUs (such as 8 GB RX 6600), `--expert-cache auto` automatically reserves **800 MiB** (`220 MiB` under `low_vram_profile`) so Windows 11 DWM never forces WDDM paging of hot VRAM experts into DDR4 host RAM. Override with `--vram-reserve-mib N` or `SLENDER_WDDM_RESERVE_MIB`.
  - **4096-token TDR safety cap:** On `<= 10.5 GiB` Windows HIP GPUs, automatic prefill chunking caps at **4096 tokens** to prevent Windows 2-second WDDM TDR resets on long prompts.
- **Multi-arch parallel builds:** Listing multiple architectures (e.g. `-DCMAKE_HIP_ARCHITECTURES="gfx1030;gfx1031;gfx1032"`) automatically passes Clang `-parallel-jobs=4` (`-DSLENDER_HIP_PARALLEL_JOBS=4`, set `<=1` to disable).

```bat
:: Windows 11 native RX 6600 (gfx1032) build with AMD HIP SDK / ROCm clang++
cmake -S . -B build-hip-rx6600 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF ^
  -DCMAKE_HIP_ARCHITECTURES="gfx1032"
cmake --build build-hip-rx6600 --target slender
```

- **Detection:** setup reads the display adapters Windows lists. An integrated Radeon is listed as not supported, except Strix
  Halo ([HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#strix-halo-gfx1151)). Phoenix / Hawk Point (780M / 760M) is not supported on Windows; on Linux it has an
  opt-in build ([RADEON_780M.md](RADEON_780M.md)).
- **HIP runtime:** the engine folder holds its own `amdhip64_7.dll` and `amd_comgr.dll`, because Windows looks in the
  program's folder before System32, where some AMD drivers install an `amdhip64_7.dll` that crashes the bundled libraries. The
  engine log names the runtime it loaded (`slender generate: HIP runtime ...`).
- **Before the model download,** setup runs `engine\slender-device.exe --list-devices`. If the HIP runtime does not see the
  card, setup stops and points to the driver. With an integrated Radeon, a discrete card is HIP device 1, not 0; `--gpu N` and
  the config's `"gpu"` are HIP numbers.
- **Several cards:** pass `--gpu 0,1` to `slenderengine` or `python -m server`. [MULTI_GPU.md](MULTI_GPU.md) lists the
  combinations measured. A tested Linux pair does not validate the same pair on Windows.
- **VRAM budget:** `hipMemGetInfo` on Windows does not subtract what the desktop and other programs hold. The engine lowers
  the free figure by what Windows' video memory budget for the process withholds (logged once). `SLENDER_WDDM_BUDGET=0` turns
  that off.
- **Pinned expert arena (#3431):** the HIP runtime gives each page-locked range of the arena a second address for the GPU, and
  it takes any pointer of the process inside that range for the arena. Through engine 0.1.54 about one start in ten on an RX
  7900 XTX had the engine thread's stack there (the same symptom was reported on an R9700): every long prompt was then read
  wrong until a restart, with no error (the log shows `KV streaming: 100.00% of 0 block reads` for each long prompt). The
  engine now keeps the address space below 1 TiB reserved, so its stacks and other memory are placed above the GPU addresses,
  and it reserves each GPU address range while the arena is pinned. When a range's GPU address still covers memory in use,
  that range and the ones after it stay unpinned and the log says so (`slender pin: ... (#3431)`); that start reads prompts more
  slowly but correctly. `SLENDER_STACK_ISOLATE=0` runs the engine as before, without the reservation below 1 TiB.
- **WMMA prompt attention** is opt-in on Windows (`SLENDER_HIP_WMMA=1`); it is the default on gfx12 on Linux.

**Reporting a Windows AMD run.** Give your card, the driver version (AMD Software > System), the output of the two commands
below (from the Slender folder, after `set PATH=%CD%\engine\rocm\bin;%PATH%`), the end of `slender-<model>.log`, and the speed
lines the server window prints for a first answer.

```bat
engine\slender-device.exe --list-devices
engine\slender-device.exe --selftest
```

**Building it yourself.** `tools\hip\build_windows.bat` (Visual Studio 2022 Build Tools with the C++ workload, Python, git; no
admin, no AMD GPU) installs ROCm from AMD's TheRock wheels into `.rocm-win`, builds, and outputs a Windows HIP build.
`tools\hip\build_windows.bat tests` also builds the HIP tests. `SLENDER_HIP_ARCHS` picks architectures (e.g. `SLENDER_HIP_ARCHS="gfx1032"` for RX 6600, or `"gfx1030;gfx1031;gfx1032"` for all RX 6000; multi-arch builds automatically enable `-parallel-jobs=4`).

## Build

Requirements: a working ROCm / AMD HIP SDK driver and runtime, HIP development headers and compiler, `hipBLAS` (and `rocBLAS`), CMake 3.24+, a C++20 host compiler, and Git. `hipBLASLt` is **no longer required** (`SLENDER_USE_HIPBLASLT=OFF` by default; pass `-DSLENDER_USE_HIPBLASLT=ON` only if you want opt-in hipBLASLt solution-table dispatch). The model still needs enough system RAM and a fast SSD for its PLE table.

```sh
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1032
cmake --build build-hip --target slender -j
```

`CMAKE_HIP_ARCHITECTURES` accepts validated targets (`gfx1030`, `gfx1032`, `gfx1100`, `gfx1201`), community-validated targets (`gfx1031`, `gfx1101`, `gfx1200`), or a semicolon list such as `"gfx1030;gfx1032;gfx1100;gfx1201"` (multi-arch builds automatically pass `-parallel-jobs=4` via `SLENDER_HIP_PARALLEL_JOBS=4`). `gfx1102`, `gfx1103`, `gfx1151`, and `gfx101x` build with a warning. At startup the engine and `slender-device` compare each GPU they use with the architectures the binary was compiled for and require wave32. A binary carried to another card stops with the card's name, its architecture and the build's list.

### All 5 Model Families + Vision on HIP

Qwen4-35B-A3B, Qwen3.8-Flash-Next, and Qwen3.6-35B-A3B are always built when `SLENDER_ENABLE_HIP=ON`. The remaining model families and in-process vision are available as opt-in CMake flags (`OFF` by default):

| CMake Flag | Default | What It Builds on HIP |
| --- | --- | --- |
| `-DSLENDER_HIP_INKLING2=ON` | `OFF` | **Inkling-2-Mini** backend (NVFP4 + GGUF), including **`gfx11` WMMA matrix-core prompt kernels** (`SLENDER_INK2_NO_WMMA=1` opts out; verified on Strix Halo `gfx1151`: 4,287-tok prompt `136 -> ~1,085 tok/s`). |
| `-DSLENDER_HIP_MINICPM5=ON` | `OFF` | **MiniCPM5-15B-A2.5B** backend (automatically enables `SLENDER_HIP_INKLING2=ON`, whose library it links). |
| `-DSLENDER_HIP_GEMMA4=ON` | `OFF` | **Gemma 4 26B-A4B** backend (portable HIP kernels, including Gemma 4 Speed Pack support). |
| `-DSLENDER_HIP_VISION=ON` | `OFF` | In-process **`libslender_vision`** encoder (`0 MiB` VRAM at rest; wires into Qwen4, Gemma 4, and Qwen3.6 using portable HIP attention). |

Example building **all 5 model families + vision** for HIP:

```sh
cmake -S . -B build-hip-all -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES="gfx1151" \
  -DSLENDER_HIP_INKLING2=ON -DSLENDER_HIP_MINICPM5=ON \
  -DSLENDER_HIP_GEMMA4=ON -DSLENDER_HIP_VISION=ON
cmake --build build-hip-all --target slender -j
```

- If CMake cannot find the HIP compiler, add `-DCMAKE_HIP_COMPILER=/path/to/rocm/llvm/bin/clang++`. Use the compiler and libraries from the same ROCm installation.
- Do not enable both GPU backends in one build.
- CMake fetches the pinned llama.cpp revision. For an offline build, point `SLENDER_GGML_DIR` at a checkout of that exact revision.
- `SLENDER_BUILD_TESTS=OFF` by default for fast builds; pass `-DSLENDER_BUILD_TESTS=ON` when running `ctest`.
- **Optional hipBLASLt tuning table (only when built with `-DSLENDER_USE_HIPBLASLT=ON`):** Point `SLENDER_HIPBLASLT_TUNING` at the file in `tools/hip/` (`gfx1151-hipblaslt-100401.txt` for hipBLASLt 1.4.1), or copy it into a `tuning/` folder next to the `slenderengine`/`slender` binary. The start log then has the line `prefill gemm: hipBLASLt tuning enabled (N rows, gfx1151, version 100401)`.

Run the registered checks with:

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1032 -DSLENDER_BUILD_TESTS=ON
cmake --build build-hip -j
ctest --test-dir build-hip --output-on-failure --timeout 60 -E '^(ple_parity|platform_memory_test)$'
```

`ple_parity` needs an external model fixture. `platform_memory_test` needs a memlock limit above the shell's default.

## Model and serving configuration

Prepare a supported model pack and its MTP runtime with the existing tools. For OrcaRouter IQ3_XXS, follow the
[compatibility conversion](ORCA.md). Add `--experts-bin` to the `tools/iq_pack.py` command: mmap requires the pack's
`experts.bin`, which the default native packing does not emit and which uses more disk. Keep each model's pack and tokenizer
together.

Start args for the original GSQ-RCO IQ3_XXS model (replace the paths):

```sh
build-hip/slender --serve \
  --pack packs/iq3xxs \
  --native /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple-gguf /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  --mmap-experts --expert-profile data/expert-profile.bin --expert-cache auto \
  --prefill 512 --spec 4 --spec-min-p 0.5 --mtp mtp/rt \
  --max-context 4096 --kv int8 --pool-workers 15 \
  --adapt-every 0 --pcie-frac 0 --vram-reserve-mib 1024
```

`--serve` is the engine's internal token protocol. For a browser Web UI or OpenAI / Anthropic / Codex API, launch **`python -m server`** pointing `--bin-dir` at `build-hip` (or use a PresetStore JSON generated by `tools/slender_setup.py`; see [SERVING_AND_WEBUI.md](SERVING_AND_WEBUI.md)):

```sh
python -m server \
  -m /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --pack packs/iq3xxs \
  --ple /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
  --bin-dir build-hip --max-context 4096 --kv int8 --port 8080
```

- Select the AMD device with `ROCR_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES` if needed.
- Start with a modest context and prefill chunk. The 4K context above is a smoke-test start, not a model limit.
- The worker count (15) was used on a 16-core CPU; measure it for yours.
- Keep the PLE file on an SSD.
- Large pinned host allocations can fail on ROCm even when RAM is free. `--mmap-experts` avoids allocating the full pinned
  arena; it depends on OS file-cache residency and does not make SSD access equal to RAM.
- **The card also drives a Linux desktop:** keep more VRAM free than the default, for example
  `--vram-reserve-mib 3072` (via `--extra-arg "--vram-reserve-mib 3072"` in `python -m server`). With the cache filling the card, the desktop's next VRAM need makes amdgpu move
  memory to system RAM, and the OOM killer can end the compositor or apps.

**Long prompts on a big card: the lend-coverage line.** With `--resident-experts` the prompt path borrows cache slots, and
the experts of those slots must also sit in RAM. After the first request of a start the engine prints
`FileExpertSource: N of M of the prompt path's lendable slots keep their experts in RAM too`. When N is not M, the missing
experts are read from the pack during the prompt (also a `WARNING` line). The resident set is sized from `MemAvailable` at
start minus `SLENDER_RESIDENT_HEADROOM_GIB` (default 4). If N is short of M, lower the headroom a little and restart; if the
machine then swaps or stalls, raise it. Re-check after a ROCm update.

### Switches for shared-expert and draft streams

| Switch | Default | Effect |
| --- | --- | --- |
| `SLENDER_SH_STREAM=1` | Off on HIP, except the gfx1151 table | Shared-expert fork on its own stream. Output is identical; speed goes both ways by PC; test with an A/B run before enabling permanently. |
| `SLENDER_MTP_SIDE_STREAM` | Off on HIP, on for gfx103x | `=0` turns it off on gfx103x, `=1` creates it on another HIP card |
| `SLENDER_DENSE_MMQ=1` | Off | Dense GGUF prompt projections through int8 MMQ kernels instead of dequantize + hipBLAS. Greedy text can diverge after a few dozen tokens (q8_1 rounding). |
| `SLENDER_HIP_ADAPT_KERNEL_COPY=1` | Off | Adaptive-tier swaps copied by a kernel instead of the SDMA engine; a workaround for a gfx1030 hang with MMQ prompts and adaptive swaps (untested by the reporter) |

**Why `SLENDER_SH_STREAM` goes both ways.** The fork has to hide something. With experts on the CPU in the window, the shared expert forks
off only after the doorbell is published (`SLENDER_SH_FORK_LATE`, `src/core/verify.cpp`), so it runs while the GPU would otherwise wait for the
CPU pool. On a 16 GB card whose cache holds only part of the experts that wait is about half of a verify window (one RX 6900 XT under Linux,
4,859 slots, `SLENDER_DECODE_TIMING=1`: GPU-reach wait 20.7 of 39.1 ms per window), which is where #1272's gain comes from. When every routed
expert is on the GPU there is no wait to fill, and the fork is two cross-stream event dependencies per layer and nothing else: 7fd67dd measured
it on an R9700 with `--resident-experts` and the KV stream path running (48,067-token prompt), 43.4 tok/s with the fork against 62.9 without;
a 256-token prompt barely moved (65.4 and 62.7). Windows adds its own cost to every cross-stream dependency (#816).

**Windows with KV streaming: leave it off.** On one RX 6900 XT under Windows 11 (the 0.2.3 `rdna2` package, engine 0.1.48, Qwen3.8-Flash-Next
IQ3_S, 64K context, `--kv int8 --kv-resident 32768 --vram-reserve-mib 1536`) the fork together with KV streaming stopped the engine on its first
request ("verify: unspecified launch failure", in other starts first reported by the MTP draft step; exit code 0xC0000409). With the fork off, or
without `--kv-resident`, the same setup answered normally. Removing the other switches one at a time (`SLENDER_HIP_PROMPT_F16`, `SLENDER_HC_PERSIST`,
`SLENDER_HIP_ADAPT_KERNEL_COPY`, `SLENDER_PREFILL_CPU_SHARE`, `SLENDER_PIPED_CONCURRENT`, `SLENDER_PREFILL_STREAM_MIN`, `SLENDER_IO_THREADS`, a rocBLAS
table) did not clear it; removing `SLENDER_SH_STREAM` did. Two RX 6900 XT under Linux (layer split, the same model, the fork and `--kv-resident
32768`) have served without the fault since 0.1.40. It is one PC and one card, and the faulting kernel was not isolated. So `--calibrate` does
not measure the fork on Windows when KV streaming is on, `slender tune` never picks it there, and a config that sets it by hand gets a warning
line at the start; nothing is refused. If you have an RX 6000 card on Windows and want to help, run it once with `SLENDER_SH_STREAM=1` and
`--kv-resident` and tell us in [#3895](https://github.com/Niko1221/Strata/pull/3895) whether the first request answered, with the card and the driver.


## Speed switches

Switches for the prompt path. A switch you set yourself, to anything, is never overridden by an architecture default. Put
them in the server config's `env`, or in the shell.

| Switch | Cards | Default | Effect |
| --- | --- | --- | --- |
| `SLENDER_HIP_WMMA` | gfx12; gfx11 on request | gfx12 Linux: on with int8 KV. Windows and gfx11: `=1` | QSA prompt attention on the matrix cores. `=0` off; `=auto` takes it only for batches of `SLENDER_HIP_WMMA_MIN_Q` (64) or more queries. Not bitwise: greedy text can differ from about token 50 on. |
| `SLENDER_PF_FUSED` | gfx12 native IQ packs | gfx12 Linux: on for IQ3_S, IQ3_XXS and Q2_0 gate/up. IQ2 formats and Windows: `=1` | Prompt experts on int8 matrix-core kernels instead of MMQ. `=0` keeps MMQ; `SLENDER_PF_FUSED_NATIVE=0` keeps MMQ with the flag set. |
| `SLENDER_SCORES_THREAD` | gfx12, gfx1100 | gfx12: on; gfx1100: `=1` | Exact long-prompt QSA scorer (below). `=0` off. |
| `SLENDER_SELECT_WMMA=1` | gfx12 | Off | Matrix-core block scorer for the QSA top-k; selects slightly differently |
| `SLENDER_HC_Q8` | gfx12, gfx1151 | On | 8-bit hyper-connection weights; `=0` restores the bf16 read ([below](#strix-halo-8-bit-hyper-connection-weights-default-on-gfx1151)) |
| `SLENDER_GDN_CHUNKED=1` | gfx11 | Off | Chunked prompt GDN (next section) |
| `SLENDER_PF_GEMM`, `SLENDER_PF_PAD` | gfx11 only | Off | RDNA4 runs neither; the engine does not pad where no kernel reads the stride |
| `SLENDER_PF_BF16_SMALL=1` (`SLENDER_PF_BF16_SMALL=1`) | gfx11 | Off | Narrow BF16 prompt GEMMs (`N <= 512`, `K >= 64`: router, gates) on WMMA matrix cores via `slender_pf_hcdown_bf16` |
| `SLENDER_HIP_ROUTER_OLD=1` | all HIP | Off | Run the portable MoE router kernel instead of the fast one |
| `SLENDER_PREFILL_WARM=0` | all | On | Turn off the warm-up BF16 and FP16 products run while the expert arena loads |
| `SLENDER_HIP_QUEUE_PRIME=0` | gfx1200, gfx1201, Linux | On | Turn off the ordered opening of two GPU queues at start (it avoids slow starts) |
| `SLENDER_PLE_AUTO_RAM=0` | all | On where the RAM fits | Keep the n-gram table in RAM when `--ple-io` was not given (RDNA4: 8K prompt +22.5%, see [RDNA4](#rdna4-gfx1201)); `=0` keeps the direct reads |
| `SLENDER_TOPK_OLD=1`, `SLENDER_TOPK_STREAM=0` | HIP | Off | Run the original top-k kernel, or the register kernel in the 90K-135K band |

### Opt-in chunked prompt GDN on gfx11

`SLENDER_GDN_CHUNKED=1` runs the prompt's gated DeltaNet recurrence in 16-token chunks on the gfx11 matrix cores, with FP16
operands and FP32 accumulation, and fuses the output norm. It is off by default because rounding differs from the
token-by-token FP32 recurrence. The CUDA switch of the same name uses a separate FP32 implementation. `=2` is the same as 1
here.

The HIP path accepts gfx1100, gfx1101, gfx1102, gfx1150 and gfx1151 and prompt chunks of at least 64 tokens. Other cards,
shorter chunks, an output row stride not divisible by eight, and `SLENDER_GDN_REC_HEADS` use the existing recurrence. Speed
and numerical checks were run on gfx1151 only.

> **Measured on:** Ryzen AI Max+ 395 (gfx1151), ROCm 7.14.1, UD-IQ4_XS, engine version not recorded, whole-prompt `prompt_ms`, 11 alternating
> pairs per row, geometric mean of off / on. "Section 5" is the Strix Halo fast-switch set ([HARDWARE_GUIDES.md#strix-halo-gfx1151](HARDWARE_GUIDES.md#strix-halo-gfx1151)); "defaults" is the
> engine without them.

| Tokens | Arm | Off -> on | Off / on |
| ---: | --- | ---: | ---: |
| 4,096 | section 5 | 3.703 -> 3.641 s | 1.018 |
| 4,096 | defaults | 5.914 -> 5.829 s | 1.014 |
| 32,768 | section 5 | 26.157 -> 25.589 s | 1.021 |
| 32,768 | defaults | 44.082 -> 43.479 s | 1.015 |
| 128,000 | section 5 | 107.149 -> 104.866 s | 1.021 |
| 128,000 | defaults | 193.439 -> 191.055 s | 1.014 |

That is about 2% on top of section 5 and 1.5% on the defaults. First-token KL against the run without the switch (12 prompts of
1.5K-24K tokens) is 0.004 to 0.007 mean, with the same top token in all of them. Long generation and perplexity were not
measured. To check it on your build:

```sh
cmake --build build-hip --target hip_gdn_chunked hip_gdn_rec_head
ctest --test-dir build-hip -R 'hip_gdn_(chunked|rec_head)' --output-on-failure
for i in 1 2 3; do ./build-hip/hip_gdn_chunked --bench-default; ./build-hip/hip_gdn_chunked --bench; done
```

### Exact long-prompt QSA scorer

`SLENDER_SCORES_THREAD=1` enables a HIP port of the exact score kernel on gfx1100 for batches of at least 64 queries with at
least 16,385 live index blocks. On gfx12 it is on by default for those batches and `SLENDER_SCORES_THREAD=0` turns it off. It
is bitwise equal to the warp scorer. The default, short-prompt and decode paths keep the existing scorer.
`SLENDER_SCORES_THREAD_TRACE=1` prints an engagement line.

> **Measured on:** Radeon AI PRO R9700 (gfx1201), 256-query batches, fresh prompts, engine 0.1.45.

| Prompt | Scorer stage | Prompt read |
| --- | --- | --- |
| 131K tokens | 3.6x faster | 8.7% faster |
| 230K tokens | 4.0x faster (at 240K) | 16.4% faster |

On one RX 7900 XTX the gain was 10-13% at about 131K tokens and 22% at 240K. Cached follow-ups and a two-task coding pilot
showed no repeatable gain, so this is opt-in on gfx1100, not a coding-speed recommendation. Data and limits:
[bench/results/2026-10-11-gfx1100-qsa-scores](../bench/results/2026-10-11-gfx1100-qsa-scores/README.md).

### Deep contexts: the prompt's top-k selection

Past about 135K cells (and from about 90K cells on a prompt read) the top-k selection runs the wide kernel, as on CUDA, with
the same ids as the reference radix. On an R9700 a fresh 500K-token prompt reads 34% faster than with the reference kernel
(716 -> 962 tok/s; 1,284 tok/s with the exact scorer above).

## Linux: verify timeouts while the kernel reclaims host memory

A `verify: timed out at layer N` or "no progress for 60 s" message does not by itself mean a kernel bug. Two community
reports found the same mechanism: the GPU's queues are suspended while the kernel reclaims host pages the GPU has pinned
through a KFD userptr. Each is one machine and one workaround; neither is a default, and neither is known to matter on
Windows or other ROCm versions.

| Case | Workaround in the server JSON `env` |
| --- | --- |
| Paged host allocations (two R9700, ROCm 7.2, #750) | `"HSA_USERPTR_FOR_PAGED_MEM": "0"` |
| `--mmap-experts` (RX 6800, ROCm 7.2.4, 31 GiB RAM, #920) | `"GPU_PINNED_MIN_XFER_SIZE": "1048576"` |

Merge the field into the existing config (this is not a complete run config), change one setting at a time, restart the
engine, and remove it to go back. If the engine runs in a systemd unit, limit it with `MemoryMax`, never `MemoryHigh`:
`MemoryHigh` counts the page cache that `--mmap-experts` reads from.

## RDNA4 (gfx1201)

The RX 9070 / 9070 XT and the Radeon AI PRO R9700 run the same kernels as gfx1100: wave32, 64 KiB of LDS per workgroup, the
signed dot4 instruction and a 100 MHz wall clock. Switch defaults for gfx12 are in [Speed switches](#speed-switches).

- **Build and tests:** `-DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSLENDER_BUILD_TESTS=ON -DSLENDER_PREFILL_MMQ=ON`. On an R9700,
  `ple_parity` (needs the Q2_0 fixture) and `expert_multi_test` (needs AVX-512) fail for reasons outside the GPU.
- **Architecture check:** a gfx1100-only build stops on a gfx1201 card at startup with a plain message.
- **hipBLASLt:** the gfx120X wheel's hipBLASLt is 1.2.0 and no table ships for it, so Linux `rx9070` uses plain hipBLAS. A
  table calibrated for it measured within noise end to end. Tables for 1.2.2 (system ROCm 7.2.4), 1.4.1 and 1.5.0 exist in
  `tools/hip` ([Tuning table](#tuning-table)). With ROCm 7.2.4's hipBLASLt 1.2.2 the plain path is far off, and its table
  roughly doubled prompt speed.
- **Two cards in one run (layer split):** `"backend": "hip", "gpu": [1, 0]` in the config (setup writes it with `--gpus 1,0`).
  With every expert on the GPUs the split gives the same tokens as the R9700 alone. On an R9700 plus a 9070 XT the split
  does not pay, because the R9700 alone holds all 12,288 expert pairs. A split is worth it when no single card holds the
  model's experts. On Linux a split pins the whole expert arena (the 8 GiB cap is for Windows and WSL2).
  `"split_skip_if_fits": true` (opt-in) runs such a pair on the first card alone when it holds every profiled expert.
  The conversation cache refuses a split at start (exit 2). See [MULTI_GPU.md](MULTI_GPU.md).
- **First prompt after a start** pays two one-time hipBLAS library loads. The engine runs a tiny BF16 and FP16 product while the
  arena loads so the first request does not carry them (`SLENDER_COLD_TRACE=1` times them).
- **Pictures:** On NVIDIA CUDA builds, SlenderEngine uses in-process `libslender_vision` (0 MiB VRAM at rest; see [VISION.md](VISION.md)). Legacy upstream Slender HIP builds used an external `slender-vision-hip` reader (~1.4 GiB VRAM), which has not run on an RDNA3 card
  (gfx1100-gfx1102) or on Windows with an AMD card.
- **Environment variables:** Canonical prefix is `SLENDER_*` (`slenderengine --help-env`); legacy `SLENDER_*` names mentioned in this guide remain accepted transparently as aliases.
- **PLE table residency (0.2.7):** when `--ple-io` is not given and the machine has room for the n-gram table plus
  8 GiB, the engine keeps the table in RAM (`--ple-io ram`: map, pre-touch, mlock attempt; `SLENDER_PLE_AUTO_RAM=0`
  turns the policy off, an explicit `--ple-io` always wins). The rows are random reads in a 26.8 GiB table, so this
  is the one prompt lever that paid on this card. Measured on p620 (R9700 32 GB, IQ3_S, engine 0.1.51, 24576 expert
  pairs of which 13207 resident): 8K prompt 2045 tok/s with direct reads, 2276 with `mmap`, **2506 with the table in
  RAM (+22.5%)**; 32K prompt 2522 against 2754 (+9.2%). Decode unchanged, answer md5 identical; the project's
  `ple_reader_selftest` proves the mapped rows are the same bytes as the direct ones. The table is 26.8 GiB
  (320,001,536 rows of 90 B), so a start reads it once: about 3 s when it is in the file cache, up to a minute
  from a cold disk, and it needs the RAM for it while the engine runs.
- **Decode: the miss split starts at 0.15 on gfx12 (0.2.7).** `--pcie-frac` decides how many of the missing
  expert rows are fetched over PCIe and how many are computed by the CPU pool. The x16 share (0.55) was measured on
  a machine where the link was the cheap side; on an R9700 with idle CPU cores it is the pool: IQ3_S, 3 rotated
  pairs, PLE direct, **8K decode 86.1 -> 94.6 tok/s at 0.15 (+9.9%), 32K 67.2 -> 84.4 (+25.6%)**, 64K 69.1 -> 72.3
  (+4.7%), prompt speed unchanged. Under `python -m server` a short chat decodes 84.4 -> 93.2 (+10.4%). The CPU lane
  rounds a missing expert's FP32 rows differently from the GPU lane, so this changes bits: the first-token KL of 0.0
  against 0.55 is **0.0013 mean** (median 0.0011, max 0.0047, same top-1 in 12 of 12 prompts), below the engine's own
  implementation-noise scale. gfx12 native packs therefore **start** at 0.15 (`SLENDER_PCIE_FRAC_DEFAULT=old` restores
  0.55; an explicit `--pcie-frac` always wins); the CUDA and gfx11 parts keep their own measured values. This is the same
  class of finding as the pcie-frac default being wrong on the 3060 and P100 in the CUDA plan.
- **Not validated:** answer-quality benchmarks and contexts beyond 16K on the 9070 XT.

> **Measured on:** Radeon AI PRO R9700 32 GB and RX 9070 XT 16 GB (gfx1201), Ryzen 9 3900X, 47 GB RAM, Ubuntu 24.04
> (KVM/VFIO guest), system ROCm 7.14, no hipBLASLt table, engine 0.1.30, Coder IQ1_M, `--expert-cache auto --prefill auto
> --spec 4 --spec-min-p 0.5`, MTP, `--kv int8`, 32K context, 128 greedy tokens.

| Card | Expert cache | 4K prompt | 4K decode | 16K prompt | 16K decode |
| --- | --- | ---: | ---: | ---: | ---: |
| R9700 32 GB | 12,288 slots | 982 tok/s | 45.5 tok/s | 1,402 tok/s | 48.3 tok/s |
| RX 9070 XT 16 GB | 4,931 slots | 782 tok/s | 30.8 tok/s | 1,235 tok/s | 35.4 tok/s |

Later engines are faster; see [History](#history--older-measurements) for the R9700 gains from WMMA attention, fused
experts and the router kernel.

## Integrated GPUs (mini PCs)

On a Radeon that shares the computer's memory (Radeon 780M / 760M gfx1103, 890M / 880M gfx1150, Strix Halo gfx1151) the
matrix-core prompt set below is on by default on the Radeon 780M (gfx1103, Linux) and opt-in on the others, because it
changes bits and only the 780M was measured. The engine picks the set from the device's own "integrated" flag and the
architecture. A discrete card never gets it, and neither does a computer that also holds a discrete card beside the iGPU.
The engine prints one line at start-up that names what it set.

| Switch | What it does |
| --- | --- |
| `SLENDER_HIP_WMMA=1` | Prompt attention on the matrix cores (needs `--kv int8`) |
| `SLENDER_PF_GEMM=1` | The prompt's FP16 projections on the 128 x 256 WMMA GEMM |
| `SLENDER_PA_FAST=1` | Prompt attention with single FP16 q and p |
| `SLENDER_SELECT_WMMA=1` | The block scorer on the matrix cores |
| `SLENDER_HC_UPMIX=1` | The hyper-connection up projection with its epilogue |

`SLENDER_IGPU_PROMPT_SET=0` turns the whole set off, `=1` turns it on where it is not the default. Each switch keeps `=0` as its
off switch. `SLENDER_IGPU_DEFAULTS=0` turns the set off whatever else is set. The same code applies on Windows but was not
tested there. Strix Halo has separate speed switches ([HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#strix-halo-gfx1151)).

> **Measured on:** Radeon 780M (Ryzen 7 255), Q2_0, `--kv int8`, 4K prompt, engine version not recorded, one run each.

| Setting | Prompt | Decode |
| --- | ---: | ---: |
| None of the switches | 109.5 tok/s | 16.6 tok/s |
| First four | 214.7 tok/s (+96%) | 17-19 tok/s (noise) |
| All five | 233 tok/s (+111%) | same |

A repeat with 6 interleaved pairs gave prompt x1.60 at 1K and x2.03 at 4K, decode x0.999, identical greedy ids. The
switches round differently from the old path; on an R9700 with the same kernels the teacher-forced KL was 0.0003 to 0.0014.

**The 780M resets its GPU on some firmware.** On the current Ubuntu firmware (gc 11.0.1 MES) a GPU reset can follow when the
kernel evicts the process's GPU queues while a kernel with barriers runs ([RADEON_780M.md](RADEON_780M.md)). The prompt set does
not cause it. `SLENDER_ARENA_PIN_GIB=none` shortened the eviction time but did not stop the resets and cost 1-4% speed, so it
is not the default. A newer `linux-firmware` is the likely cure and is a host change.

## Community-validated cards

Run by their owners, not on the maintainers' machines. Setup accepts them like gfx1100 and gfx1201. A hipBLASLt table ships
for gfx1200; gfx1101 has none (make one with [Tuning table](#tuning-table) and compare the prompt speed).

> **Measured on:** the machine in each row, Coder IQ1_M, MTP, owner-calibrated tables.

| Card | Machine | Result |
| --- | --- | --- |
| gfx1101, RX 7800 XT 16 GB (#254) | Ryzen 9 5950X, 121 GiB RAM, hipBLASLt 1.4.1, engine 0.1.29, 64K context | Prompts 4K-9K at 898-953 tok/s, decode 38-44 tok/s |
| gfx1200, RX 9060 XT 16 GB (#256) | Ryzen 9 7950X, 64 GiB RAM, ROCm 7.2, hipBLASLt 1.2.2, engine 0.1.29 | 2,374-token prompt 540 tok/s, decode 27.1 tok/s; 65K prompt 748-753 tok/s; 130K prompt 725 tok/s; llama.cpp HIP on the same card: 20 tok/s decode, 450 prompt |
| gfx1102, RX 7600 XT 16 GB (#942) | i7-13700K, 64 GB, Swift IQ3_XXS, 146 requests up to 51K context | About 43 tok/s decode, 250-300 tok/s prompt; setup accepts it, unvalidated |

The shipped gfx1200 table (`gfx1200-hipblaslt-100202.txt`) against plain hipBLAS, engine 0.1.31, two runs each:

| Prompt | With table | Plain hipBLAS | Gain |
| --- | --- | --- | --- |
| 2,374 tokens | 597-599 tok/s | 396-398 tok/s | 1.50x |
| 65,045 tokens | 754-757 tok/s | 380 tok/s | 1.99x |
| 130,091 tokens | 719 tok/s | 363-370 tok/s | 1.98x |

## RDNA2 (`gfx1030`) & RX 6600 (`gfx1032`)

**RX 6600 / 6600M / 6600 XT (`gfx1032`)** and **RX 6800 / 6800 XT / 6900 XT / 6950 XT (`gfx1030`)** are **validated** targets in SlenderEngine (`gfx1031` RX 6700 XT is community-validated). All RDNA2 GPUs run wave32 with 64 KiB LDS per workgroup and native signed `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) + Wave 1–4 native RDNA HIP kernels — requiring **zero `libhipblaslt` dependencies** (`SLENDER_USE_HIPBLASLT=OFF` default).

### Linux vs Windows 11 (`gfx1032` RX 6600)

- **Linux ROCm:** Build with `-DCMAKE_HIP_ARCHITECTURES="gfx1032"` (or `"gfx1030;gfx1032"`). If your distro ROCm / rocBLAS stack does not recognize `gfx1032` natively, set `HSA_OVERRIDE_GFX_VERSION=10.3.0` on Linux (`ROCr`-only).
- **Windows 11 + AMD HIP SDK:** **Never set `HSA_OVERRIDE_GFX_VERSION`** (it is Linux ROCr-only). Build natively with `-DCMAKE_HIP_ARCHITECTURES="gfx1032"`. SlenderEngine automatically enables the 800 MiB WDDM compositor reserve (`SLENDER_WDDM_RESERVE_MIB` / `--vram-reserve-mib` overrides) and 4096-token TDR safety prefill cap on 8 GB Windows HIP cards, and bypasses Windows rocBLAS's weak `gfx1032` Tensile tables via our native RDNA2 HIP kernels.

### Wave 1–4 Native RDNA2/3/4 HIP Kernels & Auto 8 GB Profile

On RDNA2 (`gfx103x`), SlenderEngine automatically enables Wave 1–4 native HIP kernels and 8 GB VRAM reclaim optimizations out of the box (no manual flags required):

| Component / Switch | Default on `gfx103x` / `<=10.5 GiB` | What It Does (and Opt-Out) |
| --- | --- | --- |
| Native grouped decode MoE (`moe_decode_kq_hip.hip`) | **ON** | Wave32 DPP grouped decode MoE for K-quants & `IQ4_XS` (100% of Qwen4 layers). Opt-out: `SLENDER_HIP_NATIVE_MOE=0`. |
| Native fused grouped prefill MoE (`moe_prefill_kq_hip.hip`) | **ON** | Wave32 `sdot4` (RDNA2) & WMMA `iu8` (RDNA3/4) fused grouped prefill MoE. Opt-out: `SLENDER_HIP_NATIVE_PREFILL_MOE=0`. |
| Native QSA prompt attention (`qsa_attn_hip.hip`) | **ON** | Wave32 `sdot4` + `fdot2` + fused sigmoid gate on `gfx103x` (and WMMA `iu8` on `gfx11`/`gfx12`). Opt-out: `SLENDER_HIP_NATIVE_QSA=0`. |
| Native dense prefill GEMM (`dense_gemm_hip.hip`) | **ON** | 0-bank-conflict LDS `fdot2`/BF16->FP32 (10.4–11.1 TF/s exact FP32 on RX 6600M, bypassing slow rocBLAS generic paths). Opt-out: `SLENDER_HIP_NATIVE_GEMM=0`. |
| Native decode dense GEMV (`dense_gemv_hip.hip`) | **ON** | Wave32 decode dense GEMV (`Q8_0` `gdn_qkv` 3.98×, `sh_down` 2.43×, `lm_head` 206.8 GB/s = 92.3% peak GDDR6). Opt-out: `SLENDER_HIP_NATIVE_GEMV=0`. |
| Native Q8_0 Hyper-Connections (`hc_q8_hip.hip`) + auto `SLENDER_HC_Q8` | **ON** | Auto-enables `SLENDER_HC_Q8` on `gfx103x`, freeing `~335 MiB` VRAM (`+188` expert slots on 8 GB). Opt-out: `SLENDER_HIP_NATIVE_HC=0` / `SLENDER_HC_Q8=0`. |
| Auto `qsa_rope_on_host` + auto `--gdn-state bf16` | **ON (`<=10.5 GiB` HIP)** | Reclaims `+94 MiB` pre-cache (`+124 MiB` total on Qwen4 / `+154 MiB` on Flash-Next = `+48` VRAM slots on 8 GB). Opt-out: `SLENDER_ROPE_ON_HOST=0` / `--gdn-state f32`. |
| `SLENDER_Q8_PACKED=0` | **0 (`<=10 GB` VRAM)** | Avoids spending `~1.28 GiB` VRAM on packed Q8 copies so the 8 GB expert cache stays maximized (`SLENDER_GFX103_DEFAULTS=0` disables the RDNA2 speed table). |
| Native `--kv nvfp4` (alias `--kv fp4`) | Opt-in (`--kv nvfp4`) | Portable HIP NVFP4 KV cache (`-45%` KV VRAM vs `int8`, `kv_nvfp4_parity` 7/7 PASS on RX 6600M). |

> **Verified on RX 6600M 8 GB (`gfx1032`, Linux ROCm 6.4.1, 100% RAM-resident Qwen4-35B-A3B `UD-Q4_K_M`, 262K ctx, pure defaults, 0 `libhipblaslt` deps):**
> - **Prefill (`pp4096`):** **`946–954 tok/s`** (`953.6 tok/s`)
> - **Decode (6-core i5-10400 sim):** **`45.9–48.3 tok/s`** (`45.93 tok/s` avg `4×128`, `48.25 tok/s` peak; **`47.90 tok/s`** `pp4096_tg128`)
> - **8 GB VRAM expert cache:** **`1,757` VRAM expert slots** (up from `1,440` before Wave 3–4 VRAM reclaim)
> - **Parity:** 10/10 HIP CTests + `kv_nvfp4_parity` 7/7 PASS

### Legacy / Opt-In RDNA2 Switches (When Native GEMM Is Disabled)

When running older Flash-Next builds or if you opt out of native dense GEMM (`SLENDER_HIP_NATIVE_GEMM=0`), the legacy rocBLAS FP16 / SGEMM switches remain available:

| Switch | Effect |
| --- | --- |
| `SLENDER_HIP_PROMPT_F16=1` | Runs the 16-bit prompt GEMMs FP16 in and out (no longer needed when native `dense_gemm_hip.hip` is active). `SLENDER_F16_RANGE=1` prints, per prompt, the largest value that entered or left FP16; `SLENDER_DBG_NAN=1` counts non-finite FP16 outputs. |
| `SLENDER_RDNA2_SGEMM=1` | Widens both GEMM inputs to FP32 (exact) and runs SGEMM, no 65504 limit. `=all` forces it on any AMD card. |
| `SLENDER_ROCBLAS_TUNING=<file or dir>` | A rocBLAS solution table for the FP16 route. See [rocBLAS table](#rocblas-table-gfx103x). |
| `SLENDER_SELECT_SIMT=1` | QSA block scores on the FP32 tiled scorer instead of the warp kernel; helps long prompts (128K: +7.4%). |
| `SLENDER_HC_PERSIST=1` | The verifier's hyper-connection read as one persistent kernel (HIP, wave32). Opt-in for measurement on gfx103x. |
| `SLENDER_FILE_CACHE_OLD_RULE` | gfx906 keeps the old file-tier cache rule; `=1` forces it on any Linux build, `=0` the current one |

On a 16 GB card keep the defaults for `--pcie-frac` and `--adapt-every`; the 7900 XTX values in
[AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md) cost 8.6 and 13.6 tok/s on an RX 6900 XT.

> **Measured on:** RX 6900 XT 16 GB (gfx1030), i7-13700KF, 63 GB RAM, NixOS, ROCm 7.2.3, engine 0.1.30, Swift 1.5 IQ3_XXS,
> `--context 131072 --kv-resident 32768 --adapt-every 1 --vram-reserve-mib 1024`, 15 CPU pool workers (one per physical
> core except the host thread).

| Workload | Result |
| --- | --- |
| Decode, 200 greedy tokens | 38-42 tok/s (8 workers: 36; 24 workers: 27) |
| Prefill, 2,000-token prompt | 246 tok/s |
| Prefill, auto 8,192-token chunk (8K and 16K prompts) | 330-339 tok/s |
| Decode after a 16K prefill | 45.5 tok/s |

The 16 GB card holds 6,310 expert slots at 16K context and 5,247 at 131,072.

Other gfx103x and RDNA2-adjacent cards (community reports):

| Card | Report |
| --- | --- |
| gfx1031, RX 6700 XT 12 GB (#524, #1027) | Setup knows it (`gfx103X-all` wheels, unvalidated). IQ2_XS on ROCm 7.2.4: decode 30-32 tok/s, prompt about 300 tok/s, 6 of 6 needles. The default list of `build_windows.bat` includes it. |
| RX 6800M 12 GB, Windows, self-built (#915, #1078) | Q2_0: decode 9-27 tok/s, prompt 50-114 tok/s; experts stream from disk with 31 GB RAM |
| gfx1032, RX 6600 / 6600M / 6600 XT | **Validated primary card** (Linux ROCm & Windows 11 WDDM — see Wave 1–4 section above: `946–954 tok/s` `pp4096`, `45.9–48.3 tok/s` decode, `1,757` VRAM slots on RX 6600M 8 GB). Also works as a helper expert GPU ([SECOND_GPU.md](SECOND_GPU.md)). |
| gfx1150, Radeon 890M (#1217) | Builds and runs as an unvalidated target. MINISFORUM N5 PRO, 96 GB, TheRock ROCm 7.14.1, IQ3_XXS: decode 15-19 tok/s, prompts 125-130 tok/s on plain hipBLAS and 1.5-1.7x faster with `gfx1150-hipblaslt-100401.txt`. Setup does not install for it: build with `-DCMAKE_HIP_ARCHITECTURES=gfx1150` and point `SLENDER_HIPBLASLT_TUNING` at the table. [Report](../bench/results/2026-10-07-community-gfx1150/README.md). |
| gfx1152, Radeon 860M / 840M (#1625) | Builds with a warning; portable kernels; no report; setup does not install for it |

On Windows, setup's ready-made engine runs an RX 6800 beside a 780M iGPU (HIP numbers the RX 6800 as 1).

## gfx906 (Instinct MI50 / MI60, Radeon VII): wave64, built from source

gfx906 is wave64 and has no WMMA and no packed byte arithmetic, so the wave32 backend refuses it. A separate opt-in build
compiles the CUDA sources as HIP through a small compat layer (`include/slender/platform/hip_compat/`), with a CUDA warp mapped
to a logical half of the 64-lane wavefront. Build by hand with `cmake` (below) and run `python -m server --bin-dir build-906` as
on any other card.

The gfx906 build is community-tested: the maintainers have no gfx906 card, and the engine here is checked to compile for
gfx906 and nothing more. The attention switches `SLENDER_GFX906_ATTN_QUERY_SWIZZLE=1` and `SLENDER_GFX906_ATTN_REDUCE12=1` are
off by default and compiled only into this build. A wave32 card seen by this build is refused at start. The Qwen3.6 family
is not part of this build; `slender --families` lists what the binary runs. Please report how it runs on your card.

**ROCm.** AMD's current ROCm releases no longer ship gfx906 libraries. The build used HIP 7.14 from the community image
[`mixa3607/rocm-gfx906:7.14-complete`](https://hub.docker.com/r/mixa3607/rocm-gfx906) (rocBLAS/hipBLAS with gfx906 kernels)
on the kernel's amdgpu driver. hipBLASLt is not used.

```sh
# inside the image, with this checkout at /src and llama.cpp at the pinned commit in third_party/llama.cpp
apt-get update && apt-get install -y cmake ninja-build git python3 build-essential
cmake -S . -B build-906 -G Ninja -DSLENDER_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSLENDER_GGML_DIR=/src/third_party/llama.cpp \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
ninja -C build-906 slender
```

`SLENDER_HIP_GFX906` turns on the CUDA targets and refuses `SLENDER_ENABLE_HIP` (one HIP build at a time). Run the container with
`--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --ulimit memlock=-1`; on some boards
`HSA_OVERRIDE_GFX_VERSION=9.0.6` is needed for the runtime to accept the card.

**What differs from the CUDA build** (each A/B switch restores the CUDA layout, and was checked bitwise against it):

| | gfx906 | Switch |
| --- | --- | --- |
| Grouped native experts | Mode 7: signs as `dp4a(g ^ m, u) - dp4a(m, u)`, grids and activations in LDS. IQ formats only (K-quant / Q5_1 / Q8_0 experts take the CUDA layout). | `SLENDER_EXP_MODE=2` |
| MMVQ | One wavefront per row, 64-lane butterfly, no LDS | `SLENDER_MMVQ_WAVE=0` |
| Router top-10 | One wavefront, register argmax | none |
| Verify-window routing | The window's tokens in one multi-column BF16 projection and one top-k | `SLENDER_ROUTE_PER_TOKEN=1` |
| Hyper-connection read | Norm loads in flight, 8 lanes per row for `up` | `SLENDER_GR_FAST=0` |
| `gr_down_multi`, opt-in | Split along K, about 3% per window; sums in another order | `SLENDER_GR_SPLIT=1` |
| IQ4 table lookup | llama.cpp's `v_perm_b32` sequence | none |
| QSA prompt attention | The FP32 kernel | none |

**Two cards: try `--pipeline-windows 2` (off by default on gfx906).** The first card starts the next verify window while the
second still verifies this one ([MULTI_GPU.md](MULTI_GPU.md)). Add `--trim-stage-weights` with the explicit `--layer-split`.
In the config: `"args": [ ..., "--pipeline-windows", "2", "--trim-stage-weights" ]`. `--pipeline-windows 0` is the plain loop.
`--batch` did not help a single interactive user. Nobody has compared the tokens against the serial loop on gfx906.

> **Measured on:** 2x Instinct MI50 16 GB, Ryzen 7 5700X, 64 GB DDR4-3600, ROCm 7.14 (community image), engine 0.1.43.1,
> original IQ3_XXS, 131,072 context, `--layer-split 27 --spec 3 --kv int8 --kv-resident 32768`, median of 7 runs, 1.6K-token
> prompt, 128 greedy tokens (#3173). One machine, one model.

| Setting | Decode | Prompt |
| --- | ---: | ---: |
| Without pipelining | 49.2 tok/s | 353 tok/s |
| `--pipeline-windows 2` | 66.9 tok/s (+36%) | 353 tok/s |
| plus `--trim-stage-weights` | +2% | 371 tok/s |

Not done on gfx906: setup detection and automatic build, Windows, images (`--vision`), MI60 and Radeon VII (same ISA, not run),
a single-card run. Other measurements are under [History](#history--older-measurements).

## Tuning table

A hipBLASLt table holds solution ids that are valid only for one GPU architecture and one hipBLASLt version, so it is calibrated
on the card with the ROCm the engine runs with. To calibrate the shipped gfx1100 table's rows for another card or version (a
few minutes):

```sh
cmake --build build-hip --target tune_hipblaslt
CASES=$(awk 'NR>2 {printf " --case %s,%s,%s,%s,%s", $1, $5, $2, $3, $4}' tools/hip/gfx1100-hipblaslt-100200.txt)
./build-hip/tune_hipblaslt $CASES --tuning-out table.txt
```

The file's second line names the architecture and version (`SLENDER_HIPBLASLT_TUNING_V1 gfx1201 100401`). Save it as
`tools/hip/<arch>-hipblaslt-<version>.txt` for setup, or point `SLENDER_HIPBLASLT_TUNING` at it. Compare the prompt speed with and
without it before keeping it. Place matching tables in a `tuning/` folder next to your built binary (or point `SLENDER_HIPBLASLT_TUNING` at the file directly). `SLENDER_HIPBLASLT_VERBOSE=1` reports
fallbacks; look for `fallbacks=0`. The test `hip_prefill_hipblaslt_gemm` is a smoke test (it checks 2 rows), and it does not
prove that every solution id is valid.

Tables in `tools/hip`:

| File | Card, calibrated with | Notes |
| --- | --- | --- |
| `gfx1100-hipblaslt-100100.txt`, `-100200.txt`, `-100202.txt` | RX 7900 XTX | 100202 is for system ROCm 7.2.4 |
| `gfx1100-hipblaslt-100401.txt` | RX 7900 XTX, ROCm 10.0.0 | 43 rows; setup uses it only with hipBLASLt 1.4.1 |
| `gfx1100-hipblaslt-100500.txt` | RX 7900 XTX, ROCm 10.2.0a20261003 nightly | 32 rows |
| `gfx1201-hipblaslt-100202.txt` | R9700, for hipBLASLt 1.2.2 | 24 of the gfx1100 table's 26 shapes |
| `gfx1201-hipblaslt-100500.txt` | R9700, ROCm 10.2.0a20260914 (`gfx120X-all` nightly) | 32 rows. The engine can check only the version number, so recalibrate for a different 1.5.0 build. |
| `gfx1200-hipblaslt-100202.txt` | RX 9060 XT | See [Community-validated cards](#community-validated-cards) |
| `gfx1151-hipblaslt-100400.txt`, `-100401.txt`, `-100500.txt` | Radeon 8060S (Strix Halo) | 100400 is for the 7.14.0a wheels setup installs; 90 rows. Used by default on Strix Halo. |
| `gfx1150-hipblaslt-100401.txt`, `-100500.txt` | Radeon 890M | Setup does not use it; point `SLENDER_HIPBLASLT_TUNING` at it |
| `gfx1103-hipblaslt-100401.txt` | Radeon 780M | 143 rows. Setup installs for gfx1103 only with `SLENDER_EXPERIMENTAL_GFX1103=1`. [Report](../bench/results/2026-10-12-community-gfx1103/README.md). |

> **Measured on:** the card in each row, fresh prompts, decode unchanged unless stated; plain hipBLAS against the table.

| Table | Card, workload | Prompt speed |
| --- | --- | --- |
| `gfx1100-hipblaslt-100401.txt` | RX 7900 XTX, Swift 1.5 IQ3_XXS, 262144 ctx, hipBLASLt 1.4.1, medians of 3 | 1.7K tokens 682 -> 1,038 tok/s; 6.5K tokens 857 -> 1,524 tok/s |
| 43-row revision | RX 7900 XTX, Qwen3.8-Flash-Next GSQ-RCO IQ2_XS, 3,151-token prompt | 711 -> 938 tok/s (+31.9%) |
| `gfx1100-hipblaslt-100500.txt` | RX 7900 XTX, engine 0.1.38 lineage | 131,071-token prompt 926 -> 1,687 tok/s |
| `gfx1201-hipblaslt-100202.txt` | R9700, full IQ3_XXS, `--kv int8 --kv-resident 32768` | 32K prompt 638 -> 1,177 tok/s; 7K prompt 656 -> 1,164 tok/s |
| `gfx1201-hipblaslt-100500.txt` | One R9700, 4,210-token prompts | 1,531 -> 1,590 tok/s (+3.9%) |
| `gfx1151-hipblaslt-100400.txt` | Strix Halo | 3.1x to 14.1x faster per GEMM (median 6.2x); whole-model prompt speed not measured |
| `gfx1103-hipblaslt-100401.txt` | Radeon 780M, Q2_0, 4K prompt, 32K context, MTP | 90 -> 187 tok/s; 277 with the WMMA opt-ins |

Tuning on the R9700 with hipBLASLt 1.2.0 or 1.4.1 gave 0 to 3% end to end (within noise), so no table ships for those and
Linux `rx9070` uses plain hipBLAS. A 1.2.0 table is not bit-identical: first-token KL 0.0157 mean against plain over 24
prompts, top-1 the same 24 of 24.

When you calibrate, time a heavy case first: the first case of a fresh `tune_hipblaslt` process times its baseline while the
clocks are still ramping. The first fresh prompt after a model loads is also not a measurement.

### rocBLAS table (gfx103x)

On RDNA2 the prompt GEMMs run through rocBLAS in FP16, and hipBLASLt has no gfx1030 kernels. The rocBLAS table does for
rocBLAS what the table above does for hipBLASLt. A table is valid for one architecture and one rocBLAS build (the full
version string, tweak hash included), so calibrate it on the card with the rocBLAS the engine loads (`/opt/rocm/lib` is
rocBLAS 5.6.0.8d1ae90e on ROCm 10.0.0):

```sh
cmake --build build-hip --target tune_rocblas
LD_LIBRARY_PATH=/opt/rocm/lib ./build-hip/tune_rocblas --tuning-out table.txt   # 14 shapes x 8 token buckets, about 5 min
```

The tool times rocBLAS's default kernel and every solution the library lists for each shape at T = 256 ... 8192 (`--case
T,N,K,ldy` adds a shape, `--tokens` changes the buckets), checks the fastest against the default's output, and writes one row
per shape and bucket: the winning solution where it beats the default by `--min-gain` (1.05), `default` otherwise. The header
names the architecture and version (`SLENDER_ROCBLAS_TUNING_V1 gfx1030 5.6.0.8d1ae90e`). Save it as
`tools/hip/<arch>-rocblas-<version>.txt` (trailing dots dropped) for setup, or point `SLENDER_ROCBLAS_TUNING` at the file.
`SLENDER_ROCBLAS_VERBOSE=1` prints the solution picked per shape and a `tuned_launches=... fallbacks=...` summary at exit. A
solution rocBLAS refuses at run time falls back to the default kernel for that call, and after three refusals for good.
`hip_prefill_rocblas_gemm` (with `SLENDER_ROCBLAS_TUNING` set) is the smoke test.

Shipped: `gfx1030-rocblas-5.6.0.8d1ae90e.txt` (ROCm 10.0.0, the `/opt/rocm` setup installs on Ubuntu), measured on an RX 6900 XT.
Other gfx1030 cards run it too, but a table calibrated for them may pick differently; `tune_rocblas` makes one in about 5
minutes. Data: [2026-10-05-rdna2-rocblas-table](../bench/results/2026-10-05-rdna2-rocblas-table/README.md).

### Community-made AMD changes (`SLENDER_AMD_COMMUNITY_TUNING`, on by default)

Four changes were made and measured by contributors on cards we do not have (no gfx1010 and no gfx1030 here). They are on by default
under one switch, `SLENDER_AMD_COMMUNITY_TUNING`, and each one applies only to the card or the exact library build it was made for. `SLENDER_AMD_COMMUNITY_TUNING=0` turns the tables and the selector default off. On a gfx1010 or gfx103x card the engine prints one line saying what is active. If one of them hurts on your card, set the switch to 0 and
tell us. The numbers below are the contributors', not ours.

| Change | Applies to | Contributor's numbers (theirs, not reproduced here) |
| --- | --- | --- |
| Integer dot product through the SDWA byte-select sequence, as gfx1012 already had (#4855, Keoian) | gfx1010 only (RX 5700 / 5700 XT), device code | 2x RX 5700 XT, Qwen3.8-Flash-Next Q2_0, decode 22.38 -> 28.77 tok/s (12 of 12 pairs faster), identical greedy text in 6 of 6 fixed-placement runs |
| `gfx1030-rocblas-5.4.0.ad84daa81c.txt` (#3343, elightcap) | gfx1030, the rocBLAS build `5.4.0.ad84daa81c` (TheRock `gfx103X-all` 7.13.0a20260515 wheels) | RX 6900 XT, UD-Q4_K_XL, `SLENDER_HIP_PROMPT_F16=1`: 268-395-token follow-up on a cached conversation 1,851 -> 1,635 ms (median), fresh 745-1,569 tokens -3.3%, fresh 4,859-6,690 tokens -1.0% |
| `gfx1030-rocblas-5.2.0.dabb6df2b98-dirty.txt` (#3924, schmittcn) | gfx1030, the rocBLAS build `5.2.0.dabb6df2b98-dirty` (Arch Linux ROCm 7.2.4) | RX 6900 XT, Coder IQ1_M, GPU timeline of prompts below 1,152 tokens 12-18% shorter, 1.3K-1.5K tokens 2-4%, 11K-12K tokens 4-9%; 11 of 12 answers identical (one differs by FP16 rounding of a different kernel) |
| `SLENDER_SELECT_SIMT=2` (the simt2 QSA block scorer) as the default (#3073, Vop3p) | gfx103x (RX 6000) only; any `SLENDER_SELECT_SIMT` value you set wins, `=0` keeps the warp kernel | 2x RX 6900 XT, IQ3_S, prompt time -1.35% at 31K and -6.53% at 119K tokens (10 of 10 interleaved cold-start pairs each); another summation order than the warp kernel, so values change in the last bits (their KL against a double-precision reference 0.0220, against main 0.0256) |

What the exact-build rule leaves out: a table loads only when the architecture and the full rocBLAS version string of the running library match the table's header.
So these two tables do nothing on a gfx1031 / gfx1032 / other card, on AMD's own Ubuntu ROCm 7.2.4 packages (they report `5.2.0.dabb6df2b9`), on a later TheRock nightly, on
Windows, or on any other rocBLAS build; the engine then logs that the table was refused and rocBLAS's default kernels run. Different GEMM solutions round FP16 differently, so answers can differ in the last bits. The tables need
`SLENDER_HIP_PROMPT_F16=1` and `SLENDER_ROCBLAS_TUNING` (setup sets the latter to `tools/hip` on gfx103x); an engine package that does not carry `tools/hip` has no table to load.

The dot product change is device code, so the environment variable cannot undo it on a build that has it: build with `-DSLENDER_AMD_COMMUNITY_TUNING=OFF` to compile the portable loop for gfx1010
again (`-DSLENDER_GFX1012_PORTABLE_DOT=ON` does the same, for gfx1010 and gfx1012). Other architectures compile the same code either way.

## Strix Halo: 8-bit hyper-connection weights (default on gfx1151)

On Strix Halo (gfx1151) and gfx12 the hyper-connection down and up projections are read as Q8_0 by default (quantized at load
from the pack, or the GGUF's own Q8_0), which halves the 13.3 MB each read moves. Decode is about 9% faster on Strix Halo
(+7.9% to +10.7% across json, code, tool call, chat and agent prompts). `SLENDER_HC_Q8=0` restores the bf16 read. It is not
bit-identical to the bf16 read: a greedy answer can pick another token at a near tie and go its own way.

> **Measured on:** RTX A4000, IQ3_XXS, quant-quality yardstick (teacher forced, 5 texts of 1,000 tokens, reference = bf16
> read), 2026-10-22. The Q8_0 weights are the same bytes on every card.

| Text | Top-1 same | KL |
| --- | ---: | ---: |
| Code | 97.9% | 0.0077 |
| Documents | 93.5% | 0.0229 |
| English | 94.7% | 0.0107 |
| Other languages | 98.0% | 0.0060 |
| Agent transcript | 93.0% | 0.0779 |
| All 4,995 positions | 95.4% | 0.0251 |

For scale, bf16 on both sides with only the experts computed on the CPU instead of the GPU (a rounding-only difference the
engine takes whenever an expert is not resident) gives KL 0.0228 over all positions with top-1 95.4%. The 8-bit read is at
that level.

### Strix Halo: Qwen4-35B-A3B `Q8_0` opt-in prompt path (gfx1151)

For a single-arch Strix Halo build (`-DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151`),
`cmake/hip_backend.cmake` sets `SLENDER_TK_T=512` so `qsa_select` avoids the 1,024-thread dispatch limit on `gfx1151` while
keeping multi-arch RDNA2/3/4 + `gfx1151` builds at `SLENDER_TK_T=1024`.

Qwen4-35B-A3B (`2048 x 512` `Q8_0` / `Q8_0` experts) supports an opt-in WMMA prompt path on `gfx1151` via
`native_f16_kernel` (`SLENDER_PF_FUSED=1 SLENDER_PF_F16=1`) and narrow BF16 GEMMs (`SLENDER_PF_BF16_SMALL=1`, also accepted as
`SLENDER_PF_BF16_SMALL=1`).

> **Measured on:** Ryzen AI Max+ Strix Halo (`gfx1151`, Radeon 8060S, 124 GB UMA), Linux, ROCm 7.14, Qwen4-35B-A3B `Q8_0` (PR #7).

| Prompt path configuration | Prefill throughput |
| --- | ---: |
| Default (no opt-in prompt switches) | 622–645 tok/s |
| `SLENDER_IGPU_PROMPT_SET=1 SLENDER_PF_FUSED=1 SLENDER_PF_F16=1 SLENDER_PF_HCDOWN=1` | 2,256–2,324 tok/s |
| Above + `SLENDER_PF_BF16_SMALL=1` (or `SLENDER_PF_BF16_SMALL=1`) | **2,318 tok/s @ 4.2K / 2,389–2,398 tok/s @ 19.8K** |

See [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#strix-halo-gfx1151) for the copy-paste build and launch recipe.

## History / older measurements

Dated results from earlier engines. They show how the numbers moved and are not instructions. Narrative from the original
write-ups (method notes, bug hunts, per-run logs) was dropped; the numbers and their labels are kept.

**RDNA4 (gfx1201), R9700 (Q2_0 32 GB unless stated), Linux, ROCm 7.14, interleaved starts.**

| Change | Engine | Result |
| --- | --- | --- |
| Packed byte ops (`__byte_perm` as one `v_perm_b32`, #262) | 0.1.31 | R9700 decode +15% (46.0 -> 53.0 tok/s, 4K prompt); 9070 XT +5-7% |
| Router kernel without serial FP64 sum | 0.1.32 | R9700 decode 62.4 -> 70.0 tok/s; a user's A/B with TheRock 7.10 and an i5-12600K: +1-4% inside 12-20% spread (#432) |
| WMMA prompt attention (Coder IQ1_M) | 0.1.32 | R9700 prompts 4K 1,784 -> 2,427, 16K 1,797 -> 2,700 tok/s; a user on TheRock 7.10: +29-34% (#432). Kernel 7.2-7.5x the portable one |
| WMMA prompt attention (IQ3_S, 431072 ctx, gfx1201 hipBLASLt 1.4.1 table) | 0.1.40 | 8,830-token prompt 1,571 -> 2,064 tok/s (+31.4%); 4,210 tokens 1,699 -> 1,990 (+17.1%); decode 89.8 -> 86.9 (unchanged) |
| WMMA gfx12 default (Q2_0) | not recorded | 20K prompt x1.46 (`=1`) / x1.54 (`auto`); 4K x1.33 / x1.34; quality: KL 0.0003 (6,024 positions), HumanEval 157/164 (default 156) |
| Fused int8 prompt experts (`SLENDER_PF_FUSED=1`, Coder IQ1_M, ROCm 7.14) | 0.1.42 | 4K prompt 1,612 -> 1,353 ms (+19.1%), 16K +8.4%, 32K +8.5%. First-token KL vs MMQ: IQ3_S 0.00284 vs 0.00332, IQ3_XXS 0.00388 vs 0.00340 (pooled 24 prompts) |
| Fused experts for Q2_0 gate/up | not recorded | One layer, 2,048 tokens: MMQ 24.5 ms, fused 4.4 ms. Prompt 4K +16.7%, 20K +19.0%; KL vs MMQ 0.0004 |
| Both defaults together (Q2_0 32 GB) | not recorded | 4K 1,151 -> 2,286 tok/s, 20K 1,384 -> 2,751; IQ3_XXS 20K 1,576 -> 1,997 |
| Queue priming at start (Linux) | 0.2.1 | About half of fresh Linux starts read prompts 10-23% slower (4K 1,980 vs 2,290 tok/s, p620); queue priming at start fixed it, answers identical |
| Layer split R9700 + 9070 XT (4K / 16K prompt, decode) | 0.1.30 | R9700 alone 1,794 / 1,804 tok/s, 51-52 decode; split 1,384 / 1,906, 42-43; 9070 XT alone 1,016 / 1,519, 38-40 |
| Layer split with experts streamed (R9700 cache 1,500, 16K prompt) | 0.1.31 | Split 1,803 tok/s against 1,287 |
| `split_skip_if_fits` (R9700 first) | 0.1.31 | 4K prompts 1,776 tok/s (split: 1,244), decode about 60 tok/s (split: about 51) |
| Pictures on the R9700 | not recorded | `slender-vision-hip`: 57 ms for a 260-token picture, 0.40 s for 972 tokens, against 3.13 s and 14.1 s on an EPYC CPU reader; cosine 0.99985. A 780M with a gfx1103 reader: 0.40 s against 2.42 s |
| Windows RX 9070 XT (#325), engine 0.1.34 | 0.1.34 | Coder IQ1_M at 32K: 29.2 tok/s decode, about 181 tok/s prefill, correct answers; ctest 42 of 46 |
| Top-k selection, R9700 | 0.1.45 | 256-query selection 0.29 -> 0.21 ms at 98K, 1.16 -> 0.49 ms at 262K, 22.0 -> 0.93 ms at 524K |

**Packages and tables.**

| Result | Where |
| --- | --- |
| R9700 and Linux `rx9070`: a 1.2.0 table read 4K prompts 2,302 vs 2,119 tok/s and 20K 2,671 vs 2,507, decode 91.2 vs 93.2 (-2.1%), mixed by start mode (0.2.1, package 0.1.45.3, Q2_0) | Not shipped |
| Strix Halo: prompts 251 -> 529 tok/s (2.11x) with the table (community A/B) | Default on gfx1151 |
| R9700, own table with hipBLASLt 1.4.1, IQ3_S 431072 ctx: 8,830-token prompts 1,606 -> 1,613 tok/s (+0.5%), decode 87.1 -> 85.1 (0.1.40) | Kept local, not shipped |
| RX 6800 (Windows, #380 #377): `--expert-cache auto` filled the card past what Windows keeps, decode fell 41 -> 30 tok/s; fixed by the video-memory budget (0.1.37) | Fixed |

**Shared-expert stream, measured by platform.** 2x RX 6900 XT Linux (#1272): turning it off costs 5-13% decode (one card 47.5 /
46.9 / 48.3 -> 50.5 / 48.5 / 51.3 tok/s with it on). RX 6800 Windows (#816): on was 12-22% slower. 4x R9700: fork off was 13-45%
faster.

**Draft side stream, RX 6800 Windows (`SLENDER_HIP_PROMPT_F16=1`, IQ3_XXS, two runs each).** A 7.9K-token prompt read 798-808
tok/s with the stream and 584-596 without; 30.4K tokens 855-863 against 553-600. Decode unchanged.

**Lend coverage, RX 7900 XTX (gfx1100), v0.1.40.2, 50 GB RAM, 74K prompt (#1389).** 6201 of 6201 slots covered: `wait copy` 0.2%,
2,583 tok/s. 5093 of 6202: 36.8%, 1,810 tok/s. Same reporter's other levers: `SLENDER_PF_FUSED=1 SLENDER_PF_GEMM=1
SLENDER_PF_SWITCH_MIN_T=4096` 925 -> 1,092 tok/s; `--resident-experts` 1,092 -> 2,503 tok/s; `--prefill auto:32768` +23% at 74K.

**RDNA2, other measurements.**

| Workload | Result |
| --- | --- |
| `SLENDER_HIP_PROMPT_F16=1`, 2x RX 6900 XT, GSQ-RCO IQ3_S, engine 0.1.39 | 9.4K / 34.7K / 105.8K prompts 744 / 915 / 926 tok/s instead of 439 / 466 / 461; decode unchanged |
| `SLENDER_RDNA2_SGEMM=1`, RX 6800 over OCuLink, Ryzen 7 8845HS, Windows 11, Coder IQ1_M, 12K prompts, engine 0.1.39 | Prompt 312 -> 452 tok/s; GPU timeline 37.2 -> 25.5 s; decode 29-34 vs 29-35 tok/s; same session: native 310, SGEMM 439, FP16 494 tok/s |
| rocBLAS table, 2x RX 6900 XT, 799-token prompt | GPU time 3,329 -> 2,985 ms; 8,874 tokens 11,978 -> 11,459 ms; 1,108 tokens unchanged (bounded by expert PCIe transfer) |
| `SLENDER_SELECT_SIMT=1`, 2x RX 6900 XT, IQ3_S, 0.1.40.3 | 128K prompt 1,735 -> 1,861 tok/s (+7.4%); 32K +0.8%. `qsa_select_bench`, 256 queries: 2.69 -> 0.587 ms at 128K |
| `SLENDER_HC_PERSIST=1`, 2x RX 6900 XT, ROCm 10.0 | Read 1.35-2.10x; -4.2% / -2.8% ms per verify window at 4K / 32K |
| Draft side stream, RX 6800 Windows | See above |
| `SLENDER_PF_PAD`/`SLENDER_PF_GEMM` on RX 9070 (gfx1201), ROCm 7.2.4, Coder IQ1_M | 4K prompt 1,247 vs 1,243 tok/s, 8K 1,330 vs 1,321 (noise); an earlier crash with padded GEMMs on RDNA4 was fixed in 0.1.46 |

**Package checks (0.2.1 to 0.2.3).** Initial package checks (build, link, `package_engine.py --verify`, GPU code listing,
`slender --version` in a clean environment, feed selection by architecture) passed without an RX 7000 or Strix Halo card.
Later evidence: [release 0.2.3](release-notes-0.2.3.md) records Windows Strix Halo inference with engine 0.1.48. An RX 7900 XTX
on Windows 11 ran the 0.1.40 Windows engine ([report #1173](../bench/results/2026-10-06-community-rx-7900-xtx/README.md));
other RX 7900 owners ran Linux builds ([COMMUNITY.md](../bench/results/COMMUNITY.md)).

**Original backend validation (PR #94, engine 0.1.20, RX 7900 XTX, Ryzen 9 7950X3D, 64 GiB, ROCm 7.1).** 25 registered tests
passed on 2026-09-29. A real GSQ-RCO IQ3_XXS server smoke with mmap, expert profile, automatic cache and MTP passed four
requests; the cache held 11,142 experts (18.08 GiB). Short checks, not a benchmark. Current evidence:
[AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md).

**MI50 (gfx906), port this build was cut from (builds on 0.1.30 / 0.1.33).** 2x MI50 16 GB (85 W each), Xeon E5-2666 v3, 32 GB,
Coder IQ1_M, 131,072 context, `--kv int8 --kv-resident 32768 --layer-split 27 --prefill 4096`, MTP `--spec 4 --spec-min-p 0.5`:
all 12,288 experts in VRAM; a 17,043-token agent prompt read in 43.5 s (392 tok/s), decode 57.7-59.3 tok/s; 407 requests, 202,940
tokens in a load test without stalls. llama.cpp (3cf0325, ROCm) on the same machine: 26.9 tok/s `tg128`.

**Community gfx1150 (890M).** Prompts 3.6K tokens 124 -> 216 tok/s and 7K 130 -> 226 tok/s with the table, decode unchanged.

**gfx1151 table (100400).** `hip_prefill_hipblaslt_gemm` passes (`launches=4 fallbacks=0`); HIP ctest 61 of 62.
