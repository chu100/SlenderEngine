# Troubleshooting

> [!NOTE]
> **SlenderEngine quick troubleshooting:** See [README.md](../README.md#troubleshooting) for the most common SlenderEngine build (`cmake --preset`), `tools/slender_setup.py`, `python -m server` (port `8080`), DFlash2, Qwen4, and Qwen3.6 `--kv-ram` fixes. Run `slenderengine --help-env` for canonical `SLENDER_*` environment variables (`SLENDER_*` names remain accepted as backwards-compatible aliases), and inspect the always-visible 1-line `slenderengine: auto: ...` startup summary (or add `--verbose` / `SLENDER_VERBOSE=1`) for diagnostics.

The entries below cover lower-level engine, memory, driver, and legacy upstream Slender issues. Detailed engine errors are also in [DETAILS.md](DETAILS.md#troubleshooting).

**Quick check.** Run these and keep the output for a bug report:

```sh
slenderengine --families
slenderengine --help-env
curl -fsS http://127.0.0.1:8080/v1/status
```

## Build, Setup & Server Startup

**I cannot find legacy `START-HERE.bat`, `SETUP.bat`, `setup.sh`, `setup.py`, or `slender launch`.**
Those belonged to legacy upstream `Niko1221/Strata`. In **SlenderEngine**, build from source with CMake presets (`cmake --preset cuda-native && cmake --build --preset cuda-native --target slender`), generate configs/launchers with `python3 tools/slender_setup.py`, and launch the Web UI + HTTP API with `python -m server -m <model.gguf> --port 8080` (see [README.md](../README.md#quick-start) and [SERVING_AND_WEBUI.md](SERVING_AND_WEBUI.md)).

**Where are the `slenderengine-split-*` binaries?**
You no longer need separate `-split-*` executables on CUDA (Linux or Windows MSVC + WDDM): multi-GPU TP2/TP4 is embedded directly into the single unified `slenderengine` / `slenderengine.exe` binary by default (`SLENDER_BUILD_SPLIT=ON`, `SLENDER_BUILD_SPLIT_EMBEDDED=ON`). Pass `--tp 2`, `--tp 4`, or `--tp auto` straight to `slenderengine` or `python -m server`. Only pass `-DSLENDER_BUILD_SPLIT_STANDALONE=ON` if you specifically want legacy standalone `slenderengine-split-*` binaries.

**Windows multi-GPU TP (`--tp 2` / `--tp 4`) under WDDM: stream memop error or hang.**
By default `FNX_CUDA_MEMOP=auto` probes WDDM driver support at startup and switches automatically to the bit-exact kernel `write_u32`/`wait_u32` synchronization fallback (with WDDM `cudaStreamQuery` flushes). If you are debugging a driver issue, set `FNX_CUDA_MEMOP=kernel` explicitly to force the kernel fallback or `FNX_CUDA_MEMOP=native` to test native driver memops.

**Standard `llama.cpp` mixed `gate != up` GGUFs (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ3_M`, e.g. `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`).**
These are fully supported out of the box on both single-GPU and multi-GPU TP. For single-GPU packs, run `python3 tools/iq_pack.py --gguf <shard1.gguf> --out <pack_dir> --compat-bf16` (preserves 100% zero-copy GGUF expert streaming).

**Windows 32 GB RAM with `--max-context 524288`, explicit `--vram-reserve-mib`, or `SLENDER_BG_COMPLEMENT`.**
- On `<= 40 GiB` RAM hosts at `--max-context 524288`, upfront uncommitted lazy-KV deduction is automatically capped (`min(2 GiB, 12% RAM)`), reclaiming `+3.14 GiB` of resident-expert / pin headroom. When partial `--resident-experts` leaves cold experts on disk, `SLENDER_RAM_ADAPT=4` and `SLENDER_DIRECT_AHEAD=2` turn on automatically (explicit env values override).
- An explicit `--vram-reserve-mib N` is honored directly without stacking a hidden `256 MiB` late-alloc margin on top. On Windows, if the DXGI local VRAM budget clamps CUDA/NVML free VRAM by `> 512 MiB`, SlenderEngine logs a one-shot diagnostic explaining the clamp.
- `SLENDER_BG_COMPLEMENT=0` is the default so resident experts finish staging before `READY`. If you opt into `SLENDER_BG_COMPLEMENT=1`, `python -m server` forwards post-`READY` warming, resident-complement, and `WARNING` lines to stderr so progress remains visible.

**`slenderengine` is not found.**
Check your preset build folder (`build/cuda-native/slenderengine`, or `build\win-msvc-cuda-native\slenderengine.exe` on Windows) and pass `--bin-dir <dir>` to `python -m server` (or add the build directory to `PATH`).

**Rolling back a local source build.**
Because SlenderEngine builds from source with `cmake --preset`, you can switch back to any prior commit with `git checkout <commit>` and rebuild `cmake --build --preset <preset> --target slender`. (The legacy upstream `slender components rollback` / `setup.py --rollback-engine` flows are retired.)

**On a Mac: "Slender is damaged and can't be opened", "cannot be opened", or "unidentified developer".**
Check first that the download is for Apple Silicon and that macOS is 15 or newer ([Mac installation](MAC.md#the-desktop-app-and-slender-launch-on-a-mac)).
Nothing is wrong with the file if the message is only about the developer: macOS marks everything a browser downloads, and
only lets a marked program run if Apple has checked it. Slender's release builds are checked by Apple ("notarised"): drag
Slender onto Applications and open it; the first time, macOS asks "Are you sure you want to open it?" and you press Open. A
test build that is not notarised says "damaged". Do not move it to the Trash. Open the Terminal app and remove the mark,
with the line that matches what you have (drag the file from Finder into the Terminal window to type its path):

    xattr -dr com.apple.quarantine ~/Downloads/<the .dmg file>        # the .dmg, before opening it
    xattr -dr com.apple.quarantine /Applications/Slender.app           # the app, after dragging it over
    xattr -dr com.apple.quarantine <the folder you unzipped>          # an unzipped Terminal folder

Then open it again. If macOS says only "the developer cannot be verified", you can instead try to open it once, then open
System Settings > Privacy & Security and press "Open Anyway" next to the message about Slender. Only remove the mark from a
file you downloaded from the official release; a warning alone does not show that a file is safe or intact. Installs made
with `curl ... | sh` carry no mark and need none of this. To see which kind you have: `spctl -a -vv /Applications/Slender.app`
answers "accepted" and "Notarized Developer ID" for a notarised build.

**The Linux AppImage does not open.**
Make the downloaded file executable. It may need FUSE 2 (`libfuse2` on Ubuntu 22.04, `libfuse2t64` on newer Ubuntu;
package names vary by distribution). Without FUSE, run the file with `--appimage-extract-and-run`. For a crash log,
run it with `--save-logs`; see [Logs and bug reports](#logs-and-bug-reports).

**Checking what is installed: `slender doctor`.**
It is a read-only check of the installed engine parts (it changes nothing): which engine and helper files a saved model
needs, and whether they are there. `slender doctor --live` also asks the computer which graphics cards it sees and compares
them with the cards the model is set to use; `--output json` prints the same as data. Put its output into a bug report.

## While installing or starting

**My PC froze, or got very slow, the first time Slender started.**
That is normal while it starts, most of all the first time. Slender loads 35-55 GB into your RAM, locks part of it for the
graphics card, and works out how much of the model fits on your GPU. The mouse can freeze for a few minutes. **Wait, and
don't close the window.** The next starts are much faster. Still frozen after 10 minutes? Restart the PC, close other
programs (browsers use a lot of RAM) and try again. If it keeps happening, pick a smaller size (Q2_0 or IQ2_XS).

**A download stopped.**
Rerun your HuggingFace download (`huggingface-cli` / `hf download`) or `python3 tools/slender_setup.py`; already-downloaded files are reused. Check free disk space and the error message.

**Setup says the engine does not match GitHub's checksum.**
Setup checks the downloaded ready-made engine against the SHA-256 GitHub publishes. On a mismatch the file is corrupt or
was changed on the way, so setup deletes it and stops; run setup again to download it afresh. If GitHub gives no checksum
(offline, rate limited, your own mirror), setup warns and installs anyway. `SLENDER_SKIP_SHA256=1` skips the check, only if
you insist.

**The engine stops at the start with no line in its log, and the error says `the engine process ended: ...`.**
The error names how the system ended the engine process, because the engine log is silent then: for example `killed by signal 4 (SIGILL, Illegal
instruction)` on Linux and Mac, or `exit code 0xC000001D: illegal instruction` on Windows. An illegal instruction means the engine ran an instruction
the CPU cannot execute; the error lists the AVX, AVX2, FMA and F16C flags the CPU lacks, or says the CPU has them all, which is a bug in the engine.
Report it with the CPU model.

**Startup takes a long time or the computer becomes slow.**
Large models need time to check files, prepare packs and fill memory. A first launch can take many minutes; there is
no fixed startup time. The engine reads 34-55 GB into RAM, and the second start is faster while the files are in the OS
cache. Watch progress and the engine log. If memory pressure is high, close memory-heavy programs and try a
smaller model or context. DeepSeek V4.1-Flash needs 46 GB of RAM at least ([model page](MODELS.md#deepseek-v41-flash)).
Started from Task Scheduler, a start can be 24x slower: see [Running it at startup](DETAILS.md#running-it-at-startup-task-scheduler).
On Linux the engine asks the kernel to read the model files ahead (a cold start went from ~920 s to 70 s on one PC);
`SLENDER_READ_AHEAD=0` turns that off. With transparent huge pages on `always`, the arena does not ask for `MADV_HUGEPAGE`
on top (a fragmented machine spent minutes compacting memory, #771); `SLENDER_NO_ARENA_THP=1` skips that request on any setting.

**The NVIDIA driver is too old.**
Use the driver required by your CUDA toolkit. CUDA 13 needs driver 580 or newer; Volta (`sm_70`) and older cards use the
[CUDA 12.8 route](NVIDIA_V100.md) ([OLDER_GPUS.md](OLDER_GPUS.md)). Update the driver (NVIDIA App or [nvidia.com/drivers](https://www.nvidia.com/drivers)), restart the
PC if needed, then rerun `python -m server`.

**Port 8080 is already in use, or I changed a running model's settings.**
Another `python -m server` instance or program may already be listening on port `8080`. Stop the existing process, switch models live from the Web UI Model Switcher (`POST /v1/engine/load`), or launch beside it on another port with `python -m server --port 8081`. Only an address that is really taken says "already in use". Any
other reason (Windows keeps the port reserved, or `--host` is not an address of this PC) is printed as what
the OS said (#769). Do not stop an unrelated program just because it holds the port.

**The engine stops on a small GPU or low-memory computer. Can I turn the draft layer off?**
Yes. The draft layer (MTP) is what makes answers faster, and it takes about 1 GB of graphics memory (plus some RAM and a
memory copy that grows with the context). Without it the expert cache gets that memory back (or switch to compact **DFlash2 Q4_0**, which uses only `~380 MiB` VRAM — see [DFLASH2_AND_SPECULATIVE.md](DFLASH2_AND_SPECULATIVE.md)). To disable drafting completely, omit `--mtp` / `--draft` (or pass `--draft-fallback none` / `--spec 0`). Also try a smaller
pack or context. Keep some VRAM free for the display; setting the reserve to zero is not a general speed fix.

**I changed `slender-<model>.json` by hand and the change came back.**
Engine options you add to `args` by hand (control vectors, `--spec`, `--vram-reserve-mib 0`, anything the app does not offer)
are kept. The file has two helper keys for this. `user_args` lists your options; every start and every setup run puts them
over the ones the app generates, and for the same option your value wins. `args_written` is a copy of `args` as the app last
wrote it, so an option you added or changed in `args` is noticed and moved into `user_args` the next time the app or setup
touches the file. To undo one, delete it from both `args` and `user_args`. A value you save in the app's Expert settings
("GPU memory for other apps") is put in `user_args` for you. Prefer the app's Expert settings or the Terminal `--set` for
supported overrides.

Two things to check in your preset JSON (`~/.config/slenderengine/presets.json` or `--presets-file`): context size, KV type, vision (`--mmproj` / `--no-mmproj`), and draft layer (`--draft` / `--mtp`). Inspect `GET /v1/status` to confirm the effective engine launch config.

**The app keeps more graphics memory free than I want (decode is slower than in 0.1.45).**
Without a value of yours the app keeps graphics memory free for the desktop: 1536 MiB on a card of 16 GB or less that drives
a display (1024 MiB on a larger card), more with a picture reader on the GPU (2048 MiB), and with the "Leave room for my work"
profile a fifth of the card (at most 1536 MiB on a card of 16 GB or less). A card that has no display attached, such as a
second GPU with the screen on the integrated one, keeps 512 MiB (700 MiB with pictures on the GPU). It reads that from the
driver (nvidia-smi `display_active`, or the Windows adapter that has the desktop); when it cannot tell, it assumes a display.
A card that shares the PC's memory (Strix Halo) does not keep a fifth. Your own value is never raised or lowered: set "GPU
memory for other apps" in Expert settings, or `--vram-reserve-mib 0` in `args`. The engine's own warning about low free
memory stays; a card that also draws the desktop can freeze or slow to a few tokens a second with a very small reserve.

**Pictures are refused or not detected.**
SlenderEngine uses **in-process vision (`libslender_vision`, 0 MiB VRAM at rest)** for Qwen4-35B-A3B and Gemma 4 26B-A4B — there is no separate `slender-vision` executable to build or 2 GiB VRAM reserve to budget. Place any `*mmproj*.gguf` (`mmproj-F16.gguf` preferred over `mmproj-BF16.gguf`) next to your model GGUF for automatic sibling discovery, or pass `--mmproj <path>` explicitly to `slenderengine` or `python -m server`. Pass `--no-mmproj` (alias: `--no-vision`) to disable vision auto-discovery. Inspect the `vision` object on `GET /v1/status` for diagnostics. See [VISION.md](VISION.md).

**"Windows blocked the engine ... Smart App Control".**
On a clean Windows 11 install, Smart App Control refuses unsigned executables. Build from source locally with MSVC (`win-msvc-cuda-*` presets in [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md)) or verify your release binary before adjusting Windows Security settings. Do not disable system-wide protection as a routine fix.

**UPDATE.bat / update.sh say "git pull did not succeed", or "has no commit in common" (#1276).**
This is for a source checkout. The repository's history was cleaned up on 2026-10-06, so a clone made before that cannot
be updated with `git pull`. The scripts from 0.1.40.2 handle it: when no tracked file is edited they keep your old commits
in the branch `pre-cleanup-backup` and move the clone to the new history; otherwise they print the two commands for you.
Your models, settings and engine are untracked files and are never touched. An older UPDATE.bat / update.sh (before
0.1.40.2) cannot do this itself: back up local work, run these once in the Slender folder, then use UPDATE.bat as usual
(add `git stash` first if `git status` lists edited files):

    git fetch origin
    git branch pre-cleanup-backup
    git checkout -B main origin/main

**Python or the build tools could not be installed.**
Install what it names (links are printed), then run it again. Everything already done is kept. The packaged Terminal
carries Python; a missing system Python is not a reason to install a compiler for the normal release.

**Linux: the engine does not compile (`unsupported GNU version`, or `exception specification is incompatible` for
`cospi`/`sinpi`/`rsqrt`).** This is for a source build. Two known mismatches between the CUDA toolkit and a new Linux (#601):
- gcc newer than 14 (Ubuntu 26.04's default 15): CUDA 12.x and 13.0 refuse it. Install `g++-14` and pass
  `CXX=g++-14 CUDAHOSTCXX=g++-14 cmake --preset cuda-native`.
- glibc 2.43 with CUDA 12.9: the toolkit's math headers clash with glibc's, already in CMake's first test compile.
  Use CUDA 12.8 or 13.x instead: pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc` (or put `/usr/local/cuda-12.8/bin` first on `PATH`).

## While it answers

**It is slow and the disk light keeps blinking.**
Your PC is out of free RAM, or the chosen model exceeds the available RAM/VRAM and is using the file tier. Close other
programs, check memory in the monitor, and pick a smaller model or size (Q2_0 or IQ2_XS) or context. Compare performance
only with the same hardware and workload.

**An answer stopped with "the engine stopped unexpectedly".**
Usually not enough RAM (on Linux the system then stops the engine). Just send your message again: Slender starts the
engine by itself. If it keeps happening, close other programs or pick a smaller size.

**On Linux the engine stops with "exit code -9", but nothing ran out of RAM.**
Check system logs for an out-of-memory kill first. Then check `ulimit -R`. If it prints 0 (or any number), the desktop
session sets a real-time CPU limit: the audio system (PipeWire) does that when rtkit is not installed, and every program
started from the desktop inherits it. The kernel can then end a program with signal 9 and no message. Install `rtkit`, or
start Slender outside the session's limits, for example `systemd-run --user --collect -p LimitRTTIME=infinity -- slender serve ...`.
Slender prints a warning at start when it sees this limit.

**The prompt exceeds the context.**
The conversation is longer than the context you chose. Start a new chat, shorten the input, or relaunch with a larger `--max-context` (e.g. `python -m server -m <model.gguf> --max-context 65536`, or update the preset in the Web UI Split Settings panel and reload). A larger context needs more memory.

**It is slower than the tables.**
The monitor plugged into the graphics card and other GPU programs take VRAM from the expert cache; RAM running below its
rated speed (enable EXPO/XMP in the BIOS) slows the CPU half.

**An earlier reply that came back empty is gone from the chat history.**
The server leaves out finished assistant turns that have no text, so the next reply does not copy the empty ones.
`SLENDER_KEEP_EMPTY_TURNS=1` (alias: `SLENDER_KEEP_EMPTY_TURNS=1`) in the server's environment renders them as before.

**A Turing card (RTX 20) reads prompts above ~90K tokens differently.**
The prompt's top-k selection takes a wider kernel there, with the same ids. `SLENDER_TOPK_STREAM=0` restores the old one.

**Decode is several times slower with `--expert-cache N` than with `auto`.**
An explicit N is a byte budget that is not checked against the free VRAM once the slots are written. On a card it
fills (the log says `0 MiB of VRAM free with everything loaded - LOW`), Windows pages the GPU's memory and decode drops
sharply with only a few hundred slots too many. Use `--expert-cache auto`, or a smaller N.

**A low-RAM PC (about 32 GB) stalls with `--resident-budget-gib N`.**
The budget is pinned (locked) in RAM, which leaves the OS and the CPU workers little room. `SLENDER_RESIDENT_PIN=0` keeps
it pageable; a smaller budget works too.

**Decode got slower in 0.1.40 on a 32 GB PC with `--resident-budget-gib N`, and the drive is read hard (#1194, #1116, #1085).**
The start line "the file tier reads unbuffered" means the experts outside the RAM copy are read straight from the drive.
0.1.40 chose that whenever the free RAM could not hold all of them; but the same few come back token after token, and
a cache a twentieth of their size serves most of the repeats. 0.1.40.2 asks for that much (at least 1.5 GiB beside the
4 GiB headroom) and reads through the cache otherwise, which measured 7% to 118% faster decode with a third to a sixth of
the drive traffic on a 20 to 32 GB box. On 0.1.40 / 0.1.40.1: `SLENDER_UNBUFFERED_LOAD=0` does the same, `=1` forces the
unbuffered reads.

**Linux: the start is OOM-killed while the engine allocates the page-locked expert copy (#1250).**
Page-locked pages come from the driver in one go and cannot wait for the kernel to give back file cache, so with the
model files' cache in the way (little really free RAM, much "available") the host could run out. Since 0.1.40.2 the engine
gives back the cached pages of the model files it mapped before it page-locks the copy; when the really free RAM still
does not cover it, it takes the pages in 1 GiB steps while the RAM available (cgroup limits included) stays above the
headroom, page-locks what it has, and keeps the rest resident but pageable with a warning ("only N of M GiB could be
page-locked"): the answers are the same, only the copies of the pageable part to the GPU go through the CPU.
`SLENDER_PIN_GUARD=0` turns this off, `SLENDER_PIN_RESERVE_GIB=N` sets the RAM that must stay free (default:
`SLENDER_RESIDENT_HEADROOM_GIB`, 4 GiB).

**The Windows display driver resets, then the PC blue-screens (0x141, then 0x116 in `nvlddmkm`) during an answer (#961).**
This is the NVIDIA driver, not Slender: the report shows the same wedge with other CUDA programs on that driver (610.88,
RTX 4080 SUPER). Try another driver (a Studio one, or an older one) and a lower power limit; if it only happens with
`--spec 4`, `--spec 0` avoids the verify window while you wait for a driver fix (a native (IQ) pack needs `--spec` 2 or
more and cannot turn speculation off).

**An RTX 50 card (a source build with CUDA 13.2) answers with nonsense, or reads prompts wrongly (#892, #968).**
CUDA 13.2.0 and 13.2.1's compiler (nvcc 13.2.51) miscompile some of the engine's kernels for sm_120: on our RTX 5070 the IQ2_S and IQ3_S
products are wrong (relative error 0.5 to 1.0 in the tests) with 13.2 and right with 13.0. The ready-made engine is built
with 13.0. If you compile it yourself, use CUDA 13.0, 13.1 or 13.2.2 (13.2.2, nvcc build 13.2.86, fixes it; an older one can sit next to a newer: `SLENDER_NVCC=<path to its nvcc>`);
setup warns when it finds 13.2.0 or 13.2.1 for such a card, and takes an older 13.x when one is installed.

## AMD cards

**Windows 11 + AMD RX 6600 (`gfx1032`): `HSA_OVERRIDE_GFX_VERSION`, missing `libhipblaslt.dll`, or WDDM paging / TDR.**
- **Do NOT set `HSA_OVERRIDE_GFX_VERSION` on Windows:** `HSA_OVERRIDE_GFX_VERSION=10.3.0` is **Linux ROCr-only** and does nothing on Windows PAL/WDDM. Build and run `gfx1032` natively with `-DCMAKE_HIP_ARCHITECTURES="gfx1032"`.
- **No `libhipblaslt.dll` required:** `SLENDER_USE_HIPBLASLT=OFF` is now the default (`0` `libhipblaslt` dependencies; rocBLAS + Wave 1–4 native RDNA HIP kernels run automatically and bypass Windows rocBLAS's weak `gfx1032` Tensile tables).
- **Automatic 8 GB WDDM protections:** On `<= 9.5 GiB` discrete Windows HIP cards, `--expert-cache auto` keeps an **800 MiB** WDDM compositor reserve (`--vram-reserve-mib N` or `SLENDER_WDDM_RESERVE_MIB` overrides) and caps automatic prefill chunks at **4096 tokens** (`<= 10.5 GiB`) to avoid 2-second WDDM TDR resets.
- **Native HIP kernel diagnostic opt-outs (Linux & Windows):** To isolate a kernel issue on RDNA2/3/4, you can selectively disable any Wave 1–4 native HIP kernel with `SLENDER_HIP_NATIVE_MOE=0`, `SLENDER_HIP_NATIVE_PREFILL_MOE=0`, `SLENDER_HIP_NATIVE_QSA=0`, `SLENDER_HIP_NATIVE_GEMM=0`, `SLENDER_HIP_NATIVE_GEMV=0`, or `SLENDER_HIP_NATIVE_HC=0` (and `SLENDER_GFX103_DEFAULTS=0` for the RDNA2 defaults table). See [AMD_HIP.md](AMD_HIP.md#rdna2-gfx1030--rx-6600-gfx1032).

**"No AMD GPU found (the amdgpu driver's KFD topology is empty)" on Linux.**
The kernel's amdgpu driver is not loaded for the card. Integrated Radeon GPUs are listed as not supported; setup
lists every card it found and whether Slender can use it.

**The engine stops at start with the card's name, its architecture and the build's list.**
The engine was compiled for another card architecture. Rebuild for your GPU with `cmake -S . -B build-hip -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=<gfx>` (see [AMD_HIP.md](AMD_HIP.md#build)).

**On Windows the engine exits with `0xC0000005` in `amdhip64_7.dll` before it prints anything (#654).**
Two things in your environment can cause it, and the server repairs both before it starts the engine (it says so in
the log): `HIP_PATH`, `HIP_DEVICE_LIB_PATH` or `LLVM_PATH` naming a ROCm folder that no longer exists (a deleted build),
and a `TEMP`/`TMP` folder the engine cannot create files in (AMD's runtime compiles its first kernels through temporary
files). If you start `slender.exe` by hand, fix them yourself: `set HIP_PATH=`, and point `TEMP` and `TMP` at a normal
folder such as `C:\Temp`.

**Windows AMD: the driver resets (VIDEO_ENGINE_TIMEOUT_DETECTED / screen flicker / the engine dies mid-answer).**
Windows gives a GPU about 2 seconds to answer; when a graphics card does not, it resets the driver (a TDR): the screen
flickers, the engine dies, and the Event Viewer shows `VIDEO_ENGINE_TIMEOUT_DETECTED` (#613, with #579 and #541 on
Linux). Slender 0.1.39 and newer say "the GPU stopped responding" in the log. It was seen with KV streaming on
(`--kv-resident 32768`, which setup turns on from 64K context) while reading a long prompt on a gfx1201 card. Try these
in order, one at a time, and tell us what changed:
1. **Send us the evidence.** The last ~80 lines of the engine log (`slender-<model>.log` in the Slender folder of a source checkout; the server window
   shows the same lines), your AMD driver version (AMD Software > System), your card and Windows version, the Slender
   version, and the exact steps (context size, how long the prompt was, which app sent it). If Windows wrote a
   dump, the newest `.dmp` in `C:\Windows\LiveKernelReports\WATCHDOG` (or `C:\Windows\Minidump`) helps; it holds no
   chats, only the driver state.
2. **Find the step that hangs:** add `"SLENDER_PF_STEP_SYNC": "1"` to the `"env"` block of the model's run config and restart. The prompt path then waits for the GPU after each step and logs any step over 250 ms, so the log names
   the step. It is slower; use it to diagnose, then take it out.
3. **`"SLENDER_KV_HOST_DMA": "1"`** in the same `"env"` block: no GPU kernel writes the RAM copy of the K/V during a
   prompt, it is copied by DMA instead. Same answers.
4. **No KV streaming:** run setup again and pick 32K context (or remove `--kv-resident` and its number from
   `"args"` in the JSON, with a context that fits the VRAM).
5. **A smaller prompt chunk:** change `--prefill` in `"args"` (for example `--prefill 512`): each GPU launch then does
   less work between two checks by Windows. Prompts are read more slowly.
6. **Optional, your decision: give Windows more time (`TdrDelay`).** The default is 2 seconds. In the registry,
   `HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`, a DWORD `TdrDelay` of `10` (seconds)
   lets a long GPU job finish before Windows resets the driver; restart the PC. It hides the symptom and does not fix
   a GPU that has really hung, and a hung GPU then freezes the screen for those 10 seconds. Slender changes no Windows
   setting itself; to undo it, delete the value.
7. **Driver:** use the newest AMD Software release for your card (Adrenalin, not a Windows Update driver) and restart
   after installing. If it started after a driver update, tell us both versions; going back one version is a fair
   test.

**Large pinned host allocations fail on ROCm although RAM is free.**
See [AMD_HIP.md](AMD_HIP.md#model-and-serving-configuration): the mapped expert mode avoids the full pinned arena.

**"verify: timed out at layer N" or "no progress for 60 s" on AMD (Linux), mostly with `--mmap-experts`.**
Two reports fixed it with `"GPU_PINNED_MIN_XFER_SIZE": "1048576"` (RX 6800) or `"HSA_USERPTR_FOR_PAGED_MEM": "0"` (two
R9700) in the `env` block of the server JSON, then a restart. Experimental, one machine each; on a systemd unit use
`MemoryMax`, not `MemoryHigh`. Details: [AMD_HIP.md](AMD_HIP.md#linux-verify-timeouts-while-the-kernel-reclaims-host-memory).

## Source-checkout problems

Python/venv, CUDA compiler versions, ROCm builds, `UPDATE.bat`, `update.sh` and generated `run-<model>` scripts
belong to [SOURCE_INSTALL.md](SOURCE_INSTALL.md); the entries above marked "source checkout" are the common ones. Use the
backend guide for build prerequisites. If `git pull` fails in an old clone, see the `UPDATE.bat` entry above and do not
overwrite local branches or edits just to make `git pull` succeed.

## Logs and bug reports

**Sending logs for a bug report.**
- **App:** Settings → Engine → Diagnostics → View logs → Save logs. It writes one text file,
  `slender-diagnostics-<date>.txt`, into your Downloads folder and shows where. It holds the engine's messages, the failed
  steps and the end of each model's server log.
- **Server / CLI:** include `slenderengine --families`, the 1-line `slenderengine: auto: ...` startup summary (plus `--verbose` / `SLENDER_VERBOSE=1` if diagnosing a kernel issue), `GET /v1/status` JSON, and the relevant terminal log excerpt.
- **Windows app crash:** if the app closes right after you start it, it shows a message with the reason and writes
  `desktop-crash-<date>.log` in `%LOCALAPPDATA%\Slender\logs`; Save logs includes it, and so can you, by hand.
- **Linux app crash:** if the window crashes or will not open, run the AppImage with `--save-logs` in a terminal; it writes
  the crash log and the other logs to one file in Downloads.
- **Installer or source checkout:** `slender-<model>.log` from the Slender folder.

Look through a log before you send it, and never send an API key. Include model and quantization, OS, GPU/VRAM, RAM,
driver, install route (app, Terminal or the installer), Slender and engine versions, exact command, expected result and
actual error. Open an [issue](https://github.com/Niko1221/Strata/issues) and attach the log. Follow
[CONTRIBUTING.md](../CONTRIBUTING.md). The full table of error messages, with the older engine fixes, is in the
[details](DETAILS.md#troubleshooting).
