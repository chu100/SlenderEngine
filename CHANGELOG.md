# Changelog

All notable changes to SlenderEngine are recorded here. This file is a draft for the next tagged release.

## v0.1.0 - draft

- **Five active model families:** Qwen4-35B-A3B / Qwen3.8-Flash-Next (`qwen4exp`), NemoChonk-Nano-95B-A7B (`nemochonk`), Inkling-2-Mini (`inkling2`), MiniCPM5-15B-A2.5B (`minicpm5_moe`) and Gemma 4 26B-A4B (`gemma4`).
- **Setup-first UX:** `START.bat` (Windows) and `start.sh` (Linux/macOS) create a repo-local `.venv`, install the optional UI dependencies with confirmation, and launch `tools/slender_setup.py`. The full-screen Textual wizard keeps a persistent GPU/RAM/disk sidebar; `--plain` is the numbered-prompt fallback, and `--check` prints the hardware and five-family fit readout.
- **Opt-in expert packing:** Qwen4 / Flash-Next load directly from the GGUF by default. The full `iq_pack` / `experts.bin` pack is opt-in for SSD streaming (`--ssd`/`--ssd2`) or DFlash2. Inkling-2-Mini, MiniCPM5 and Gemma 4 need no pack. NemoChonk's required `nc_experts.bank` (`47,915,728,896` B = 44.625 GiB on the real 95B) is still built and checked automatically.
- **Fast build defaults:** `SLENDER_BUILD_TESTS=OFF` and `SLENDER_FAST_BUILD=ON` (optional compiler cache and fast linker) keep normal builds quick; pass `-DSLENDER_BUILD_TESTS=ON` for CTest. `nc_pack_bank` is a standard target and now lives in `tools/nc_pack_bank.cpp`.
- **NemoChonk Day-0 notes:** exact CUDA forward, FP8 sparse MQA + indexer, MXFP4 experts streamed from a 4K-aligned NVMe bank through pinned RAM into VRAM slots, and the bundled Tekken v15 tokenizer / Mistral v15 chat path. Measured baseline on a 12 GB RTX 4070 Ti + 32 GB DDR5: about 2.6-3.0 tok/s greedy decode. RAM KV paging and the checkpoint's ~1.75 GiB depth-3 MTP head are not wired yet; the TUI notes this and skips the MTP head.
- **Qwen3.6-35B-A3B retired:** its engine path and launchers are removed; the old tuning page is kept under `docs/archive/` as a historical snapshot.
- **Environment hard cut:** `STRATA_*` environment variables are retired; use `SLENDER_*` (`slenderengine --help-env`). Internal namespaces, headers, targets and launchers use the SlenderEngine / `slender` naming.
