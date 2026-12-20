# NemoChonk-Nano-95B-A7B on a 12 GB card (Day-0)

This page is for running [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on the `nemochonk` engine path (`src/models/nemochonk/`). The engine runs the real 95B checkpoint token by token:
an exact CUDA forward, MXFP8/FP8 trunk linears (BF16 for the plain weights, 1.03125 B/param for the 104
`qscale_weight` linears), routed MXFP4 experts paged from a 4K-aligned NVMe bank through a bounded pinned-RAM cache
into 32 VRAM staging slots, and untied FP32 logits. The Python layer ships the exact Tekken v15 tokenizer and the
Mistral v15 chat template (`tools/slender_tokenizer.py`, `server/chat.py`).

> **Measured on:** RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5-6000, two NVMe SSDs, Windows 11, CUDA 13.4 (sm_89),
> `NemoChonk-Nano-95B-A7B-Preview` snapshot of 2026-12-18, greedy, `SLENDER_NC_HOST_EMBED=1`,
> `SLENDER_NC_RAM_CACHE_GIB=8`, `--ctx 4096`. Other cards and PCs will differ.

**Day-0 means correctness first.** The forward is token-by-token (no chunked/batched prefill, MTP, vision or
speculative decode) and greedy argmax is the only sampling on this path. Expect single-digit tok/s on this card; the
numbers below are a verified baseline, not a speed target. Everything in this page was run on the PC above unless
marked otherwise.

## Quick start

### Do I need a pack?

| Model family | Pack required? | What it means |
|---|---|---|
| **Inkling 2 Mini**, **MiniCPM5-15B-A2.5B**, **Gemma 4 26B-A4B** | **No** | Runs directly from the GGUF or native checkpoint directory. |
| **Qwen4-35B-A3B / Qwen3.8-Flash-Next** | **Opt-in** | Direct GGUF load by default; enable the `iq_pack` / `experts.bin` pack for SSD streaming or DFlash2. |
| **NemoChonk-Nano-95B-A7B** | **Required** | `nc_experts.bank` (exactly `47,915,728,896` B = 44.625 GiB for the real 95B) is required for 4K-aligned NVMe streaming on 12 GB-class cards. |

- **Windows:** double-click [`START.bat`](../../START.bat).
- **Linux / macOS:** run [`./start.sh`](../../start.sh).
- **Check first:** `python tools/slender_setup.py --check` prints GPU/VRAM, RAM, free disk, the built binary status,
  and which of the five models fit right now.
- **Short manual path:** pack the bank with
  `build/<preset>/nc_pack_bank "<snapshot_dir>" "<bank_path>/nc_experts.bank"`, launch the server with
  `python -m server -m "<snapshot_dir>" --ssd "<bank_path>/nc_experts.bank" --port 8080`, or drive the engine
  directly with `slenderengine --model "<snapshot_dir>" --ssd "<bank_path>/nc_experts.bank"`.

The full-screen wizard uses Textual when available and falls back to numbered prompts (`--plain`) when it is not;
missing tools are offered only with confirmation. The bank stays required for this model; it is not an opt-in pack.

## What you need

- The Hugging Face snapshot directory, containing `params.json`, `consolidated.safetensors.index.json`, the four
  `consolidated-*-of-00004.safetensors` shards, and `tekken.json`. Treat it as read-only; never write the bank or
  logs into it.
- About 45 GiB free on a fast drive for `nc_experts.bank` (44.625 GiB).
- A 12 GB NVIDIA GPU and 32 GB of system RAM. The engine must be built with CUDA (`SLENDER_ENABLE_CUDA=ON`; presets
  set it for you). Preset builds put the engine at `build/<preset>/slenderengine[.exe]` and the bank packer at
  `build/<preset>/nc_pack_bank[.exe]`; `slenderengine --families` lists `nemochonk`.
- Python 3 for the tokenizer/chat tools; the Tekken v15 path is standard library only (the web server needs its
  usual Python packages).

**Easiest path:** `START.bat` (Windows) or `./start.sh` (Linux/macOS) opens the setup wizard; for a scripted run,
`python tools/slender_setup.py --model nemochonk` does the build, the required bank pack and the launcher for you
(section 1). The manual steps follow it.

## 1. Build and pack the bank

### Setup wizard (builds both targets and packs)

```
python tools/slender_setup.py --model nemochonk
```

It builds `slender` and `nc_pack_bank` with the preset for your GPU, prompts for the snapshot directory and a bank
path, checks for ~45 GiB free, runs `nc_pack_bank` if the bank is missing or not the exact 47,915,728,896-byte size,
optionally copies the bank to a second SSD with `--ssd2`, and writes the preset + launchers (`run-nemochonk-web` /
`run-nemochonk-cli`). The bank is required for 4K-aligned NVMe streaming on 12 GB-class cards. The wizard prompts
only when stdin is a real terminal; in a script or CI it uses the flags (or its defaults). Pass
`--model-path "<snapshot_dir>"` and `--ssd "<bank_path>"` to skip the prompts; `--ssd`/`--ssd2` accept a bank file
path or an existing directory (the wizard appends `nc_experts.bank`). `--no-pack` skips packing and the mirror copy
and prints the manual commands, `--no-build` skips the build, and `--dry-run` prints the planned commands, configs
and launcher text without building, packing, copying or writing files. `python tools/slender_setup.py --check`
prints the fit readout without touching anything; `--tui` / `--plain` choose the full-screen wizard or the
numbered-prompt fallback.

### Manual build

`nc_pack_bank` is a **standard build target** — it sits outside the tests block, so it is built by
`--target slender nc_pack_bank` and does **not** need `SLENDER_BUILD_TESTS=ON`. Preset builds put both binaries in
`build/<preset>/`:

```
# Windows (VS 2022 x64 Native Tools prompt): win-msvc-cuda-sm89 for Ada / RTX 40
cmake --preset win-msvc-cuda-sm89
cmake --build --preset win-msvc-cuda-sm89 --target slender nc_pack_bank
# -> build\win-msvc-cuda-sm89\slenderengine.exe and build\win-msvc-cuda-sm89\nc_pack_bank.exe

# Linux: cuda-native (or cuda-sm89, ...)
cmake --preset cuda-native
cmake --build --preset cuda-native --target slender nc_pack_bank
# -> build/cuda-native/slenderengine and build/cuda-native/nc_pack_bank
```

Presets enable CUDA and `Release` automatically; a manual `cmake -S . -B` build needs `-DSLENDER_ENABLE_CUDA=ON`.
After a manual build, run `python tools/slender_setup.py --model nemochonk --no-build` to let the wizard handle the
pack check, the dual-SSD copy and the launchers without rebuilding.

### Pack the routed-expert bank once

The engine does not read the ~44.6 GiB of routed-expert tensors from the shards at open. Pack them once with
`nc_pack_bank` (`tools/nc_pack_bank.cpp`), writing the bank **outside** the snapshot:

```
build\<preset>\nc_pack_bank.exe "<snapshot_dir>" "<bank_path>\nc_experts.bank"
# Linux: build/<preset>/nc_pack_bank "<snapshot_dir>" "<bank_path>/nc_experts.bank"
```

- Output layout: 28 MoE blocks x 512 experts x 3,342,336-byte expert records (`w1` codes, `w1` scales, `w2` codes,
  `w2` scales, MXFP4 E2M1 + E8M0/32 as shipped), expert-major then MoE-block-major.
- The output is **exactly 47,915,728,896 bytes = 44.625 GiB**, 4K-aligned (`% 4096 == 0`); the pager refuses any
  other size.
- The packer mmaps the four shards and copies each part straight from its mapped bytes to the output, so no tensor
  or full bank is buffered in host RAM. It prints one progress line per MoE block.
- Measured: **121.5 s** for the 28-block pack loop (0.37 GiB/s), 129.3 s end to end including index/shard open and
  the final validation. Allow ~2-3 minutes and 44.625 GiB of free space for a repack.
- Running it again on a complete file with the exact size verifies and skips the pack; pass `--force` to repack.
  A failed pack removes its partial output.
- `nc_pack_bank` is real-95B-only (it refuses a geometry that is not 28 MoE blocks x 512 experts).
- A spot check of first/middle/last MoE blocks and first/last experts against the shard bytes matched 20/20 record
  parts byte-for-byte.

Point the engine at the bank with `--ssd <bank_path>` (alias `--bank`) or `SLENDER_NC_BANK`. When neither is given,
the engine falls back to `<model_dir>/nc_experts.bank`, which would put the bank inside the snapshot; prefer the
flag (or the env var).

## 2. Run the engine

### Command-line flags

| Flag | Meaning |
| --- | --- |
| `--model <dir>`, `-m <dir>`, `--native <dir>` | NemoChonk snapshot directory (required). |
| `--ssd <bank>`, `--bank <bank>` | Primary expert bank **file** path. Wins over `SLENDER_NC_BANK`; falls back to `<model_dir>/nc_experts.bank`. |
| `--ssd2 <bank2>`, `--bank2 <bank2>` | Second bank **file** path on the second drive; must be a full copy of the first bank. Wins over `SLENDER_NC_BANK2`; never guessed. |
| `--ram-cache-gib <GiB>`, `--ram <GiB>` | Pinned host-RAM expert cache budget. Non-negative number; `0` = pure SSD streaming. Auto when omitted (see below). Negative, NaN/Inf and non-numeric values are rejected. |
| `--host-embed` / `--no-host-embed` | Keep the ~1.5 GiB BF16 `tok_embeddings` table in host RAM (`--host-embed`) or in VRAM (`--no-host-embed`). Auto when omitted. `--host-embed=1` is rejected (use the switch). |
| `--vram-slots <N>` | VRAM expert staging slots, integer 1..1024 (default 32; 32 slots = 107 MB). The CLI rejects out-of-range values; the env path clamps to 1..1024. |
| `--ctx <N>`, `--max-context <N>`, `-c <N>` | KV/indexer state capacity. Positive integer; default 8192, capped by `max_position_embeddings`. `--ctx 0` and non-integer values now error. 4096 was used for the measurements. The engine CLI expands `262k`-style sizes to tokens before dispatch; `python -m server` takes plain integers. |

**Precedence:** explicit CLI flag > `SLENDER_NC_*` env var > OOM-safe auto default > built-in default. Explicit flags
and env values always win. The auto rules only choose placement and the RAM-cache budget (host vs VRAM embedding,
how much host RAM to pin); they are numerically identical to the explicit flags and cannot change forward results.
Long flags accept both `--flag value` and `--flag=value`; short aliases (`-m`, `-c`) take the space form only.

Windows (flags are the preferred form; the measured run passed the equivalent `SLENDER_NC_HOST_EMBED=1` and
`SLENDER_NC_RAM_CACHE_GIB=8` env values). One line, works in `cmd.exe` and PowerShell:

```
build\win-msvc-cuda-sm89\slenderengine.exe --model "<snapshot_dir>" --ssd "<bank_path>\nc_experts.bank" --ram 8 --host-embed --vram-slots 32 --ctx 4096 --tokens <comma-separated ids> --n 128 --stop-eos
```

`cmd.exe` uses `set SLENDER_NC_BANK=...` for env values; PowerShell uses `$env:SLENDER_NC_BANK = "..."`.

- `--tokens LIST` is the prompt as comma-separated Tekken token IDs; `--tokens @file` reads the list from a file.
  Tokens come from the tokenizer in section 3 (or from your own chat template).
- `--n N` / `--max-new N` is the maximum number of generated tokens (default 64). `--ctx N` / `--max-context N`
  sets the KV/indexer state capacity (default 8192, capped by `max_position_embeddings`); 4096 was used for the
  measurements here.
- `--stop-eos` stops when the model emits `</s>` (ID 2). The generated list includes that final EOS token.
- This path is **greedy only**: it always picks the argmax of the last logits, and sampling flags are ignored.
  `--temp` is not a flag (there is no `--temp 0` switch to pass).
- `--dump-full-logits PATH` writes headerless raw little-endian FP32, 262,144 floats per generated position
  (row k is the logits that produced generated token k), for verification. `--dump-logits` is a GGUF-path flag and
  is silently ignored for NemoChonk.
- stdout carries `gen: <ids>`; stderr carries the `nemochonk: opened ...` line (vocab, capacity, RAM cache slots,
  VRAM slots), the auto-default lines, the timing line, and the pager line:
  `nemochonk: experts fetched N (nvme reads X, ram hits Y), ram slots S, vram slots V, bf16_trunk=0`.

Environment variables (now **fallbacks** for the CLI flags above):

| Variable | Default | Meaning |
| --- | --- | --- |
| `SLENDER_NC_BANK` | `<model_dir>/nc_experts.bank` | Fallback for `--ssd` / `--bank`. Set it to keep the snapshot read-only. |
| `SLENDER_NC_BANK2` | unset | Fallback for `--ssd2` / `--bank2`; a full copy of the bank on the second drive. Never guessed. A `--ssd2`/`--bank2` flag wins over it; when it is set in the environment there is no CLI way to unset it (unset the variable or drop it in the shell). |
| `SLENDER_NC_HOST_EMBED` | auto (see below) | `1` keeps `tok_embeddings.weight` (1.5 GiB BF16) in host RAM and uploads one row per token; `0` puts the full table in VRAM. When unset, the auto rule picks. |
| `SLENDER_NC_RAM_CACHE_GIB` | auto (see below) | Pinned host-RAM expert cache, non-negative GiB; `0` = pure cold streaming. When unset, the auto rule picks. |
| `SLENDER_NC_VRAM_SLOTS` | `32` | VRAM expert staging slots; clamped to 1..1024 (the CLI `--vram-slots` rejects out-of-range instead). |
| `SLENDER_NC_BF16_TRUNK` | `0` | `1` stores the 104 qscale linears as BF16 instead of MXFP8 (reference/control; more VRAM). |
| `SLENDER_NC_DUMP_TENSORS` | unset | Directory for raw FP32 tensor dumps (diagnostics only; unset = no dump work). |

### OOM-safe auto defaults

- **Pinned RAM cache (`--ram-cache-gib` / `--ram`):** when neither the flag nor `SLENDER_NC_RAM_CACHE_GIB` is set, the
  budget is `clamp(available host RAM - 10 GiB, 0, 8 GiB)` — the cache never eats the last 10 GiB of available RAM.
  So `<= 10 GiB` available gives `0` = pure SSD streaming; the formula gives 2 GiB at 12 GiB available; the measured
  ~19.6 GiB available gives 8.00 GiB (capped). If the OS query fails (Windows `GlobalMemoryStatusEx`, Linux `/proc/meminfo`
  `MemAvailable`), the fallback is 4.00 GiB. Auto prints one line, e.g.:
  `nemochonk: RAM cache: auto 8.00 GiB (available host RAM 19.60 GiB - 10.00 GiB headroom = 9.60 GiB, capped at 8.00 GiB; ...)`.
- **Host embedding (`--host-embed` / `--no-host-embed`):** when neither the flag nor `SLENDER_NC_HOST_EMBED` is set,
  the ~1.5 GiB BF16 `tok_embeddings` table stays in host RAM (`host_embed` ON) when free VRAM is **below 10.5 GiB**,
  and stays in VRAM (OFF) when free VRAM is **10.5 GiB or more**. If `cudaMemGetInfo` fails, it keeps the embedding
  in host RAM (ON, the safe choice). Auto prints one line, e.g.:
  `nemochonk: host_embed: auto OFF (free VRAM 10.80 GiB >= 10.50 GiB threshold; the embedding stays in VRAM; ...)`.
- The auto rules only choose placement/budget; explicit flags and env values always win. On the measured 12 GB card,
  idle free VRAM was 10.64–10.80 GiB, so the auto rule picks `host_embed: auto OFF`; the measured runs passed
  `SLENDER_NC_HOST_EMBED=1` explicitly instead. Available host RAM was 19.4–19.6 GiB, so auto picks
  `RAM cache: auto 8.00 GiB`.
- Not exercised on the measured PC: the auto-ON host-embed branch (free VRAM stayed above the 10.5 GiB threshold),
  the `auto 0.00 GiB` clamp (available RAM was ~19.5 GiB), and the 4.00 GiB fallback. Explicit `--host-embed` ON
  was exercised and gave the same bits as the other placement.

### Dual-SSD setup

Pass both bank files on the command line:

```
build\win-msvc-cuda-sm89\slenderengine.exe --model "<snapshot_dir>" --ssd "<drive1>\nc_experts.bank" --ssd2 "<drive2>\nc_experts.bank" --ctx 4096 --tokens <ids> --n 128 --stop-eos
```

- `--ssd` is the primary bank (drive 0) and `--ssd2` is the second bank (drive 1). The second file must be a **full
  copy** of the first with the exact same 47,915,728,896-byte size. Only the size is validated on `bank2` at open; a
  same-size file with different content would change odd-expert reads, so copy the real bank.
- Reads are split by `expert_id & 1`: **even** expert IDs are read from drive 0 (the first bank), **odd** expert IDs
  from drive 1 (the second bank). The engine logs
  `nemochonk: expert banks: drive 0 <bank1> (even expert ids), drive 1 <bank2> (odd expert ids); reads split by expert_id & 1`.
- A missing or wrong-size second bank fails loudly at open (`cannot open second bank ...` / `second bank size mismatch
  ...`, naming `--ssd2` / `SLENDER_NC_BANK2`, the path and the expected bytes); it never falls back to one drive
  silently.
- **Verified:** on the synthetic checkpoint (2,228,224-byte bank: 2 MoE blocks x 8 experts), the default path, the
  `--ssd`/`--ssd2` path, and `--ssd`/`--ssd2 --ram-cache-gib 0 --vram-slots 8 --host-embed` (pure SSD streaming) all
  produced the same 8 argmaxes and **8/8 logits files bitwise identical** to the pre-change baseline. The real 95B
  was not re-measured with two drives, so no dual-SSD speedup number is claimed here; this is a correctness check.
- The setup wizard can copy the bank for you: `python tools/slender_setup.py --model nemochonk --ssd2 <second drive or
  bank path>` copies the bank in 64 MiB chunks with percent progress (to a `.part` file, then an atomic replace) and
  wires `--ssd`/`--ssd2` into the launcher and preset. With an explicit `--ssd2` and no `--no-pack`/`--dry-run` the
  copy runs automatically; the interactive wizard asks before copying (default yes; only an explicit `n`/`no` skips);
  `--no-pack` prints the manual copy command and `--dry-run` prints the planned copy, and both still wire the paths.
  To copy by hand: `copy "<drive1>\nc_experts.bank" "<drive2>\nc_experts.bank"`
  (Windows) or `cp "<drive1>/nc_experts.bank" "<drive2>/nc_experts.bank"` (Linux), then pass both paths as above.

### Server launch and Web UI

```
python -m server -m "<snapshot_dir>" --ssd "<bank_path>\nc_experts.bank" [--ssd2 "<bank2_path>\nc_experts.bank"] --ctx 4096 --port 8080
```

- **`python -m server`** is the HTTP server and Web UI (default port 8080; `--port` belongs to the server only).
  **`slenderengine --serve`** is the internal stdin/stdout worker (`READY` / `GEN` / `GENI` / `BGEN`) that the server
  supervises; it has no HTTP port. Under `--serve` the worker prints `INFO batch_slots=1` then `READY ...`.
- The server auto-discovers `build/<preset>/slenderengine[.exe]` (and `build/<preset>/Release/`); if you built
  somewhere else, pass `--bin-dir build/<preset>`. When no binary is found it fails with a message listing the
  directories it searched and how to build one.
- The server's `--ctx` (alias `--max-context`) takes an integer, e.g. `--ctx 4096`. The engine CLI also accepts
  `-c 262k`-style sizes, which the server does not.
- `--ssd` / `--ssd2` take the bank **file** paths on the server too. `--ram` / `--ram-cache-gib`,
  `--host-embed` / `--no-host-embed`, and `--vram-slots` work through the server the same way as on the engine CLI.
- `--model-dir <parent>` lists the `params.json` snapshot directory in the Web UI **Model Switcher** (native
  `params.json` NemoChonk snapshots and `config.json` + `.safetensors` directories are now listed alongside `.gguf`
  files; the NemoChonk entry reports arch `nemochonk`, context from `max_position_embeddings`, blocks from
  `n_layers`, and quant from `moe.experts_fake_quant`, e.g. MXFP4).
- **Unsupported flags are warned about and dropped** (never silently ignored): NemoChonk warns and drops `--kv`,
  `--lora`, `--draft`, `--spec`, `--pack`, `--mtp`, `--mmproj`, `--vram-budget`, `--host-cap`, `--reserve-mib` and
  the Qwen4-only resident/cache flags; `--pack` hints to use `--model <snapshot_dir>` + `--ssd`, and `--ssd-stripe`
  hints to use `--ssd`/`--ssd2`. NemoChonk has a fixed FP8 KV cache and no vision, LoRA or speculative decoding.
  (`--tp` is not a soft warning: a `--tp > 1` / `--tp auto` request on NemoChonk fails with a clear error — see
  Single-slot below.)
- **Single-slot:** the engine reports `INFO batch_slots=1`; `--batch > 1` is clamped to 1 with a `[warn]` line and
  the server sends solo `GEN` (never a `BGEN` the engine would reject). `--tp` is Qwen4 / Flash-Next only:
  `--tp > 1` or `--tp auto` on NemoChonk fails with a clear error; use `--gpu <id>` to pick a card.
- Day-0 is greedy and text only. Chat uses the Mistral v15 template and the Tekken v15 tokenizer (the server detects
  `tekken.json`); tool and image layouts are not wired for this format yet.

### Reasoning budget

The model writes a `[THINK]...[/THINK]` trace even at `reasoning_effort: "low"`, and `--n` counts those tokens.
Give it room: Prompt A (`What is 2 + 2?`, effort `low`) needed **46 generated tokens including EOS** before the
final answer, and a haiku request needed more than 32. With a small `--n` the output stops mid-trace; that is a
token budget limit, not an error. `--n 128` or `--n 192` is a reasonable start for short answers.

## 3. Tokenizer and chat template

The exact v15 tokenizer is `tools/tekken_tokenizer.py`, wired into `tools/slender_tokenizer.py` and `server/chat.py`.
It is standard-library Python and auto-detects `<model_dir>/tekken.json`:

```
python tools/slender_tokenizer.py --model "<snapshot_dir>" --encode-file prompt.txt
python tools/slender_tokenizer.py --model "<snapshot_dir>" --decode "34,1073,..."
python tools/slender_tokenizer.py --model "<snapshot_dir>" --decode-file run.metrics.json
python tools/slender_tokenizer.py --model "<snapshot_dir>" --encode-chat --user "What is 2 + 2? Answer in one short sentence." --reasoning-effort low
```

- `--encode` / `--encode-file` print comma-separated IDs; `--decode` takes comma/space-separated IDs;
  `--decode-file` accepts a text list, an engine `gen: ...` line, a JSON list, or a metrics JSON with
  `gen_ids`/`token_ids`/`ids`.
- `--encode-chat` renders the Mistral v15 template for `--user` (and optional `--system`) and prints its IDs;
  `--reasoning-effort low|high|max` defaults to `high`; `--show-prompt` prints the rendered prompt to stderr.
- Python API: `from tools.slender_tokenizer import open_tokenizer; tok = open_tokenizer(snapshot); ids = tok.encode(text); text = tok.decode(ids)`.
  `open_tokenizer` checks `tekken.json` first, then a pack `tokenizer/` directory, then a GGUF file.
- v15 is exact byte-level BPE: the text is split with the model's `config.pattern` and the lowest-rank adjacent byte
  pair is merged repeatedly. It is **not** greedy longest-match (`haiku` is the usual counterexample). Special tokens
  are IDs `0..999` (`<s>`=1, `</s>`=2, `[INST]`=3, `[/INST]`=4, `[SYSTEM_PROMPT]`=17, `[/SYSTEM_PROMPT]`=18,
  `[THINK]`=34, `[/THINK]`=35, `[MODEL_SETTINGS]`=36, `[/MODEL_SETTINGS]`=37); regular tokens are `1000 + rank`.
- Do not pass a prompt with inline JSON quotes through PowerShell 5.1's native-argument handling (`--encode '...'`):
  the embedded `"` are stripped. Use `--encode-file`, `--encode-chat`, or the Python API.

Chat template (`server/chat.py`):

```
<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS][INST]{user}[/INST]
```

Without a system prompt the `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` block is omitted. `reasoning_effort` defaults to
`high`; the model's enum is `low`, `high`, `max` (aliases: `minimal` -> `low`, `medium` -> `high`, `xhigh` -> `max`,
`none`/`off`/`disabled` -> `low`; there is no off switch in the model's own settings). An unknown value raises
`ValueError` (HTTP 400 in the server). `ChatFormatter.from_model(<snapshot_dir>)` detects `tekken.json` and selects
this format (family `mistral`, `think_style="mistral"`, EOS `</s>` and `[INST]`); the model's
`[THINK]...[/THINK]` content is split from the visible answer by `server/parsers.py` and reaches the server's
reasoning fields (OpenAI `reasoning_content`, Anthropic `thinking`, Responses `reasoning` summary).

Multi-turn history is rendered as the header once followed by `[INST]user[/INST]assistant</s>` per completed turn,
with the generation prompt ending at `[/INST]`. Tools and images are not rendered for this format on the Day-0 path
(no verified Mistral tool/image layout has been wired yet).

Unit tests: `tests/server/test_nemochonk_mistral_v15.py` checks the Prompt A/Prompt B IDs, round-trips, template
rendering (with/without system, `low`/`high`/`max`), literal protection, `[THINK]` parsing (one-shot, streaming,
unclosed), and a mock-engine API end-to-end assertion that the engine receives the 29 Prompt A IDs. The tokenizer and
chat layers are tested there; a full HTTP server run of the 95B was not measured in this phase (the CLI path below is
what was measured).

## 4. Measured Day-0 behaviour

| Metric | Measured |
| --- | --- |
| Bank pack | 47,915,728,896 B; 121.5 s loop (0.37 GiB/s); 129.3 s end to end; 4K-aligned |
| Load (spawn -> `nemochonk: opened`) | **94.4 s** for the Prompt A `--n 96` run; 96-101 s across the other warm runs; 118.3 s on the first run ever (cold page cache / first CUDA context) |
| Prefill | 29 tokens in 12.1-13.0 s = **2.2-2.4 tok/s** (token-by-token, no chunking) |
| Decode | **2.6-3.0 tok/s** (24 tokens in 8.3 s; 46 tokens in 15.3 s) |
| VRAM peak (`nvidia-smi`) | **8,001-8,400 MiB total** on a 12,282 MiB card (desktop baseline 621-868 MiB), peak delta 7.25-7.56 GiB; ~3.8-4.1 GiB headroom. The 2a.2 projection for weights+pager+state at `HOST_EMBED=1` is 6.868 GiB; the rest is CUDA/WDDM context. |
| Host RAM | Anonymous use ~**9.5 GiB** = 8 GiB pinned RAM cache + 1.5 GiB host embeddings. Peak working set **11,675 MiB** during load (the mmapped shard pages, released before the RAM cache is pinned); post-load working set **~10.0 GiB**; minimum system-available RAM **10.78 GiB** in the `--n 96` run (12.52 GiB after load). |
| Pager (Prompt A, `--n 96`) | 20,720 expert fetches = 74 forwards x 280 (28 MoE blocks x top-10): 6,023 NVMe reads, 14,697 RAM hits; 2,570 RAM slots, 32 VRAM slots, `bf16_trunk=0` |
| 2-token RAM vs cold check | `--tokens 1,3 --n 2 --ctx 256` with `SLENDER_NC_RAM_CACHE_GIB=8` vs `0`: same generated IDs `[1408, 2025]`, **logits bitwise identical** (0 / 524,288 floats differ); RAM arm 840 fetched / 696 NVMe / 144 RAM hits, cold arm 840 / 840 / 0 |

Prompt A (`What is 2 + 2? Answer in one short sentence.`, `reasoning_effort: "low"`, `--n 96 --ctx 4096 --stop-eos`)
generated 46 tokens and stopped on EOS (ID 2):

```
[THINK]I need respond to user simple arithmetic one short sentence. I'll respond "2 + 2 = 4." Ensure one short sentence. No need identity. Respond concise.[/THINK]2 + 2 = 4.</s>
```

The first 24 generated tokens and their logits rows are bitwise identical to the `--n 24` run from Phase 2b.1
(6,291,456 floats, max abs diff 0.0); all 46 dumped rows are finite (0 NaN / 0 Inf) and every row's argmax equals
its generated token.

The 9.8 GiB of file-backed shard pages that used to overlap the pinned RAM cache are gone: in Phase 2b.1 the same
load peaked at 19,756 MiB working set with 2.5 GiB minimum available RAM; after scoping the checkpoint to
`load_weights()` (so the four shard mappings are unmapped before the pager allocates the cache) the peak is
11,675 MiB and the minimum available RAM is 10.78 GiB. A same-command 2-token before/after pair fell from
19,756 MiB / 3.64 GiB available to 11,675 MiB / 9.05 GiB available, with bitwise-identical logits.

## 5. Limits and troubleshooting

- **Speed is Day-0.** Everything is token-by-token: prefill costs ~0.4-0.45 s per prompt token and decode ~0.33-0.36 s
  per token on this card. No chunked or batched prefill, no MTP/DFlash2, no vision, no speculative decoding, and one
  sequence (1 slot). A long prompt costs its length in prefill time; there is no KV streaming or sliding window.
- **Greedy only.** The CLI runtime path ignores sampling flags and always picks the argmax. No temperature/top-p.
- **Thinking is on.** The model always emits `[THINK]...[/THINK]`, including at `reasoning_effort: "low"`; there is no
  off switch. Give `--n` enough room for the trace plus the answer, or the cut lands mid-thought.
- **RAM.** The pinned cache is now auto-sized: `clamp(available host RAM - 10 GiB, 0, 8 GiB)` (0 = pure SSD streaming
  when <= 10 GiB is available). On the 32 GB measured PC that gives 8 GiB; on a smaller machine lower it with
  `--ram-cache-gib` / `--ram` (e.g. 4) or set 0 for cold NVMe streaming. The 2-token check shows the same bits
  either way. `--host-embed` / `--no-host-embed` (or `SLENDER_NC_HOST_EMBED`) trades the 1.5 GiB host embedding for
  ~1.5 GiB more VRAM; auto keeps the embedding in host RAM when free VRAM is below 10.5 GiB.
- **VRAM.** A 12 GB card fits with ~3.8-4.1 GiB headroom; smaller cards were not measured. The auto host-embed rule
  targets 8-10 GB cards by keeping the 1.5 GiB embedding table in host RAM, but no card below 12 GB was measured.
  If the driver context uses more than expected, close other GPU apps.
- **Primary bank missing or wrong size.** `NEMOCHONK pager: primary bank open failed: DirectFile: cannot open
  <path>: ...` means `--ssd`/`--bank` (or `SLENDER_NC_BANK`) points at a file that is not there; the error appends a
  hint with the exact `nc_pack_bank <model_dir> <out_bank>` command and the ways to point at an existing bank
  (`--ssd <path>` / `--bank <path>` / `SLENDER_NC_BANK=<path>`). `NEMOCHONK pager: bank size mismatch for <path>
  (expected 47915728896 bytes, got <N>)` means the file is not the 47,915,728,896-byte bank for this checkpoint
  (wrong path, partial pack, or a different model): re-run `nc_pack_bank` and check `--ssd`.
- **Second bank missing or wrong size.** `NEMOCHONK pager: cannot open second bank (--ssd2 / SLENDER_NC_BANK2) at
  <path2> (expected 47915728896 bytes; it must be a full copy of the first bank <bank>)` means the second drive has no
  bank yet: copy the bank there, or drop `--ssd2` / `SLENDER_NC_BANK2` to use one drive. `NEMOCHONK pager: second bank
  size mismatch for <path2> (--ssd2 / SLENDER_NC_BANK2): expected 47915728896 bytes, got <N> bytes; ... copy the bank
  file to <path2>, or drop --ssd2 / SLENDER_NC_BANK2 to use a single drive` means the second file is not a full copy
  (a partial split is not supported). The primary bank still goes in `--ssd`; the snapshot goes in `--model`.
- **Bad flag values.** `nemochonk: invalid --ram-cache-gib value '...' (expected a non-negative number of GiB; 0 =
  pure SSD streaming)`, `nemochonk: invalid --vram-slots value '...' (expected an integer in 1..1024)`,
  `nemochonk: invalid --ctx value '...' (expected a positive integer)` and `nemochonk: --host-embed does not take a
  value` are rejected up front. `--host-embed=1` is not accepted; use `--host-embed` or `--no-host-embed`.
- **Output looks like a truncated thought.** That is the `--n` budget; raise it. A stop at ID 2 (`</s>`) is a clean
  end of turn. With `--dump-full-logits`, check finiteness if you suspect a numerical problem; the real checkpoint
  produced 0 NaN/Inf across Prompt A and Prompt B.
- **No tool/image rendering.** The Mistral v15 chat path renders system/user/assistant text only; tool and image
  layouts are not wired for this family yet.
- **Build.** This page was measured on a CUDA (sm_89) build (Ninja Release) from a standalone build directory; preset
  builds now put the same binaries in `build/<preset>/`. The build was configured with `SLENDER_NATIVE_EXPERTS=ON`,
  `SLENDER_GGML_DIR=<pinned llama.cpp>` and `SLENDER_BUILD_SPLIT=OFF`. `nc_pack_bank` is a standard target, not a
  test-only one, so `SLENDER_BUILD_TESTS=ON` is not needed to build or run it. HIP/Metal builds of
  `src/models/nemochonk` were not tested.

## 6. Tests

```
ctest --test-dir "build/<preset>" --output-on-failure -R "nemochonk_unit_test|runtime_registry_test"
python -m pytest tests/server/test_nemochonk_mistral_v15.py -q -p no:cacheprovider --basetemp=<writable dir>
python -m pytest tests/server -q -p no:cacheprovider --basetemp=<writable dir>
python -m pytest tools/test_slender_tokenizer.py tools/test_tokenizer_plain_spans.py -q -p no:cacheprovider
```

`ctest` needs a build configured with `-DSLENDER_BUILD_TESTS=ON`. If pytest reports `PermissionError` on its
`tmp_path` base (a stale `%TEMP%\pytest-of-<user>` ACL on some Windows machines), pass
`--basetemp=<writable dir>` as shown. The tokenizer tests skip cleanly when the snapshot or the llama.cpp vocab
vectors are not present.
