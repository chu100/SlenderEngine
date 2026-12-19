# NemoChonk-Nano-95B-A7B on a 12 GB card (Day-0)

This page is for running [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on the `nemochonk` engine path (`src/models/nemochonk/`). The engine runs the real 95B checkpoint token by token:
an exact CUDA forward, MXFP8/FP8 trunk linears (BF16 for the plain weights, 1.03125 B/param for the 104
`qscale_weight` linears), routed MXFP4 experts paged from a 4K-aligned NVMe bank through a bounded pinned-RAM cache
into 32 VRAM staging slots, and untied FP32 logits. The Python layer ships the exact Tekken v15 tokenizer and the
Mistral v15 chat template (`tools/strata_tokenizer.py`, `server/chat.py`).

> **Measured on:** RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5-6000, two NVMe SSDs, Windows 11, CUDA 13.4 (sm_89),
> `NemoChonk-Nano-95B-A7B-Preview` snapshot of 2026-12-18, greedy, `STRATA_NC_HOST_EMBED=1`,
> `STRATA_NC_RAM_CACHE_GIB=8`, `--ctx 4096`. Other cards and PCs will differ.

**Day-0 means correctness first.** The forward is token-by-token (no chunked/batched prefill, MTP, vision or
speculative decode) and greedy argmax is the only sampling on this path. Expect single-digit tok/s on this card; the
numbers below are a verified baseline, not a speed target. Everything in this page was run on the PC above unless
marked otherwise.

## What you need

- The Hugging Face snapshot directory, containing `params.json`, `consolidated.safetensors.index.json`, the four
  `consolidated-*-of-00004.safetensors` shards, and `tekken.json`. Treat it as read-only; never write the bank or
  logs into it.
- About 45 GiB free on a fast drive for `nc_experts.bank` (44.625 GiB).
- A 12 GB NVIDIA GPU and 32 GB of system RAM. The engine must be built with `STRATA_ENABLE_CUDA=ON` (the fork's
  build directory is `build/`; `slenderengine.exe --families` lists `nemochonk`).
- Python 3 for the tokenizer/chat tools; the Tekken v15 path is standard library only (the web server needs its
  usual Python packages).

## 1. Pack the routed-expert bank once

The engine does not read the ~44.6 GiB of routed-expert tensors from the shards at open. Pack them once with
`nc_pack_bank` (`tests/models/nc_pack_bank.cpp`), writing the bank **outside** the snapshot:

```
build\nc_pack_bank.exe "<snapshot_dir>" "<bank_path>\nc_experts.bank"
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

Point `STRATA_NC_BANK` at the bank. The engine falls back to `<model_dir>/nc_experts.bank` when the variable is
unset, which would put the bank inside the snapshot; prefer the environment variable.

## 2. Run the engine

PowerShell:

```
$env:STRATA_NC_BANK = "<bank_path>\nc_experts.bank"
$env:STRATA_NC_HOST_EMBED = "1"
$env:STRATA_NC_RAM_CACHE_GIB = "8"
build\slenderengine.exe --model "<snapshot_dir>" --tokens <comma-separated ids> --n 128 --ctx 4096 --stop-eos
```

`cmd.exe` uses `set STRATA_NC_BANK=...` for the same variables.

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
  VRAM slots), the timing line, and the pager line:
  `nemochonk: experts fetched N (nvme reads X, ram hits Y), ram slots S, vram slots V, bf16_trunk=0`.

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `STRATA_NC_BANK` | `<model_dir>/nc_experts.bank` | Path to the packed expert bank. Set it to keep the snapshot read-only. |
| `STRATA_NC_HOST_EMBED` | `0` | `1` keeps `tok_embeddings.weight` (1.5 GiB BF16) in host RAM and uploads one row per token; recommended on a 12 GB card. `0` puts the full table in VRAM. |
| `STRATA_NC_RAM_CACHE_GIB` | `8` | Pinned host-RAM expert cache. `8` GiB = 2,570 records; `0` = pure cold streaming through one pinned staging record. Never leave it unbudgeted on a 32 GB PC. |
| `STRATA_NC_VRAM_SLOTS` | `32` | VRAM expert staging slots (32 slots = 107 MB). |
| `STRATA_NC_BF16_TRUNK` | `0` | `1` stores the 104 qscale linears as BF16 instead of MXFP8 (reference/control; more VRAM). |
| `STRATA_NC_DUMP_TENSORS` | unset | Directory for raw FP32 tensor dumps (diagnostics only; unset = no dump work). |

### Reasoning budget

The model writes a `[THINK]...[/THINK]` trace even at `reasoning_effort: "low"`, and `--n` counts those tokens.
Give it room: Prompt A (`What is 2 + 2?`, effort `low`) needed **46 generated tokens including EOS** before the
final answer, and a haiku request needed more than 32. With a small `--n` the output stops mid-trace; that is a
token budget limit, not an error. `--n 128` or `--n 192` is a reasonable start for short answers.

## 3. Tokenizer and chat template

The exact v15 tokenizer is `tools/tekken_tokenizer.py`, wired into `tools/strata_tokenizer.py` and `server/chat.py`.
It is standard-library Python and auto-detects `<model_dir>/tekken.json`:

```
python tools/strata_tokenizer.py --model "<snapshot_dir>" --encode-file prompt.txt
python tools/strata_tokenizer.py --model "<snapshot_dir>" --decode "34,1073,..."
python tools/strata_tokenizer.py --model "<snapshot_dir>" --decode-file run.metrics.json
python tools/strata_tokenizer.py --model "<snapshot_dir>" --encode-chat --user "What is 2 + 2? Answer in one short sentence." --reasoning-effort low
```

- `--encode` / `--encode-file` print comma-separated IDs; `--decode` takes comma/space-separated IDs;
  `--decode-file` accepts a text list, an engine `gen: ...` line, a JSON list, or a metrics JSON with
  `gen_ids`/`token_ids`/`ids`.
- `--encode-chat` renders the Mistral v15 template for `--user` (and optional `--system`) and prints its IDs;
  `--reasoning-effort low|high|max` defaults to `high`; `--show-prompt` prints the rendered prompt to stderr.
- Python API: `from tools.strata_tokenizer import open_tokenizer; tok = open_tokenizer(snapshot); ids = tok.encode(text); text = tok.decode(ids)`.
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
| 2-token RAM vs cold check | `--tokens 1,3 --n 2 --ctx 256` with `STRATA_NC_RAM_CACHE_GIB=8` vs `0`: same generated IDs `[1408, 2025]`, **logits bitwise identical** (0 / 524,288 floats differ); RAM arm 840 fetched / 696 NVMe / 144 RAM hits, cold arm 840 / 840 / 0 |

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
- **RAM.** 32 GB is recommended with `STRATA_NC_RAM_CACHE_GIB=8` + `STRATA_NC_HOST_EMBED=1` (about 9.5 GiB anonymous
  host use plus reclaimable page cache). For less host RAM, lower `STRATA_NC_RAM_CACHE_GIB` (e.g. 4) or set it to 0
  for cold NVMe streaming; the 2-token check shows the same bits either way. `STRATA_NC_HOST_EMBED=0` trades the
  1.5 GiB host embedding for ~1.5 GiB more VRAM.
- **VRAM.** A 12 GB card fits with ~3.8-4.1 GiB headroom; smaller cards were not measured. If the driver/driver
  context uses more than expected, close other GPU apps.
- **Bank size mismatch.** `NEMOCHONK pager: bank size mismatch ...` means the bank is not the 47,915,728,896-byte
  file for this checkpoint (wrong path, partial pack, or a different model). Re-run `nc_pack_bank` and check
  `STRATA_NC_BANK`.
- **Output looks like a truncated thought.** That is the `--n` budget; raise it. A stop at ID 2 (`</s>`) is a clean
  end of turn. With `--dump-full-logits`, check finiteness if you suspect a numerical problem; the real checkpoint
  produced 0 NaN/Inf across Prompt A and Prompt B.
- **No tool/image rendering.** The Mistral v15 chat path renders system/user/assistant text only; tool and image
  layouts are not wired for this family yet.
- **Build.** This page was measured on a CUDA (sm_89) build from `build/` configured with
  `STRATA_NATIVE_EXPERTS=ON`, `STRATA_GGML_DIR=<pinned llama.cpp>`, `STRATA_BUILD_SPLIT=OFF`. HIP/Metal builds of
  `src/models/nemochonk` were not tested.

## 6. Tests

```
ctest --test-dir "<build_dir>" --output-on-failure -R "nemochonk_unit_test|runtime_registry_test"
python -m pytest tests/server/test_nemochonk_mistral_v15.py -q --basetemp=<writable dir>
python -m pytest tests/server -q --basetemp=<writable dir>
python -m pytest tools/test_strata_tokenizer.py tools/test_tokenizer_plain_spans.py -q
```

If pytest reports `PermissionError` on its `tmp_path` base (a stale `%TEMP%\pytest-of-<user>` ACL on some Windows
machines), pass `--basetemp <writable dir>`. The tokenizer tests skip cleanly when the snapshot or the llama.cpp
vocab vectors are not present.
