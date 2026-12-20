# Qwen3.6-35B-A3B: RAM-Paged 262K KV, Parallel Requests & Tuning

This page covers running [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (35B MoE, 3B active, 256 experts, top-8) on SlenderEngine (`qwen35moe`).

> [!NOTE]
> - **12 GB VRAM / 262K Context Guide:** See **[archive/QWEN36-12GB.md](archive/QWEN36-12GB.md)** and **[HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#1216-gb-vram-rtx-4070-ti--rtx-5060-ti--rtx-3060-12-gb)** (`--kv q8_0 --kv-ram` / `SLENDER_Q36_KV_RAM=1`).
> - **Current Benchmarks:** See **[BENCHMARKS.md](BENCHMARKS.md)** and **[archive/QWEN36-12GB.md](archive/QWEN36-12GB.md)** (legacy Slender 0.1.45 tables have been removed).
> - **Environment variables:** Canonical prefix is `SLENDER_*` (`slenderengine --help-env`); legacy `SLENDER_*` aliases remain accepted.

## Quick Start

```bash
# Qwen3.6-35B-A3B with 262K host-paged KV on 12 GB VRAM + built-in MTP
slenderengine -m models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -c 262k --kv q8_0 --kv-ram --mtp 2 --vram-budget auto --bench-pp 512 --bench-tg 128

# Concurrent serving (2–8 batch slots)
slenderengine --serve -m models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -c 32k --kv q8_0 --batch 4 --batch-mtp --mtp 2
```

## Pictures

- For **Qwen4-35B-A3B** and **Gemma 4 26B-A4B**, SlenderEngine uses built-in **in-process vision (`libslender_vision`, 0 MiB VRAM at rest)** via `--mmproj` / automatic sibling `*mmproj*.gguf` discovery — see [VISION.md](VISION.md).
- On **Qwen3.6-35B-A3B**, the engine accepts pre-encoded `SVE1` embeddings (`--vision --emb <file>` / `GENI`) and places them at `<|image_pad|>` spans with interleaved 2-D M-RoPE (rotary sections 11 / 11 / 10). Pictures work with batching, MTP drafts, and the conversation prefix cache.

## Several requests at once

`"parallel": N` in the model's config (`slender-qwen36-<size>.json`) or `--parallel N` makes the engine keep N
conversations open (`--batch N`, up to 8) and decode them together. Every window carries one token of each
conversation, so the dense weights, the head and every routed expert that conversations share are read once for all of
them. The server speaks the same engine protocol as for Flash-Next ([BATCHING.md](BATCHING.md)).

A new request waits only for the read of its own prompt, which runs between the decode windows of the others. A
conversation continues in the slot that holds its start, or the engine copies the longer held start from another slot.
A request that runs alone (the solo path, with its MTP drafts) moves into a batch slot when another arrives, and back
when it is alone again, and gives the same text either way.
`SLENDER_Q36_READ_WINDOWS=4` lets the decoding slots produce more tokens during a long prompt read, at the cost of a
slower read. The default is one decode window per chunk.

**MTP drafts.** A request that has the engine to itself keeps its MTP drafts. With several requests the batch window has
no drafts unless `--batch-mtp` is in the config's `args` (opt-in). Each slot's window then also carries the proposal its
MTP block made, one per slot, up to the rows to spare in the 8-row window.

**What a slot costs.** Each slot keeps its own cache in VRAM: 1.5 GB at a context of 32K (fp32 keys and values of the 10
attention layers and the MTP block, 45 KB per token) and 0.07 GB of recurrent state. Setup writes the context for one
conversation, so N slots take N times that from the room the experts would have. On a card that does not hold every
expert (12 and 16 GB, the hybrid mode) the expert slots lose that room, and a batch reads more distinct experts from RAM.

Setup offers `--parallel` where the sessions do not eat the experts' room, says the price in the same breath and asks
"How many requests at once?" Enter keeps one at a time, and any number you give is kept.

| Card type | Slots setup offers |
| --- | --- |
| Every expert still fits | Up to 3 to 4 (3 on a 32 GB card at 32K) |
| Hybrid mode | The count whose sessions take at most 35% of the room the experts would have. 12 GB: 4 slots at 8K, none at 32K. 16 GB: 2 slots at 32K. |

The engine says what the sessions take before it allocates them and refuses, with the numbers, a count that cannot fit.

In the hybrid mode the text of a request can differ a little between running alone and running beside others. The
experts that sit on the GPU or on the CPU change with the routing of all the requests, and the two compute with
different rounding. With the slot tables fixed (`SLENDER_Q36_FIXED_SLOTS=1`, a test setting) every slot equals its solo
run there too.

## Prompt chunk

The MoE prompt kernels read every expert once per chunk, so a bigger chunk feeds them more rows per expert. With every
expert in VRAM the engine takes the largest of 4096 / 2048 / 1024 that fits beside the experts, the 0.77 GiB reserve
and the sessions' caches.

| Situation | Chunk |
| --- | --- |
| Every expert in VRAM, 8K to 64K context | 4096 |
| Every expert in VRAM, 100K context | 2048 |
| Every expert in VRAM, 131K context | 512 |
| `--batch 2..4` | 1024 at most, so the other slots are not held for a whole chunk |
| `--batch 8` | 512 |
| Hybrid mode | 2048; 1024 or 512 on a card with 7.5 or 5.5 GiB free |

In the hybrid mode a bigger chunk takes expert slots (an RTX 3060 at chunk 4096 read prompts 5% faster and decoded 13%
slower). `--prefill 512` (or `SLENDER_Q36_CHUNK=512`) gives the 512 size, and then the text is the base engine's, bit
for bit. The chunk size changes the GEMM tiles the BLAS picks and with them the last bits of the prompt state. This is
the size of the llama.cpp CPU-against-HIP difference on the same file, not a quality loss. A prompt shorter than the
chunk (every chat turn after the first) is one chunk either way.

## Speed and exactness

Every change on the decode path gives the old kernels' bits. `SLENDER_Q36_VERIFY=1 slenderengine ... --no-graph` runs the old
kernel beside each new one on the real activations and compares them bit for bit. `SLENDER_Q36_OLD_KERNELS=1` switches
the new kernels off. Gate/up for Q4_K experts uses the V2K kernels (`SLENDER_EXPERT_V2K`, the default on gfx12).

For current verified Qwen3.6-35B-A3B benchmarks, see **[BENCHMARKS.md](BENCHMARKS.md)** and **[archive/QWEN36-12GB.md](archive/QWEN36-12GB.md)**.

## Limits

- Eight slots at most (the window holds 8 rows). `--batch-mtp` shares those rows between slots and proposals.
- A sampling request in a batch decodes one token per window without proposals.
- `logit_bias` is not available on this engine path. The server refuses a request that has it (as it does with
  `--batch` for Flash-Next).
- A slot that stopped being alone goes back to the solo path only through the server's own hand-over. The MTP block's
  cache has holes for the tokens a slot decoded in batch windows, so the drafts of a later solo stretch are a little
  worse. The text is not affected.
- Intel Arc (SYCL) and Mac do not run this family.

## Testing

The gates are in `tools/qwen35/` and talk to the engine through its serve protocol (no server needed). Run them under
the box's GPU lock.

| Script | Checks |
| --- | --- |
| `q36_solo_gate.py` + `q36_cmp_gate.py` | The 10 parity prompts x 128 greedy tokens through `GEN`, compared with another build's. |
| `q36_batch_gate.py --slots N --waves --long 2500` | Every slot's tokens equal its solo tokens, slots reused, a long prompt read beside decoding slots. |
| `q36_proto_edge.py` | `max_new` 1, `BSTOP`, a busy slot, `STOP` during a prompt read, held-state reuse, sampled requests, the context's end. |
| `q36_interleave_probe.py` | What the decoding slots see while a long prompt is read. |
| `q36_vision_cmp.py` (with `q36_mtmd_dump.cpp` built against llama.cpp) | The picture comparison against llama.cpp. |
| `q36_vision_proto.py` | Pictures through `GENI` / `BGENI` (solo, in a batch, the conversation cache). |
| `q36_vision_serve.py`, `q36_serve_par.py`, `q36_serve_handoff.py` | The same through the server. |
| `q36_par_bench.py` | The aggregate-throughput A/B against `llama-server -np N`. |

## Current Benchmarks

Legacy upstream Slender 0.1.45 Qwen3.6 tables previously listed here have been removed. See **[BENCHMARKS.md](BENCHMARKS.md)** and **[archive/QWEN36-12GB.md](archive/QWEN36-12GB.md)** for current verified SlenderEngine measurements.
