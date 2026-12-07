# In-Process Vision (`libstrata_vision`)

SlenderEngine includes a built-in, in-process CUDA vision encoder (`libstrata_vision`) for **Qwen4-35B-A3B** (Qwen3-VL projector) and **Gemma 4 26B-A4B** (SigLIP2 projector).

> [!NOTE]
> The legacy external `strata-vision` subprocess (and its separate `llama.cpp` build step / 2 GiB VRAM reserve) is **retired** for Qwen4 and Gemma 4. Vision runs directly inside `slenderengine` with **0 MiB VRAM at rest**.

---

## How It Works

- **0 MiB VRAM at rest:** The `mmproj` GGUF weights stay staged in pinned host RAM and stream layer-by-layer through a 2-slot CUDA pipeline only while an image is actively being encoded. Text-only requests pay **zero VRAM penalty** and keep every expert cache slot.
- **Automatic sibling discovery:** Place any `*mmproj*.gguf` file (for example `mmproj-F16.gguf` or `mmproj-BF16.gguf`) in the same directory as your model GGUF. SlenderEngine prefers `mmproj-F16.gguf` over `mmproj-BF16.gguf` automatically.
- **Explicit override & opt-out:**
  - `--mmproj <path>` — explicitly load a specific `mmproj` GGUF file (also accepted on `python3 -m serve.server`).
  - `--no-mmproj` (alias: `--no-vision`) — disable vision and suppress automatic sibling `*mmproj*.gguf` discovery.
  - `--vision-max-tokens N` (Qwen4, default `4096`) / `--vision-budget N` (Gemma 4, default `280`) — cap visual tokens per image.

---

## Out-of-the-Box Serving (`--serve` + `serve/server.py`)

When running `python3 -m serve.server` with `slenderengine --serve`, images work out of the box through **`InProcPictures` + `GENI` / `BGENI`**:

1. `serve/server.py` accepts OpenAI `image_url` parts (`data:` base64 URLs, `http(s)://` URLs, or local file paths) and Anthropic `image` blocks, as well as drag-and-drop uploads in the Web UI.
2. JPEG, PNG, BMP, and GIF pass through directly; WebP, TIFF, and AVIF are normalized to PNG when Pillow is installed.
3. `InProcPictures` computes a stable 64-bit content hash (`img_keys=`) so repeated turns in the same image conversation hit the engine's KV / prefix cache without re-encoding or re-prefilling.
4. `serve/server.py` sends normalized image path(s) to the worker over `GENI` / `BGENI`, and `slenderengine` encodes them in-process via `libstrata_vision` and expands the image placeholder (`<|image_pad|>` on Qwen4, `<|image|>` on Gemma 4) to the exact visual token count before prefill.

```bash
# Zero-config worker with automatic sibling *mmproj*.gguf discovery
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Explicit mmproj path via serve/server.py (no separate vision binary or 2 GiB reserve)
python3 -m serve.server --engine strata --config server-qwen4.json --mmproj models/mmproj-F16.gguf --port 8095

# Disable vision auto-discovery
python3 -m serve.server --engine strata --config server-qwen4.json --no-mmproj --port 8095
```

### OpenAI API Example

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="none")
img_b64 = base64.b64encode(open("photo.png", "rb").read()).decode()

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": "Describe what is in this image."},
        ],
    }],
)
print(resp.choices[0].message.content)
```

---

## Direct CLI Examples (`--image`)

```bash
# Qwen4-35B-A3B direct CLI image prompt (auto-expands <|image_pad|>)
slenderengine \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj models/mmproj-F16.gguf \
  --vision-max-tokens 4096 \
  --image photo.png \
  --tokens-file prompt_with_image_pads.ids \
  -c 16k --kv int8 --max-new 128

# Gemma 4 26B-A4B direct CLI image prompt (auto-expands <|image|>)
slenderengine \
  -m models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mmproj models/mmproj-F16.gguf \
  --vision-budget 280 \
  --image photo.png \
  --tokens-file prompt_with_image_token.ids \
  -c 16k --kv q8_0 --max-new 128
```

- **Pre-encoded embeddings (`--emb`):** Both CLI and `--serve` also continue to accept pre-encoded `SVE1` embedding files via `--emb <path>` (used by Qwen3.6 `--vision --emb` or offline embedding tests).
- **Measured vision latency:** See [BENCHMARKS.md](BENCHMARKS.md) for verified encode timings (e.g., Qwen4 `mmproj-F16`: `23 ms` at 256 px / `216 ms` at 1024 px on RTX 5060 Ti 16 GB, `0 MiB` VRAM at rest).
