# In-Process Vision (`libslender_vision`)

SlenderEngine includes a built-in, in-process CUDA vision encoder (`libslender_vision`) for **Qwen4-35B-A3B** (Qwen3-VL projector) and **Gemma 4 26B-A4B** (SigLIP2 projector).

> [!NOTE]
> The legacy external `slender-vision` subprocess (and its separate `llama.cpp` build step / 2 GiB VRAM reserve) is **retired** for Qwen4 and Gemma 4. Vision runs directly inside `slenderengine` with **0 MiB VRAM at rest**.

---

## How It Works

- **0 MiB VRAM at rest:** The `mmproj` GGUF weights stay staged in pinned host RAM and stream layer-by-layer through a 2-slot CUDA pipeline only while an image is actively being encoded. Text-only requests pay **zero VRAM penalty** and keep every expert cache slot.
- **Automatic sibling discovery:** Place any `*mmproj*.gguf` file (for example `mmproj-F16.gguf` or `mmproj-BF16.gguf`) in the same directory as your model GGUF. SlenderEngine prefers `mmproj-F16.gguf` over `mmproj-BF16.gguf` automatically.
- **Explicit override & opt-out:**
  - `--mmproj <path>` — explicitly load a specific `mmproj` GGUF file (also accepted on `python -m server`).
  - `--no-mmproj` (alias: `--no-vision`) — disable vision and suppress automatic sibling `*mmproj*.gguf` discovery.
  - `--vision-max-tokens N` (Qwen4, default `4096`) / `--vision-budget N` (Gemma 4, default `280`) — cap visual tokens per image.

---

## Out-of-the-Box Serving (`--serve` + `python -m server`)

When running `python -m server` with `slenderengine --serve`, in-process CUDA vision works everywhere out of the box through **`MediaManager` (`server/media.py`) + `GENI` / `BGENI`**:

1. `python -m server` accepts OpenAI `image_url` parts (`data:` base64 URLs, local uploads, or `http(s)://` URLs with `--allow-remote-images`), Anthropic `image` blocks, Codex `/v1/responses` image inputs, and drag-and-drop uploads in the Web UI (`web/`).
2. `server/media.py` applies EXIF orientation, normalizes to RGB PNG/JPEG, resizes oversized images safely, and cleans up temporary files automatically.
3. Each image receives a stable 64-bit content hash (`img_keys=`) so repeated turns in the same image conversation hit the engine's KV / prefix cache without re-encoding or re-prefilling.
4. `python -m server` sends normalized image path(s) to the worker over `GENI` / `BGENI`, and `slenderengine` encodes them in-process via `libslender_vision` and expands the image placeholder (`<|image_pad|>` on Qwen4, `<|image|>` on Gemma 4) to the exact visual token count before prefill.

```bash
# Zero-config server with automatic sibling *mmproj*.gguf discovery
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack --max-context 262144 --port 8080

# Explicit mmproj path via `python -m server` (no separate vision binary or 2 GiB reserve)
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mmproj models/mmproj-F16.gguf --port 8080

# Disable vision auto-discovery
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --no-mmproj --port 8080
```

### OpenAI API Example

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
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
