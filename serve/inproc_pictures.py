"""In-process vision preparation for engines with a built-in CUDA vision encoder (Qwen4 / Qwen3-VL and Gemma 4).

Unlike the legacy external `strata-vision` subprocess (`serve/server.py` `class Vision`), the engine itself stages the
mmproj GGUF in host RAM (0 MiB VRAM at rest) and encodes raw image files on demand during `GENI` / `BGENI`.  The server
therefore only has to:
  1. load each request image (`data:` URL, `http(s)://` URL, or local path), normalize EXIF orientation and convert
     non-stb formats (WebP, TIFF, AVIF) to PNG when Pillow is installed (raw JPEG/PNG/BMP/GIF pass through directly
     even without Pillow),
  2. compute a stable 64-bit content key (`sha256(normalized_bytes)[:16]`) for `img_keys=` so the engine's KV /
     conversation prefix cache hits across multi-turn image conversations,
  3. write the normalized image(s) to unique per-request temp files in a space-free managed work directory and join
     their paths with `|` for `GENI` / `BGENI`, returning a cleanup callback so temp files never leak, and
  4. ensure the tokenized prompt carries exactly one placeholder token per image (`<|image_pad|>` for Qwen4 inside
     `<|vision_start|>...<|vision_end|>`; `<|image|>` for Gemma 4 inside `<|image>...<image|>`), which the engine
     expands to the exact visual token count before prefill.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Callable

#: The picture formats Pillow is allowed to open (JPEG, PNG, WebP, GIF, BMP, TIFF, AVIF; phone MPO opens via JPEG).
#: Keeps rarely used decoders (such as JPEG 2000 / OpenJPEG) unreachable from a picture request.
PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")


def args_after(args, flag):
    """The value that follows `flag` in an engine argument list (None when absent)."""
    for i, a in enumerate(args or []):
        if a == flag and i + 1 < len(args):
            return str(args[i + 1])
    return None

QWEN_VISION_START = "<|vision_start|>"
QWEN_IMAGE_PAD = "<|image_pad|>"
QWEN_VISION_END = "<|vision_end|>"

GEMMA4_IMAGE_START = "<|image>"
GEMMA4_IMAGE_PAD = "<|image|>"
GEMMA4_IMAGE_END = "<image|>"

DEFAULT_QWEN_MAX_TOKENS = 4096
DEFAULT_GEMMA4_BUDGET = 280


def _work_dir(preferred: Path | None = None) -> Path:
    """Create a managed temp directory whose path contains no spaces (`GENI` splits fields at spaces, #480)."""
    candidates: list[Path | None] = []
    if preferred is not None:
        candidates.append(preferred)
    candidates.extend((None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)))
    for parent in candidates:
        try:
            if parent is not None:
                parent.mkdir(parents=True, exist_ok=True)
            d = Path(tempfile.mkdtemp(prefix="strata-inproc-vis-", dir=str(parent) if parent is not None else None))
        except OSError:
            continue
        if " " not in str(d):
            return d
        try:
            d.rmdir()
        except OSError:
            pass
    return Path(tempfile.mkdtemp(prefix="strata-inproc-vis-"))


def _image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Lightweight image (width, height) parser for PNG, GIF, BMP, and JPEG without requiring Pillow."""
    n = len(data)
    if n >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return (w, h) if w > 0 and h > 0 else None
    if n >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        return (w, h) if w > 0 and h > 0 else None
    if n >= 26 and data[:2] == b"BM":
        w, h = struct.unpack("<ii", data[18:26])
        h = abs(h)
        return (w, h) if w > 0 and h > 0 else None
    if n >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i:i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            # SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg_len >= 7:
                    h, w = struct.unpack(">HH", data[i + 3:i + 7])
                    return (w, h) if w > 0 and h > 0 else None
                break
            i += seg_len
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
            return im.size if im.width > 0 and im.height > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _estimate_qwen_tokens(w: int, h: int, max_tokens: int = DEFAULT_QWEN_MAX_TOKENS,
                          min_tokens: int = 64, patch: int = 16, merge: int = 2) -> int:
    """Mirror `strata::vision::fit_size` to estimate merged visual tokens for context-room accounting."""
    if w <= 0 or h <= 0 or max_tokens <= 0:
        return min(max_tokens or DEFAULT_QWEN_MAX_TOKENS, 1024)
    f = patch * merge
    min_px = max(0, min_tokens) * f * f
    max_px = max_tokens * f * f

    def round_f(x: float) -> int:
        return int(round(x / f)) * f

    def ceil_f(x: float) -> int:
        return int(math.ceil(x / f)) * f

    def floor_f(x: float) -> int:
        return int(math.floor(x / f)) * f

    wb, hb = round_f(float(w)), round_f(float(h))
    if hb * wb > max_px:
        beta = math.sqrt((h * w) / max_px)
        hb = max(f, floor_f(h / beta))
        wb = max(f, floor_f(w / beta))
    elif hb * wb < min_px:
        beta = math.sqrt(min_px / (h * w))
        hb = ceil_f(h * beta)
        wb = ceil_f(w * beta)
    hb, wb = max(f, hb), max(f, wb)
    while (hb // f) * (wb // f) > max_tokens:
        if hb == f and wb == f:
            break
        if hb == f:
            wb = max(f, max_tokens * f)
        elif wb == f:
            hb = max(f, max_tokens * f)
        else:
            beta = math.sqrt((hb * wb) / max_px)
            h2 = max(f, floor_f(hb / beta))
            w2 = max(f, floor_f(wb / beta))
            if h2 == hb and w2 == wb:
                if hb > wb:
                    hb -= f
                else:
                    wb -= f
            else:
                hb, wb = h2, w2
    return max(1, (hb // f) * (wb // f))


def _estimate_gemma4_tokens(w: int, h: int, budget: int = DEFAULT_GEMMA4_BUDGET,
                            patch: int = 16, pool: int = 3) -> int:
    """Mirror `strata::vision::plan_gemma4_image` cell count for context-room accounting."""
    if w <= 0 or h <= 0 or budget <= 0:
        return max(1, budget or DEFAULT_GEMMA4_BUDGET)
    max_patches = budget * pool * pool
    side = pool * patch
    target_px = float(max_patches * patch * patch)
    factor = math.sqrt(target_px / float(h * w))
    th = int(math.floor(factor * h / side)) * side
    tw = int(math.floor(factor * w / side)) * side
    if th == 0 and tw == 0:
        return max(1, budget)
    max_side = (max_patches // (pool * pool)) * side
    if th == 0:
        th = side
        tw = min(int(math.floor(w / h)) * side, max_side)
    elif tw == 0:
        tw = side
        th = min(int(math.floor(h / w)) * side, max_side)
    cells = (tw // side) * (th // side)
    return max(1, min(budget, cells)) if cells > 0 else max(1, budget)


def _is_gemma4_family(family: str | None, tok=None) -> bool:
    if family and str(family).strip().lower().startswith("gemma4"):
        return True
    if tok is not None:
        try:
            g4 = tok.encode(GEMMA4_IMAGE_PAD, parse_special=True)
            qw = tok.encode(QWEN_IMAGE_PAD, parse_special=True)
            if len(g4) == 1 and len(qw) != 1:
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


class InProcPictures:
    """Duck-typed picture handler for engines with in-process CUDA vision (`vision=inproc`).

    Matches `DsPictures`'s surface (`alive`, `elastic`, `unload`, `restart`, `stop`, `close`, `shutdown`, `encode`,
    `is_inproc = True`) while delegating image encoding to the engine itself via `GENI` / `BGENI`.
    """

    elastic = False
    elastic_mib = 0
    is_inproc = True

    def __init__(self, family: str | None = None, max_tokens: int = DEFAULT_QWEN_MAX_TOKENS,
                 vision_budget: int = DEFAULT_GEMMA4_BUDGET, tmp_dir: Path | str | None = None):
        self.family = (family or "").strip().lower() or None
        self.max_tokens = max(1, int(max_tokens)) if max_tokens else DEFAULT_QWEN_MAX_TOKENS
        self.vision_budget = max(1, int(vision_budget)) if vision_budget else DEFAULT_GEMMA4_BUDGET
        self.dir = _work_dir(Path(tmp_dir) if tmp_dir else None)

    @classmethod
    def from_config(cls, cfg: dict | None, engine_info: dict | None = None, family: str | None = None,
                    tmp_dir: Path | str | None = None) -> InProcPictures:
        cfg = cfg or {}
        args = [str(a) for a in (cfg.get("args") or [])]
        arch = family or cfg.get("arch") or (engine_info or {}).get("arch") or ""
        vis_cfg = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}

        max_tokens = DEFAULT_QWEN_MAX_TOKENS
        raw_mt = args_after(args, "--vision-max-tokens") or vis_cfg.get("max_tokens")
        if raw_mt is not None:
            try:
                v = int(raw_mt)
                if v > 0:
                    max_tokens = v
            except (TypeError, ValueError):
                pass

        vision_budget = DEFAULT_GEMMA4_BUDGET
        raw_vb = args_after(args, "--vision-budget") or args_after(args, "--vision-max-tokens")
        if raw_vb is not None:
            try:
                v = int(raw_vb)
                if v > 0:
                    vision_budget = v
            except (TypeError, ValueError):
                pass

        return cls(family=str(arch) or None, max_tokens=max_tokens, vision_budget=vision_budget, tmp_dir=tmp_dir)

    # ---- lifecycle methods expected by Service
    def alive(self) -> bool:
        return True

    def restart(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def all_cached(self, sources: list) -> bool:  # noqa: ARG002
        return True

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def shutdown(self) -> None:
        self.close()

    def _ensure_dir(self) -> None:
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)

    # ---- image loading & normalization
    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001
            return False

    @classmethod
    def normalize(cls, data: bytes) -> tuple[bytes, str]:
        """Return `(normalized_bytes, file_suffix)` readable directly by the engine's `stb_image` decoder.

        Raw PNG/JPEG/BMP/GIF pass through without Pillow (turning EXIF-rotated JPEGs upright when Pillow is present).
        WebP/TIFF/AVIF and other Pillow-supported formats are converted to PNG (compositing alpha over white).
        """
        if not data:
            raise ValueError("the image is empty")
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return data, ".png"
        if data[:3] == b"\xff\xd8\xff":
            if not cls._exif_rotated(data):
                return data, ".jpg"
        elif data[:2] == b"BM":
            return data, ".bmp"
        elif data[:6] in (b"GIF87a", b"GIF89a"):
            return data, ".gif"

        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            im = ImageOps.exif_transpose(im)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue(), ".png"

    @staticmethod
    def load_bytes(source: str | bytes) -> bytes:
        if isinstance(source, bytes):
            return source
        from serve.server import Vision
        return Vision.load(source)

    def encode(self, source: str | bytes) -> None:
        """Validate/normalize a tool-returned picture (`_note_unreadable_tool_images`); writes no temp files."""
        self.normalize(self.load_bytes(source))

    def estimate_tokens(self, data: bytes, family: str | None = None, tok=None) -> int:
        dims = _image_dimensions(data)
        gemma4 = _is_gemma4_family(family or self.family, tok)
        if gemma4:
            if dims is None:
                return self.vision_budget
            return _estimate_gemma4_tokens(dims[0], dims[1], budget=self.vision_budget)
        if dims is None:
            return min(self.max_tokens, 1024)
        # Cover both patch=16 (Qwen4/Qwen3-VL) and patch=14 (Qwen2.5-VL) conservatively for room checks.
        est16 = _estimate_qwen_tokens(dims[0], dims[1], max_tokens=self.max_tokens, patch=16, merge=2)
        est14 = _estimate_qwen_tokens(dims[0], dims[1], max_tokens=self.max_tokens, patch=14, merge=2)
        return min(self.max_tokens, max(est16, est14))

    @staticmethod
    def prepare_ids(ids: list[int], n_images: int, tok, family: str | None = None) -> list[int]:
        """Ensure `ids` has exactly one engine placeholder token per image, escaping stray literal placeholders."""
        if _is_gemma4_family(family, tok):
            pad_toks = tok.encode(GEMMA4_IMAGE_PAD, parse_special=True)
            if len(pad_toks) != 1:
                raise ValueError("tokenizer is missing the Gemma 4 <|image|> special token")
            pad = pad_toks[0]
            boi_toks = tok.encode(GEMMA4_IMAGE_START, parse_special=True)
            eoi_toks = tok.encode(GEMMA4_IMAGE_END, parse_special=True)
            boi = boi_toks[0] if len(boi_toks) == 1 else None
            eoi = eoi_toks[0] if len(eoi_toks) == 1 else None
            literal = tok.encode(GEMMA4_IMAGE_PAD, parse_special=False)

            if boi is not None and eoi is not None:
                out: list[int] = []
                k = 0
                j = 0
                n = len(ids)
                while j < n:
                    t = ids[j]
                    if t == boi and j + 1 < n and ids[j + 1] == eoi:
                        # Official Gemma 4 template emits `<|image><image|>`: insert 1 `<|image|>` for engine expansion.
                        out.extend((boi, pad, eoi))
                        k += 1
                        j += 2
                        continue
                    if t == boi and j + 1 < n and ids[j + 1] == pad:
                        # Template emitted `<|image><|image|>[...]<image|>`: normalize span to single `<|image|>`.
                        out.extend((boi, pad))
                        k += 1
                        j += 2
                        while j < n and ids[j] == pad:
                            j += 1
                        continue
                    if t == pad:
                        out.extend(literal)
                    else:
                        out.append(t)
                    j += 1
                if k == n_images:
                    return out
                if k > 0:
                    raise ValueError("the prompt and its images do not match")

            # Fallback for templates that emit bare `<|image|>` without `<|image>`/`<image|>` wrappers.
            out = []
            k = 0
            j = 0
            n = len(ids)
            while j < n:
                if ids[j] == pad:
                    out.append(pad)
                    k += 1
                    while j < n and ids[j] == pad:
                        j += 1
                else:
                    out.append(ids[j])
                    j += 1
            if k != n_images:
                raise ValueError("the prompt and its images do not match")
            return out

        # Qwen3-VL / Qwen4: keep exactly one `<|image_pad|>` right after `<|vision_start|>`, escape stray pads (#150).
        pad_toks = tok.encode(QWEN_IMAGE_PAD, parse_special=True)
        start_toks = tok.encode(QWEN_VISION_START, parse_special=True)
        if len(pad_toks) != 1 or len(start_toks) != 1:
            raise ValueError("tokenizer is missing <|vision_start|> or <|image_pad|> special tokens")
        pad, start = pad_toks[0], start_toks[0]
        literal = tok.encode(QWEN_IMAGE_PAD, parse_special=False)
        out = []
        k = 0
        j = 0
        n = len(ids)
        while j < n:
            t = ids[j]
            if t == pad and j > 0 and ids[j - 1] == start:
                if k == n_images:
                    raise ValueError("the prompt and its images do not match")
                out.append(pad)
                k += 1
                j += 1
                while j < n and ids[j] == pad:
                    j += 1
            elif t == pad:
                out.extend(literal)
                j += 1
            else:
                out.append(t)
                j += 1
        if k != n_images:
            raise ValueError("the prompt and its images do not match")
        return out

    def build(self, ids: list[int], sources: list[str | bytes], *, tok, family: str | None = None,
              cancel=None) -> tuple[list[int], str, list[str], int, Callable[[], None]]:
        """Prepare a multimodal request for `GENI` / `BGENI`.

        Returns `(prepared_ids, media_paths_spec, img_keys, extra_visual_tokens, cleanup_fn)`:
          - `prepared_ids`: prompt token IDs with exactly 1 placeholder token per image.
          - `media_paths_spec`: `|`-joined absolute paths to per-request temp image files (no spaces).
          - `img_keys`: list of 16-char lowercase hex SHA-256 prefixes (fits uint64 `img_keys=` on `GENI`).
          - `extra_visual_tokens`: estimated additional tokens the engine will expand beyond the 1 placeholder/image.
          - `cleanup_fn`: zero-arg callable that unlinks all temp image files created for this request.
        """
        from serve.server import ClientGone

        eff_family = family or self.family
        prepared_ids = self.prepare_ids(ids, len(sources), tok, eff_family)
        self._ensure_dir()
        written: list[str] = []
        img_keys: list[str] = []
        extra_tokens = 0

        def _cleanup_paths(paths: list[str]) -> None:
            for p in paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass

        try:
            for idx, src in enumerate(sources):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                raw = self.load_bytes(src)
                norm, suffix = self.normalize(raw)
                # 16 hex chars = 64 bits -> parses cleanly into uint64_t via std::strtoull(..., 16) in generate.cpp/serve.cpp
                digest_hex = hashlib.sha256(norm).hexdigest()[:16]
                img_keys.append(digest_hex)
                est = self.estimate_tokens(norm, eff_family, tok)
                extra_tokens += max(0, est - 1)
                fd, path = tempfile.mkstemp(prefix=f"img-{idx}-{digest_hex[:8]}-", suffix=suffix, dir=str(self.dir))
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(norm)
                except Exception:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                    raise
                written.append(path)
        except Exception:
            _cleanup_paths(written)
            raise

        files_to_clean = list(written)

        def cleanup() -> None:
            _cleanup_paths(files_to_clean)

        return prepared_ids, "|".join(written), img_keys, extra_tokens, cleanup
