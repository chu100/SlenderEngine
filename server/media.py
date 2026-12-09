"""Image loading, SSRF-safe remote fetch, EXIF/RGB normalization, and temp file management."""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import io
import ipaddress
import os
import socket
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urljoin, urlparse

# Explicitly allow only safe raster formats; NEVER JPEG2000 (GHSA-78g4-xqwv-q3g8).
ALLOWED_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
DEFAULT_MAX_EDGE = 2048
DEFAULT_MAX_BYTES = 20 * 1024 * 1024
DEFAULT_TIMEOUT = 10.0


def space_free_temp_dir(preferred: Path | str | None = None) -> Path:
    """Return a writable directory guaranteed to contain no spaces (`GENI` splits on spaces)."""
    fallback = Path("C:/Temp/se_img") if os.name == "nt" else Path("/tmp/se_img")
    candidates = ([Path(preferred)] if preferred is not None else []) + [Path(tempfile.gettempdir()) / "se_img", fallback]
    for cand in candidates:
        if " " in str(cand):
            continue
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".probe_{uuid.uuid4().hex}"
            probe.write_bytes(b"")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    raise RuntimeError("Unable to create a space-free temporary directory for images")


def _validate_public_url(url: str) -> str:
    """Validate an http(s) URL and reject private, loopback, link-local, or reserved IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported or invalid image URL: {url!r}")
    host = parsed.hostname
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if not ip_obj.is_global:
            raise ValueError(f"Blocked non-public image IP address: {host}")
        return url
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve image host {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"No DNS records for image host {host!r}")
    for _, _, _, _, sockaddr in infos:
        if not ipaddress.ip_address(sockaddr[0]).is_global:
            raise ValueError(f"Blocked non-public resolved IP {sockaddr[0]} for host {host!r}")
    return url


def fetch_remote_image(url: str, *, timeout: float = DEFAULT_TIMEOUT, max_bytes: int = DEFAULT_MAX_BYTES) -> bytes:
    """Fetch an image over HTTP(S) with strict SSRF validation on every hop and size/timeout caps."""
    import httpx

    current = url
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        for _ in range(6):
            _validate_public_url(current)
            with client.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ValueError("Redirect missing Location header")
                    current = urljoin(current, loc)
                    continue
                resp.raise_for_status()
                cl = resp.headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > max_bytes:
                    raise ValueError(f"Remote image exceeds max size ({max_bytes} bytes)")
                buf = bytearray()
                for chunk in resp.iter_bytes(65536):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise ValueError(f"Remote image exceeds max size ({max_bytes} bytes)")
                return bytes(buf)
    raise ValueError("Too many redirects while fetching remote image")


def decode_image_source(source: str, *, allow_remote_images: bool = False,
                        max_bytes: int = DEFAULT_MAX_BYTES, timeout: float = DEFAULT_TIMEOUT) -> bytes:
    """Load raw image bytes from a base64 data URI or (if enabled) an http(s) URL."""
    s = source.strip() if isinstance(source, str) else ""
    if not s:
        raise ValueError("Empty image source")
    if s.startswith("data:"):
        header, sep, payload = s.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("Image data URI must be base64-encoded")
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 image data: {exc}") from exc
        if len(raw) > max_bytes:
            raise ValueError(f"Image exceeds max size ({max_bytes} bytes)")
        return raw
    if s.startswith(("http://", "https://")):
        if not allow_remote_images:
            raise ValueError("Remote image URLs are disabled (start with --allow-remote-images to enable)")
        return fetch_remote_image(s, timeout=timeout, max_bytes=max_bytes)
    raise ValueError("Unsupported image source (expected base64 data URI or http/https URL)")


def normalize_image(raw: bytes, *, max_edge: int = DEFAULT_MAX_EDGE) -> tuple[bytes, str]:
    """Decode allowed raster formats, EXIF-transpose, convert to RGB, cap max edge, return (png_bytes, img_key)."""
    if not raw:
        raise ValueError("Empty image payload")
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw), formats=ALLOWED_FORMATS) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")
            w, h = im.size
            if max_edge > 0 and max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            im.save(out, format="PNG")
            data = out.getvalue()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unsupported or corrupted image: {exc}") from exc
    return data, hashlib.sha256(data).hexdigest()[:16]


@dataclasses.dataclass
class PreparedMedia:
    paths: list[Path]
    img_keys: list[str]

    @property
    def media_spec(self) -> str:
        return "|".join(str(p) for p in self.paths)

    def cleanup(self) -> None:
        for p in self.paths:
            p.unlink(missing_ok=True)
        self.paths.clear()

    def __enter__(self) -> PreparedMedia:
        return self

    def __exit__(self, *_exc) -> None:
        self.cleanup()


class MediaManager:
    """Prepares request images into a space-free work directory with per-request cleanup."""

    def __init__(self, work_dir: Path | str | None = None, *, allow_remote_images: bool = False,
                 max_edge: int = DEFAULT_MAX_EDGE, max_bytes: int = DEFAULT_MAX_BYTES, timeout: float = DEFAULT_TIMEOUT):
        self.work_dir = space_free_temp_dir(work_dir)
        self.allow_remote_images = allow_remote_images
        self.max_edge, self.max_bytes, self.timeout = max_edge, max_bytes, timeout

    def prepare_sync(self, sources: list[str]) -> PreparedMedia:
        paths, keys, tag = [], [], uuid.uuid4().hex[:12]
        try:
            for idx, src in enumerate(sources):
                raw = decode_image_source(src, allow_remote_images=self.allow_remote_images,
                                          max_bytes=self.max_bytes, timeout=self.timeout)
                data, key = normalize_image(raw, max_edge=self.max_edge)
                p = self.work_dir / f"img_{tag}_{idx}_{key}.png"
                p.write_bytes(data)
                paths.append(p)
                keys.append(key)
        except Exception:
            for p in paths:
                p.unlink(missing_ok=True)
            raise
        return PreparedMedia(paths=paths, img_keys=keys)

    async def prepare(self, sources: list[str]) -> PreparedMedia:
        return await asyncio.to_thread(self.prepare_sync, sources) if sources else PreparedMedia([], [])
