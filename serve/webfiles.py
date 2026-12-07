"""Which files of serve/web2 the server hands out below /web2/vendor/: the vendored KaTeX.

The flat files (app.js, app.css, ...) are served by serve/server.py itself. The vendor folder holds more than one
level, so it has its own whitelist: a prefix and the types it may have. Nothing outside this folder is ever
read, a name with a backslash, a colon or a percent sign is refused, and the resolved path must stay inside the folder.
"""
from __future__ import annotations

from pathlib import Path

WEB = Path(__file__).resolve().parent / "web2"

# /web2/vendor/katex/dist/... : the script, the style sheet and the fonts only
VENDOR_TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2"}
VENDOR_PREFIX = "/web2/vendor/katex/"


def subtree_file(path: str, web: Path = WEB):
    """(file, content type) for a /web2/vendor/katex path, or None when it is not served."""
    if any(c in path for c in ("\\", ":", "%", "\0")) or ".." in path:
        return None
    if path.startswith(VENDOR_PREFIX):
        vendor = (web / "vendor" / "katex").resolve()
        f = (vendor / path[len(VENDOR_PREFIX):]).resolve()
        ctype = VENDOR_TYPES.get(f.suffix)
        if ctype and f.is_relative_to(vendor) and f.is_file():
            return f, ctype
    return None
