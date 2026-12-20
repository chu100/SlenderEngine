"""Core setup logic for SlenderEngine.

Everything here is UI-free: the Textual wizard (`tools/slender_tui.py`), the plain
numbered-prompt fallback, `tools/slender_setup.py`, and the tests call the same
functions.
"""
from __future__ import annotations

__all__ = [
    "probe",
    "toolchain",
    "builder",
    "scanner",
    "downloader",
    "estimator",
    "storage",
    "launcher",
    "errors",
]

__version__ = "1.0"
