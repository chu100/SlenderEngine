"""CLI entrypoint for `python -m server`."""
from __future__ import annotations

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
