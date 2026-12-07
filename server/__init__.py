"""SlenderEngine minimal async Python server."""
from __future__ import annotations

__version__ = "0.2.0"

from .app import ServerConfig, create_app

__all__ = ["ServerConfig", "__version__", "create_app"]
