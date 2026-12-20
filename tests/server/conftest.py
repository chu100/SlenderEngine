"""Shared fixtures for the server unit tests.

Most server tests inspect the engine argv that `server.presets.build_engine_argv` builds; they do not need a
compiled engine on disk.  Since `_find_binary()` now raises a clear `EngineBinaryNotFound` when nothing is found, the
autouse fixture below keeps those tests independent of the host's `build/` tree and PATH: it hides real binaries and
restores the historical "bare executable name" fallback.  Tests that exercise the real discovery / missing-binary error
paths opt out with the `real_binary_lookup` marker and point `server.presets._repo_root` at their own temp tree.
"""
from __future__ import annotations

import pytest

import server.presets as presets_mod


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "real_binary_lookup: use the real binary discovery / missing-binary error paths in server.presets",
    )


@pytest.fixture(autouse=True)
def _isolate_engine_binary_lookup(request, monkeypatch):
    if request.node.get_closest_marker("real_binary_lookup") is not None:
        return
    monkeypatch.setattr(presets_mod, "_default_bin_dirs", lambda: [])
    monkeypatch.setattr(presets_mod.shutil, "which", lambda _name: None)

    def _legacy_fallback(names, bin_dir):
        suf = presets_mod._exe_suffix()
        fn0 = names[0] + suf if suf and not names[0].endswith(suf) else names[0]
        return str((bin_dir / fn0) if bin_dir else fn0)

    monkeypatch.setattr(presets_mod, "_find_binary", _legacy_fallback)
