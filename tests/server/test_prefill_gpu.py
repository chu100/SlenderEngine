"""Tests for ergonomic `--prefill-gpu <N>` CLI parsing, validation, GPU reordering, and argv generation."""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from server.app import parse_args
from server.console import ConsoleLog
from server.presets import ENGINE_KEYS, PresetStore, build_engine_argv, plan_prefill_gpu


def _flag_value(argv: list[str], flag: str) -> str:
    assert flag in argv, f"expected {flag!r} in {argv}"
    idx = argv.index(flag)
    assert idx + 1 < len(argv), f"missing value after {flag!r} in {argv}"
    return argv[idx + 1]


def test_prefill_gpu_in_engine_keys_and_preset_roundtrip(tmp_path: Path):
    assert "prefill_gpu" in ENGINE_KEYS
    assert "peer_prefill_rows" in ENGINE_KEYS

    store = PresetStore(tmp_path / "presets.json")
    saved = store.upsert({
        "id": "mismatched-rig",
        "name": "5060 Ti + V100",
        "engine": {
            "model": "/m/qwen4.gguf",
            "gpu": "0,1",
            "prefill_gpu": 0,
            "peer_prefill_rows": 0,
        },
    })
    assert saved["engine"]["prefill_gpu"] == 0
    assert saved["engine"]["peer_prefill_rows"] == 0

    reloaded = PresetStore(tmp_path / "presets.json").get("mismatched-rig")
    assert reloaded is not None
    assert reloaded["engine"]["prefill_gpu"] == 0
    assert reloaded["engine"]["peer_prefill_rows"] == 0


def test_parse_args_prefill_gpu_valid_cases():
    cfg0 = parse_args(["--model", "/m/q.gguf", "--gpu", "0,1", "--prefill-gpu", "0"])
    assert cfg0.initial_engine["gpu"] == "0,1"
    assert cfg0.initial_engine["prefill_gpu"] == 0

    cfg1 = parse_args(["--model", "/m/q.gguf", "--gpu", "0,1", "--prefill-gpu", "1"])
    assert cfg1.initial_engine["prefill_gpu"] == 1

    cfg_omitted = parse_args(["--model", "/m/q.gguf", "--prefill-gpu", "0"])
    assert "gpu" not in cfg_omitted.initial_engine
    assert cfg_omitted.initial_engine["prefill_gpu"] == 0

    cfg_ppr = parse_args([
        "--model", "/m/q.gguf", "--gpu", "0,1", "--prefill-gpu", "0", "--peer-prefill-rows", "512",
    ])
    assert cfg_ppr.initial_engine["prefill_gpu"] == 0
    assert cfg_ppr.initial_engine["peer_prefill_rows"] == 512


@pytest.mark.parametrize("bad_argv", [
    ["--prefill-gpu", "-1"],
    ["--prefill-gpu", "abc"],
    ["--prefill-gpu", "1.5"],
    ["--prefill-gpu", ""],
    ["--gpu", "0,1", "--prefill-gpu", "2"],
    ["--gpu", "0,1", "--prefill-gpu", "0", "--tp", "2"],
    ["--gpu", "0,1", "--prefill-gpu", "0", "--tp", "auto"],
    ["--gpu", "0,1", "--prefill-gpu", "0", "--extra-arg=--layer-split", "--extra-arg=auto"],
    ["--gpu", "0,1", "--prefill-gpu", "0", "--extra-arg=--split-device=1"],
    ["--gpu", "0,1,2,3,4", "--prefill-gpu", "0"],
])
def test_parse_args_prefill_gpu_invalid_cases(bad_argv: list[str], capsys):
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--model", "/m/q.gguf", *bad_argv])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "--prefill-gpu" in err


def test_build_engine_argv_two_gpus_reordering_and_peer_prefill_rows_zero():
    # Primary already first: --gpu 0,1 --prefill-gpu 0
    argv0, backend0 = build_engine_argv({"model": "/m/q.gguf", "gpu": "0,1", "prefill_gpu": 0})
    assert backend0 == "slenderengine"
    assert _flag_value(argv0, "--gpu") == "0,1"
    assert _flag_value(argv0, "--prefill-gpu") == "0"
    assert _flag_value(argv0, "--peer-device") == "1"
    assert _flag_value(argv0, "--peer-prefill-rows") == "0"

    # Primary is second: --gpu 0,1 --prefill-gpu 1 -> reorders --gpu to 1,0!
    argv1, backend1 = build_engine_argv({"model": "/m/q.gguf", "gpu": "0,1", "prefill_gpu": 1})
    assert backend1 == "slenderengine"
    assert _flag_value(argv1, "--gpu") == "1,0"
    assert _flag_value(argv1, "--prefill-gpu") == "1"
    assert _flag_value(argv1, "--peer-device") == "1"
    assert _flag_value(argv1, "--peer-prefill-rows") == "0"

    # Primary already first in reversed list: --gpu 1,0 --prefill-gpu 1 -> stays 1,0
    argv2, _ = build_engine_argv({"model": "/m/q.gguf", "gpu": "1,0", "prefill_gpu": 1})
    assert _flag_value(argv2, "--gpu") == "1,0"
    assert _flag_value(argv2, "--prefill-gpu") == "1"
    assert _flag_value(argv2, "--peer-device") == "1"
    assert _flag_value(argv2, "--peer-prefill-rows") == "0"

    # Whitespace and list/tuple gpu specs normalize cleanly
    argv_ws, _ = build_engine_argv({"model": "/m/q.gguf", "gpu": " 2 , 0 ", "prefill_gpu": 0})
    assert _flag_value(argv_ws, "--gpu") == "0,2"
    assert _flag_value(argv_ws, "--peer-device") == "1"
    assert _flag_value(argv_ws, "--peer-prefill-rows") == "0"

    argv_list, _ = build_engine_argv({"model": "/m/q.gguf", "gpu": [3, 1], "prefill_gpu": 1})
    assert _flag_value(argv_list, "--gpu") == "1,3"
    assert _flag_value(argv_list, "--peer-device") == "1"
    assert _flag_value(argv_list, "--peer-prefill-rows") == "0"


def test_build_engine_argv_preserves_explicit_peer_prefill_rows():
    # Via explicit cfg["peer_prefill_rows"]
    argv_cfg, _ = build_engine_argv({
        "model": "/m/q.gguf",
        "gpu": "0,1",
        "prefill_gpu": 0,
        "peer_prefill_rows": 256,
    })
    assert _flag_value(argv_cfg, "--peer-device") == "1"
    assert argv_cfg.count("--peer-prefill-rows") == 1
    assert _flag_value(argv_cfg, "--peer-prefill-rows") == "256"

    # Via explicit cfg["peer_prefill_rows"] == 0 (no duplicate injection)
    argv_zero, _ = build_engine_argv({
        "model": "/m/q.gguf",
        "gpu": "0,1",
        "prefill_gpu": 0,
        "peer_prefill_rows": 0,
    })
    assert argv_zero.count("--peer-prefill-rows") == 1
    assert _flag_value(argv_zero, "--peer-prefill-rows") == "0"

    # Via extra_args list form
    argv_extra_list, _ = build_engine_argv({
        "model": "/m/q.gguf",
        "gpu": "0,1",
        "prefill_gpu": 1,
        "extra_args": ["--peer-prefill-rows", "1024"],
    })
    assert _flag_value(argv_extra_list, "--gpu") == "1,0"
    assert _flag_value(argv_extra_list, "--peer-device") == "1"
    assert argv_extra_list.count("--peer-prefill-rows") == 1
    assert _flag_value(argv_extra_list, "--peer-prefill-rows") == "1024"

    # Via extra_args string `--peer-prefill-rows=512` form
    argv_extra_eq, _ = build_engine_argv({
        "model": "/m/q.gguf",
        "gpu": "0,1",
        "prefill_gpu": 0,
        "extra_args": "--peer-prefill-rows=512",
    })
    assert "--peer-prefill-rows" not in argv_extra_eq
    assert "--peer-prefill-rows=512" in argv_extra_eq


def test_build_engine_argv_three_and_four_gpus_and_single_gpu():
    # 3 GPUs: reorders prefill GPU first and wires --expert-cache-device1..2 auto (decode-only)
    argv3, backend3 = build_engine_argv({"model": "/m/q.gguf", "gpu": "2,0,1", "prefill_gpu": 0})
    assert backend3 == "slenderengine"
    assert _flag_value(argv3, "--gpu") == "0,2,1"
    assert _flag_value(argv3, "--prefill-gpu") == "0"
    assert "--peer-device" not in argv3
    assert "--peer-prefill-rows" not in argv3
    assert _flag_value(argv3, "--expert-cache-device1") == "auto"
    assert _flag_value(argv3, "--expert-cache-device2") == "auto"
    assert "--expert-cache-device3" not in argv3

    # 4 GPUs: reorders prefill GPU first and wires --expert-cache-device1..3 auto
    argv4, _ = build_engine_argv({"model": "/m/q.gguf", "gpu": "0,1,2,3", "prefill_gpu": 2})
    assert _flag_value(argv4, "--gpu") == "2,0,1,3"
    assert _flag_value(argv4, "--prefill-gpu") == "2"
    assert "--peer-device" not in argv4
    assert _flag_value(argv4, "--expert-cache-device1") == "auto"
    assert _flag_value(argv4, "--expert-cache-device2") == "auto"
    assert _flag_value(argv4, "--expert-cache-device3") == "auto"

    # 1 GPU: no peer or remote cache flags injected
    argv1, _ = build_engine_argv({"model": "/m/q.gguf", "gpu": "0", "prefill_gpu": 0})
    assert _flag_value(argv1, "--gpu") == "0"
    assert _flag_value(argv1, "--prefill-gpu") == "0"
    assert "--peer-device" not in argv1
    assert "--peer-prefill-rows" not in argv1
    assert "--expert-cache-device1" not in argv1

    # --gpu omitted: forwards --prefill-gpu directly so engine inspects visible devices
    argv_nogpu, _ = build_engine_argv({"model": "/m/q.gguf", "prefill_gpu": 1})
    assert "--gpu" not in argv_nogpu
    assert _flag_value(argv_nogpu, "--prefill-gpu") == "1"
    assert "--peer-device" not in argv_nogpu

    # Explicit --expert-cache-device1 in extra_args prevents conflicting --peer-device injection on 2 GPUs
    argv_ec, _ = build_engine_argv({
        "model": "/m/q.gguf",
        "gpu": "0,1",
        "prefill_gpu": 0,
        "extra_args": ["--expert-cache-device1", "2048"],
    })
    assert "--peer-device" not in argv_ec
    assert "--peer-prefill-rows" not in argv_ec
    assert _flag_value(argv_ec, "--expert-cache-device1") == "2048"

    # tp=1 (Web UI default for single-card / non-TP) is compatible with --prefill-gpu
    argv_tp1, _ = build_engine_argv({"model": "/m/q.gguf", "gpu": "0,1", "prefill_gpu": 0, "tp": 1})
    assert _flag_value(argv_tp1, "--peer-device") == "1"
    assert _flag_value(argv_tp1, "--peer-prefill-rows") == "0"


@pytest.mark.parametrize("bad_cfg,match", [
    ({"prefill_gpu": True}, "invalid --prefill-gpu"),
    ({"prefill_gpu": -1}, "invalid --prefill-gpu"),
    ({"prefill_gpu": "abc"}, "invalid --prefill-gpu"),
    ({"gpu": "0,1", "prefill_gpu": 3}, "is not in --gpu"),
    ({"gpu": "0,1", "prefill_gpu": 0, "tp": 2}, "cannot be combined with --tp"),
    ({"gpu": "0,1", "prefill_gpu": 0, "tp": "auto"}, "cannot be combined with --tp"),
    ({"gpu": "0,1", "prefill_gpu": 0, "extra_args": ["--tp", "2"]}, "cannot be combined with --tp"),
    ({"gpu": "0,1", "prefill_gpu": 0, "extra_args": ["--layer-split", "auto"]}, "cannot be combined with --layer-split"),
    ({"gpu": "0,1", "prefill_gpu": 0, "extra_args": "--split-device 1"}, "cannot be combined with --layer-split"),
    ({"gpu": "0,1,2,3,4", "prefill_gpu": 0}, "at most 4 GPUs"),
    ({"gpu": "0,bad", "prefill_gpu": 0}, "invalid GPU index"),
])
def test_plan_and_build_prefill_gpu_errors(bad_cfg: dict, match: str):
    with pytest.raises(ValueError, match=match):
        plan_prefill_gpu(bad_cfg)
    with pytest.raises(ValueError, match=match):
        build_engine_argv({"model": "/m/q.gguf", **bad_cfg})


def test_console_launch_logs_prefill_gpu():
    buf = io.StringIO()
    con = ConsoleLog(level="normal", stream=buf, color=False)
    con.print_engine_launch(
        ["slenderengine", "--serve", "--gpu", "1,0", "--prefill-gpu", "1"],
        {"model": "/m/q.gguf", "gpu": "0,1", "prefill_gpu": 1},
    )
    out = buf.getvalue()
    assert "prefill_gpu=1" in out
