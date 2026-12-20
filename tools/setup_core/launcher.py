"""Safe JSON presets, run-<model>.bat/.sh launchers, port checks, and a live self-test.

Engine/server argv values live in the JSON preset whenever possible.  The generated
launcher only supplies the preset file, preset id, bin dir and port, so cmd.exe's
``%`` / ``!`` / ``^`` quoting rules are never asked to parse model paths.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

from . import builder, storage

IS_WIN = platform.system() == "Windows"
DEFAULT_PORT = 8080


# Mapping mirrors server/presets.py's first-class preset engine keys.
_KEY_MAP = {
    "model": "model",
    "native": "model",
    "pack": "pack",
    "ple-gguf": "ple",
    "mmproj": "mmproj",
    "no-mmproj": "no_mmproj",
    "draft": "draft",
    "mtp-draft-vocab": "draft_vocab",
    "spec": "spec",
    "max-context": "max_context",
    "kv": "kv",
    "kv-resident": "kv_resident",
    "batch": "batch",
    "batch-mtp": "batch_mtp",
    "resident-experts": "resident_experts",
    "expert-cache": "expert_cache",
    "gpu": "gpu",
    "ssd": "ssd",
    "ssd2": "ssd2",
    "bank": "ssd",
    "bank2": "ssd2",
    "ssd-stripe": "ssd_stripe",
    "ram-cache-gib": "ram_cache_gib",
    "ram": "ram_cache_gib",
    "host-embed": "host_embed",
    "vram-slots": "vram_slots",
    "vram-budget": "vram_budget",
    "expert-vram": "vram_budget",
    "host-cap": "host_cap",
    "reserve-mib": "reserve_mib",
    "drafter": "drafter",
    "mtp": "mtp",
    "draft-pack": "draft",
}


def engine_cfg_to_args(cfg: dict) -> list[str]:
    args: list[str] = []
    for key, value in cfg.items():
        if key.startswith("//") or key.startswith("_") or value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(f"--{key}")
        else:
            args.extend([f"--{key}", str(value)])
    return args


def engine_cfg_to_preset(cfg: dict) -> dict:
    """Convert flat setup keys to the server preset's first-class engine keys."""
    engine: dict = {}
    extra: list[str] = []
    for key, value in cfg.items():
        if key.startswith("//") or key.startswith("_") or value is None:
            continue
        mapped = _KEY_MAP.get(key)
        if mapped:
            if isinstance(value, bool):
                if value:
                    engine[mapped] = True
            else:
                engine[mapped] = value
        elif isinstance(value, bool):
            if value:
                extra.append(f"--{key}")
        else:
            extra.extend([f"--{key}", str(value)])
    draft_pack = cfg.get("draft-pack")
    if draft_pack and not isinstance(draft_pack, bool):
        engine["draft"] = draft_pack
    if extra:
        engine["extra_args"] = extra
    return engine


def build_server_preset(
    slug: str,
    title: str,
    family: str,
    engine_cfg: dict,
    *,
    description: str = "",
    sampling: dict | None = None,
    system_prompt: str = "",
) -> dict:
    return {
        "version": 1,
        "presets": [
            {
                "id": slug,
                "name": title,
                "description": description or f"{title} ({family})",
                "engine": engine_cfg_to_preset(engine_cfg),
                "sampling": sampling or {},
                "system_prompt": system_prompt,
            }
        ],
    }


def write_preset(
    slug: str,
    title: str,
    family: str,
    engine_cfg: dict,
    *,
    out_dir: str | os.PathLike[str],
    description: str = "",
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"server-{slug}.json"
    doc = build_server_preset(slug, title, family, engine_cfg, description=description)
    storage.atomic_write_text(path, json.dumps(doc, indent=2) + "\n")
    return path


def _quote_win_arg(token: str) -> str:
    if not token:
        return '""'
    token = token.replace("%", "%%")
    if any(ch in token for ch in ' \t&|<>^()!'):
        return '"' + token.replace('"', '\\"') + '"'
    return token


def launcher_text(
    slug: str,
    preset_name: str,
    *,
    bin_dir: str,
    port: int,
    kind: str = "web",
    extra_args: Iterable[str] | None = None,
    windows: bool | None = None,
    open_browser: bool = False,
) -> str:
    """Return a .bat or .sh launcher that runs `python -m server` from the repo.

    ``bin_dir`` is relative to the repo root when possible; the launcher changes to
    its own directory first, so the path is anchored at the repo even after a
    double-click from Explorer.
    """
    windows = IS_WIN if windows is None else windows
    extra = list(extra_args or [])
    if windows:
        extra_text = "".join(" " + _quote_win_arg(str(a)) for a in extra)
        bin_for_cmd = str(bin_dir).replace("%", "%%")
        browser_line = (
            f'start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; '
            f"Start-Process 'http://127.0.0.1:{port}'\"\r\n"
            if open_browser
            else ""
        )
        content = (
            "@echo off\r\n"
            "setlocal\r\n"
            f"title SlenderEngine - {slug}\r\n"
            'cd /d "%~dp0"\r\n'
            f'if exist ".venv\\Scripts\\python.exe" (set "PY=.venv\\Scripts\\python.exe") else (set "PY=python")\r\n'
            f'echo Starting SlenderEngine {slug} at http://127.0.0.1:{port} ...\r\n'
            + browser_line
            + f'"%PY%" -m server --presets-file "server-{slug}.json" --preset "{preset_name}" '
            f'--bin-dir "{bin_for_cmd}"{extra_text} --port {port} %*\r\n'
            "if errorlevel 1 pause\r\n"
        )
        return content
    extra_text = "".join(" " + _quote_posix_arg(str(a)) for a in extra)
    browser_line = (
        f'(sleep 2; (xdg-open "http://127.0.0.1:{port}" >/dev/null 2>&1 || open "http://127.0.0.1:{port}" >/dev/null 2>&1 || true)) &\n'
        if open_browser
        else ""
    )
    return (
        "#!/usr/bin/env sh\n"
        f"# SlenderEngine {slug} Web UI & OpenAI/Anthropic/Codex API on http://127.0.0.1:{port}\n"
        'cd "$(dirname "$0")" || exit 1\n'
        'if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; else PY=python3; fi\n'
        f'echo "Starting SlenderEngine {slug} at http://127.0.0.1:{port} ..."\n'
        + browser_line
        + f'exec "$PY" -m server --presets-file "server-{slug}.json" --preset "{preset_name}" '
        f'--bin-dir "{bin_dir}"{extra_text} --port {port} "$@"\n'
    )


def _quote_posix_arg(token: str) -> str:
    if not token:
        return "''"
    if all(ch.isalnum() or ch in "/._-:=,+@" for ch in token):
        return token
    return "'" + token.replace("'", "'\"'\"'") + "'"


def _rel_bin_dir(repo_root: Path, bin_dir: str | os.PathLike[str]) -> str:
    try:
        return str(Path(bin_dir).resolve().relative_to(repo_root.resolve())).replace("\\", "/")
    except (ValueError, OSError):
        return str(Path(bin_dir))


def write_launcher(
    slug: str,
    title: str,
    family: str,
    engine_cfg: dict,
    *,
    repo_root: str | os.PathLike[str],
    out_dir: str | os.PathLike[str] | None = None,
    bin_dir: str | os.PathLike[str],
    port: int = DEFAULT_PORT,
    extra_args: Iterable[str] | None = None,
    preset_name: str | None = None,
    windows: bool | None = None,
    description: str = "",
    open_browser: bool = False,
) -> dict:
    """Write ``server-<slug>.json`` + ``run-<slug>.bat`` / ``run-<slug>.sh`` atomically."""
    repo = Path(repo_root)
    out = Path(out_dir) if out_dir is not None else repo
    out.mkdir(parents=True, exist_ok=True)
    preset = out / f"server-{slug}.json"
    doc = build_server_preset(slug, title, family, engine_cfg, description=description)
    storage.atomic_write_text(preset, json.dumps(doc, indent=2) + "\n")

    rel_bin = _rel_bin_dir(repo, bin_dir)
    preset_id = preset_name or slug
    files: list[Path] = [preset]
    for name, text, is_win in (
        (f"run-{slug}.bat", launcher_text(slug, preset_id, bin_dir=rel_bin, port=port, extra_args=extra_args,
                                          windows=True, open_browser=open_browser), True),
        (f"run-{slug}.sh", launcher_text(slug, preset_id, bin_dir=rel_bin, port=port, extra_args=extra_args,
                                         windows=False, open_browser=open_browser), False),
    ):
        p = out / name
        storage.atomic_write_bytes(p, text.encode("utf-8"))
        if not is_win:
            p.chmod(0o755)
        files.append(p)
    return {"preset": preset, "files": files, "bin_dir": rel_bin, "extra_args": list(extra_args or [])}


def check_port_available(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.settimeout(timeout)
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def suggest_free_port(start: int = DEFAULT_PORT, host: str = "127.0.0.1", limit: int = 100) -> int:
    for port in range(int(start), int(start) + limit):
        if check_port_available(port, host):
            return port
    return int(start)


def bind_security_warning(host: str, api_key: str | None = None) -> str:
    if host in ("127.0.0.1", "localhost", "::1"):
        return ""
    if not api_key:
        return (
            f"Binding to {host} exposes the server beyond this PC without an API key. "
            "Set an API key or keep 127.0.0.1."
        )
    return f"Binding to {host} with an API key; keep the key private and use a firewall on untrusted networks."


def _url_json(url: str, *, timeout: float = 2.0) -> tuple[int, dict | None, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), ""
            except ValueError:
                return resp.status, None, raw[:200]
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return exc.code, None, body[:200]
    except Exception as exc:
        return 0, None, str(exc)


def self_test_server(
    command: list[str],
    *,
    port: int,
    host: str = "127.0.0.1",
    timeout: float = 180.0,
    poll_interval: float = 0.5,
    send_one_token: bool = False,
    model_name: str | None = None,
    cwd: str | os.PathLike[str] | None = None,
    env: dict | None = None,
) -> dict:
    """Start ``command``, poll /health and /v1/models, then stop it cleanly.

    The caller supplies the already-complete server command (usually
    ``python -m server --presets-file ... --preset ... --bin-dir ... --port ...``).
    """
    start = time.time()
    proc = subprocess.Popen(
        command,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if IS_WIN else 0,
    )
    result = {
        "ok": False,
        "port": port,
        "health": None,
        "models": None,
        "load_seconds": None,
        "one_token": None,
        "message": "",
        "stdout": "",
    }
    try:
        deadline = start + timeout
        health_doc = None
        models_doc = None
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            code, doc, _ = _url_json(f"http://{host}:{port}/health", timeout=1.0)
            if code == 200 and doc is not None:
                health_doc = doc
                break
            time.sleep(poll_interval)
        if health_doc is None:
            result["message"] = "server did not answer /health with 200 before the timeout"
            return result
        result["health"] = health_doc
        result["load_seconds"] = round(time.time() - start, 2)
        code, doc, _ = _url_json(f"http://{host}:{port}/v1/models", timeout=3.0)
        result["models"] = doc
        if code != 200:
            result["message"] = f"/v1/models returned HTTP {code}"
            return result
        if send_one_token:
            names = []
            if isinstance(doc, dict):
                for row in doc.get("data") or []:
                    if isinstance(row, dict) and row.get("id"):
                        names.append(str(row["id"]))
            model = model_name or (names[0] if names else "")
            payload = json.dumps(
                {"model": model, "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 1}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://{host}:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    result["one_token"] = json.loads(body)
                    result["ok"] = resp.status == 200
                    result["message"] = "server healthy and answered a 1-token request"
            except Exception as exc:
                result["message"] = f"/health and /v1/models OK, but the 1-token request failed: {exc}"
                result["ok"] = True
        else:
            result["ok"] = True
            result["message"] = "server healthy; /v1/models returned 200"
        return result
    finally:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=8)
        except Exception:
            pass
        try:
            if proc.stdout is not None:
                result["stdout"] = proc.stdout.read()
        except Exception:
            pass


def server_command(
    *,
    preset_file: str | os.PathLike[str],
    preset_id: str,
    bin_dir: str | os.PathLike[str],
    port: int,
    extra_args: Iterable[str] | None = None,
    python: str | None = None,
) -> list[str]:
    cmd = [
        python or sys.executable,
        "-m",
        "server",
        "--presets-file",
        str(preset_file),
        "--preset",
        str(preset_id),
        "--bin-dir",
        str(bin_dir),
        *[str(a) for a in (extra_args or [])],
        "--port",
        str(port),
    ]
    return cmd
