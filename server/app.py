"""Starlette ASGI application factory, Bearer auth middleware, static mount, and CLI entrypoint."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hmac
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import api_admin, api_anthropic, api_openai
from .console import ConsoleLog, resolve_log_level
from .engine import AsyncEngineSupervisor
from .media import MediaManager
from .park import ConversationParker, VALID_PARK_MODES
from .presets import ENGINE_KEYS, PresetStore, plan_prefill_gpu

_DEFAULT_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_DEFAULT_PRESETS_FILE = Path.home() / ".config" / "slenderengine" / "presets.json"


@dataclasses.dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    api_key: str | None = None
    allow_remote_images: bool = False
    model_dirs: list[str] = dataclasses.field(default_factory=list)
    presets_file: str = str(_DEFAULT_PRESETS_FILE)
    initial_preset: str | None = None
    initial_engine: dict[str, Any] = dataclasses.field(default_factory=dict)
    bin_dir: str | None = None
    web_dir: str | None = str(_DEFAULT_WEB_DIR)
    log_level: str | None = None
    park: str = "ram"
    park_dir: str | None = None
    park_max_gb: float = 20.0
    park_min_tokens: int = 2048
    park_save_stride: int = 16384
    # Test/embedding overrides:
    engine_override: AsyncEngineSupervisor | None = None
    console_override: ConsoleLog | None = None
    media_work_dir: str | None = None


_PROTECTED_BARE_PATHS = frozenset({
    "/models",
    "/chat/completions",
    "/completions",
    "/responses",
    "/messages",
    "/messages/count_tokens",
})


class _BearerAuthMiddleware:
    """Pure ASGI Bearer / x-api-key auth protecting `/v1/*` and bare API aliases while leaving `/health` and static UI open."""

    def __init__(self, app, api_key: str):
        self.app = app
        self._key = api_key.encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path") or ""
        method = scope.get("method") or "GET"
        if method == "OPTIONS" or not (path.startswith("/v1/") or path in _PROTECTED_BARE_PATHS):
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
        token: bytes | None = None
        auth = headers.get(b"authorization", b"").decode("latin-1")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip().encode("utf-8")
        elif b"x-api-key" in headers:
            token = headers[b"x-api-key"].strip()

        if token is None or not hmac.compare_digest(token, self._key):
            resp = JSONResponse({"error": {"message": "Unauthorized", "type": "authentication_error"}}, status_code=401)
            await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)


def create_app(config: ServerConfig | None = None) -> Starlette:
    cfg = config or ServerConfig()
    console = cfg.console_override or ConsoleLog(level=resolve_log_level(cfg.log_level))
    if cfg.engine_override is not None:
        engine = cfg.engine_override
        if cfg.console_override is not None:
            engine.console = console
        parker = engine.parker
        if parker is None:
            parker = ConversationParker(
                mode=cfg.park, park_dir=cfg.park_dir, max_gb=cfg.park_max_gb,
                min_tokens=cfg.park_min_tokens, save_stride=cfg.park_save_stride, console=console,
            )
            engine.parker = parker
    else:
        parker = ConversationParker(
            mode=cfg.park, park_dir=cfg.park_dir, max_gb=cfg.park_max_gb,
            min_tokens=cfg.park_min_tokens, save_stride=cfg.park_save_stride, console=console,
        )
        engine = AsyncEngineSupervisor(bin_dir=cfg.bin_dir, console=console, parker=parker)
    presets = PresetStore(cfg.presets_file)
    media = MediaManager(work_dir=cfg.media_work_dir, allow_remote_images=cfg.allow_remote_images)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        console.print_startup_banner(cfg.host, cfg.port, cfg, len(presets.list()), cfg.web_dir, park_stats=parker.stats())
        if cfg.initial_preset:
            p = presets.get(cfg.initial_preset)
            if p is not None:
                console.print_engine_event("preset", f"activating '{p.get('name') or cfg.initial_preset}'")
                merged = dict(p.get("engine") or {})
                merged.update(cfg.initial_engine)
                await engine.load(merged, preset_id=cfg.initial_preset)
            else:
                console.print_engine_event("error", f"initial preset not found: '{cfg.initial_preset}'")
        elif cfg.initial_engine.get("model"):
            await engine.load(cfg.initial_engine)
        try:
            yield
        finally:
            await engine.shutdown()

    routes: list[Any] = [
        Route("/health", api_admin.health, methods=["GET"]),
        Route("/metrics", api_admin.metrics, methods=["GET"]),
        Route("/props", api_admin.props, methods=["GET"]),
        Route("/slots", api_admin.slots, methods=["GET"]),
        # OpenAI & Codex endpoints (+ bare llama-server / OpenAI-compat aliases)
        Route("/v1/models", api_openai.list_models, methods=["GET"]),
        Route("/models", api_openai.list_models, methods=["GET"]),
        Route("/v1/chat/completions", api_openai.chat_completions, methods=["POST"]),
        Route("/chat/completions", api_openai.chat_completions, methods=["POST"]),
        Route("/v1/completions", api_openai.text_completions, methods=["POST"]),
        Route("/completions", api_openai.text_completions, methods=["POST"]),
        Route("/v1/responses", api_openai.codex_responses, methods=["POST"]),
        Route("/responses", api_openai.codex_responses, methods=["POST"]),
        # Anthropic endpoints (+ bare & /v1/v1 aliases)
        Route("/v1/messages", api_anthropic.messages_endpoint, methods=["POST"]),
        Route("/messages", api_anthropic.messages_endpoint, methods=["POST"]),
        Route("/v1/v1/messages", api_anthropic.messages_endpoint, methods=["POST"]),
        Route("/v1/messages/count_tokens", api_anthropic.count_tokens, methods=["POST"]),
        Route("/messages/count_tokens", api_anthropic.count_tokens, methods=["POST"]),
        Route("/v1/v1/messages/count_tokens", api_anthropic.count_tokens, methods=["POST"]),
        # Admin, telemetry, discovery, engine lifecycle, presets
        Route("/v1/status", api_admin.status, methods=["GET"]),
        Route("/v1/live", api_admin.live, methods=["GET"]),
        Route("/v1/cancel", api_admin.cancel_requests, methods=["POST"]),
        Route("/v1/models/discover", api_admin.models_discover, methods=["GET"]),
        Route("/v1/engine/load", api_admin.engine_load, methods=["POST"]),
        Route("/v1/engine/unload", api_admin.engine_unload, methods=["POST"]),
        Route("/v1/engine/restart", api_admin.engine_restart, methods=["POST"]),
        Route("/v1/engine/vram", api_admin.engine_vram, methods=["GET"]),
        Route("/v1/park", api_admin.park_list, methods=["GET"]),
        Route("/v1/park", api_admin.park_clear, methods=["DELETE"]),
        Route("/v1/park/{id}", api_admin.park_delete, methods=["DELETE"]),
        Route("/v1/presets", api_admin.presets_list, methods=["GET"]),
        Route("/v1/presets", api_admin.presets_create, methods=["POST"]),
        Route("/v1/presets/{id}", api_admin.presets_update, methods=["PUT"]),
        Route("/v1/presets/{id}", api_admin.presets_delete, methods=["DELETE"]),
        Route("/v1/presets/{id}/activate", api_admin.presets_activate, methods=["POST"]),
    ]

    if cfg.web_dir and Path(cfg.web_dir).is_dir():
        routes.append(Mount("/", app=StaticFiles(directory=cfg.web_dir, html=True), name="static"))

    middleware = [
        Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
    ]
    if cfg.api_key:
        middleware.append(Middleware(_BearerAuthMiddleware, api_key=cfg.api_key))

    app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)
    app.state.config = cfg
    app.state.console = console
    app.state.engine = engine
    app.state.parker = parker
    app.state.presets = presets
    app.state.media = media
    app.state.hw_cache = {}
    return app


def _parse_tp(value: str) -> str | int:
    s = str(value).strip()
    if s.lower() == "auto":
        return "auto"
    try:
        n = int(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --tp value: {value!r} (expected integer or 'auto')") from exc
    if n < 1:
        raise argparse.ArgumentTypeError(f"invalid --tp value: {value!r} (must be >= 1 or 'auto')")
    return n


def _parse_prefill_gpu(value: str) -> int:
    s = str(value).strip()
    if not s or not s.isascii() or not s.isdigit():
        raise argparse.ArgumentTypeError(
            f"invalid --prefill-gpu value: {value!r} (expected non-negative integer GPU index)"
        )
    return int(s)


def _parse_budget(value: str) -> str | float:
    """Accept a non-negative number or the literal `auto` (VRAM budget / host cap)."""
    s = str(value).strip()
    if s.lower() == "auto":
        return "auto"
    try:
        num = float(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid value: {value!r} (expected a number or 'auto')") from exc
    if num < 0:
        raise argparse.ArgumentTypeError(f"invalid value: {value!r} (must be >= 0 or 'auto')")
    return num


def _parse_nonneg_float(value: str) -> float:
    """Accept a non-negative number (e.g. GiB budgets; 0 is meaningful)."""
    try:
        num = float(str(value).strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid value: {value!r} (expected a non-negative number)") from exc
    if num < 0:
        raise argparse.ArgumentTypeError(f"invalid value: {value!r} (must be >= 0)")
    return num


def parse_args(argv: list[str] | None = None) -> ServerConfig:
    p = argparse.ArgumentParser(prog="python -m server", description="SlenderEngine async HTTP server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("-m", "--model", default=None)
    p.add_argument("--preset", default=None)
    p.add_argument("--presets-file", default=str(_DEFAULT_PRESETS_FILE))
    p.add_argument("--model-dir", action="append", default=[], dest="model_dirs")
    p.add_argument("--api-key", default=None)
    p.add_argument("--allow-remote-images", action="store_true")
    p.add_argument("--bin-dir", default=None)
    p.add_argument("--web-dir", default=str(_DEFAULT_WEB_DIR))
    log_grp = p.add_mutually_exclusive_group()
    log_grp.add_argument("-q", "--quiet", action="store_true", help="Only print errors")
    log_grp.add_argument("-v", "--verbose", action="store_true", help="Print full engine argv, all engine stderr, and HTTP access logs")
    # Pass-through engine defaults
    p.add_argument("--pack", default=None)
    p.add_argument("--ple", default=None)
    p.add_argument("--ple-io", default=None)
    p.add_argument("--ctx", "--max-context", dest="max_context", type=int, default=None,
                   help="KV/state capacity in tokens (aliases: --ctx, --max-context)")
    p.add_argument("--kv", default=None)
    p.add_argument("--kv-resident", type=int, default=None)
    p.add_argument("--inkling-kv", default=None)
    p.add_argument("--mtp", default=None)
    p.add_argument("--spec", type=int, default=None)
    p.add_argument("--spec-min-p", type=float, default=None)
    p.add_argument("--draft", default=None)
    p.add_argument("--draft-vocab", default=None)
    p.add_argument("--draft-fallback", default=None)
    p.add_argument("--lora", action="append", default=None)
    p.add_argument("--mmproj", default=None)
    p.add_argument("--no-mmproj", action="store_true")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--batch-mtp", action="store_true")
    p.add_argument("--gpu", default=None, help="Comma-separated physical GPU indices (nvidia-smi/PCI order), e.g. 0,1")
    p.add_argument(
        "--prefill-gpu",
        type=_parse_prefill_gpu,
        default=None,
        help="Physical GPU index (matching --gpu / nvidia-smi, or visible index if --gpu is omitted) that owns 100%% of prefill; secondary GPU(s) act as decode-only VRAM expert-cache peers (not with --tp or --layer-split)",
    )
    p.add_argument(
        "--peer-prefill-rows",
        type=int,
        default=None,
        help="Prompt rows per layer computed on --peer-device (0 = 100%% prefill on primary GPU)",
    )
    p.add_argument("--tp", type=_parse_tp, default=None, help="Tensor-parallel GPU count (2..4) or 'auto'")
    p.add_argument("--tp-weights", default=None, help="Per-card TP ratios for mismatched GPUs: auto or w0,w1,...")
    p.add_argument("--resident-experts", action="store_true")
    p.add_argument("--resident-budget-gib", type=float, default=None, help="Host RAM budget in GiB for resident experts")
    p.add_argument("--ram-keep-gib", type=float, default=None)
    p.add_argument("--vram-reserve-mib", type=int, default=None, help="Free VRAM headroom in MiB reserved outside the expert cache")
    p.add_argument("--prefill", default=None, help="Prefill chunk size or policy (e.g. auto, auto:8192, 4096)")
    p.add_argument("--expert-cache", default=None)
    p.add_argument("--expert-profile", default=None)
    p.add_argument("--park", choices=VALID_PARK_MODES, default="ram", help="Conversation parking mode (default: ram)")
    p.add_argument("--park-dir", default=None, help="Directory for SSD conversation snapshots")
    p.add_argument("--park-max-gb", type=float, default=20.0, help="Max disk budget in GiB for SSD snapshots (default: 20.0)")
    p.add_argument("--park-min-tokens", type=int, default=2048, help="Min conversation tokens to park on SSD (default: 2048)")
    p.add_argument("--park-save-stride", type=int, default=16384, help="Periodic SSD safety checkpoint stride in tokens (default: 16384; 0 = evict + shutdown only)")
    p.add_argument("--conversation-cache-mib", type=int, default=None, help="In-engine RAM conversation cache budget in MiB (0 = off)")
    p.add_argument("--conversation-cache-slots", type=int, default=None, help="Max in-engine RAM parked conversation slots")
    p.add_argument("--conversation-cache-min-free-mib", type=int, default=None, help="Minimum free host RAM in MiB kept outside the RAM conversation cache")
    p.add_argument("--prompt-cache", type=int, default=None, help="In-engine prompt checkpoint count (0 = off)")
    # Happy-path flags: each is forwarded only to the family that uses it; unsupported uses are warned about and dropped.
    p.add_argument("--ram", "--ram-cache-gib", dest="ram_cache_gib", type=_parse_nonneg_float, default=None,
                   help="NemoChonk pinned host-RAM expert cache in GiB (0 = pure SSD streaming; default: auto clamp(available RAM - 10 GiB, 0, 8 GiB))")
    p.add_argument("--vram-budget", "--expert-vram", dest="vram_budget", type=_parse_budget, default=None,
                   help="Inkling 2 Mini / MiniCPM5 VRAM budget in GiB or 'auto'")
    p.add_argument("--host-cap", dest="host_cap", type=_parse_budget, default=None,
                   help="Gemma 4 host-RAM cap in GiB ('auto'/0 = automatic)")
    p.add_argument("--reserve-mib", dest="reserve_mib", type=int, default=None,
                   help="Gemma 4 free VRAM headroom in MiB reserved outside the expert cache")
    p.add_argument("--drafter", default=None,
                   help="Drafter for Inkling 2 Mini / MiniCPM5 (auto|none|mtp|dspark|<path>); --draft is mapped to it for those families")
    p.add_argument("--ssd", default=None,
                   help="NemoChonk: expert bank file; Qwen4 / Flash-Next: first expert directory (with --ssd2 -> --ssd-stripe)")
    p.add_argument("--ssd2", default=None,
                   help="NemoChonk: second bank file (full copy); Qwen4 / Flash-Next: second expert directory")
    p.add_argument("--ssd-stripe", dest="ssd_stripe", default=None,
                   help="Qwen4 / Flash-Next expert directories DIR1,DIR2 (overrides --ssd/--ssd2)")
    p.add_argument("--host-embed", dest="host_embed", action="store_true", default=None,
                   help="NemoChonk: keep the BF16 embedding table in host RAM (default: auto when free VRAM < 10.5 GiB)")
    p.add_argument("--no-host-embed", dest="host_embed", action="store_false",
                   help="NemoChonk: keep the BF16 embedding table in VRAM")
    p.add_argument("--vram-slots", dest="vram_slots", type=int, default=None,
                   help="NemoChonk VRAM expert staging slots (1..1024, default 32)")
    p.add_argument("--extra-arg", action="append", default=None, dest="extra_args")
    args = p.parse_args(argv)

    eng: dict[str, Any] = {}
    for k in ENGINE_KEYS:
        v = getattr(args, k, None)
        if k == "host_embed":
            # Tri-state: unset -> auto, True -> --host-embed, False -> --no-host-embed.
            if v is not None:
                eng[k] = bool(v)
        elif v is not None and v is not False:
            eng[k] = v
    try:
        plan_prefill_gpu(eng)
    except ValueError as exc:
        p.error(str(exc))

    log_level = "quiet" if args.quiet else ("verbose" if args.verbose else None)
    return ServerConfig(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        allow_remote_images=args.allow_remote_images,
        model_dirs=args.model_dirs,
        presets_file=args.presets_file,
        initial_preset=args.preset,
        initial_engine=eng,
        bin_dir=args.bin_dir,
        web_dir=args.web_dir,
        log_level=log_level,
        park=args.park,
        park_dir=args.park_dir,
        park_max_gb=args.park_max_gb,
        park_min_tokens=args.park_min_tokens,
        park_save_stride=args.park_save_stride,
    )


def main(argv: list[str] | None = None) -> int:
    import uvicorn
    cfg = parse_args(argv)
    verbosity = resolve_log_level(cfg.log_level)
    cfg.log_level = verbosity
    uvicorn.run(
        create_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_level="warning" if verbosity != "verbose" else "info",
        access_log=(verbosity == "verbose"),
    )
    return 0
