"""Async engine supervisor speaking to generate.cpp, runtime/serve.cpp, and sfnx.cpp over stdio."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import ctypes
import dataclasses
import os
import re
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Literal

try:
    import anyio as _anyio
except ImportError:  # pragma: no cover
    _anyio = None

from .chat import ChatFormatter
from .console import ConsoleLog
from .park import ConversationParker, ParkEntry, build_model_key, compute_prefix_hashes
from .presets import build_engine_argv, peek_model_meta, peek_pack_meta


def _shield_cancel():
    return _anyio.CancelScope(shield=True) if _anyio is not None else contextlib.nullcontext()

EngineState = Literal["unloaded", "loading", "ready", "unloading", "error"]
CORE_KEYS = frozenset({
    "temperature", "top_p", "top_k", "min_p",
    "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "seed", "img_keys",
})
SFNX_KEYS = CORE_KEYS | frozenset({"keep", "ckpt"})
ENGINE_KEYS = CORE_KEYS | frozenset({"keep", "ckpt", "pin", "logprobs", "logit_bias", "pen_from"})
_ALIASES = {
    "repeat_penalty": "penalty_repeat", "repetition_penalty": "penalty_repeat",
    "frequency_penalty": "penalty_freq", "presence_penalty": "penalty_present",
    "repeat_last_n": "penalty_last_n",
}
_INT_KEYS = frozenset({"top_k", "penalty_last_n", "seed", "keep", "ckpt", "pin", "logprobs", "pen_from"})
_PROGRESS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_CTX_OVERFLOW_RE = re.compile(
    r"prompt\s*\(\s*(\d+)\s+tokens?\s*\)\s*\+\s*max_new\s*\(\s*(\d+)\s*\)\s+exceeds\s+(?:the\s+)?context\s*\(\s*(\d+)\s*\)",
    re.IGNORECASE,
)
_EXPANDED_CTX_OVERFLOW_RE = re.compile(
    r"expanded\s+multimodal\s+prompt\s*\(\s*(\d+)\s+tokens?\s*\)\s+exceeds\s+(?:the\s+)?context\s*\(\s*(\d+)\s*\)",
    re.IGNORECASE,
)


class ContextLengthExceededError(RuntimeError):
    """Raised when the engine rejects a prompt that does not fit the active context window."""

    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int,
        max_new: int,
        max_context: int,
        client_prompt_len: int | None = None,
    ):
        super().__init__(message)
        self.prompt_tokens = int(prompt_tokens)
        self.max_new = int(max_new)
        self.max_context = int(max_context)
        self.client_prompt_len = int(client_prompt_len) if client_prompt_len is not None else None


def parse_context_overflow_error(msg: str) -> tuple[int, int, int] | None:
    """Parse engine context-overflow ERR text into `(prompt_n, max_new, max_context)`, or None if unrelated."""
    text = str(msg or "")
    if m := _CTX_OVERFLOW_RE.search(text):
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m := _EXPANDED_CTX_OVERFLOW_RE.search(text):
        return int(m.group(1)), 0, int(m.group(2))
    return None


@dataclasses.dataclass
class EngineEvent:
    kind: Literal["token", "pp", "done", "error"]
    token_id: int | None = None
    logprob: float | None = None
    finish_reason: str = "stop"
    stats: dict[str, Any] = dataclasses.field(default_factory=dict)
    error: str = ""


@dataclasses.dataclass
class _InFlight:
    request_id: str
    prompt_ids: list[int]
    queue: asyncio.Queue[EngineEvent]
    slot: int | None = None
    in_batch_decode: bool = False
    is_text_only: bool = True
    bco_sent: bool = False
    finished: bool = False
    cancel_sent: bool = False
    reused_tokens: int = 0
    produced: int = 0
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    started_at: float = dataclasses.field(default_factory=time.monotonic)
    first_token_at: float | None = None
    last_token_at: float | None = None
    prompt_read: int = 0
    prompt_total: int = 0
    prefill_tps: float = 0.0
    max_tokens: int = 0
    _tok_ts: collections.deque[float] = dataclasses.field(default_factory=lambda: collections.deque(maxlen=1024))
    done_event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    admit_event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    last_ev: EngineEvent | None = None


def format_sampling_kv(params: dict[str, Any] | None, backend: str = "slenderengine") -> list[str]:
    """Build backend-filtered `k=v` wire tokens; never injects defaults/penalties when temperature<=0."""
    if not params:
        return []
    allowed = SFNX_KEYS if backend == "sfnx" else ENGINE_KEYS
    norm = {_ALIASES.get(k, k): v for k, v in params.items() if v is not None and _ALIASES.get(k, k) in allowed}
    out: list[str] = []
    if "temperature" in norm:
        t = float(norm.pop("temperature"))
        out.append("temperature=0" if t <= 0.0 else f"temperature={t:g}")
    for k, v in norm.items():
        if k == "img_keys":
            s = ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)
            if s:
                out.append(f"img_keys={s}")
        elif k in _INT_KEYS:
            out.append(f"{k}={int(v)}")
        elif isinstance(v, float):
            out.append(f"{k}={v:g}")
        else:
            out.append(f"{k}={v}")
    return out


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    i, n = 0, min(len(a), len(b))
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _parse_done(parts: list[str]) -> dict[str, Any]:
    gi = lambda i: int(parts[i]) if i < len(parts) and parts[i].lstrip("-").isdigit() else 0
    gf = lambda i: float(parts[i]) if i < len(parts) else 0.0
    return {
        "produced": gi(1), "prompt_tokens": gi(2), "prompt_ms": gf(3), "decode_ms": gf(4),
        "finish_reason": parts[5] if len(parts) > 5 else "stop",
        "drafts_accepted": gi(6), "drafts_offered": gi(7), "cached_tokens": gi(8),
    }


def _parse_bdone(parts: list[str]) -> tuple[int, dict[str, Any]]:
    gi = lambda i: int(parts[i]) if i < len(parts) and parts[i].lstrip("-").isdigit() else 0
    return int(parts[1]), {
        "produced": gi(2), "finish_reason": parts[3] if len(parts) > 3 else "stop",
        "decode_ms": float(parts[4]) if len(parts) > 4 else 0.0,
        "drafts_accepted": gi(5), "drafts_offered": gi(6),
    }


def _linux_pdeathsig() -> None:
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    except Exception:
        pass


def _attach_windows_job(pid: int) -> int | None:
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        sz = 144 if ctypes.sizeof(ctypes.c_void_p) == 8 else 112
        buf = (ctypes.c_ubyte * sz)()
        # BasicLimitInformation.LimitFlags sits at byte offset 16 (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000).
        ctypes.c_uint32.from_buffer(buf, 16).value = 0x2000
        k32.SetInformationJobObject(job, 9, ctypes.byref(buf), sz)
        hp = k32.OpenProcess(0x001F0FFF, False, pid)
        if hp:
            k32.AssignProcessToJobObject(job, hp)
            k32.CloseHandle(hp)
        return int(job)
    except Exception:
        return None


def parse_vram_cards(raw: Any, gpu_ids_raw: Any = None) -> list[dict[str, int]]:
    """Parse `vram_cards=used/total:free,...` (plus optional `gpu_ids=0,1,...`) into structured per-card dicts."""
    if not raw:
        return []
    text = str(raw).strip()
    if not text:
        return []
    gpu_ids: list[int] = []
    if gpu_ids_raw is not None:
        if isinstance(gpu_ids_raw, (list, tuple)):
            for x in gpu_ids_raw:
                try:
                    gpu_ids.append(int(x))
                except (TypeError, ValueError):
                    pass
        else:
            for part in str(gpu_ids_raw).split(","):
                p = part.strip()
                if p.lstrip("-").isdigit():
                    gpu_ids.append(int(p))
    cards: list[dict[str, int]] = []
    for idx, item in enumerate(text.split(",")):
        s = item.strip()
        if not s:
            continue
        try:
            used_total, free_s = s.split(":", 1) if ":" in s else (s, "")
            used_s, total_s = used_total.split("/", 1) if "/" in used_total else (used_total, "0")
            used_m = int(float(used_s))
            total_m = int(float(total_s))
            free_m = int(float(free_s)) if free_s != "" else max(0, total_m - used_m)
        except ValueError:
            continue
        gid = gpu_ids[idx] if idx < len(gpu_ids) else idx
        cards.append({
            "card": idx,
            "gpu_id": gid,
            "used_mib": used_m,
            "total_mib": total_m,
            "free_mib": free_m,
        })
    return cards


def _parse_gpu_ids_field(raw: Any) -> list[int]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        out: list[int] = []
        for x in raw:
            try:
                out.append(int(x))
            except (TypeError, ValueError):
                pass
        return out
    out = []
    for part in str(raw).split(","):
        p = part.strip()
        if p.lstrip("-").isdigit():
            out.append(int(p))
    return out


def _extract_argv_flag(argv: list[str], flag: str) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _exl3_quant_from_info(info: dict[str, Any]) -> str | None:
    if not info.get("exl3_pack"):
        return None
    bpw = str(info.get("exl3_bpw") or "").strip()
    if not bpw or bpw.lower() == "asym":
        return "EXL3 (asym)"
    try:
        return f"EXL3 ({float(bpw):.1f}bpw)"
    except ValueError:
        return f"EXL3 ({bpw})"


def _load_meta_and_formatter(
    mpath: Any, pack_dir: Any = None, *, load_formatter: bool = True,
) -> tuple[dict[str, Any], ChatFormatter | None]:
    meta = dict(peek_model_meta(mpath))
    if pack_meta := peek_pack_meta(pack_dir):
        meta.update(pack_meta)
    fmt = ChatFormatter.from_model(mpath, pack_dir=pack_dir, arch=meta.get("arch", "")) if load_formatter else None
    return meta, fmt


class AsyncEngineSupervisor:
    """Manages one engine subprocess lifecycle, wire demux, batch slots, cancellation, and live metrics."""

    _TERM_STAGES: tuple[tuple[str, float], ...] = (("eof", 3.0), ("term", 2.0), ("kill", 2.0))

    def __init__(self, *, bin_dir: str | None = None, startup_timeout: float = 300.0,
                 console: ConsoleLog | None = None, parker: ConversationParker | None = None):
        self.bin_dir, self.startup_timeout = bin_dir, startup_timeout
        self.console = console or ConsoleLog()
        self.parker: ConversationParker | None = parker
        self.state: EngineState = "unloaded"
        self.error: str | None = None
        self.vision_error: str | None = None
        self.load_progress = 0.0
        self._load_pct_seen = False
        self.launch_config: dict[str, Any] = {}
        self.active_preset: str | None = None
        self.backend = "slenderengine"
        self.engine_info: dict[str, Any] = {}
        self.model_meta: dict[str, Any] = {}
        self.max_context, self.batch_slots = 0, 1
        self.formatter: ChatFormatter | None = None
        self.vram_info: dict[str, Any] = {}
        self.warming: bool = False

        self._proc: asyncio.subprocess.Process | None = None
        self._win_job: int | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._lifecycle_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._admit_lock = asyncio.Lock()
        self._slot_cond = asyncio.Condition()

        self._ready_fut: asyncio.Future[int] | None = None
        self._vram_fut: asyncio.Future[dict[str, Any]] | None = None
        self._session_fut: asyncio.Future[dict[str, Any]] | None = None
        self._session_last_beat: float = 0.0
        self._session_allowance: float = 60.0
        self.live_tokens: list[int] = []
        self._live_prompt_len: int = 0
        self._live_park_id: str | None = None
        self._live_saved_len: int = 0
        self._park_unsupported_logged: bool = False
        self._control_req: _InFlight | None = None
        self._slot_reqs: dict[int, _InFlight] = {}
        self._requests: dict[str, _InFlight] = {}
        self._bco_waiters: collections.deque[_InFlight] = collections.deque()
        self._bco_pending: dict[int, list[int]] = {}
        self._slot_busy, self._slot_history, self._slot_last_used = [False], [[]], [0.0]
        self.stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self.recent_requests: collections.deque[dict[str, Any]] = collections.deque(maxlen=50)
        self.totals = {
            "requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
            "prompt_eval_tokens": 0, "prompt_ms": 0.0, "decode_ms": 0.0,
        }
        self._tok_ts: collections.deque[tuple[float, int]] = collections.deque(maxlen=1024)

    @property
    def loaded(self) -> bool:
        return self.state == "ready" and self._proc is not None and self._proc.returncode is None

    @property
    def vision_inproc(self) -> bool:
        return self.engine_info.get("vision") == "inproc"

    @property
    def has_images(self) -> bool:
        v = self.engine_info.get("vision")
        return self.vision_inproc or str(v or "").lower() in ("1", "true", "on", "yes", "ext", "external")

    @staticmethod
    def _req_tok_per_s(req: _InFlight, now: float) -> float:
        ts_q = req._tok_ts
        if not ts_q:
            return 0.0
        last_ts = ts_q[-1]
        if now - last_ts > 0.75:
            return 0.0
        cutoff = now - 1.5
        prev_ts = last_ts
        first_ts = last_ts
        count = 0
        for ts in reversed(ts_q):
            if ts < cutoff:
                break
            if prev_ts - ts > 0.75:
                break
            first_ts = ts
            count += 1
            prev_ts = ts
        dt = max(now - first_ts, last_ts - first_ts)
        if count >= 2 and dt >= 0.05:
            return round((count - 1) / dt, 1)
        if req.first_token_at is not None and req.produced > 0:
            age = now - req.first_token_at
            if age <= 0.15:
                return round(req.produced / max(0.05, age), 1)
        return 0.0

    @property
    def live_tok_per_s(self) -> float:
        now = time.monotonic()
        cutoff = now - 1.5
        while self._tok_ts and self._tok_ts[0][0] < cutoff:
            self._tok_ts.popleft()
        if not self._requests or not self._tok_ts:
            return 0.0
        last_ts = self._tok_ts[-1][0]
        if now - last_ts > 0.75:
            return 0.0
        prev_ts = last_ts
        first_ts = last_ts
        total = 0
        first_n = 0
        count = 0
        for ts, n in reversed(self._tok_ts):
            if ts < cutoff:
                break
            if prev_ts - ts > 0.75:
                break
            first_ts = ts
            first_n = n
            total += n
            count += 1
            prev_ts = ts
        dt = max(now - first_ts, last_ts - first_ts)
        if count >= 2 and dt >= 0.05:
            return round((total - first_n) / dt, 1)
        fallback = 0.0
        for req in self._requests.values():
            if req.first_token_at is not None and req.produced > 0:
                last_t = req.last_token_at if req.last_token_at is not None else req.first_token_at
                age = now - req.first_token_at
                if (now - last_t) <= 0.75 and age <= 0.15:
                    fallback += req.produced / max(0.05, age)
        return round(fallback, 1)

    async def _send_line(self, line: str) -> None:
        async with self._write_lock:
            p = self._proc
            if p is None or p.stdin is None or p.returncode is not None:
                raise RuntimeError("Engine process is not running")
            p.stdin.write((line + "\n").encode("utf-8"))
            await p.stdin.drain()

    async def load(self, cfg: dict[str, Any], *, argv_override: list[str] | None = None,
                   backend_override: str | None = None, formatter_override: ChatFormatter | None = None,
                   preset_id: str | None = None) -> None:
        async with self._lifecycle_lock:
            if self._proc is not None:
                await self._unload_locked()
            t0 = time.monotonic()
            self.state, self.error, self.vision_error, self.load_progress = "loading", None, None, 0.0
            self._load_pct_seen = False
            self._tok_ts.clear()
            self.engine_info, self.vram_info, self.launch_config, self.active_preset = {}, {}, dict(cfg), preset_id
            self.warming = False
            self.live_tokens, self._live_prompt_len = [], 0
            self._live_park_id, self._live_saved_len, self._park_unsupported_logged = None, 0, False
            if self.parker is not None:
                self.parker.configure(
                    mode=cfg.get("park"),
                    park_dir=cfg.get("park_dir"),
                    max_gb=cfg.get("park_max_gb"),
                    min_tokens=cfg.get("park_min_tokens"),
                    save_stride=cfg.get("park_save_stride"),
                )
            self.stderr_lines.clear()

            build_cfg = dict(cfg)
            if "park" not in build_cfg and self.parker is not None and self.parker.mode != "ram":
                build_cfg["park"] = self.parker.mode
            if argv_override is not None:
                argv, backend = list(argv_override), backend_override or "slenderengine"
            else:
                try:
                    argv, backend = build_engine_argv(
                        build_cfg, self.bin_dir,
                        warn=lambda msg: self.console.print_engine_event("warn", msg),
                    )
                except Exception as exc:
                    # e.g. no built engine binary, unsupported --tp family, or --ssd/--ssd2 not directories: fail with the
                    # actionable message before attempting to spawn a process.
                    self.state, self.error = "error", str(exc)
                    self.console.print_engine_event("error", f"engine failed to start: {exc}")
                    raise
            self.backend = backend
            effective_pack = cfg.get("pack") or _extract_argv_flag(argv, "--pack")
            pack_meta = peek_pack_meta(effective_pack)
            self.model_meta = dict(pack_meta)
            mpath = cfg.get("model")
            has_model = bool(mpath and os.path.exists(str(mpath)))
            load_formatter = formatter_override is None and has_model

            self.console.print_engine_launch(argv, cfg, self.model_meta, preset_name=preset_id)
            self._ready_fut = asyncio.get_running_loop().create_future()
            kw: dict[str, Any] = {"stdin": asyncio.subprocess.PIPE, "stdout": asyncio.subprocess.PIPE,
                                  "stderr": asyncio.subprocess.PIPE, "limit": 4 * 1024 * 1024}
            if backend == "sfnx":
                gpu_val = cfg.get("gpu")
                if gpu_val is not None:
                    if isinstance(gpu_val, (list, tuple)):
                        gpu_str = ",".join(str(x).strip() for x in gpu_val if str(x).strip())
                    else:
                        gpu_str = ",".join(part.strip() for part in str(gpu_val).split(",") if part.strip())
                    if gpu_str:
                        env = dict(os.environ)
                        env["CUDA_VISIBLE_DEVICES"] = gpu_str
                        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                        if (
                            not env.get("HIP_VISIBLE_DEVICES")
                            or os.environ.get("ROCM_PATH")
                            or os.environ.get("ROCM_HOME")
                            or os.path.isdir("/opt/rocm")
                        ):
                            env["HIP_VISIBLE_DEVICES"] = gpu_str
                        kw["env"] = env
            if sys.platform.startswith("linux"):
                kw.update(start_new_session=True, preexec_fn=_linux_pdeathsig)
            elif os.name != "nt":
                kw["start_new_session"] = True

            ready_task: asyncio.Task[int] | None = None
            meta_fmt_task: asyncio.Task[tuple[dict[str, Any], ChatFormatter | None]] | None = None
            try:
                if has_model:
                    meta_fmt_task = asyncio.create_task(
                        asyncio.to_thread(
                            _load_meta_and_formatter, mpath, effective_pack, load_formatter=load_formatter,
                        )
                    )
                self._proc = await asyncio.create_subprocess_exec(*argv, **kw)
                if os.name == "nt" and self._proc.pid:
                    self._win_job = _attach_windows_job(self._proc.pid)
                self._tasks = [asyncio.create_task(self._stdout_loop()), asyncio.create_task(self._stderr_loop())]
                ready_task = asyncio.create_task(asyncio.wait_for(self._ready_fut, timeout=self.startup_timeout))
                if meta_fmt_task is not None:
                    ctx, (meta, loaded_fmt) = await asyncio.gather(ready_task, meta_fmt_task)
                else:
                    ctx = await ready_task
                    meta, loaded_fmt = {}, None
            except BaseException as exc:
                for t in (ready_task, meta_fmt_task):
                    if t is not None:
                        if not t.done():
                            t.cancel()
                        try:
                            await t
                        except BaseException:
                            pass
                if self._ready_fut is not None:
                    if not self._ready_fut.done():
                        self._ready_fut.cancel()
                    elif not self._ready_fut.cancelled():
                        self._ready_fut.exception()
                if isinstance(exc, Exception):
                    self.state, self.error = "error", str(exc)
                    tail = [ln for ln in list(self.stderr_lines)[-5:] if ln.strip()]
                    err_msg = str(exc)
                    if tail and tail[-1] not in err_msg:
                        err_msg = f"{err_msg} | {' | '.join(tail[-3:])}"
                    self.console.print_engine_event("error", f"engine failed to start: {err_msg}")
                else:
                    self.state = "unloaded"
                await self._terminate_proc()
                raise

            self.model_meta = dict(meta)
            if pack_meta and not self.model_meta.get("is_exl3"):
                self.model_meta.update(pack_meta)
            if not self.model_meta.get("is_exl3") and (exl3_q := _exl3_quant_from_info(self.engine_info)):
                self.model_meta["is_exl3"] = True
                self.model_meta["quant"] = exl3_q
            if formatter_override is not None:
                self.formatter = formatter_override
            elif loaded_fmt is not None:
                self.formatter = loaded_fmt
            if self.formatter is not None and self.formatter.arch and not self.model_meta.get("arch"):
                self.model_meta["arch"] = self.formatter.arch

            self.max_context = ctx
            # Batch-slot truth: an `INFO batch_slots=<N>` from the engine is authoritative and is NEVER overridden by
            # a requested `--batch N`.  Single-slot backends now always emit `INFO batch_slots=1`; when the user asked
            # for more slots, clamp to 1, say so clearly, and use the solo GEN path (no BGEN that the engine would reject).
            info_slots = self.engine_info.get("batch_slots")
            requested_batch = cfg.get("batch")
            try:
                req_batch = int(requested_batch or 1)
            except (TypeError, ValueError):
                req_batch = 1
            if info_slots is not None:
                try:
                    self.batch_slots = max(1, int(info_slots))
                except (TypeError, ValueError):
                    self.batch_slots = 1
                if self.batch_slots == 1 and req_batch > 1:
                    self.console.print_engine_event(
                        "warn",
                        f"batch={req_batch} requested, but the engine reports batch_slots=1 for this model; clamped "
                        "to 1 (single-slot backend, batched BGEN requests disabled).",
                    )
            else:
                # Older engines that do not print INFO batch_slots: keep the historical cfg fallback.
                self.batch_slots = max(1, req_batch)
            if self.engine_info.get("engine") == "sfnx":
                self.backend = "sfnx"
            self._slot_busy = [False] * self.batch_slots
            self._slot_history = [[] for _ in range(self.batch_slots)]
            self._slot_last_used = [0.0] * self.batch_slots
            self.load_progress, self.state = 1.0, "ready"
            self.console.print_engine_ready(
                {
                    "model": (self.model_meta or {}).get("name") or (Path(str(mpath)).stem if mpath else "slenderengine"),
                    "quant": (self.model_meta or {}).get("quant", ""),
                    "arch": (self.model_meta or {}).get("arch", ""),
                    "max_context": self.max_context,
                    "vram": dict(self.vram_info),
                    "warming": self.warming,
                    "vision_inproc": self.vision_inproc,
                    "images": self.has_images,
                    "batch_slots": self.batch_slots,
                    "launch_config": self.launch_config,
                    "engine_info": self.engine_info,
                    "active_preset": self.active_preset,
                },
                time.monotonic() - t0,
            )

    async def unload(self) -> None:
        async with self._lifecycle_lock:
            await self._unload_locked()

    async def restart(self) -> None:
        if not self.launch_config:
            raise RuntimeError("No engine configuration to restart")
        await self.load(dict(self.launch_config), preset_id=self.active_preset)

    async def shutdown(self) -> None:
        await self.unload()

    async def _unload_locked(self) -> None:
        if self._proc is None:
            self.state = "unloaded"
            return
        if (
            self.state == "ready"
            and self.parker is not None
            and self.parker.ssd_enabled
            and self._session_supported()
            and len(self.live_tokens) >= self.parker.min_tokens
            and (self._live_park_id is None or len(self.live_tokens) > self._live_saved_len)
        ):
            acquired = False
            try:
                await asyncio.wait_for(self._admit_lock.acquire(), timeout=5.0)
                acquired = True
                if (
                    self.state == "ready"
                    and self._session_supported()
                    and len(self.live_tokens) >= self.parker.min_tokens
                    and (self._live_park_id is None or len(self.live_tokens) > self._live_saved_len)
                ):
                    await self._save_live_to_park_locked()
            except Exception as exc:
                self.console.print_engine_event("park", f"unload save skipped: {exc}")
            finally:
                if acquired:
                    self._admit_lock.release()
        self.state = "unloading"
        self.console.print_engine_event("engine", "unloading...")
        await self.cancel_all()
        await self._terminate_proc()
        self.state, self.max_context, self.batch_slots, self.load_progress = "unloaded", 0, 1, 0.0
        self._load_pct_seen = False
        self._tok_ts.clear()
        self.vision_error = None
        self.warming = False
        self.engine_info, self.vram_info, self._control_req = {}, {}, None
        self.live_tokens, self._live_prompt_len = [], 0
        self._live_park_id, self._live_saved_len, self._park_unsupported_logged = None, 0, False
        self._slot_reqs.clear()
        self._requests.clear()
        self._bco_waiters.clear()
        self._bco_pending.clear()
        self.console.print_engine_event("engine", "unloaded (VRAM freed)")

    async def _terminate_proc(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.returncode is None:
                for stage, wait_s in self._TERM_STAGES:
                    if stage == "eof":
                        if proc.stdin and not proc.stdin.is_closing():
                            try:
                                proc.stdin.close()
                            except Exception:
                                pass
                    elif stage == "term":
                        try:
                            if os.name == "nt":
                                proc.terminate()
                            elif proc.pid:
                                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                            else:
                                proc.terminate()
                        except Exception:
                            pass
                    elif stage == "kill":
                        try:
                            if os.name == "nt":
                                proc.kill()
                            elif proc.pid:
                                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                            else:
                                proc.kill()
                        except Exception:
                            pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=wait_s)
                        break
                    except asyncio.TimeoutError:
                        continue
            elif proc.stdin and not proc.stdin.is_closing():
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if tr := getattr(proc, "_transport", None):
                tr.close()
        for t in self._tasks:
            if not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        self._tasks.clear()
        if os.name == "nt" and self._win_job:
            try:
                ctypes.windll.kernel32.CloseHandle(self._win_job)
            except Exception:
                pass
            self._win_job = None

    async def _stderr_loop(self) -> None:
        # Capture the process locally: `_terminate_proc()` clears `self._proc` while a final stderr line (e.g. the
        # engine's exit report) is still in flight, and re-reading `self._proc.stderr` would raise AttributeError.
        proc = self._proc
        assert proc and proc.stderr
        while raw := await proc.stderr.readline():
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            self.stderr_lines.append(line)
            if self.state == "loading" and (m := _PROGRESS_RE.search(line)):
                self._load_pct_seen = True
                self.load_progress = max(self.load_progress, min(1.0, float(m.group(1)) / 100.0))
            if (
                self.state == "loading"
                or self.warming
                or self.console.level == "verbose"
                or "resident complement" in line.lower()
                or "warning:" in line.lower()
            ):
                self.console.forward_engine_line(line)

    async def _stdout_loop(self) -> None:
        proc = self._proc
        assert proc and proc.stdout
        try:
            while raw := await proc.stdout.readline():
                if line := raw.decode("utf-8", "replace").strip():
                    self._dispatch(line)
        finally:
            rc = proc.returncode if proc is not None and proc.returncode is not None else -1
            tail = " | ".join(list(self.stderr_lines)[-3:])
            msg = f"Engine exited unexpectedly (code={rc})" + (f": {tail}" if tail else "")
            if self._ready_fut and not self._ready_fut.done():
                self._ready_fut.set_exception(RuntimeError(msg))
            if self._vram_fut and not self._vram_fut.done():
                self._vram_fut.set_result(dict(self.vram_info))
            if self._session_fut and not self._session_fut.done():
                self._session_fut.set_exception(RuntimeError(msg))
            for req in list(self._requests.values()):
                if not req.finished:
                    req.finished = True
                    req.done_event.set()
                    req.admit_event.set()
                    req.queue.put_nowait(EngineEvent("error", error=msg))
            if self.state == "ready":
                self.state, self.error = "error", msg
                self.console.print_engine_event("error", msg)

    def _dispatch(self, line: str) -> None:
        parts = line.split()
        cmd = parts[0]
        if cmd == "INFO":
            for t in parts[1:]:
                if "=" in t:
                    k, v = t.split("=", 1)
                    val: Any = int(v) if v.lstrip("-").isdigit() else v
                    self.engine_info[k] = val
            for src, dst in (("vram_free_mib", "free_mib"), ("vram_used_mib", "used_mib"), ("vram_total_mib", "total_mib")):
                if src in self.engine_info:
                    self.vram_info[dst] = self.engine_info[src]
            for k in (
                "expert_cache_mib", "arena_mib", "resident_mib", "host_complement_mib",
                "vram_expert_cache_mib", "vram_dense_mib", "vram_kv_mib", "vram_drafter_mib",
                "vram_vision_mib", "vram_prefill_mib", "vram_other_mib", "vram_elastic",
                "tp", "topo", "vram_cards", "kv_tokens_all_vram", "kv_fmt", "wht_head",
                "exl3_pack", "exl3_mode", "exl3_bpw", "vram_park",
                "conversation_cache_mib", "conversation_cache_mode",
                "cache_parked", "cache_vram_parked", "cache_ram_mib", "cache_evictions",
            ):
                if k in self.engine_info:
                    self.vram_info[k] = self.engine_info[k]
            if "gpu_ids" in self.engine_info:
                self.vram_info["gpu_ids"] = _parse_gpu_ids_field(self.engine_info["gpu_ids"])
            if "vram_cards" in self.engine_info:
                parsed_cards = parse_vram_cards(self.engine_info["vram_cards"], self.engine_info.get("gpu_ids"))
                if parsed_cards:
                    self.vram_info["cards"] = parsed_cards
            if "warming" in self.engine_info:
                w = self.engine_info["warming"]
                if isinstance(w, bool):
                    self.warming = w
                elif isinstance(w, (int, float)):
                    self.warming = w != 0
                else:
                    self.warming = str(w).strip().lower() in ("1", "true", "yes", "on")
        elif cmd == "READY":
            ctx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 4096
            if self._ready_fut and not self._ready_fut.done():
                self._ready_fut.set_result(ctx)
        elif cmd == "RESUME" and self._control_req and len(parts) > 1:
            req = self._control_req
            req.reused_tokens = int(parts[1])
            if req.prompt_read == 0:
                req.prompt_total = max(0, len(req.prompt_ids) - req.reused_tokens)
        elif cmd == "PP" and self._control_req and len(parts) >= 5:
            req = self._control_req
            done, total, ms, tps = int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])
            req.prompt_read = done
            req.prompt_total = total
            if tps > 0.0:
                req.prefill_tps = tps
            elif ms > 0.0 and done > 0:
                req.prefill_tps = 1000.0 * done / ms
            elif done > 0:
                elapsed = time.monotonic() - req.started_at
                if elapsed > 0.0:
                    req.prefill_tps = done / elapsed
            req.queue.put_nowait(EngineEvent("pp", stats={
                "done": done, "total": total, "ms": ms, "tps": tps,
            }))
        elif cmd == "T" and self._control_req and len(parts) >= 2:
            req = self._control_req
            now = time.monotonic()
            req.produced += 1
            if req.first_token_at is None:
                req.first_token_at = now
            req.last_token_at = now
            req._tok_ts.append(now)
            self._tok_ts.append((now, 1))
            req.last_ev = EngineEvent("token", token_id=int(parts[1]))
            req.queue.put_nowait(req.last_ev)
        elif cmd == "LP" and self._control_req and self._control_req.last_ev and len(parts) >= 2:
            try:
                self._control_req.last_ev.logprob = float(parts[1])
            except ValueError:
                pass
        elif cmd == "DONE" and self._control_req:
            req, st = self._control_req, _parse_done(parts)
            st["cached_tokens"] = st["cached_tokens"] or req.reused_tokens
            req.prompt_ms, req.decode_ms = st["prompt_ms"], st["decode_ms"]
            if req.prefill_tps <= 0.0 and req.prompt_ms > 0.0:
                fresh = max(0, len(req.prompt_ids) - int(st["cached_tokens"] or 0))
                if fresh > 0:
                    req.prefill_tps = 1000.0 * fresh / req.prompt_ms
            ev = EngineEvent("done", finish_reason=st["finish_reason"], stats=st)
            if req.slot is None:
                self._control_req, req.finished = None, True
                req.done_event.set()
                req.queue.put_nowait(ev)
            else:
                req.reused_tokens, req.last_ev = st["cached_tokens"], ev
        elif cmd == "BCOK" and len(parts) >= 3:
            slot_id, n_tok = int(parts[1]), int(parts[2])
            ids = self._bco_pending.pop(slot_id, None)
            if ids is not None and 0 <= slot_id < len(self._slot_history):
                self._slot_history[slot_id] = ids[: max(0, n_tok)]
                self._slot_last_used[slot_id] = time.monotonic()
        elif cmd == "BADM" and len(parts) >= 3:
            req, self._control_req = self._control_req, None
            if req:
                slot, cont = int(parts[1]), int(parts[2]) == 1
                if cont:
                    req.in_batch_decode = True
                    self._slot_reqs[slot] = req
                else:
                    req.finished = True
                    req.done_event.set()
                    ev = req.last_ev if (req.last_ev and req.last_ev.kind == "done") else EngineEvent("done", stats={"cached_tokens": req.reused_tokens})
                    req.queue.put_nowait(ev)
                req.admit_event.set()
        elif cmd == "BT" and len(parts) >= 3 and (req := self._slot_reqs.get(int(parts[1]))):
            now = time.monotonic()
            req.produced += 1
            if req.first_token_at is None:
                req.first_token_at = now
            req.last_token_at = now
            req._tok_ts.append(now)
            self._tok_ts.append((now, 1))
            req.queue.put_nowait(EngineEvent("token", token_id=int(parts[2])))
        elif cmd == "BDONE" and len(parts) >= 4:
            slot, st = _parse_bdone(parts)
            if req := self._slot_reqs.pop(slot, None):
                st.update(prompt_tokens=len(req.prompt_ids), prompt_ms=req.prompt_ms, cached_tokens=req.reused_tokens)
                req.decode_ms = st["decode_ms"]
                req.finished = True
                ev = EngineEvent("done", finish_reason=st["finish_reason"], stats=st)
                req.last_ev = ev
                req.done_event.set()
                req.queue.put_nowait(ev)
        elif cmd == "VRAM":
            info: dict[str, Any] = {"raw": line}
            for t in parts[1:]:
                if "=" in t:
                    k, v = t.split("=", 1)
                    try:
                        info[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        info[k] = v
            if "gpu_ids" in info:
                info["gpu_ids"] = _parse_gpu_ids_field(info["gpu_ids"])
            if "vram_cards" in info:
                parsed_cards = parse_vram_cards(info["vram_cards"], info.get("gpu_ids"))
                if parsed_cards:
                    info["cards"] = parsed_cards
            self.vram_info = info
            if self._vram_fut and not self._vram_fut.done():
                self._vram_fut.set_result(info)
        elif cmd in ("SAVED", "RESTORED"):
            if self._session_fut and not self._session_fut.done():
                self._session_fut.set_result({
                    "ok": True,
                    "op": "save" if cmd == "SAVED" else "restore",
                    "tokens": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0,
                    "bytes": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0,
                    "ms": float(parts[3]) if len(parts) > 3 else 0.0,
                })
        elif cmd == "SESSION":
            self._session_last_beat = time.monotonic()
        elif cmd == "SWAIT":
            self._session_last_beat = time.monotonic()
            if len(parts) >= 3:
                try:
                    self._session_allowance = max(self._session_allowance, float(parts[2]) + 15.0)
                except ValueError:
                    pass
        elif cmd == "SERR":
            if self._session_fut and not self._session_fut.done():
                kind = parts[1] if len(parts) > 1 else "invalid"
                published = len(parts) > 2 and parts[2] == "1"
                reason = " ".join(parts[3:]) if len(parts) > 3 else line[5:].strip()
                self._session_fut.set_result({"ok": False, "kind": kind, "published": published, "error": reason})
        elif cmd == "FATAL":
            msg = line[6:].strip() or line
            if self._session_fut and not self._session_fut.done():
                self._session_fut.set_exception(RuntimeError(msg))
            elif self._ready_fut and not self._ready_fut.done():
                self._ready_fut.set_exception(RuntimeError(msg))
            elif req := self._control_req:
                self._control_req, req.finished = None, True
                req.done_event.set()
                req.admit_event.set()
                req.queue.put_nowait(EngineEvent("error", error=msg))
        elif cmd in ("YIELDED", "BSTAT", "PSTAT"):
            self.engine_info[cmd.lower()] = line
        elif cmd == "ERR":
            msg = line[4:].strip()
            if self._session_fut and not self._session_fut.done():
                self._session_fut.set_result({"ok": False, "kind": "err", "error": msg})
            elif self._ready_fut and not self._ready_fut.done():
                self._ready_fut.set_exception(RuntimeError(msg))
            elif req := self._control_req:
                self._control_req, req.finished = None, True
                req.done_event.set()
                req.admit_event.set()
                req.queue.put_nowait(EngineEvent("error", error=msg))

    async def _acquire_slot(self, prompt_ids: list[int]) -> int:
        async with self._slot_cond:
            while True:
                best, key = -1, (-1, -1, 0.0)
                for i in range(self.batch_slots):
                    if self._slot_busy[i]:
                        continue
                    pref = _common_prefix_len(self._slot_history[i], prompt_ids)
                    cand = (pref, 1 if (pref == 0 and not self._slot_history[i]) else 0, -self._slot_last_used[i])
                    if best < 0 or cand > key:
                        best, key = i, cand
                if best >= 0:
                    self._slot_busy[best] = True
                    return best
                await self._slot_cond.wait()

    async def cancel(self, request_id: str) -> bool:
        req = self._requests.get(request_id)
        if req is None or req.finished or req.cancel_sent:
            return False
        req.cancel_sent = True
        try:
            await self._send_line(f"BSTOP {req.slot}" if (req.in_batch_decode and req.slot is not None) else "STOP")
            return True
        except Exception:
            return False

    async def cancel_all(self) -> int:
        return sum([1 for rid in list(self._requests) if await self.cancel(rid)])

    def _supports_live_vram(self) -> bool:
        if self.backend != "sfnx":
            return True
        return bool(self.engine_info.get("vram_cards") or self.engine_info.get("session_io"))

    async def query_vram(self) -> dict[str, Any]:
        if not self.loaded or not self._supports_live_vram():
            return dict(self.vram_info)
        self._vram_fut = asyncio.get_running_loop().create_future()
        try:
            await self._send_line("VRAM 0")
            return await asyncio.wait_for(self._vram_fut, timeout=1.0)
        except Exception:
            return dict(self.vram_info)

    def _session_supported(self) -> bool:
        if not self.loaded:
            return False
        if self.batch_slots > 1:
            if not self._park_unsupported_logged:
                self._park_unsupported_logged = True
                self.console.print_engine_event("park", f"SSD session SAVE/RESTORE skipped (batch_slots={self.batch_slots}; requires solo mode)")
            return False
        if self.backend == "sfnx":
            if int(self.engine_info.get("session_io") or 0) == 1:
                return True
            if not self._park_unsupported_logged:
                self._park_unsupported_logged = True
                self.console.print_engine_event("park", "SSD session SAVE/RESTORE skipped (backend=sfnx without session_io=1)")
            return False
        if self.backend != "slenderengine":
            if not self._park_unsupported_logged:
                self._park_unsupported_logged = True
                self.console.print_engine_event("park", f"SSD session SAVE/RESTORE skipped (backend={self.backend})")
            return False
        return True

    def _model_key(self) -> str:
        base = build_model_key(self.launch_config, self.max_context)
        tp = self.engine_info.get("tp") or self.launch_config.get("tp")
        try:
            tp_n = int(tp) if tp is not None and str(tp).strip().lower() != "auto" else 1
        except (TypeError, ValueError):
            tp_n = 1
        if self.backend == "sfnx" or tp_n >= 2:
            pack = str(self.launch_config.get("pack") or "").strip()
            pack_tag = f"|pack={Path(pack).name}" if pack else ""
            return f"{base}|tp={max(2, tp_n)}{pack_tag}"
        return base

    async def _session_cmd_locked(self, op: str, path: str, timeout: float = 60.0) -> dict[str, Any]:
        if not self._session_supported():
            return {"ok": False, "skipped": True, "error": "session commands unsupported"}
        if self._control_req is not None:
            return {"ok": False, "skipped": True, "error": "request in flight"}
        clean = str(path).strip()
        if not clean or "\n" in clean or "\r" in clean:
            return {"ok": False, "kind": "invalid", "error": "invalid session path"}
        self._session_fut = asyncio.get_running_loop().create_future()
        self._session_last_beat = time.monotonic()
        self._session_allowance = max(float(timeout), 30.0)
        try:
            await self._send_line(f"{op} {clean}")
            while not self._session_fut.done():
                remaining = self._session_allowance - (time.monotonic() - self._session_last_beat)
                if remaining <= 0:
                    raise asyncio.TimeoutError(f"{op} timed out after {self._session_allowance:.0f}s")
                try:
                    return await asyncio.wait_for(asyncio.shield(self._session_fut), timeout=min(1.0, remaining))
                except asyncio.TimeoutError:
                    continue
            return self._session_fut.result()
        finally:
            self._session_fut = None

    async def save_session(self, path: str) -> dict[str, Any]:
        async with self._admit_lock:
            return await self._session_cmd_locked("SAVE", path)

    async def restore_session(self, path: str) -> dict[str, Any]:
        async with self._admit_lock:
            return await self._session_cmd_locked("RESTORE", path)

    async def _save_live_to_park_locked(self, *, force_new: bool = False) -> bool:
        parker = self.parker
        if parker is None or not parker.ssd_enabled or len(self.live_tokens) < parker.min_tokens:
            return False
        eid = None if force_new else self._live_park_id
        eid, path = parker.allocate_path(eid)
        try:
            res = await self._session_cmd_locked("SAVE", path)
        except Exception as exc:
            self.console.print_engine_event("park", f"save error: {exc}")
            return False
        if not res.get("ok"):
            if not res.get("skipped"):
                self.console.print_engine_event("park", f"save skipped: {res.get('error', 'unknown')}")
            return False
        now = time.time()
        n_tok = int(res.get("tokens") or len(self.live_tokens))
        sz = int(res.get("bytes") or (os.path.getsize(path) if os.path.isfile(path) else 0))
        extra = (self._live_prompt_len,) if 0 < self._live_prompt_len < len(self.live_tokens) else ()
        entry = ParkEntry(
            id=eid, path=path, size_bytes=sz, mtime=now, last_used=now,
            model_key=self._model_key(), n_tokens=n_tok,
            prefix_hashes=compute_prefix_hashes(self.live_tokens, extra_points=extra),
        )
        parker.record_saved(entry)
        self._live_park_id, self._live_saved_len = eid, len(self.live_tokens)
        self.console.print_engine_event(
            "park", f"saved {n_tok:,}t to SSD ({sz / (1024 * 1024):.1f} MiB, {float(res.get('ms') or 0.0):.0f} ms)"
        )
        return True

    async def _maybe_park_before_gen_locked(self, prompt_ids: list[int]) -> str | None:
        parker = self.parker
        if parker is None or not parker.ssd_enabled or not self._session_supported():
            return None
        live_match = _common_prefix_len(self.live_tokens, prompt_ids)
        best = parker.find_best_match(prompt_ids, self._model_key(), current_live_prefix_len=live_match)
        if best is not None:
            if len(self.live_tokens) >= parker.min_tokens:
                if self._live_park_id != best.id and (self._live_park_id is None or len(self.live_tokens) > self._live_saved_len):
                    await self._save_live_to_park_locked()
                elif self._live_park_id == best.id and len(self.live_tokens) > self._live_saved_len:
                    await self._save_live_to_park_locked(force_new=True)
            try:
                res = await self._session_cmd_locked("RESTORE", best.path)
            except Exception as exc:
                self.console.print_engine_event("park", f"restore error: {exc}")
                if self.live_tokens and live_match < int(0.5 * len(self.live_tokens)):
                    self._live_park_id, self._live_saved_len = None, 0
                return None
            if res.get("ok"):
                parker.mark_restored(best.id)
                self._live_park_id = best.id
                self._live_saved_len = int(res.get("tokens") or best.n_tokens)
                self.live_tokens, self._live_prompt_len = [], 0
                self.console.print_engine_event(
                    "park",
                    f"restored {int(res.get('tokens') or best.n_tokens):,}t from SSD ({float(res.get('ms') or 0.0):.0f} ms)",
                )
                return best.id
            if not res.get("skipped"):
                self.console.print_engine_event("park", f"restore skipped: {res.get('error', 'unknown')}")
            if self.live_tokens and live_match < int(0.5 * len(self.live_tokens)):
                self._live_park_id, self._live_saved_len = None, 0
            return None
        # No SSD match, but if an unrelated conversation is about to evict live VRAM state, save it first.
        if self.live_tokens and live_match < int(0.5 * len(self.live_tokens)):
            if len(self.live_tokens) >= parker.min_tokens and (
                self._live_park_id is None or len(self.live_tokens) > self._live_saved_len
            ):
                await self._save_live_to_park_locked()
            self._live_park_id, self._live_saved_len = None, 0
        return None

    async def _maybe_park_after_done_locked(
        self, prompt_ids: list[int], gen_ids: list[int], finish_reason: str, restored_id: str | None,
    ) -> None:
        if finish_reason == "cancel":
            self.live_tokens, self._live_prompt_len, self._live_park_id, self._live_saved_len = [], 0, None, 0
            return
        prev = self.live_tokens
        if restored_id is not None:
            is_new_conv = False
        elif prev and self._live_park_id is not None:
            ov = _common_prefix_len(prev, prompt_ids)
            is_new_conv = ov < max(1, int(0.5 * min(len(prev), len(prompt_ids))))
        else:
            is_new_conv = True
        if is_new_conv:
            self._live_park_id, self._live_saved_len = None, 0
        self.live_tokens = list(prompt_ids) + list(gen_ids)
        self._live_prompt_len = len(prompt_ids)
        parker = self.parker
        if parker is None or not parker.ssd_enabled or not self._session_supported():
            return
        stride = parker.save_stride
        if stride <= 0 or len(self.live_tokens) < parker.min_tokens:
            return
        if self._live_park_id is None:
            should_save = len(self.live_tokens) >= max(parker.min_tokens, stride)
        else:
            should_save = (len(self.live_tokens) - self._live_saved_len) >= stride
        if should_save:
            await self._save_live_to_park_locked(force_new=is_new_conv)

    def _coalesce_prefill_limit(self) -> int:
        if self.batch_slots <= 1 or self.backend != "slenderengine":
            return 0
        raw = os.environ.get("SLENDER_COALESCE_PREFILL")
        if raw is None or raw == "":
            raw = os.environ.get("SLENDER_COALESCE_PREFILL")
        if raw is None or raw == "":
            limit = 4
        else:
            try:
                limit = int(raw)
            except ValueError:
                limit = 4
        if limit <= 1:
            return 0
        return min(limit, self.batch_slots)

    async def generate(self, prompt_ids: list[int], *, max_tokens: int = 512, sampling: dict[str, Any] | None = None,
                       media_spec: str | None = None, img_keys: list[str] | None = None,
                       eos_ids: list[int] | set[int] | None = None, request_id: str | None = None) -> AsyncIterator[EngineEvent]:
        if not self.loaded:
            raise RuntimeError("No model is currently loaded")
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        rid = request_id or f"req_{uuid.uuid4().hex[:12]}"
        use_batch = self.batch_slots > 1
        slot = await self._acquire_slot(prompt_ids) if use_batch else None
        max_tok = max(1, int(max_tokens))
        req = _InFlight(
            rid, list(prompt_ids), asyncio.Queue(),
            slot=slot, is_text_only=(media_spec is None),
            prompt_total=len(prompt_ids), max_tokens=max_tok,
        )
        self._requests[rid] = req
        if use_batch and media_spec is None and len(prompt_ids) >= 3:
            self._bco_waiters.append(req)

        params = {**(sampling or {}), **({"img_keys": img_keys} if media_spec and img_keys else {})}
        cmd = ("BGENI" if media_spec else "BGEN") if use_batch else ("GENI" if media_spec else "GEN")
        head = [cmd] + ([str(slot)] if use_batch else []) + [str(max_tok)]
        wire = " ".join(head + format_sampling_kv(params, self.backend) + ([media_spec] if media_spec else []) + [",".join(map(str, prompt_ids))])
        stop_set = set(eos_ids) if eos_ids is not None else (set(self.formatter.eos_ids) if self.formatter else set())
        gen_ids: list[int] = []
        admit_held, final_stats, final_reason = False, {}, "stop"
        finished_at: float | None = None

        async def _finish_admit() -> None:
            nonlocal admit_held
            if use_batch and admit_held:
                if not req.admit_event.is_set():
                    try:
                        await asyncio.wait_for(req.admit_event.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        pass
                self._admit_lock.release()
                admit_held = False

        try:
            await self._admit_lock.acquire()
            admit_held = True
            try:
                self._bco_waiters.remove(req)
            except ValueError:
                pass
            co_limit = self._coalesce_prefill_limit()
            if use_batch and co_limit > 1 and media_spec is None and len(prompt_ids) >= 2:
                # Yield one event-loop turn (0ms) so sibling concurrent generate() calls can claim free slots
                # and register in _bco_waiters before we emit BCO + BGEN in one pass.
                await asyncio.sleep(0)
                co_reqs: list[_InFlight] = []
                remaining: collections.deque[_InFlight] = collections.deque()
                while self._bco_waiters:
                    w = self._bco_waiters.popleft()
                    if w is req or w.finished or w.cancel_sent:
                        continue
                    if (
                        len(co_reqs) < co_limit - 1
                        and w.is_text_only
                        and not w.bco_sent
                        and w.slot is not None
                        and w.slot != slot
                        and len(w.prompt_ids) >= 3
                    ):
                        w.bco_sent = True
                        co_reqs.append(w)
                    else:
                        remaining.append(w)
                self._bco_waiters = remaining
                for w in co_reqs:
                    assert w.slot is not None
                    self._bco_pending[w.slot] = list(w.prompt_ids)
                    await self._send_line(f"BCO {w.slot} {','.join(map(str, w.prompt_ids))}")
            restored_id: str | None = None
            if not use_batch:
                restored_id = await self._maybe_park_before_gen_locked(prompt_ids)
            self._control_req = req
            await self._send_line(wire)

            while True:
                if use_batch and admit_held and req.admit_event.is_set():
                    self._admit_lock.release()
                    admit_held = False
                try:
                    ev = await asyncio.wait_for(req.queue.get(), timeout=0.05) if (use_batch and admit_held) else await req.queue.get()
                except asyncio.TimeoutError:
                    continue
                if ev.kind == "error":
                    raise RuntimeError(ev.error)
                if ev.kind == "token" and ev.token_id is not None:
                    if ev.token_id in stop_set:
                        final_reason = "stop"
                        # Wait briefly for engine's own DONE/BDONE on EOS before sending STOP/BSTOP.
                        if not req.finished:
                            try:
                                await asyncio.wait_for(req.done_event.wait(), timeout=0.03)
                            except asyncio.TimeoutError:
                                pass
                        if not req.finished:
                            await self.cancel(rid)
                            await _finish_admit()
                            if req.in_batch_decode and not req.finished:
                                req.cancel_sent = False
                                await self.cancel(rid)
                        break
                    gen_ids.append(ev.token_id)
                    yield ev
                elif ev.kind == "done":
                    final_stats, final_reason = ev.stats, ev.finish_reason
                    finished_at = time.monotonic()
                    if not use_batch:
                        await self._maybe_park_after_done_locked(prompt_ids, gen_ids, final_reason, restored_id)
                    yield ev
                    return
                elif ev.kind == "pp":
                    yield ev

            await self._drain(req)
            finished_at = time.monotonic()
            if not final_stats and req.last_ev and req.last_ev.kind == "done" and req.last_ev.stats:
                final_stats = dict(req.last_ev.stats)
            if not use_batch:
                await self._maybe_park_after_done_locked(prompt_ids, gen_ids, final_reason, restored_id)
            yield EngineEvent("done", finish_reason=final_reason, stats={
                "produced": len(gen_ids), "prompt_tokens": len(prompt_ids),
                "cached_tokens": req.reused_tokens, "prompt_ms": req.prompt_ms, "decode_ms": req.decode_ms, **final_stats,
            })
        except BaseException:
            if finished_at is None:
                finished_at = time.monotonic()
            with _shield_cancel():
                await self.cancel(rid)
                await _finish_admit()
                if req.in_batch_decode and not req.finished:
                    req.cancel_sent = False
                    await self.cancel(rid)
                await self._drain(req)
            raise
        finally:
            try:
                self._bco_waiters.remove(req)
            except ValueError:
                pass
            if admit_held:
                self._admit_lock.release()
            self._requests.pop(rid, None)
            if not self._requests:
                self._tok_ts.clear()
            if slot is not None:
                with _shield_cancel():
                    async with self._slot_cond:
                        self._slot_history[slot] = prompt_ids + gen_ids
                        self._slot_last_used[slot] = time.monotonic()
                        self._slot_busy[slot] = False
                        self._slot_cond.notify(1)
            st = final_stats or (req.last_ev.stats if (req.last_ev and req.last_ev.kind == "done") else {})
            cached = int(st.get("cached_tokens", req.reused_tokens) or 0)
            prompt_ms = float(st.get("prompt_ms", req.prompt_ms) or 0.0)
            decode_ms = float(st.get("decode_ms", req.decode_ms) or 0.0)
            fresh_prompt = max(0, len(prompt_ids) - cached)
            comp_tokens = len(gen_ids)
            prefill_tok_s = round(1000.0 * fresh_prompt / prompt_ms, 2) if (prompt_ms > 0.0 and fresh_prompt > 0) else 0.0
            decode_tok_s = round(1000.0 * comp_tokens / decode_ms, 2) if (decode_ms > 0.0 and comp_tokens > 0) else 0.0
            end_ts = finished_at if finished_at is not None else time.monotonic()
            elapsed_ms = round(max(0.0, (end_ts - req.started_at) * 1000.0), 1)
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += len(prompt_ids)
            self.totals["cached_tokens"] += cached
            self.totals["completion_tokens"] += comp_tokens
            self.totals["prompt_eval_tokens"] += fresh_prompt
            self.totals["prompt_ms"] = round(float(self.totals["prompt_ms"]) + prompt_ms, 1)
            self.totals["decode_ms"] = round(float(self.totals["decode_ms"]) + decode_ms, 1)
            self.recent_requests.append({
                "id": rid, "slot": slot, "prompt_tokens": len(prompt_ids), "cached_tokens": cached,
                "completion_tokens": comp_tokens, "elapsed_ms": elapsed_ms,
                "prompt_ms": round(prompt_ms, 1), "decode_ms": round(decode_ms, 1),
                "prefill_tok_s": prefill_tok_s, "decode_tok_s": decode_tok_s,
                "finish_reason": final_reason, "ts": time.time(),
            })

    async def _drain(self, req: _InFlight, timeout: float = 5.0) -> None:
        if not req.finished:
            try:
                await asyncio.wait_for(req.done_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

    def active_requests_snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        out: list[dict[str, Any]] = []
        for r in self._requests.values():
            phase = "reading" if r.produced == 0 else "generating"
            tok_s = self._req_tok_per_s(r, now)
            tok_s_mean = (
                round(r.produced / max(0.05, now - r.first_token_at), 1)
                if (r.first_token_at is not None and r.produced > 0)
                else 0.0
            )
            out.append({
                "id": r.request_id, "slot": r.slot, "phase": phase, "state": phase,
                "prompt_tokens": len(r.prompt_ids), "reused": r.reused_tokens,
                "prompt_read": r.prompt_read, "prompt_total": r.prompt_total,
                "prefill_tok_s": round(r.prefill_tps, 1), "max_tokens": r.max_tokens,
                "produced": r.produced, "tok_s": tok_s, "tok_s_mean": tok_s_mean,
                "elapsed_ms": round((now - r.started_at) * 1000.0, 1),
            })
        return out
