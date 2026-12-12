"""Admin, health, status, live telemetry, model discovery, engine control, and preset CRUD routes."""
from __future__ import annotations

import asyncio
import shutil
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse

from .api_openai import active_model_id
from .presets import discover_models


def _log_event(request: Request, tag: str, msg: str) -> None:
    con = getattr(request.app.state, "console", None)
    if con is not None:
        try:
            con.print_engine_event(tag, msg)
        except Exception:
            pass


_HW_TTL = 2.0


def _host_telemetry_fast() -> dict[str, Any]:
    hw: dict[str, Any] = {"cpu_percent": None, "ram_used_gb": None, "ram_total_gb": None, "gpus": []}
    try:
        import psutil
        vm = psutil.virtual_memory()
        hw.update(
            cpu_percent=psutil.cpu_percent(interval=None),
            ram_used_gb=round(vm.used / (1024 ** 3), 2),
            ram_total_gb=round(vm.total / (1024 ** 3), 2),
        )
    except Exception:
        pass
    return hw


async def _probe_hardware_telemetry() -> dict[str, Any]:
    hw = _host_telemetry_fast()
    if shutil.which("nvidia-smi"):
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=1.5)
            for line in out.decode("utf-8", "replace").splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 6:
                    hw["gpus"].append({
                        "index": int(cols[0]), "name": cols[1], "vram_used_mib": int(float(cols[2])),
                        "vram_total_mib": int(float(cols[3])), "util_percent": int(float(cols[4])), "temp_c": int(float(cols[5])),
                    })
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
            raise
        except Exception:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
        finally:
            if proc is not None:
                if tr := getattr(proc, "_transport", None):
                    tr.close()
    return hw


async def _hardware_telemetry(cache: dict[str, Any]) -> dict[str, Any]:
    """Stale-while-revalidate hardware telemetry: never blocks the request on `nvidia-smi`."""
    now = time.monotonic()
    loop = asyncio.get_running_loop()
    if cache.get("_loop") is not loop:
        cache["_loop"] = loop
        cache["_lock"] = asyncio.Lock()
        cache["_task"] = None

    data = cache.get("data")
    ts = float(cache.get("ts") or 0.0)
    if data is not None and now - ts < _HW_TTL:
        return data

    lock: asyncio.Lock = cache["_lock"]
    task: asyncio.Task[None] | None = cache.get("_task")
    if task is None or task.done():
        async def _refresh() -> None:
            async with lock:
                t_now = time.monotonic()
                if cache.get("data") is not None and t_now - float(cache.get("ts") or 0.0) < _HW_TTL:
                    return
                hw = await _probe_hardware_telemetry()
                cache["data"] = hw
                cache["ts"] = time.monotonic()

        cache["_task"] = loop.create_task(_refresh())

    if data is not None:
        return data
    return _host_telemetry_fast()


def _format_load_progress(eng) -> float | dict[str, Any]:
    if eng.state in ("loading", "unloading"):
        pct_seen = bool(getattr(eng, "_load_pct_seen", False)) or (float(eng.load_progress or 0.0) > 0.0)
        pct = round(float(eng.load_progress) * 100.0, 1) if (eng.state == "loading" and pct_seen) else None
        return {"percent": pct, "lines": list(eng.stderr_lines)[-30:]}
    return round(float(eng.load_progress or 0.0), 3)


async def health(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    return JSONResponse({"status": "ok", "state": eng.state, "loaded": eng.loaded})


async def status(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    fmt = eng.formatter
    if eng.state == "unloaded":
        vis_inproc = False
        vis_enabled = False
        vis_err: str | None = None
    else:
        vis_inproc = bool(eng.vision_inproc)
        vis_enabled = bool(vis_inproc or getattr(eng, "has_images", False))
        vis_err = getattr(eng, "vision_error", None) or (eng.engine_info or {}).get("vision_error") or None
        if vis_err is None and eng.state == "error" and eng.error and any(w in eng.error.lower() for w in ("vision", "mmproj")):
            vis_err = eng.error
    vision_block = {
        "enabled": vis_enabled,
        "available": bool(vis_enabled and not vis_err),
        "inproc": vis_inproc,
        "error": vis_err,
    }
    max_ctx = int(eng.max_context or 0)
    raw_native = (
        (eng.model_meta or {}).get("context_length")
        or (eng.engine_info or {}).get("native_context")
        or (eng.engine_info or {}).get("native_ctx")
        or (eng.engine_info or {}).get("context_length")
    )
    native_ctx = int(raw_native) if (eng.loaded and isinstance(raw_native, (int, float)) and int(raw_native) > 0) else max_ctx
    context_block = {"native": native_ctx, "max": max_ctx}
    vram: dict[str, Any] = dict(eng.vram_info)
    for vk in (
        "resident_mib", "host_complement_mib", "vram_expert_cache_mib", "vram_dense_mib",
        "vram_kv_mib", "vram_drafter_mib", "vram_vision_mib", "vram_prefill_mib", "vram_other_mib",
        "tp", "topo", "vram_cards", "kv_tokens_all_vram", "kv_fmt", "wht_head",
        "exl3_pack", "exl3_mode", "exl3_bpw", "vram_park",
        "conversation_cache_mib", "conversation_cache_mode",
        "cache_parked", "cache_vram_parked", "cache_ram_mib", "cache_evictions",
    ):
        if vk not in vram and vk in (eng.engine_info or {}):
            vram[vk] = eng.engine_info[vk]
    if "host_complement_mib" not in vram and "resident_mib" in vram:
        vram["host_complement_mib"] = vram["resident_mib"]
    if "vram_expert_cache_mib" not in vram and "expert_cache_mib" in vram:
        vram["vram_expert_cache_mib"] = vram["expert_cache_mib"]
    if "used_mib" not in vram or "total_mib" not in vram:
        hw = await _hardware_telemetry(request.app.state.hw_cache)
        gpus = hw.get("gpus") or []
        if gpus:
            gpu_cfg = str((eng.launch_config or {}).get("gpu") or "").split(",")[0].strip()
            pick = next((g for g in gpus if gpu_cfg.isdigit() and g.get("index") == int(gpu_cfg)), gpus[0])
            vram.setdefault("used_mib", pick.get("vram_used_mib"))
            vram.setdefault("total_mib", pick.get("vram_total_mib"))
            if "free_mib" not in vram and pick.get("vram_total_mib") is not None and pick.get("vram_used_mib") is not None:
                vram["free_mib"] = max(0, int(pick["vram_total_mib"]) - int(pick["vram_used_mib"]))
    multi_gpu: dict[str, Any] | None = None
    cards = vram.get("cards") if isinstance(vram.get("cards"), list) else []
    tp_n = int(vram.get("tp") or 0) if str(vram.get("tp") or "").lstrip("-").isdigit() else 0
    if eng.loaded and (tp_n >= 2 or len(cards) >= 2):
        multi_gpu = {
            "tp": tp_n or len(cards),
            "gpu_ids": vram.get("gpu_ids") or [c.get("gpu_id", c.get("card")) for c in cards],
            "topo": vram.get("topo") or "",
            "cards": cards,
            "kv_tokens_all_vram": vram.get("kv_tokens_all_vram"),
            "kv_fmt": vram.get("kv_fmt"),
            "wht_head": bool(vram.get("wht_head")),
            "exl3_pack": bool(vram.get("exl3_pack")),
            "exl3_mode": vram.get("exl3_mode"),
            "vram_park": bool(vram.get("vram_park")),
            "session_io": bool(int((eng.engine_info or {}).get("session_io") or 0)),
        }
    parker = getattr(request.app.state, "parker", None) or getattr(eng, "parker", None)
    resp_doc: dict[str, Any] = {
        "state": eng.state, "loaded": eng.loaded,
        "warming": bool(eng.loaded and getattr(eng, "warming", False)),
        "resident_mib": vram.get("resident_mib") if eng.loaded else None,
        "host_complement_mib": vram.get("host_complement_mib") if eng.loaded else None,
        "model": active_model_id(eng) if eng.loaded else None,
        "arch": eng.model_meta.get("arch", "") if eng.loaded else "",
        "quant": eng.model_meta.get("quant", "") if eng.loaded else "",
        "max_context": max_ctx, "context": context_block,
        "images": vis_enabled, "vision_inproc": vis_inproc, "vision": vision_block,
        "batch_slots": eng.batch_slots,
        "reasoning_efforts": fmt.reasoning_efforts if fmt else [],
        "default_reasoning_effort": fmt.default_reasoning_effort if fmt else "medium",
        "launch_config": eng.launch_config, "active_preset": eng.active_preset,
        "load_progress": _format_load_progress(eng), "error": eng.error, "vram": vram,
        "park": parker.stats() if parker is not None else None,
        "capabilities": {"vision": vis_enabled, "presets": True, "model_switch": True},
    }
    if multi_gpu is not None:
        resp_doc["multi_gpu"] = multi_gpu
    return JSONResponse(resp_doc)


async def live(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    active = eng.active_requests_snapshot()
    recent = list(eng.recent_requests)
    tok_per_s = eng.live_tok_per_s
    parker = getattr(request.app.state, "parker", None) or getattr(eng, "parker", None)

    live_state = (
        ("generating" if any(a.get("phase") == "generating" for a in active) else "reading")
        if active else "idle"
    )
    pf_vals = [float(a["prefill_tok_s"]) for a in active if float(a.get("prefill_tok_s") or 0.0) > 0.0]
    live_block = {
        "state": live_state,
        "tok_s": tok_per_s if live_state == "generating" else 0.0,
        "tok_s_mean": (
            round(sum(float(a.get("tok_s_mean") or 0.0) for a in active if a.get("phase") == "generating"), 1)
            if live_state == "generating" else 0.0
        ),
        "generated": sum(int(a.get("produced") or 0) for a in active),
        "elapsed_s": round(float(active[0]["elapsed_ms"]) / 1000.0, 1) if active else None,
        "prompt_tokens": sum(int(a.get("prompt_tokens") or 0) for a in active),
        "prompt_read": sum(int(a.get("prompt_read") or 0) for a in active),
        "prompt_total": sum(int(a.get("prompt_total") or 0) for a in active),
        "prefill_tok_s_mean": round(sum(pf_vals) / len(pf_vals), 1) if pf_vals else 0.0,
        "reused": sum(int(a.get("reused") or 0) for a in active),
    }

    last_block: dict[str, Any] = {}
    if recent:
        latest = recent[-1]
        pt = int(latest.get("prompt_tokens") or 0)
        cached = int(latest.get("cached_tokens") or 0)
        comp = int(latest.get("completion_tokens") or 0)
        pm = float(latest.get("prompt_ms") or 0.0)
        dm = float(latest.get("decode_ms") or 0.0)
        pf_s = float(latest.get("prefill_tok_s") or 0.0)
        dec_s = float(latest.get("decode_tok_s") or 0.0)
        last_block = {
            "at": latest.get("ts"),
            "prompt_ms": pm,
            "decode_ms": dm,
            "predicted_ms": dm,
            "prompt_per_second": pf_s,
            "predicted_per_second": dec_s,
            "prompt_tokens": pt,
            "prompt_n": max(0, pt - cached),
            "cached_tokens": cached,
            "cache_n": cached,
            "output_tokens": comp,
            "predicted_n": comp,
        }

    return JSONResponse({
        "state": eng.state,
        "model": active_model_id(eng) if eng.loaded else None,
        "max_context": int(eng.max_context or 0),
        "load_progress": _format_load_progress(eng),
        "park": parker.stats() if parker is not None else None,
        "tok_per_s": tok_per_s,
        "live": live_block,
        "last": last_block,
        "active_requests": active,
        "recent_requests": recent,
        "totals": dict(eng.totals),
        "hardware": await _hardware_telemetry(request.app.state.hw_cache),
    })


async def metrics(request: Request) -> PlainTextResponse:
    eng = request.app.state.engine
    lines = [
        f"slenderengine_loaded {1 if eng.loaded else 0}",
        f"slenderengine_requests_total {eng.totals['requests']}",
        f"slenderengine_prompt_tokens_total {eng.totals['prompt_tokens']}",
        f"slenderengine_cached_tokens_total {eng.totals['cached_tokens']}",
        f"slenderengine_completion_tokens_total {eng.totals['completion_tokens']}",
        f"slenderengine_active_requests {len(eng._requests)}",
        f"slenderengine_tok_per_second {eng.live_tok_per_s}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


async def props(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    return JSONResponse({"default_generation_settings": {"n_ctx": eng.max_context},
                         "total_slots": eng.batch_slots, "model_path": eng.launch_config.get("model", "")})


async def slots(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    return JSONResponse([{"id": i, "is_processing": bool(eng._slot_busy[i]) if i < len(eng._slot_busy) else False,
                          "n_ctx": eng.max_context} for i in range(eng.batch_slots)])


async def cancel_requests(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    rid = None
    try:
        body = await request.json()
        rid = body.get("id") if isinstance(body, dict) else None
    except Exception:
        pass
    if rid:
        n = 1 if await eng.cancel(str(rid)) else 0
        _log_event(request, "cancel", f"request {rid} ({'cancelled' if n else 'not found'})")
        return JSONResponse({"cancelled": n, "id": str(rid)})
    n = await eng.cancel_all()
    _log_event(request, "cancel", f"cancelled {n} active request(s)")
    return JSONResponse({"cancelled": n})


async def models_discover(request: Request) -> JSONResponse:
    dirs = list(request.app.state.config.model_dirs)
    if extra := request.query_params.get("dir"):
        dirs.append(extra)
    return JSONResponse({"dirs": [str(d) for d in dirs], "models": await asyncio.to_thread(discover_models, dirs)})


async def engine_load(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Body must be a JSON object")
    except Exception as exc:
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
    cfg = body.get("engine") if isinstance(body.get("engine"), dict) else body
    pid = body.get("preset_id")
    target = str(cfg.get("model") or (f"preset '{pid}'" if pid else "engine"))
    _log_event(request, "engine", f"API load requested ({target})")
    try:
        await eng.load(cfg, preset_id=pid)
    except Exception as exc:
        return JSONResponse({"error": {"message": str(exc)}, "state": eng.state}, status_code=500)
    return await status(request)


async def engine_unload(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    if eng._proc is None:
        _log_event(request, "engine", "unload requested (already unloaded)")
    await eng.unload()
    return await status(request)


async def engine_restart(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    _log_event(request, "engine", "restarting...")
    try:
        await eng.restart()
    except Exception as exc:
        return JSONResponse({"error": {"message": str(exc)}, "state": eng.state}, status_code=500)
    return await status(request)


async def engine_vram(request: Request) -> JSONResponse:
    info = await request.app.state.engine.query_vram()
    hw = await _hardware_telemetry(request.app.state.hw_cache)
    return JSONResponse({"engine": info, "gpus": hw.get("gpus", [])})


async def park_list(request: Request) -> JSONResponse:
    parker = request.app.state.parker
    return JSONResponse({**parker.stats(), "entries": parker.list_entries()})


async def park_clear(request: Request) -> JSONResponse:
    parker = request.app.state.parker
    removed = parker.clear()
    _log_event(request, "park", f"cleared {removed} SSD snapshot(s)")
    return JSONResponse({"cleared": removed, **parker.stats()})


async def park_delete(request: Request) -> JSONResponse:
    parker = request.app.state.parker
    eid = request.path_params["id"]
    if not parker.delete(eid):
        return JSONResponse({"error": {"message": f"Parked snapshot not found: {eid}"}}, status_code=404)
    _log_event(request, "park", f"deleted SSD snapshot {eid}")
    return JSONResponse({"deleted": eid, **parker.stats()})


async def presets_list(request: Request) -> JSONResponse:
    return JSONResponse({"presets": request.app.state.presets.list(), "active_preset": request.app.state.engine.active_preset})


async def presets_create(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Preset must be a JSON object")
        return JSONResponse(request.app.state.presets.upsert(body), status_code=201)
    except Exception as exc:
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)


async def presets_update(request: Request) -> JSONResponse:
    pid = request.path_params["id"]
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Preset must be a JSON object")
        return JSONResponse(request.app.state.presets.upsert({**body, "id": pid}))
    except Exception as exc:
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)


async def presets_delete(request: Request) -> JSONResponse:
    pid = request.path_params["id"]
    if not request.app.state.presets.delete(pid):
        return JSONResponse({"error": {"message": f"Preset not found: {pid}"}}, status_code=404)
    return JSONResponse({"deleted": pid})


async def presets_activate(request: Request) -> JSONResponse:
    pid = request.path_params["id"]
    preset = request.app.state.presets.get(pid)
    if preset is None:
        return JSONResponse({"error": {"message": f"Preset not found: {pid}"}}, status_code=404)
    eng = request.app.state.engine
    _log_event(request, "preset", f"activating '{preset.get('name') or pid}'")
    try:
        await eng.load(preset.get("engine") or {}, preset_id=pid)
    except Exception as exc:
        return JSONResponse({"error": {"message": str(exc)}, "state": eng.state}, status_code=500)
    return await status(request)
