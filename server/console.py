"""TTY-aware, NO_COLOR-aware, Windows-encoding-safe terminal logging for SlenderEngine server."""
from __future__ import annotations

import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Literal, TextIO

LogLevel = Literal["quiet", "normal", "verbose"]
_VALID_LEVELS = frozenset({"quiet", "normal", "verbose"})

_SIGNAL_RE = re.compile(
    r"slenderengine:\s*auto:|weights|vram|resident(\s+complement)?|expert|dflash2?|mtp|lora|"
    r"vision|mmproj|asymmetric\s+tp|tp\d*\s+p2p|graphs?\s+captured|ready|error|failed|warning:|warn|"
    r"hipblaslt|tuning enabled|draft head",
    re.IGNORECASE,
)
_ERR_RE = re.compile(r"\b(error|failed)\b", re.IGNORECASE)
_WARN_RE = re.compile(r"\bwarn", re.IGNORECASE)

_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_RED = "\x1b[31m"
_GREEN = "\x1b[32m"
_YELLOW = "\x1b[33m"
_BLUE = "\x1b[34m"
_CYAN = "\x1b[36m"


def resolve_log_level(explicit: str | None = None) -> LogLevel:
    """Resolve log verbosity from explicit CLI flag, SLENDER_SERVER_LOG env var, or default 'normal'."""
    for candidate in (explicit, os.environ.get("SLENDER_SERVER_LOG")):
        if candidate:
            low = str(candidate).strip().lower()
            if low in _VALID_LEVELS:
                return low  # type: ignore[return-value]
    return "normal"


def _fmt_lora(raw: Any) -> str:
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out: list[str] = []
    for it in items:
        s = str(it).strip()
        if not s:
            continue
        # Preserve optional :scale suffix while shortening directory path
        if ":" in s and not s.endswith(":"):
            head, tail = s.rsplit(":", 1)
            try:
                float(tail)
                out.append(f"{Path(head).name}:{tail}")
                continue
            except ValueError:
                pass
        out.append(Path(s).name)
    return ",".join(out)


def _resolve_spec_label(status_dict: dict[str, Any]) -> str:
    direct = status_dict.get("spec")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    lcfg = status_dict.get("launch_config") if isinstance(status_dict.get("launch_config"), dict) else {}
    einfo = status_dict.get("engine_info") if isinstance(status_dict.get("engine_info"), dict) else {}
    # Explicit --spec 0 / --spec 1 disables speculative decoding even when the preset carries draft/mtp paths.
    lcfg_spec = lcfg.get("spec")
    if lcfg_spec is not None and not isinstance(lcfg_spec, bool):
        try:
            if int(lcfg_spec) <= 1:
                return ""
        except (TypeError, ValueError):
            pass
    if isinstance(direct, (int, float)) and not isinstance(direct, bool) and int(direct) <= 1:
        return ""
    draft = lcfg.get("draft")
    if draft:
        ds = str(draft)
        return "dflash2" if "dflash" in ds.lower() else Path(ds).stem
    if lcfg.get("mtp"):
        return "mtp"
    spec_n = lcfg_spec if lcfg_spec is not None else (einfo.get("spec") if einfo.get("spec") is not None else (direct if isinstance(direct, int) else 0))
    if isinstance(spec_n, (int, float)) and int(spec_n) > 1:
        if int(einfo.get("mtp_max") or 0) > 0:
            return "mtp"
        return str(int(spec_n))
    return ""


class ConsoleLog:
    """Crisp, encoding-safe terminal reporter for startup, engine lifecycle, and inference requests."""

    def __init__(self, level: str | None = None, *, stream: TextIO | None = None, color: bool | None = None):
        self.level: LogLevel = resolve_log_level(level)
        self._stream: TextIO = stream if stream is not None else sys.stderr
        if color is not None:
            self._color = bool(color)
        else:
            try:
                is_tty = bool(self._stream.isatty())
            except Exception:
                is_tty = False
            self._color = is_tty and not os.environ.get("NO_COLOR")
        enc = (getattr(self._stream, "encoding", None) or "").lower()
        self._utf8 = (not enc) or ("utf" in enc)
        self._dot = " \u00b7 " if self._utf8 else " / "
        self._dash = "\u2014" if self._utf8 else "--"
        self._rule = "\u2500" if self._utf8 else "-"

    def _s(self, text: str, *codes: str) -> str:
        return ("".join(codes) + text + _RESET) if (self._color and codes) else text

    def _write(self, text: str) -> None:
        line = text + "\n"
        try:
            self._stream.write(line)
            self._stream.flush()
        except UnicodeEncodeError:
            enc = getattr(self._stream, "encoding", None) or "ascii"
            safe = line.encode(enc, "replace").decode(enc, "replace")
            try:
                self._stream.write(safe)
                self._stream.flush()
            except Exception:
                pass
        except Exception:
            pass

    def print_startup_banner(
        self, host: str, port: int, config: Any, presets_count: int, web_dir: str | None,
        park_stats: dict[str, Any] | None = None,
    ) -> None:
        if self.level == "quiet":
            return
        from . import __version__

        base_url = f"http://{host}:{port}"
        ui_ok = bool(web_dir and Path(web_dir).is_dir())
        api_key = getattr(config, "api_key", None)
        dirs = getattr(config, "model_dirs", None) or []
        pf = getattr(config, "presets_file", "") or "(none)"
        p_noun = "preset" if presets_count == 1 else "presets"
        init_preset = getattr(config, "initial_preset", None)
        init_eng = getattr(config, "initial_engine", None) or {}
        if init_preset:
            startup = f"preset '{init_preset}'"
        elif init_eng.get("model"):
            startup = f"model {Path(str(init_eng['model'])).name}"
        else:
            startup = f"No model loaded {self._dash} open Web UI to pick a model or preset"

        pstats = park_stats or {}
        pmode = str(pstats.get("mode") or getattr(config, "park", "ram") or "ram")
        if pmode in ("ssd", "both"):
            pdir = str(pstats.get("dir") or getattr(config, "park_dir", None) or "")
            pmax = float(pstats.get("max_gb") if pstats.get("max_gb") is not None else getattr(config, "park_max_gb", 20.0))
            pcnt = int(pstats.get("count") or 0)
            pstride = int(pstats.get("save_stride") if pstats.get("save_stride") is not None else getattr(config, "park_save_stride", 16384))
            stride_s = f"stride {pstride:,}t" if pstride > 0 else "evict+shutdown only"
            park_line = f"{pmode} ({pdir}, max {pmax:g} GiB, {stride_s}, {pcnt} cached)"
        elif pmode == "off":
            park_line = self._s("off", _DIM)
        else:
            park_line = "ram (in-engine RAM cache)"

        rule = self._s(self._rule * 64, _DIM)
        rows = [
            ("Server", self._s(base_url, _BOLD, _CYAN)),
            ("Web UI", self._s(f"{base_url}/", _CYAN) if ui_ok else self._s("disabled", _DIM)),
            ("APIs", "/v1/chat/completions  /v1/messages  /v1/responses  /v1/status"),
            ("Auth", self._s("Bearer / x-api-key required", _YELLOW) if api_key else self._s("open", _GREEN)),
            ("Models", ", ".join(str(d) for d in dirs) if dirs else self._s("(none)", _DIM)),
            ("Presets", f"{pf} ({presets_count} {p_noun})"),
            ("Park", park_line),
            ("Startup", startup),
        ]
        lines = [
            self._s(f"SlenderEngine Server v{__version__}", _BOLD, _CYAN),
            rule,
            *[f"  {self._s(f'{k:<8}', _DIM)} {v}" for k, v in rows],
            rule,
        ]
        self._write("\n".join(lines))

    def print_engine_launch(
        self, argv: list[str], cfg: dict[str, Any], meta: dict[str, Any] | None = None, preset_name: str | None = None,
    ) -> None:
        if self.level == "quiet":
            return
        meta = meta or {}
        model_name = str(meta.get("name") or (Path(str(cfg["model"])).name if cfg.get("model") else "model"))
        qual = [x for x in (str(meta.get("quant") or ""), str(meta.get("arch") or "")) if x]
        qual_s = f" ({self._dot.join(qual)})" if qual else ""
        binary = Path(argv[0]).name if argv else "slenderengine"
        if meta.get("is_exl3") and meta.get("pack_dir"):
            pp = Path(str(meta["pack_dir"]))
            pack_lbl = f"{pp.parent.name}/{pp.name}" if pp.parent.name else pp.name
            base_s = Path(str(cfg["model"])).name if cfg.get("model") else ""
            base_tag = "base/PLE" if cfg.get("ple") else "base"
            base_sfx = f" [{base_tag}: {base_s}]" if base_s else ""
            load_target = f"{self._s(pack_lbl, _BOLD)}{qual_s}{self._s(base_sfx, _DIM)}"
        else:
            load_target = f"{self._s(model_name, _BOLD)}{qual_s}"

        details: list[str] = []
        if preset_name:
            details.append(f"preset={preset_name}")
        if cfg.get("max_context"):
            details.append(f"ctx={int(cfg['max_context']):,}")
        if cfg.get("kv"):
            details.append(f"kv={cfg['kv']}")
        if cfg.get("inkling_kv"):
            details.append(f"inkling_kv={cfg['inkling_kv']}")
        if cfg.get("kv_resident") is not None and not isinstance(cfg.get("kv_resident"), bool):
            details.append(f"kv_resident={int(cfg['kv_resident']):,}")
        if cfg.get("gpu") is not None:
            details.append(f"gpu={cfg['gpu']}")
        if cfg.get("prefill_gpu") is not None:
            details.append(f"prefill_gpu={cfg['prefill_gpu']}")
        if cfg.get("tp") is not None:
            details.append(f"tp={cfg['tp']}")
        if cfg.get("tp_weights"):
            details.append(f"tp_weights={cfg['tp_weights']}")
        spec_raw = cfg.get("spec")
        spec_off = False
        if spec_raw is not None and not isinstance(spec_raw, bool) and str(spec_raw).strip() != "":
            try:
                spec_off = int(spec_raw) <= 1
            except (TypeError, ValueError):
                spec_off = False
        if not spec_off and cfg.get("draft"):
            details.append(f"draft={Path(str(cfg['draft'])).name}")
        if not spec_off and cfg.get("mtp"):
            ms = str(cfg["mtp"])
            details.append(f"mtp={Path(ms).name if ('/' in ms or chr(92) in ms) else ms}")
        if spec_raw is not None and not isinstance(spec_raw, bool) and str(spec_raw).strip() != "":
            details.append(f"spec={spec_raw}")
        if cfg.get("lora"):
            if lora_s := _fmt_lora(cfg["lora"]):
                details.append(f"lora={lora_s}")
        if cfg.get("mmproj"):
            details.append(f"mmproj={Path(str(cfg['mmproj'])).name}")
        elif cfg.get("no_mmproj"):
            details.append("mmproj=off")
        if cfg.get("batch"):
            details.append(f"batch={cfg['batch']}{'+mtp' if cfg.get('batch_mtp') else ''}")
        if cfg.get("resident_experts"):
            details.append("resident_experts")
        if cfg.get("park") and str(cfg["park"]).strip().lower() != "ram":
            details.append(f"park={cfg['park']}")

        self._write(f"{self._s('[engine]', _BOLD, _BLUE)} loading {load_target} via {binary}")
        if details:
            self._write(f"         {self._s(' | '.join(details), _DIM)}")
        if self.level == "verbose" and argv:
            cmd = " ".join(shlex.quote(str(a)) for a in argv)
            self._write(f"{self._s('[engine]', _DIM)} cmd: {self._s(cmd, _DIM)}")

    def forward_engine_line(self, line: str) -> bool:
        text = (line or "").strip()
        if not text or self.level == "quiet":
            return False
        if self.level != "verbose" and not _SIGNAL_RE.search(text):
            return False
        if _ERR_RE.search(text):
            styled = self._s(text, _RED)
        elif _WARN_RE.search(text):
            styled = self._s(text, _YELLOW)
        else:
            styled = self._s(text, _DIM)
        self._write(f"{self._s('[engine]', _DIM)} {styled}")
        return True

    def print_engine_ready(self, status_dict: dict[str, Any], elapsed_s: float) -> None:
        if self.level == "quiet":
            return
        model = str(status_dict.get("model") or "slenderengine")
        qual = [x for x in (str(status_dict.get("quant") or ""), str(status_dict.get("arch") or "")) if x]
        qual_s = f" ({self._dot.join(qual)})" if qual else ""
        parts: list[str] = [f"{self._s(model, _BOLD)}{qual_s} in {float(elapsed_s):.1f}s"]
        if max_ctx := int(status_dict.get("max_context") or 0):
            parts.append(f"ctx {max_ctx:,}")
        vram = status_dict.get("vram") if isinstance(status_dict.get("vram"), dict) else {}
        einfo = status_dict.get("engine_info") if isinstance(status_dict.get("engine_info"), dict) else {}
        cards = vram.get("cards") if isinstance(vram.get("cards"), list) else []
        raw_tp = vram.get("tp") if vram.get("tp") is not None else einfo.get("tp")
        tp_n = int(raw_tp) if str(raw_tp or "").lstrip("-").isdigit() else 0
        topo = str(vram.get("topo") or einfo.get("topo") or "").strip()
        if tp_n >= 2 or len(cards) >= 2:
            n_cards = tp_n or len(cards)
            parts.append(f"TP{n_cards} ({topo})" if topo else f"TP{n_cards}")
        used, total, free = vram.get("used_mib"), vram.get("total_mib"), vram.get("free_mib")
        expert_cache, arena = vram.get("expert_cache_mib"), vram.get("arena_mib")
        if len(cards) >= 2 and used is not None and total:
            card_used_g = [float(c.get("used_mib", 0)) / 1024.0 for c in cards]
            card_tot_g = [float(c.get("total_mib", 0)) / 1024.0 for c in cards]
            if max(card_used_g) - min(card_used_g) <= 0.25 and max(card_tot_g) - min(card_tot_g) <= 0.25:
                per_s = f"{len(cards)}x {card_used_g[0]:.1f}/{card_tot_g[0]:.1f} GiB"
            else:
                per_s = ", ".join(f"g{c.get('gpu_id', c.get('card'))}:{u:.1f}/{t:.1f}" for c, u, t in zip(cards, card_used_g, card_tot_g))
            parts.append(f"VRAM {float(used) / 1024.0:.1f}/{float(total) / 1024.0:.1f} GiB ({per_s})")
        elif used is not None and total:
            parts.append(f"VRAM {float(used) / 1024.0:.1f}/{float(total) / 1024.0:.1f} GiB")
        elif expert_cache is not None and float(expert_cache) > 0 and free is not None:
            parts.append(f"VRAM cache {float(expert_cache) / 1024.0:.1f} GiB ({float(free) / 1024.0:.1f} GiB free)")
        elif arena is not None and float(arena) > 0 and free is not None:
            parts.append(f"VRAM arena {float(arena) / 1024.0:.1f} GiB ({float(free) / 1024.0:.1f} GiB free)")
        elif free is not None:
            parts.append(f"VRAM {float(free) / 1024.0:.1f} GiB free")
        if tp_n >= 2 or len(cards) >= 2:
            mgpu_tags: list[str] = []
            kv_all = vram.get("kv_tokens_all_vram") if vram.get("kv_tokens_all_vram") is not None else einfo.get("kv_tokens_all_vram")
            kv_fmt = str(vram.get("kv_fmt") or einfo.get("kv_fmt") or "").strip()
            if kv_all is not None and int(kv_all) > 0:
                kv_k = int(kv_all) // 1024 if int(kv_all) >= 4096 else int(kv_all)
                kv_u = f"{kv_k}k" if int(kv_all) >= 4096 else str(int(kv_all))
                mgpu_tags.append(f"kv={kv_fmt}:{kv_u}" if kv_fmt else f"kv={kv_u}")
            if vram.get("wht_head") or einfo.get("wht_head"):
                mgpu_tags.append("WHT")
            if (vram.get("exl3_pack") or einfo.get("exl3_pack")) and "exl3" not in str(status_dict.get("quant") or "").lower():
                mgpu_tags.append("EXL3")
            if vram.get("vram_park") or einfo.get("vram_park"):
                mgpu_tags.append("vram_park")
            if mgpu_tags:
                parts.append(" ".join(mgpu_tags))
        if status_dict.get("warming"):
            parts.append("warming RAM complement")
        vis = status_dict.get("vision") if isinstance(status_dict.get("vision"), dict) else {}
        if status_dict.get("vision_inproc") or vis.get("inproc"):
            parts.append("vision=inproc (0 MiB idle)")
        elif status_dict.get("images") or vis.get("enabled"):
            parts.append("vision=on")
        if (bs := int(status_dict.get("batch_slots") or 1)) > 1:
            parts.append(f"batch={bs}")
        if spec_lbl := _resolve_spec_label(status_dict):
            parts.append(f"spec={spec_lbl}")
        self._write(f"{self._s('[ready]', _BOLD, _GREEN)} {' | '.join(parts)}")

    def print_engine_event(self, tag: str, msg: str) -> None:
        t = str(tag or "engine").strip().lower()
        is_err = t in ("error", "err", "fatal")
        if self.level == "quiet" and not is_err:
            return
        codes = (_BOLD, _RED) if is_err else ((_YELLOW,) if t in ("warn", "warning") else ((_CYAN,) if t == "preset" else (_BLUE,)))
        self._write(f"{self._s(f'[{tag}]', *codes)} {msg}")

    def print_request_done(
        self,
        method: str,
        path: str,
        status_code: int,
        stream: bool = False,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        prompt_ms: float = 0.0,
        gen_tokens: int = 0,
        decode_ms: float = 0.0,
        finish_reason: str | None = None,
        images: int = 0,
        elapsed_s: float = 0.0,
        error: str | None = None,
    ) -> None:
        try:
            code = int(status_code or 0)
        except Exception:
            code = 0
        if self.level == "quiet" and code < 500:
            return
        st_codes = (_RED,) if (code >= 500 or error) else ((_YELLOW,) if code >= 400 else (_GREEN,))
        head = f"{method} {path} {self._s(str(code), *st_codes)}" + (" (stream)" if stream else "")
        try:
            el = max(0.0, float(elapsed_s or 0.0))
        except Exception:
            el = 0.0

        if error or code >= 400:
            parts = [head]
            if error:
                first_line = str(error).strip().splitlines()[0][:200] if str(error).strip() else ""
                if first_line:
                    parts.append(first_line)
            if el >= 0.005:
                parts.append(f"{el:.2f}s")
            tag_codes = (_BOLD, _RED) if (code >= 500 or error) else (_YELLOW,)
            self._write(f"{self._s('[req]', *tag_codes)} {' | '.join(parts)}")
            return

        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, int(cached_tokens or 0))
        pms = max(0.0, float(prompt_ms or 0.0))
        gt = max(0, int(gen_tokens or 0))
        dms = max(0.0, float(decode_ms or 0.0))
        imgs = max(0, int(images or 0))

        p_seg = f"prompt {pt:,}t"
        if ct > 0:
            p_seg += f" ({ct:,} cached)"
        eval_n = pt - ct if ct < pt else 0
        if eval_n > 0 and pms > 0:
            p_seg += f" @ {1000.0 * eval_n / pms:,.0f} tok/s"

        g_seg = f"gen {gt:,}t"
        if gt > 0 and dms > 0:
            g_seg += f" @ {1000.0 * gt / dms:,.1f} tok/s"

        parts = [head, p_seg, g_seg]
        if imgs > 0:
            parts.append(f"+{imgs} img")
        if finish_reason:
            parts.append(f"finish={finish_reason}")
        parts.append(f"{el:.2f}s")
        self._write(f"{self._s('[req]', _DIM)} {' | '.join(parts)}")
