"""Fast GGUF header peek, model discovery with sibling auto-detection, PresetStore, and argv builder."""
from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import struct
import uuid
from pathlib import Path
from typing import Any

GGUF_MAGIC = 0x46554747
_SCALAR_FMT = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
    6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4", 40: "NVFP4", 42: "Q2_0",
}
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(?:^|[._-])(NVFP4|MXFP4|BF16|F16|F32|IQ[1-4]_[A-Z0-9]+|Q[2-8]_K(?:_[SML])?|Q[2-8]_[01]|TQ[12]_0)(?:$|[._-])",
    re.IGNORECASE,
)
_AUX_PATTERNS = ("mmproj", "ple", "engram", "dflash", "draft", ".lora")
ENGINE_KEYS = (
    "model", "pack", "ple", "ple_io", "mmproj", "no_mmproj", "mtp", "draft", "draft_vocab",
    "draft_fallback", "spec", "spec_min_p", "lora", "max_context", "kv", "kv_resident",
    "inkling_kv", "batch", "batch_mtp", "resident_experts", "resident_budget_gib", "ram_keep_gib",
    "vram_reserve_mib", "prefill",
    "expert_cache", "expert_profile", "gpu", "prefill_gpu", "peer_prefill_rows", "tp", "tp_weights",
    "park", "park_dir", "park_max_gb", "park_min_tokens", "park_save_stride",
    "conversation_cache_mib", "conversation_cache_slots", "conversation_cache_min_free_mib", "prompt_cache",
    "extra_args",
)
_WANT_FIXED = frozenset({
    "general.architecture", "general.name", "general.file_type", "split.count", "split.no",
    "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.bos_token_id",
})


def peek_gguf(path: Path | str, *, include_template: bool = False) -> dict[str, Any]:
    """Fast (<5 ms) GGUF metadata-only peek: skips large arrays and never reads tensor tables."""
    p, out = Path(path), {}
    with p.open("rb") as fh:
        hdr = fh.read(24)
        if len(hdr) < 24:
            raise ValueError(f"{p.name}: truncated GGUF header")
        magic, version, _nt, n_kv = struct.unpack("<IIQQ", hdr)
        if magic != GGUF_MAGIC or version not in (2, 3):
            raise ValueError(f"{p.name}: invalid or unsupported GGUF header")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", fh.read(8))
            return fh.read(n).decode("utf-8", "replace")

        def skip_str() -> None:
            (n,) = struct.unpack("<Q", fh.read(8))
            fh.read(n) if n <= 4096 else fh.seek(n, os.SEEK_CUR)

        for _ in range(n_kv):
            key = read_str()
            (vtype,) = struct.unpack("<I", fh.read(4))
            keep = (key in _WANT_FIXED or key.endswith((".context_length", ".block_count"))
                    or (include_template and key == "tokenizer.chat_template"))
            if vtype == 8:
                if keep:
                    out[key] = read_str()
                else:
                    skip_str()
            elif vtype == 9:
                etype, count = struct.unpack("<IQ", fh.read(12))
                if etype == 8:
                    for _ in range(count):
                        skip_str()
                elif etype in _SCALAR_FMT:
                    fh.seek(count * _SCALAR_FMT[etype][1], os.SEEK_CUR)
                else:
                    break
            elif vtype in _SCALAR_FMT:
                fmt, sz = _SCALAR_FMT[vtype]
                raw = fh.read(sz)
                if keep:
                    out[key] = struct.unpack(f"<{fmt}", raw)[0]
            else:
                break

    arch = str(out.get("general.architecture") or "")
    ft = out.get("general.file_type")
    quant = FILE_TYPES.get(ft) if isinstance(ft, int) else None
    if not quant:
        m = _QUANT_RE.search(p.stem)
        quant = m.group(1).upper() if m else ""
    res = {
        "arch": arch, "name": str(out.get("general.name") or p.stem), "file_type": ft, "quant": quant,
        "context_length": out.get(f"{arch}.context_length") if arch else None,
        "block_count": out.get(f"{arch}.block_count") if arch else None,
        "split_count": int(out.get("split.count") or 1), "split_no": int(out.get("split.no") or 0),
        "eos_token_id": out.get("tokenizer.ggml.eos_token_id"),
        "eot_token_id": out.get("tokenizer.ggml.eot_token_id"),
        "bos_token_id": out.get("tokenizer.ggml.bos_token_id"),
    }
    if "tokenizer.chat_template" in out:
        res["chat_template"] = out["tokenizer.chat_template"]
    return res


def _normalize_config_arch(cfg_doc: dict[str, Any]) -> str:
    tc = cfg_doc.get("text_config") if isinstance(cfg_doc.get("text_config"), dict) else {}
    raw_mt = str(cfg_doc.get("model_type") or tc.get("model_type") or "").strip()
    archs = cfg_doc.get("architectures") or tc.get("architectures") or []
    arch_str = " ".join(str(a) for a in archs) if isinstance(archs, list) else str(archs)
    low = f"{raw_mt} {arch_str}".lower()
    if "inkling" in low:
        return "inkling2"
    if "gemma4" in low or "gemma_4" in low:
        return "gemma4"
    return raw_mt.lower()


def peek_model_meta(path: Path | str) -> dict[str, Any]:
    """Read lightweight metadata for a GGUF file or a safetensors checkpoint directory/file."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() != ".safetensors":
        try:
            return peek_gguf(p)
        except Exception:
            pass
    cfg_dir = p if p.is_dir() else p.parent
    cfg_path = cfg_dir / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {}
    except Exception:
        return {}
    tc = doc.get("text_config") if isinstance(doc.get("text_config"), dict) else {}
    ctx = doc.get("max_position_embeddings") or tc.get("max_position_embeddings") or doc.get("max_seq_len")
    blocks = doc.get("num_hidden_layers") or tc.get("num_hidden_layers")
    name = cfg_dir.name if cfg_dir.name else p.stem
    m_quant = _QUANT_RE.search(name)
    return {
        "arch": _normalize_config_arch(doc),
        "name": name,
        "quant": m_quant.group(1).upper() if m_quant else "",
        "context_length": int(ctx) if isinstance(ctx, (int, float)) and int(ctx) > 0 else None,
        "block_count": int(blocks) if isinstance(blocks, (int, float)) and int(blocks) > 0 else None,
    }


_EXL3_ID_BPW: dict[int, float] = {
    238: 1.0, 239: 1.5, 240: 2.0, 241: 2.5, 242: 3.0, 243: 3.5,
    244: 4.0, 245: 5.0, 246: 6.0, 247: 7.0, 248: 8.0,
}
_EXL3_NAME_RE = re.compile(r"^exl3[_-]?(\d+(?:[._]\d+)?)$", re.IGNORECASE)


def _parse_exl3_type_token(tok: str) -> float | None:
    s = tok.strip()
    if not s:
        return None
    if s.isdigit():
        return _EXL3_ID_BPW.get(int(s))
    m = _EXL3_NAME_RE.match(s)
    if m:
        try:
            return float(m.group(1).replace("_", "."))
        except ValueError:
            return None
    return None


def peek_pack_meta(pack_dir: Path | str | None) -> dict[str, Any]:
    """Fast metadata peek for a native expert pack directory (detects EXL3 v8 packs and bpw/asym)."""
    if not pack_dir or not str(pack_dir).strip():
        return {}
    p = Path(str(pack_dir).strip())
    ne = p / "native_experts.txt"
    if not ne.is_file():
        return {}
    try:
        text = ne.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {}
    bpws: set[float] = set()
    saw_non_exl3 = False
    saw_multi_tier = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 5:
            continue
        # Format: layer gu_type d_type offset blob [tier1_gu tier1_d tier1_blob ...]
        tier_pairs: list[tuple[str, str]] = [(toks[1], toks[2])]
        idx = 5
        while idx + 2 < len(toks):
            tier_pairs.append((toks[idx], toks[idx + 1]))
            saw_multi_tier = True
            idx += 3
        for gu_tok, d_tok in tier_pairs:
            for sub in gu_tok.split(","):
                b = _parse_exl3_type_token(sub)
                if b is None:
                    saw_non_exl3 = True
                else:
                    bpws.add(b)
            bd = _parse_exl3_type_token(d_tok)
            if bd is None:
                saw_non_exl3 = True
            else:
                bpws.add(bd)
    if not bpws or saw_non_exl3:
        return {}
    if len(bpws) == 1 and not saw_multi_tier:
        only = next(iter(bpws))
        quant = f"EXL3 ({only:.1f}bpw)"
    else:
        quant = "EXL3 (asym)"
    return {
        "is_exl3": True,
        "quant": quant,
        "pack_name": p.name,
        "pack_dir": str(p),
        "exl3_bpws": sorted(bpws),
    }


def _pack_matches_model(pack_dir: Path, model_name: str) -> int:
    """Score a candidate pack* directory for model_name: 2=exact native_experts match, 1=has native_experts, 0=dir only."""
    ne = pack_dir / "native_experts.txt"
    if not ne.is_file():
        return 0
    try:
        first = ne.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except Exception:
        return 1
    if model_name and model_name in first:
        return 2
    return 1 if ".gguf" not in first.lower() else -1


def _find_siblings(model_path: Path) -> dict[str, Any]:
    dirs = [model_path.parent] + ([model_path.parent.parent] if model_path.parent.parent != model_path.parent else [])
    mmproj = pack = ple = draft = None
    pack_score = -2
    loras: list[str] = []
    for idx, d in enumerate(dirs):
        try:
            entries = sorted(d.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            continue
        for item in entries:
            low = item.name.lower()
            if item.is_dir():
                if low.startswith("pack"):
                    sc = _pack_matches_model(item, model_path.name)
                    if sc >= 0 and (sc > pack_score or (sc == pack_score and idx == 0 and pack is None)):
                        if sc > 0 or idx == 0:
                            pack, pack_score = str(item), sc
                continue
            if item == model_path:
                continue
            if low.endswith(".gguf"):
                if "mmproj" in low and mmproj is None:
                    mmproj = str(item)
                elif ("ple" in low or "engram" in low) and ple is None:
                    ple = str(item)
                elif ("dflash" in low or "draft" in low) and draft is None:
                    draft = str(item)
                elif ".lora" in low or low.endswith("_lora.gguf"):
                    loras.append(str(item))
            elif idx == 0 and ("dflash" in low or "draft" in low) and draft is None:
                draft = str(item)
    return {"mmproj": mmproj, "pack": pack, "ple": ple, "draft": draft, "loras": loras}


def _walk_ggufs(root: Path, max_depth: int = 3) -> list[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root] if root.suffix.lower() == ".gguf" else []
    found, base = [], len(root.parts)
    for dp, dnames, fnames in os.walk(root):
        cur = Path(dp)
        if len(cur.parts) - base >= max_depth:
            dnames[:] = []
        dnames[:] = sorted(d for d in dnames if not d.startswith("."))
        found.extend(cur / f for f in sorted(fnames) if f.lower().endswith(".gguf"))
    return found


def discover_models(dirs: list[str | Path]) -> list[dict[str, Any]]:
    """Scan directories for GGUF models, grouping multi-shard sets and detecting sibling assets."""
    groups: dict[str, dict[str, Any]] = {}
    seen: set[Path] = set()
    for d in dirs:
        for f in _walk_ggufs(Path(d)):
            rf = f.resolve() if f.exists() else f
            if rf in seen or any(t in f.name.lower() for t in _AUX_PATTERNS):
                continue
            seen.add(rf)
            m = _SHARD_RE.match(f.name)
            stem, sidx, stot = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (f.stem, 1, 1)
            gkey = str((f.parent / stem).resolve()) if m else str(rf)
            sz = f.stat().st_size if f.exists() else 0
            g = groups.get(gkey)
            if g is None:
                groups[gkey] = {"stem": stem, "primary": f, "pidx": sidx, "shards": [f], "size": sz}
            else:
                g["shards"].append(f)
                g["size"] += sz
                if sidx < g["pidx"]:
                    g["primary"], g["pidx"] = f, sidx

    models: list[dict[str, Any]] = []
    for g in sorted(groups.values(), key=lambda x: str(x["primary"]).lower()):
        primary: Path = g["primary"]
        try:
            meta = peek_gguf(primary)
        except Exception:
            meta = {"arch": "", "name": g["stem"], "quant": "", "context_length": None, "block_count": None}
        sib = _find_siblings(primary)
        size_gb = round(g["size"] / (1024 ** 3), 2)
        models.append({
            "path": str(primary), "name": meta.get("name") or g["stem"], "arch": meta.get("arch") or "",
            "quant": meta.get("quant") or "", "context_length": meta.get("context_length"),
            "block_count": meta.get("block_count"),
            "shard_count": max(len(g["shards"]), int(meta.get("split_count") or 1)),
            "size_bytes": g["size"], "size_gb": size_gb, "vram_est_gb": round(size_gb * 1.15 + 0.5, 2),
            **sib,
        })
    return models


class PresetStore:
    """Atomic JSON store for engine + sampling + system_prompt presets."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._presets: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items = data.get("presets", data) if isinstance(data, dict) else data
            if isinstance(items, list):
                self._presets = {str(p["id"]): self._norm(p) for p in items if isinstance(p, dict) and p.get("id")}
            elif isinstance(items, dict):
                self._presets = {str(k): self._norm({**v, "id": k}) for k, v in items.items() if isinstance(v, dict)}

    @staticmethod
    def _norm(raw: dict[str, Any]) -> dict[str, Any]:
        pid = str(raw.get("id") or uuid.uuid4().hex[:10])
        eng = raw.get("engine") if isinstance(raw.get("engine"), dict) else {}
        return {
            "id": pid, "name": str(raw.get("name") or pid), "description": str(raw.get("description") or ""),
            "engine": {k: eng[k] for k in ENGINE_KEYS if k in eng and eng[k] is not None},
            "sampling": dict(raw.get("sampling") or {}) if isinstance(raw.get("sampling"), dict) else {},
            "system_prompt": str(raw.get("system_prompt") or ""),
        }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps({"version": 1, "presets": list(self._presets.values())}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def list(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(p) for p in self._presets.values()]

    def get(self, preset_id: str) -> dict[str, Any] | None:
        return copy.deepcopy(self._presets[preset_id]) if preset_id in self._presets else None

    def upsert(self, preset: dict[str, Any]) -> dict[str, Any]:
        norm = self._norm(preset)
        self._presets[norm["id"]] = norm
        self._save()
        return copy.deepcopy(norm)

    def delete(self, preset_id: str) -> bool:
        if preset_id not in self._presets:
            return False
        del self._presets[preset_id]
        self._save()
        return True

    def duplicate(self, preset_id: str, new_name: str | None = None) -> dict[str, Any]:
        orig = self._presets.get(preset_id)
        if orig is None:
            raise KeyError(f"Unknown preset: {preset_id}")
        dup = {**copy.deepcopy(orig), "id": uuid.uuid4().hex[:10], "name": new_name or f"{orig['name']} (copy)"}
        return self.upsert(dup)


def _exe_suffix() -> str:
    return ".exe" if os.name == "nt" else ""


def _find_in_dirs(names: list[str], dirs: list[Path], *, search_path: bool = False) -> str | None:
    suf = _exe_suffix()
    for name in names:
        fn = name + suf if suf and not name.endswith(suf) else name
        for d in dirs:
            if (d / fn).is_file():
                return str(d / fn)
        if search_path:
            hit = shutil.which(fn) or shutil.which(name)
            if hit:
                return hit
    return None


def _default_bin_dirs() -> list[Path]:
    root = Path(__file__).resolve().parent.parent
    return [
        root / "build",
        root / "build" / "Release",
        root / "build" / "src" / "split",
        root / "build" / "src" / "split" / "Release",
        root / "bin",
    ]


def _find_existing_binary(names: list[str], bin_dir: Path | None) -> str | None:
    dirs = ([bin_dir] if bin_dir else []) + _default_bin_dirs()
    return _find_in_dirs(names, dirs, search_path=True)


def _find_binary(names: list[str], bin_dir: Path | None) -> str:
    hit = _find_existing_binary(names, bin_dir)
    if hit:
        return hit
    suf = _exe_suffix()
    fn0 = names[0] + suf if suf and not names[0].endswith(suf) else names[0]
    return str((bin_dir / fn0) if bin_dir else fn0)


_NONNEG_INT_RE = re.compile(r"^[0-9]+$")


def _extract_extra_args(extra: Any) -> list[str]:
    if isinstance(extra, str) and extra.strip():
        return shlex.split(extra)
    if isinstance(extra, (list, tuple)):
        return [str(a) for a in extra if str(a).strip()]
    return []


def _has_cli_flag(args: list[str], *names: str) -> bool:
    for a in args:
        if a in names:
            return True
        for n in names:
            if a.startswith(n + "="):
                return True
    return False


_SPLIT_UNSUPPORTED_VAL_FLAGS = frozenset({
    "--ple-io", "--ram-keep-gib", "--resident-budget-gib", "--vram-reserve-mib",
    "--expert-cache", "--expert-profile", "--kv-resident", "--inkling-kv",
    "--prefill", "--spec-min-p", "--conversation-cache-slots",
    "--conversation-cache-min-free-mib", "--prompt-cache", "--draft-fallback",
    "--peer-prefill-rows", "--prefill-gpu", "--peer-device",
    "--expert-cache-device1", "--expert-cache-device2", "--expert-cache-device3",
})
_SPLIT_UNSUPPORTED_BOOL_FLAGS = frozenset({
    "--resident-experts", "--batch-mtp",
})


def _strip_cli_flags(args: list[str], value_flags: set[str], bool_flags: set[str]) -> list[str]:
    """Strip flags (and their argument tokens) from `extra_args` when explicitly overridden by first-class `cfg` keys."""
    if not args or (not value_flags and not bool_flags):
        return list(args)
    out: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        head = tok.split("=", 1)[0] if "=" in tok else tok
        if head in value_flags:
            if "=" not in tok and i + 1 < n and not args[i + 1].startswith("--"):
                i += 2
            else:
                i += 1
            continue
        if head in bool_flags:
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _dedupe_extra_args(args: list[str]) -> list[str]:
    """Deduplicate repeated `--flag value` pairs in extra_args (keeping the last value) while preserving repeatable `--lora`."""
    if len(args) < 2:
        return list(args)
    repeatable = {"--lora", "--lora-scaled"}
    seen_pos: dict[str, int] = {}
    items: list[tuple[str | None, list[str]]] = []
    i, n = 0, len(args)
    while i < n:
        tok = args[i]
        if tok.startswith("-"):
            head = tok.split("=", 1)[0] if "=" in tok else tok
            if "=" not in tok and i + 1 < n and not args[i + 1].startswith("-"):
                chunk = [tok, args[i + 1]]
                i += 2
            else:
                chunk = [tok]
                i += 1
            if head not in repeatable and head in seen_pos:
                items[seen_pos[head]] = (None, [])
            if head not in repeatable:
                seen_pos[head] = len(items)
            items.append((head, chunk))
        else:
            items.append((None, [tok]))
            i += 1
    out: list[str] = []
    for _, chunk in items:
        out.extend(chunk)
    return out


def _parse_gpu_list(raw_gpu: Any) -> list[int]:
    if raw_gpu is None:
        return []
    if isinstance(raw_gpu, bool):
        raise ValueError(f"invalid --gpu value: {raw_gpu!r}")
    if isinstance(raw_gpu, int):
        if raw_gpu < 0:
            raise ValueError(f"invalid --gpu value: {raw_gpu!r} (expected non-negative integer GPU indices)")
        return [raw_gpu]
    if isinstance(raw_gpu, (list, tuple)):
        raw_parts = [str(x).strip() for x in raw_gpu]
    else:
        s = str(raw_gpu).strip()
        if not s:
            return []
        raw_parts = [p.strip() for p in s.split(",")]
    out: list[int] = []
    for tok in raw_parts:
        if not tok or not _NONNEG_INT_RE.fullmatch(tok):
            raise ValueError(f"invalid GPU index {tok!r} in --gpu {raw_gpu!r} (expected comma-separated non-negative integers)")
        gid = int(tok)
        if gid not in out:
            out.append(gid)
    return out


def plan_prefill_gpu(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and resolve `--prefill-gpu <N>` against `--gpu`, `--tp`, and `extra_args`.

    Returns None when `prefill_gpu` is unset; otherwise returns a dict with:
      - prefill_gpu: int
      - ordered_gpus: list[int] (prefill_gpu first, empty if --gpu omitted)
      - gpu_csv: str | None
      - secondary_gpus: list[int]
    """
    raw_pg = cfg.get("prefill_gpu")
    if raw_pg is None or (isinstance(raw_pg, str) and raw_pg.strip() == ""):
        return None
    if isinstance(raw_pg, bool):
        raise ValueError(f"invalid --prefill-gpu value: {raw_pg!r} (expected non-negative integer GPU index)")
    s_pg = str(raw_pg).strip()
    if not _NONNEG_INT_RE.fullmatch(s_pg):
        raise ValueError(f"invalid --prefill-gpu value: {raw_pg!r} (expected non-negative integer GPU index)")
    prefill_gpu = int(s_pg)

    extra_list = _extract_extra_args(cfg.get("extra_args"))
    raw_tp = cfg.get("tp")
    tp_auto = isinstance(raw_tp, str) and raw_tp.strip().lower() == "auto"
    tp_conflict = tp_auto or _has_cli_flag(extra_list, "--tp")
    if not tp_conflict and raw_tp is not None and str(raw_tp).strip() != "":
        if isinstance(raw_tp, bool):
            tp_conflict = bool(raw_tp)
        else:
            try:
                tp_conflict = int(raw_tp) >= 2
            except (TypeError, ValueError):
                tp_conflict = True
    if tp_conflict:
        raise ValueError(
            f"--prefill-gpu {prefill_gpu} cannot be combined with --tp "
            f"(tensor parallelism runs prefill across all GPUs; omit --tp to run 100% of prefill on GPU {prefill_gpu} "
            f"with decode-only VRAM expert-cache peers)"
        )
    if _has_cli_flag(extra_list, "--layer-split", "--split-device"):
        raise ValueError(
            f"--prefill-gpu {prefill_gpu} cannot be combined with --layer-split "
            f"(layer-split runs prefill across every stage; omit --layer-split to run 100% of prefill on GPU {prefill_gpu} "
            f"with decode-only VRAM expert-cache peers)"
        )

    gpu_ids = _parse_gpu_list(cfg.get("gpu"))
    ordered_gpus: list[int] = []
    if gpu_ids:
        if prefill_gpu not in gpu_ids:
            avail = ",".join(str(g) for g in gpu_ids)
            raise ValueError(
                f"--prefill-gpu {prefill_gpu} is not in --gpu {avail} "
                f"(include {prefill_gpu} in --gpu or choose one of: {avail})"
            )
        if len(gpu_ids) > 4:
            raise ValueError(
                f"--prefill-gpu supports at most 4 GPUs "
                f"(1 primary prefill GPU + up to 3 decode-only expert-cache GPUs; got {len(gpu_ids)} in --gpu)"
            )
        ordered_gpus = [prefill_gpu] + [g for g in gpu_ids if g != prefill_gpu]

    return {
        "prefill_gpu": prefill_gpu,
        "ordered_gpus": ordered_gpus,
        "gpu_csv": ",".join(str(g) for g in ordered_gpus) if ordered_gpus else None,
        "secondary_gpus": ordered_gpus[1:] if len(ordered_gpus) > 1 else [],
    }


def build_engine_argv(cfg: dict[str, Any], bin_dir: str | Path | None = None) -> tuple[list[str], str]:
    """Build clean engine argv and return (argv, backend_kind) where backend_kind is 'slenderengine' or 'sfnx'."""
    pg_plan = plan_prefill_gpu(cfg)
    extra_list = _extract_extra_args(cfg.get("extra_args"))
    raw_tp = cfg.get("tp")
    tp_auto = isinstance(raw_tp, str) and raw_tp.strip().lower() == "auto"
    tp = 1 if tp_auto else int(raw_tp or 1)
    is_split = (not tp_auto) and tp in (2, 3, 4)
    bdir = Path(bin_dir) if bin_dir else None
    unified_names = ["slenderengine", "strata", "strata-generate"]
    use_unified_tp = False
    if is_split:
        if tp == 3:
            split_names = ["slenderengine-split-3", "strata-split-3",
                           "slenderengine-split-qwen4-3", "strata-split-qwen4-3"]
            legacy_hit = _find_existing_binary(split_names, bdir)
            if legacy_hit:
                exe_path = legacy_hit
            else:
                exe_path = _find_binary(unified_names, bdir)
                use_unified_tp = True
        else:
            split_names = [f"slenderengine-split-qwen4-{tp}", f"slenderengine-split-{tp}",
                           f"strata-split-qwen4-{tp}", f"strata-split-{tp}"]
            # Prefer unified `slenderengine[.exe] --tp N` (in-process embedded TP2/TP4).
            # Fall back to legacy standalone `slenderengine-split-*` ONLY if unified binary is absent
            # (or if explicit --bin-dir contains only standalone split binaries).
            unified_hit = _find_in_dirs(unified_names, [bdir], search_path=False) if bdir else None
            legacy_in_bdir = _find_in_dirs(split_names, [bdir], search_path=False) if (bdir and not unified_hit) else None
            if unified_hit:
                exe_path = unified_hit
                use_unified_tp = True
            elif legacy_in_bdir:
                exe_path = legacy_in_bdir
            else:
                unified_hit = _find_in_dirs(unified_names, _default_bin_dirs(), search_path=True)
                if unified_hit:
                    exe_path = unified_hit
                    use_unified_tp = True
                else:
                    legacy_hit = _find_in_dirs(split_names, _default_bin_dirs(), search_path=True)
                    if legacy_hit:
                        exe_path = legacy_hit
                    else:
                        exe_path = _find_binary(unified_names, bdir)
                        use_unified_tp = True
    else:
        exe_path = _find_binary(unified_names, bdir)
    argv = [exe_path, "--serve"]
    # Track first-class flags explicitly set in `cfg` so conflicting duplicates in `extra_args` are stripped.
    override_val_flags: set[str] = set()
    override_bool_flags: set[str] = set()
    is_multi_tp = is_split or tp_auto
    if tp_auto:
        argv += ["--tp", "auto"]
        override_val_flags.add("--tp")
    elif use_unified_tp:
        argv += ["--tp", str(tp)]
        override_val_flags.add("--tp")
    if (use_unified_tp or tp_auto) and cfg.get("gpu") is not None:
        raw_gpu = cfg["gpu"]
        gpu_s = ",".join(str(x).strip() for x in raw_gpu if str(x).strip()) if isinstance(raw_gpu, (list, tuple)) else str(raw_gpu).strip()
        if gpu_s != "":
            argv += ["--gpu", gpu_s]
            override_val_flags.add("--gpu")
    if cfg.get("tp_weights") is not None and str(cfg["tp_weights"]).strip() != "":
        argv += ["--tp-weights", str(cfg["tp_weights"]).strip()]
        override_val_flags.add("--tp-weights")
    spec_val = cfg.get("spec")
    spec_n: int | None = None
    if spec_val is not None and not isinstance(spec_val, bool) and str(spec_val).strip() != "":
        try:
            spec_n = int(spec_val)
        except (TypeError, ValueError):
            spec_n = None
    spec_disabled = (not is_multi_tp) and (spec_n is not None and spec_n <= 1)
    _FLAG_ALIASES = {
        "--model": {"--model", "-m", "--native"},
        "--ple-gguf": {"--ple-gguf", "--ple"},
        "--max-context": {"--max-context", "--ctx", "-c"},
        "--draft": {"--draft", "--draft-model", "--draft-pack"},
    }
    for key, flag in (("model", "--model"), ("ple", "--ple-gguf"), ("max_context", "--max-context"),
                      ("kv", "--kv"), ("mtp", "--mtp"), ("draft", "--draft")):
        if spec_disabled and key in ("mtp", "draft"):
            override_val_flags.update(_FLAG_ALIASES.get(flag, {flag}))
            continue
        if cfg.get(key) is not None and str(cfg[key]).strip() != "":
            argv += [flag, str(cfg[key]).strip()]
            override_val_flags.update(_FLAG_ALIASES.get(flag, {flag}))
    if is_split and tp == 4 and "--kv" not in override_val_flags and not _has_cli_flag(extra_list, "--kv"):
        # 4-GPU 64 GB class: default to lossless FP16 KV cache unless caller explicitly overrides --kv.
        argv += ["--kv", "f16"]
        override_val_flags.add("--kv")
    if spec_n is not None and spec_n >= 0:
        argv += ["--spec", str(spec_n)]
        override_val_flags.add("--spec")
    if spec_disabled:
        override_val_flags.update({"--draft", "--draft-model", "--draft-pack", "--mtp",
                                   "--draft-vocab", "--mtp-draft-vocab", "--draft-fallback"})
        override_bool_flags.add("--batch-mtp")
    elif cfg.get("draft_vocab"):
        dv_flag = "--draft-vocab" if is_split else "--mtp-draft-vocab"
        argv += [dv_flag, str(cfg["draft_vocab"])]
        override_val_flags.update({"--draft-vocab", "--mtp-draft-vocab"})
    if cfg.get("no_mmproj"):
        argv.append("--no-mmproj")
        override_bool_flags.update({"--no-mmproj", "--no-vision"})
        override_val_flags.add("--mmproj")
    elif cfg.get("mmproj"):
        argv += ["--mmproj", str(cfg["mmproj"])]
        override_val_flags.add("--mmproj")
        override_bool_flags.update({"--no-mmproj", "--no-vision"})
    if cfg.get("batch") is not None and int(cfg["batch"]) > 1:
        argv += ["--batch", str(int(cfg["batch"]))]
        override_val_flags.add("--batch")
    # Forward --pack cleanly for single-GPU AND multi-GPU (--tp 2 / --tp 4 / --tp auto, EXL3 v8/v42 packs!).
    pack_val = cfg.get("pack")
    if not pack_val and cfg.get("model"):
        mp = Path(str(cfg["model"]))
        if mp.is_file():
            sib_pack = _find_siblings(mp).get("pack")
            if sib_pack:
                if is_split:
                    if peek_pack_meta(sib_pack).get("is_exl3"):
                        pack_val = sib_pack
                elif _pack_matches_model(Path(sib_pack), mp.name) >= 1:
                    pack_val = sib_pack
    if pack_val is not None and str(pack_val).strip() != "":
        argv += ["--pack", str(pack_val).strip()]
        override_val_flags.add("--pack")
    park_mode = str(cfg.get("park") or "ram").strip().lower()
    conv_mib_raw = cfg.get("conversation_cache_mib")
    has_conv_mib = conv_mib_raw is not None and not isinstance(conv_mib_raw, bool) and str(conv_mib_raw).strip() != ""
    if park_mode == "off":
        argv += ["--conversation-cache-mib", "0"]
        override_val_flags.add("--conversation-cache-mib")
    elif park_mode == "ssd":
        argv += ["--conversation-cache-mib", str(int(conv_mib_raw)) if has_conv_mib else "0"]
        override_val_flags.add("--conversation-cache-mib")
    elif has_conv_mib:
        argv += ["--conversation-cache-mib", str(int(conv_mib_raw))]
        override_val_flags.add("--conversation-cache-mib")
    if is_multi_tp:
        # Never leak single-GPU-only flags (e.g. --ram-keep-gib, --ple-io) into split / --tp auto argv.
        override_val_flags.update(_SPLIT_UNSUPPORTED_VAL_FLAGS)
        override_bool_flags.update(_SPLIT_UNSUPPORTED_BOOL_FLAGS)
    else:
        conv_slots_raw = cfg.get("conversation_cache_slots")
        if conv_slots_raw is not None and not isinstance(conv_slots_raw, bool) and str(conv_slots_raw).strip() != "":
            argv += ["--conversation-cache-slots", str(int(conv_slots_raw))]
            override_val_flags.add("--conversation-cache-slots")
        conv_min_free_raw = cfg.get("conversation_cache_min_free_mib")
        if conv_min_free_raw is not None and not isinstance(conv_min_free_raw, bool) and str(conv_min_free_raw).strip() != "":
            argv += ["--conversation-cache-min-free-mib", str(int(conv_min_free_raw))]
            override_val_flags.add("--conversation-cache-min-free-mib")
        pc_raw = cfg.get("prompt_cache")
        has_pc = pc_raw is not None and not isinstance(pc_raw, bool) and str(pc_raw).strip() != ""
        if has_pc:
            argv += ["--prompt-cache", str(int(pc_raw))]
            override_val_flags.add("--prompt-cache")
        kv_res = cfg.get("kv_resident")
        if kv_res is not None and not isinstance(kv_res, bool):
            kv_res_s = str(kv_res).strip()
            if kv_res_s != "" and kv_res_s.lower() not in ("true", "false"):
                argv += ["--kv-resident", kv_res_s]
                override_val_flags.add("--kv-resident")
        for key, flag in (("inkling_kv", "--inkling-kv"),
                          ("ple_io", "--ple-io"),
                          ("expert_cache", "--expert-cache"),
                          ("expert_profile", "--expert-profile"),
                          ("resident_budget_gib", "--resident-budget-gib"),
                          ("ram_keep_gib", "--ram-keep-gib"),
                          ("vram_reserve_mib", "--vram-reserve-mib"),
                          ("prefill", "--prefill"),
                          ("spec_min_p", "--spec-min-p")):
            if cfg.get(key) is not None and str(cfg[key]).strip() != "":
                argv += [flag, str(cfg[key]).strip()]
                override_val_flags.add(flag)
        if pg_plan is not None:
            if pg_plan["gpu_csv"] is not None:
                argv += ["--gpu", pg_plan["gpu_csv"]]
                override_val_flags.add("--gpu")
            argv += ["--prefill-gpu", str(pg_plan["prefill_gpu"])]
            override_val_flags.add("--prefill-gpu")
        elif cfg.get("gpu") is not None:
            raw_gpu = cfg["gpu"]
            gpu_s = ",".join(str(x).strip() for x in raw_gpu if str(x).strip()) if isinstance(raw_gpu, (list, tuple)) else str(raw_gpu).strip()
            if gpu_s != "":
                argv += ["--gpu", gpu_s]
                override_val_flags.add("--gpu")

        ppr_raw = cfg.get("peer_prefill_rows")
        has_cfg_ppr = ppr_raw is not None and not isinstance(ppr_raw, bool) and str(ppr_raw).strip() != ""
        has_extra_ppr = _has_cli_flag(extra_list, "--peer-prefill-rows")
        if has_cfg_ppr:
            argv += ["--peer-prefill-rows", str(int(ppr_raw))]
            override_val_flags.add("--peer-prefill-rows")

        if pg_plan is not None:
            n_gpus = len(pg_plan["ordered_gpus"])
            has_peer_dev = _has_cli_flag(extra_list, "--peer-device")
            has_remote_ec = _has_cli_flag(extra_list, "--expert-cache-device1", "--expert-cache-device2", "--expert-cache-device3")
            if n_gpus == 2:
                if not has_peer_dev and not has_remote_ec:
                    argv += ["--peer-device", "1"]
                    if not has_cfg_ppr and not has_extra_ppr:
                        argv += ["--peer-prefill-rows", "0"]
                elif has_peer_dev and not has_cfg_ppr and not has_extra_ppr:
                    argv += ["--peer-prefill-rows", "0"]
            elif n_gpus in (3, 4):
                if not has_peer_dev and not has_remote_ec:
                    for r in range(1, n_gpus):
                        argv += [f"--expert-cache-device{r}", "auto"]
                elif has_peer_dev and not has_cfg_ppr and not has_extra_ppr:
                    argv += ["--peer-prefill-rows", "0"]
        df = cfg.get("draft_fallback")
        if not spec_disabled and df is not None and str(df).strip() != "":
            df_val = ("mtp" if df else "none") if isinstance(df, bool) else str(df).strip()
            argv += ["--draft-fallback", df_val]
            override_val_flags.add("--draft-fallback")
        if cfg.get("resident_experts"):
            argv.append("--resident-experts")
            override_bool_flags.add("--resident-experts")
        if not spec_disabled and cfg.get("batch_mtp"):
            argv.append("--batch-mtp")
            override_bool_flags.add("--batch-mtp")
    loras = cfg.get("lora")
    for item in ([loras] if isinstance(loras, str) else (loras or [])):
        if item and str(item).strip():
            argv += ["--lora", str(item).strip()]
    if extra_list:
        argv.extend(_dedupe_extra_args(_strip_cli_flags(extra_list, override_val_flags, override_bool_flags)))
    return argv, ("sfnx" if is_split else "slenderengine")
