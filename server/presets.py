"""Fast GGUF header peek, model discovery with sibling auto-detection, PresetStore, and argv builder."""
from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import struct
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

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
    "ram_cache_gib", "vram_budget", "host_cap", "reserve_mib", "drafter",
    "ssd", "ssd2", "ssd_stripe", "host_embed", "vram_slots",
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


def _peek_nemochonk_params_meta(cfg_dir: Path) -> dict[str, Any]:
    """Metadata for a native NemoChonk snapshot directory.

    A NemoChonk snapshot has `params.json` (Mistral/Megatron geometry) and usually `tekken.json`.  It is recognized as
    `arch="nemochonk"` when `params.json` carries the Mistral NemoChonk fields (`hybrid_layer_pattern` + `gdp`) or when
    `tekken.json` sits beside it.
    """
    pfile = cfg_dir / "params.json"
    if not pfile.is_file():
        return {}
    try:
        doc = json.loads(pfile.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    has_mistral_nc_fields = "hybrid_layer_pattern" in doc and "gdp" in doc
    if not has_mistral_nc_fields and not (cfg_dir / "tekken.json").is_file():
        return {}
    ctx = doc.get("max_position_embeddings")
    blocks = doc.get("n_layers")
    quant = ""
    moe = doc.get("moe")
    if isinstance(moe, dict):
        fq = str(moe.get("experts_fake_quant") or "").strip()
        if fq:
            quant = fq.upper()
    return {
        "arch": "nemochonk",
        "name": cfg_dir.name or "nemochonk",
        "quant": quant,
        "context_length": int(ctx) if isinstance(ctx, (int, float)) and int(ctx) > 0 else None,
        "block_count": int(blocks) if isinstance(blocks, (int, float)) and int(blocks) > 0 else None,
    }


def peek_model_meta(path: Path | str) -> dict[str, Any]:
    """Read lightweight metadata for a GGUF file, a native NemoChonk `params.json` snapshot, or a `config.json` checkpoint."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() != ".safetensors":
        try:
            return peek_gguf(p)
        except Exception:
            pass
    cfg_dir = p if p.is_dir() else p.parent
    nc_meta = _peek_nemochonk_params_meta(cfg_dir)
    if nc_meta:
        return nc_meta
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
    # A GGUF model's siblings live beside the file (its parent directory); a native checkpoint directory's siblings
    # may sit inside the checkpoint folder or beside it.
    dirs = ([model_path] if model_path.is_dir() else []) + [model_path.parent]
    if model_path.parent.parent != model_path.parent:
        dirs.append(model_path.parent.parent)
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


def _walk_native_dirs(root: Path, max_depth: int = 3) -> list[Path]:
    """Find native checkpoint directories: a `params.json` or `config.json` beside at least one `.safetensors` file."""
    if not root.exists() or root.is_file():
        return []
    found, base = [], len(root.parts)
    for dp, dnames, fnames in os.walk(root):
        cur = Path(dp)
        if len(cur.parts) - base >= max_depth:
            dnames[:] = []
        dnames[:] = sorted(d for d in dnames if not d.startswith("."))
        lows = {f.lower() for f in fnames}
        has_meta = "params.json" in lows or "config.json" in lows
        has_weights = any(f.endswith(".safetensors") for f in lows)
        if has_meta and has_weights:
            found.append(cur)
    return found


def discover_models(dirs: list[str | Path]) -> list[dict[str, Any]]:
    """Scan directories for GGUF models and native checkpoint directories, grouping shards and detecting siblings.

    Native directories are listed alongside GGUF files so the WebUI Model Switcher can find NemoChonk `params.json`
    snapshots and `config.json` + `.safetensors` checkpoints (e.g. Inkling 2 Mini) automatically.
    """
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

    # Native checkpoint directories (`params.json` NemoChonk snapshots, `config.json` + `.safetensors` checkpoints).
    seen_native: set[Path] = set()
    for d in dirs:
        for nd in _walk_native_dirs(Path(d)):
            try:
                rn = nd.resolve()
            except OSError:
                rn = nd
            if rn in seen_native:
                continue
            seen_native.add(rn)
            meta = peek_model_meta(nd)
            if not meta or not meta.get("arch"):
                continue
            try:
                weights = sorted(
                    (p for p in nd.iterdir() if p.is_file() and p.suffix.lower() == ".safetensors"),
                    key=lambda p: p.name.lower(),
                )
                total = sum(p.stat().st_size for p in weights)
            except OSError:
                continue
            if not weights:
                continue
            sib = _find_siblings(nd)
            size_gb = round(total / (1024 ** 3), 2)
            entry: dict[str, Any] = {
                "path": str(nd), "name": meta.get("name") or nd.name, "arch": meta.get("arch") or "",
                "quant": meta.get("quant") or "", "context_length": meta.get("context_length"),
                "block_count": meta.get("block_count"),
                "shard_count": len(weights), "size_bytes": total, "size_gb": size_gb,
                "vram_est_gb": round(size_gb * 1.15 + 0.5, 2),
                **sib,
            }
            if (nd / "nc_experts.bank").is_file():
                entry["bank"] = str(nd / "nc_experts.bank")
            models.append(entry)
    models.sort(key=lambda m: str(m["path"]).lower())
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


_UNIFIED_BINARY_NAMES = ["slenderengine", "strata", "strata-generate"]


class EngineBinaryNotFound(RuntimeError):
    """Raised when no built `slenderengine` binary can be found in the searched directories or on PATH."""

    def __init__(self, message: str, searched: list[str] | None = None):
        super().__init__(message)
        self.searched = list(searched or [])


def _repo_root() -> Path:
    """Repository root: the folder that holds `server/`, `build/` and `bin/`."""
    return Path(__file__).resolve().parent.parent


def _default_bin_dirs() -> list[Path]:
    root = _repo_root()
    dirs: list[Path] = [
        root / "build",
        root / "build" / "Release",
        root / "build" / "src" / "split",
        root / "build" / "src" / "split" / "Release",
        root / "bin",
    ]
    # CMake presets build into `build/<preset>/` (and optionally `build/<preset>/Release/`).  Scan every immediate
    # subdirectory of `build/` so a fresh `cmake --preset cuda-native` (etc.) is found without `--bin-dir`.
    build_root = root / "build"
    try:
        children = sorted(
            (c for c in build_root.iterdir() if c.is_dir() and not c.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
    except OSError:
        children = []
    for child in children:
        if child not in dirs:
            dirs.append(child)
        rel = child / "Release"
        if rel.is_dir() and rel not in dirs:
            dirs.append(rel)
    return dirs


def _find_existing_binary(names: list[str], bin_dir: Path | None) -> str | None:
    dirs = ([bin_dir] if bin_dir else []) + _default_bin_dirs()
    return _find_in_dirs(names, dirs, search_path=True)


def _find_binary(names: list[str], bin_dir: Path | None) -> str:
    hit = _find_existing_binary(names, bin_dir)
    if hit:
        return hit
    suf = _exe_suffix()
    looked: list[str] = []
    for name in names:
        fn = name + suf if suf and not name.endswith(suf) else name
        if fn not in looked:
            looked.append(fn)
    searched: list[str] = []
    for d in ([str(bin_dir)] if bin_dir else []) + [str(p) for p in _default_bin_dirs()] + ["PATH"]:
        if d not in searched:
            searched.append(d)
    raise EngineBinaryNotFound(
        f"SlenderEngine binary not found (looked for {', '.join(looked)}).\n"
        f"Searched: {'; '.join(searched)}.\n"
        "Build it with the preset for your GPU, for example:\n"
        "  cmake --preset cuda-native          (Windows: win-msvc-cuda-native)\n"
        "  cmake --build --preset cuda-native --target strata\n"
        f"or pass --bin-dir <dir> pointing at the folder that contains {looked[0]}.",
        searched=searched,
    )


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


# ---------------------------------------------------------------------------------------------------------------
# Family detection, per-family flag normalization and the OOM-safe conversation-cache default.
# ---------------------------------------------------------------------------------------------------------------
_FAMILY_LABELS = {
    "qwen4exp": "Qwen4 / Flash-Next",
    "inkling2": "Inkling 2 Mini",
    "minicpm5_moe": "MiniCPM5-15B-A2.5B",
    "gemma4": "Gemma 4 26B-A4B",
    "nemochonk": "NemoChonk-Nano-95B-A7B",
}
_REGISTRY_FAMILIES = ("nemochonk", "inkling2", "minicpm5_moe", "gemma4")
_COMMON_REGISTRY_KEYS = frozenset({"model", "max_context", "gpu", "batch", "tp", "park", "extra_args"})
_FAMILY_SUPPORTED_KEYS = {
    "nemochonk": _COMMON_REGISTRY_KEYS | {"ssd", "ssd2", "ram_cache_gib", "host_embed", "vram_slots"},
    "inkling2": _COMMON_REGISTRY_KEYS | {"vram_budget", "spec", "mtp", "drafter", "draft", "kv", "inkling_kv"},
    "minicpm5_moe": _COMMON_REGISTRY_KEYS | {"vram_budget", "spec", "mtp", "drafter", "draft"},
    "gemma4": _COMMON_REGISTRY_KEYS | {"host_cap", "reserve_mib", "vram_reserve_mib", "mmproj", "no_mmproj", "mtp", "kv"},
}
# Server-side conversation-parking settings (used by server/park.py) and the explicit extra_args escape hatch are not
# engine flags for the registry families and never produce "unsupported" warnings.
_EXEMPT_REGISTRY_KEYS = frozenset({
    "extra_args", "park", "park_dir", "park_max_gb", "park_min_tokens", "park_save_stride",
})
_BOOL_CFG_KEYS = frozenset({"resident_experts", "batch_mtp", "no_mmproj", "host_embed"})
_EXTRA_FLAG_ALIASES = {
    # extra_args spelling -> canonical first-class cfg key
    "--ram": "ram_cache_gib",
    "--bank": "ssd",
    "--bank2": "ssd2",
    "--expert-vram": "vram_budget",
    "--no-host-embed": "host_embed",
    "--no-vision": "no_mmproj",
}
_EXTRA_FLAG_ONLY = ("--draft-model", "--draft-pack")  # DFlash2-only; no registry family takes them
_EXTRA_FLAG_RENAMES = {
    "inkling2": {"--draft": "--drafter"},
    "minicpm5_moe": {"--draft": "--drafter"},
    "gemma4": {"--vram-reserve-mib": "--reserve-mib"},
    "nemochonk": {},
}
# First-class keys the legacy Qwen4 / Flash-Next path does NOT accept; they are warned about and dropped there.
_LEGACY_UNSUPPORTED_KEYS = ("ram_cache_gib", "vram_budget", "host_cap", "reserve_mib", "drafter", "host_embed", "vram_slots")
_LEGACY_UNSUPPORTED_HINTS = {
    "--ram-cache-gib": "the pinned host-RAM expert cache is a NemoChonk option; use --ram-keep-gib / --resident-budget-gib for Qwen4 / Flash-Next.",
    "--vram-budget": "use --vram-reserve-mib (free VRAM headroom) or --resident-budget-gib (host experts) for Qwen4 / Flash-Next.",
    "--host-cap": "the host-RAM cap is a Gemma 4 option.",
    "--reserve-mib": "use --vram-reserve-mib for Qwen4 / Flash-Next.",
    "--drafter": "Qwen4 / Flash-Next use --draft <pack> (DFlash2) or --mtp <path>; --drafter is for Inkling 2 Mini / MiniCPM5.",
    "--host-embed": "the host-embedding switch is a NemoChonk option.",
    "--vram-slots": "VRAM staging slots are a NemoChonk option.",
}


def _normalize_family(raw: Any) -> str | None:
    """Map an engine architecture string to the active family id used by the server (or None when unknown)."""
    s = str(raw or "").strip().lower()
    if not s:
        return None
    if s == "qwen4exp" or s.startswith("qwen4"):
        return "qwen4exp"
    if s.startswith("inkling"):
        return "inkling2"
    if s.startswith("minicpm5"):
        return "minicpm5_moe"
    if s.startswith("gemma4") or s.startswith("gemma_4"):
        return "gemma4"
    if s == "nemochonk":
        return "nemochonk"
    return None


def detect_model_family(cfg: dict[str, Any]) -> str | None:
    """Detect the active model family from an existing `--model` path (`qwen4exp`, `inkling2`, `minicpm5_moe`, `gemma4`, `nemochonk`).

    Returns None when the model path does not exist or its architecture is unknown (for example an unsupported
    architecture or a unit test that passes a placeholder path).  Callers treat None as the legacy parser.
    """
    raw_model = cfg.get("model")
    if not raw_model or isinstance(raw_model, (list, tuple, dict, bool)):
        return None
    p = Path(str(raw_model).strip())
    if not p.exists():
        return None
    try:
        meta = peek_model_meta(p)
    except Exception:
        meta = {}
    return _normalize_family(meta.get("arch"))


def _make_warn(warn: Callable[[str], None] | None) -> Callable[[str], None]:
    if warn is not None:
        return warn

    def _stderr(msg: str) -> None:
        print(f"[server] warning: {msg}", file=sys.stderr)

    return _stderr


def _cfg_str(value: Any) -> str:
    if value is None or isinstance(value, (bool, dict, list, tuple)):
        return ""
    return str(value).strip()


def _cfg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def _fmt_num(value: Any) -> str:
    """Render a numeric budget compactly (8.0 -> '8', 9.5 -> '9.5', 'auto' passes through)."""
    s = _cfg_str(value)
    if s.lower() == "auto":
        return "auto"
    try:
        f = float(s)
    except (TypeError, ValueError):
        return s
    if f.is_integer():
        return str(int(f))
    return f"{f:g}"


def _cfg_present(cfg: dict[str, Any], key: str) -> bool:
    """True when a first-class engine key carries a meaningful value (a switch counts only when turned on)."""
    if key not in cfg:
        return False
    v = cfg[key]
    if v is None:
        return False
    if isinstance(v, bool):
        if key == "host_embed":
            return True  # False is a real value: --no-host-embed
        return bool(v)
    if isinstance(v, (list, tuple)):
        return len(v) > 0
    if isinstance(v, str):
        return v.strip() != ""
    return True


def _gpu_csv(raw_gpu: Any) -> str:
    if raw_gpu is None or isinstance(raw_gpu, bool):
        return ""
    if isinstance(raw_gpu, (list, tuple)):
        return ",".join(str(x).strip() for x in raw_gpu if str(x).strip())
    return ",".join(part.strip() for part in str(raw_gpu).split(",") if part.strip())


def _tp_label(value: Any) -> str | None:
    """Return 'auto' or the number for a tensor-parallel request above 1; None when single-GPU."""
    s = str(value).strip().lower()
    if s == "auto":
        return "auto"
    try:
        n = int(float(s))
    except (TypeError, ValueError):
        return None
    return str(n) if n > 1 else None


def _requested_tp_label(cfg: dict[str, Any], extra_list: list[str]) -> str | None:
    """Last-wins tensor-parallel request from first-class `tp` and `--extra-arg --tp` (None = single GPU)."""
    label: str | None = None
    raw_tp = cfg.get("tp")
    if raw_tp is not None and not isinstance(raw_tp, bool) and str(raw_tp).strip() != "":
        label = _tp_label(raw_tp)
    i = 0
    while i < len(extra_list):
        tok = extra_list[i]
        if tok == "--tp":
            if i + 1 < len(extra_list) and not extra_list[i + 1].startswith("-"):
                label = _tp_label(extra_list[i + 1])
                i += 2
                continue
            i += 1
            continue
        if tok.startswith("--tp="):
            label = _tp_label(tok.split("=", 1)[1])
        i += 1
    return label


def _unsupported_hint(family: str, flag: str) -> str:
    """One helpful sentence for a flagged first-class option that this family does not take."""
    if flag == "--ssd":
        return ("dual-SSD striping (--ssd/--ssd2) is for Qwen4 / Flash-Next expert directories and NemoChonk bank files; "
                "this family runs from its GGUF or native checkpoint.")
    if flag == "--ssd2":
        return ("--ssd2 is for Qwen4 / Flash-Next expert directories and NemoChonk bank files; this family runs from its "
                "GGUF or native checkpoint.")
    if flag == "--ssd-stripe":
        if family == "nemochonk":
            return "use --ssd <bank> and --ssd2 <bank2> (two full copies of the bank) instead."
        return "SSD striping is for Qwen4 / Flash-Next; NemoChonk uses --ssd/--ssd2."
    if flag == "--ram-cache-gib":
        if family == "qwen4exp":
            return "the pinned host-RAM expert cache is a NemoChonk option; use --ram-keep-gib / --resident-budget-gib for Qwen4 / Flash-Next."
        return "the pinned host-RAM expert cache is a NemoChonk option."
    if flag == "--vram-budget":
        return "VRAM budgeting is an Inkling 2 Mini / MiniCPM5 option (Gemma 4 uses --reserve-mib / --host-cap, Qwen4 uses --vram-reserve-mib)."
    if flag == "--host-cap":
        return "the host-RAM cap is a Gemma 4 option."
    if flag == "--reserve-mib":
        if family == "qwen4exp":
            return "use --vram-reserve-mib for Qwen4 / Flash-Next."
        return "Gemma 4 uses --reserve-mib (the server maps --vram-reserve-mib to it for Gemma 4)."
    if flag == "--drafter":
        if family == "gemma4":
            return "Gemma 4 uses --mtp <path> for its assistant drafter."
        if family == "qwen4exp":
            return "Qwen4 / Flash-Next use --draft <pack> (DFlash2) or --mtp <path>; --drafter is for Inkling 2 Mini / MiniCPM5."
        return "use --draft <pack> for Qwen4 / Flash-Next, or --mtp <path> for Gemma 4."
    if flag == "--host-embed":
        return "the host-embedding switch is a NemoChonk option."
    if flag == "--vram-slots":
        return "VRAM staging slots are a NemoChonk option."
    if flag == "--pack":
        if family == "nemochonk":
            return "NemoChonk reads the model from --model <snapshot_dir> and the expert bank from --ssd/--ssd2."
        return "only Qwen4 / Flash-Next read an expert pack (--pack); this family runs from its GGUF or native checkpoint."
    if flag == "--kv":
        if family == "minicpm5_moe":
            return "MiniCPM5 uses a fixed internal Q8 KV cache."
        if family == "nemochonk":
            return "NemoChonk uses a fixed FP8 KV cache."
        return "this family chooses its own KV cache; drop --kv."
    if flag == "--lora":
        return "LoRA adapters are not supported for this family."
    if flag == "--mtp":
        if family == "nemochonk":
            return "NemoChonk has no MTP / speculative decoding."
        return "use --drafter <auto|path> or --spec <N> for this family."
    if flag == "--spec":
        if family == "nemochonk":
            return "NemoChonk has no speculative decoding."
        if family == "gemma4":
            return "Gemma 4 has no --spec switch; use --mtp <path> (its assistant drafter)."
        return "this family does not take --spec."
    if flag in ("--mmproj", "--no-mmproj"):
        if family == "nemochonk":
            return "NemoChonk has no vision path on Day 0."
        return "vision is not supported by this family (Qwen4 / Flash-Next and Gemma 4 have the vision path)."
    if flag in ("--resident-experts", "--resident-budget-gib", "--ram-keep-gib", "--expert-cache",
                "--expert-profile", "--prefill", "--kv-resident", "--ple", "--ple-io", "--prefill-gpu",
                "--peer-prefill-rows", "--tp-weights", "--conversation-cache-mib", "--conversation-cache-slots",
                "--conversation-cache-min-free-mib", "--prompt-cache", "--draft-vocab", "--draft-fallback",
                "--spec-min-p", "--batch-mtp"):
        return "this option is Qwen4 / Flash-Next only (the legacy expert engine); this family has its own memory plan."
    if flag == "--vram-reserve-mib":
        return "use --vram-budget for Inkling 2 Mini / MiniCPM5, or --ram-cache-gib / --vram-slots for NemoChonk."
    return ""


def _drop_extra_flag_values(args: list[str], flags: set[str], values: set[str]) -> tuple[list[str], str | None]:
    """Drop `--flag <value>` / `--flag=<value>` pairs from extra_args when the value is in `values`."""
    out: list[str] = []
    dropped: str | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        head, eq, val = tok.partition("=")
        if head in flags:
            if eq:
                if val.strip().lower() in values:
                    dropped = val.strip()
                    i += 1
                    continue
            elif i + 1 < len(args) and not args[i + 1].startswith("-"):
                if args[i + 1].strip().lower() in values:
                    dropped = args[i + 1].strip()
                    i += 2
                    continue
        out.append(tok)
        i += 1
    return out, dropped


def _rename_extra_flags(args: list[str], renames: dict[str, str]) -> list[str]:
    """Rename alias flag spellings in extra_args (e.g. `--draft` -> `--drafter` for Inkling / MiniCPM5)."""
    if not renames:
        return list(args)
    out: list[str] = []
    for tok in args:
        if tok.startswith("--") and "=" in tok:
            head, val = tok.split("=", 1)
            out.append(f"{renames.get(head, head)}={val}")
        else:
            out.append(renames.get(tok, tok))
    return out


def _registry_unsupported_map(family: str) -> dict[str, str]:
    """Map every first-class / alias flag spelling this registry family does not take to its canonical flag name."""
    unsupported_keys = {
        k for k in ENGINE_KEYS if k not in _FAMILY_SUPPORTED_KEYS[family] and k not in _EXEMPT_REGISTRY_KEYS
    }
    out: dict[str, str] = {}
    for key in unsupported_keys:
        flag = "--" + key.replace("_", "-")
        out[flag] = flag
    for alias, key in _EXTRA_FLAG_ALIASES.items():
        if key in unsupported_keys:
            out[alias] = "--" + key.replace("_", "-")
    for flag in _EXTRA_FLAG_ONLY:
        out.setdefault(flag, flag)
    return out


_EXTRA_BOOL_CANONICAL = frozenset({"--resident-experts", "--batch-mtp", "--no-mmproj", "--host-embed"})


def _strip_extra_unsupported(args: list[str], flag_map: dict[str, str]) -> tuple[list[str], list[str]]:
    """Remove flags this family does not take from extra_args; returns (kept_args, canonical_dropped_flags)."""
    out: list[str] = []
    dropped: list[str] = []
    i, n = 0, len(args)
    while i < n:
        tok = args[i]
        head = tok.split("=", 1)[0] if "=" in tok else tok
        canon = flag_map.get(head)
        if canon is not None:
            dropped.append(canon)
            is_bool = canon in _EXTRA_BOOL_CANONICAL or head in ("--no-host-embed", "--no-vision")
            if is_bool or "=" in tok:
                i += 1
            elif i + 1 < n and not args[i + 1].startswith("-"):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    return out, dropped


def _available_host_ram_gib() -> tuple[float | None, float | None]:
    """Return (available_gib, total_gib) of host physical RAM, or (None, None) when it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return (None, None)
            return (round(st.ullAvailPhys / (1024 ** 3), 2), round(st.ullTotalPhys / (1024 ** 3), 2))
        total = avail = None
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total = round(int(line.split()[1]) / (1024 ** 2), 2)
                elif line.startswith("MemAvailable:"):
                    avail = round(int(line.split()[1]) / (1024 ** 2), 2)
        if avail is None or total is None:
            return (None, None)
        return (avail, total)
    except Exception:
        return (None, None)


def _safe_conversation_cache_mib(avail_gib: float | None, total_gib: float | None) -> int:
    """OOM-safe explicit `--conversation-cache-mib` cap instead of the engine's auto-grab (up to 8 GiB).

    `0` when available host RAM is unknown or below 12 GiB; `2048` on 16-24 GB-class machines; `4096` on 32 GB+.
    """
    if avail_gib is None or avail_gib < 12.0:
        return 0
    if total_gib is not None and total_gib >= 30.0:
        return 4096
    return 2048


def _build_registry_argv(
    cfg: dict[str, Any], family: str, bdir: Path | None, warn: Callable[[str], None],
) -> tuple[list[str], str]:
    """Build argv for the four registry families with per-family flag normalization and loud unsupported-flag warnings."""
    extra_list = _extract_extra_args(cfg.get("extra_args"))
    exe_path = _find_binary(_UNIFIED_BINARY_NAMES, bdir)
    argv: list[str] = [exe_path, "--serve"]
    override_val: set[str] = set()
    override_bool: set[str] = set()
    warned: set[str] = set()
    label = _FAMILY_LABELS[family]

    def _warn(msg: str) -> None:
        if msg in warned:
            return
        warned.add(msg)
        warn(msg)

    model = _cfg_str(cfg.get("model"))
    if model:
        argv += ["--model", model]
        override_val.update({"--model", "-m", "--native"})
    ctx = _cfg_str(cfg.get("max_context"))
    if ctx:
        argv += ["--ctx", ctx]
        override_val.update({"--ctx", "--max-context", "-c"})
    gpu = _gpu_csv(cfg.get("gpu"))
    if gpu:
        argv += ["--gpu", gpu]
        override_val.add("--gpu")
    batch = _cfg_int(cfg.get("batch"))
    if batch is not None and batch > 1:
        argv += ["--batch", str(batch)]
        override_val.add("--batch")

    if family == "nemochonk":
        ssd = _cfg_str(cfg.get("ssd"))
        if ssd:
            argv += ["--ssd", ssd]
            override_val.update({"--ssd", "--bank"})
        ssd2 = _cfg_str(cfg.get("ssd2"))
        if ssd2:
            argv += ["--ssd2", ssd2]
            override_val.update({"--ssd2", "--bank2"})
        if _cfg_present(cfg, "ram_cache_gib"):
            argv += ["--ram-cache-gib", _fmt_num(cfg.get("ram_cache_gib"))]
            override_val.update({"--ram-cache-gib", "--ram"})
        host_embed = cfg.get("host_embed")
        if host_embed is True:
            argv.append("--host-embed")
            override_bool.update({"--host-embed", "--no-host-embed"})
        elif host_embed is False:
            argv.append("--no-host-embed")
            override_bool.update({"--host-embed", "--no-host-embed"})
        if _cfg_present(cfg, "vram_slots"):
            slots = _cfg_int(cfg.get("vram_slots"))
            argv += ["--vram-slots", str(slots if slots is not None else _cfg_str(cfg.get("vram_slots")))]
            override_val.add("--vram-slots")
    elif family == "inkling2":
        if _cfg_present(cfg, "vram_budget"):
            argv += ["--vram-budget", _fmt_num(cfg.get("vram_budget"))]
            override_val.update({"--vram-budget", "--expert-vram"})
        drafter = _cfg_str(cfg.get("drafter"))
        draft = _cfg_str(cfg.get("draft"))
        if drafter and draft and drafter != draft:
            _warn(f"--draft {draft!r} is ignored for {label} because --drafter is already set to {drafter!r}.")
        eff_drafter = drafter or draft
        if eff_drafter:
            argv += ["--drafter", eff_drafter]
            override_val.update({"--drafter", "--draft", "--draft-model", "--draft-pack"})
        spec_n = _cfg_int(cfg.get("spec"))
        if spec_n is not None:
            argv += ["--spec", str(spec_n)]
            override_val.add("--spec")
        mtp = _cfg_str(cfg.get("mtp"))
        if mtp:
            argv += ["--mtp", mtp]
            override_val.add("--mtp")
        kv = _cfg_str(cfg.get("kv"))
        inkv = _cfg_str(cfg.get("inkling_kv"))
        if inkv and kv and inkv != kv:
            _warn(f"--kv {kv!r} is ignored for {label} because --inkling-kv is already set to {inkv!r}.")
        eff_kv = inkv or kv
        if eff_kv:
            if eff_kv.lower() in ("fp16", "f16"):
                _warn(f"--kv {eff_kv} is not supported for {label} (allowed: q8_0, q4_0, f32); dropping it so the engine uses its default q8_0 KV cache.")
                override_val.update({"--kv", "--inkling-kv"})
            else:
                argv += ["--inkling-kv" if inkv else "--kv", eff_kv]
                override_val.update({"--kv", "--inkling-kv"})
    elif family == "minicpm5_moe":
        if _cfg_present(cfg, "vram_budget"):
            argv += ["--vram-budget", _fmt_num(cfg.get("vram_budget"))]
            override_val.update({"--vram-budget", "--expert-vram"})
        drafter = _cfg_str(cfg.get("drafter"))
        draft = _cfg_str(cfg.get("draft"))
        if drafter and draft and drafter != draft:
            _warn(f"--draft {draft!r} is ignored for {label} because --drafter is already set to {drafter!r}.")
        eff_drafter = drafter or draft
        if eff_drafter:
            argv += ["--drafter", eff_drafter]
            override_val.update({"--drafter", "--draft", "--draft-model", "--draft-pack"})
        spec_n = _cfg_int(cfg.get("spec"))
        if spec_n is not None:
            argv += ["--spec", str(spec_n)]
            override_val.add("--spec")
        mtp = _cfg_str(cfg.get("mtp"))
        if mtp:
            argv += ["--mtp", mtp]
            override_val.add("--mtp")
    elif family == "gemma4":
        if _cfg_present(cfg, "host_cap"):
            argv += ["--host-cap", _fmt_num(cfg.get("host_cap"))]
            override_val.add("--host-cap")
        reserve = _cfg_int(cfg.get("reserve_mib"))
        vres = _cfg_int(cfg.get("vram_reserve_mib"))
        if reserve is not None:
            if vres is not None and vres != reserve:
                _warn(f"--vram-reserve-mib {vres} is ignored for {label} because --reserve-mib is already set to {reserve}.")
            argv += ["--reserve-mib", str(reserve)]
            override_val.update({"--reserve-mib", "--vram-reserve-mib"})
        elif vres is not None:
            argv += ["--reserve-mib", str(vres)]
            override_val.update({"--reserve-mib", "--vram-reserve-mib"})
        if cfg.get("no_mmproj"):
            argv.append("--no-mmproj")
            override_bool.update({"--no-mmproj", "--no-vision"})
            override_val.add("--mmproj")
        elif _cfg_str(cfg.get("mmproj")):
            argv += ["--mmproj", _cfg_str(cfg.get("mmproj"))]
            override_val.add("--mmproj")
            override_bool.update({"--no-mmproj", "--no-vision"})
        mtp = _cfg_str(cfg.get("mtp"))
        if mtp:
            argv += ["--mtp", mtp]
            override_val.add("--mtp")
        kv = _cfg_str(cfg.get("kv"))
        if kv:
            argv += ["--kv", kv]
            override_val.add("--kv")

    # Warn once about every present first-class option this family does not take (never silently ignore it).
    # The `park*` keys are server-side conversation parking settings (used by server/park.py), not engine flags, so they
    # never warn; `extra_args` is the explicit escape hatch for flags the server does not model.
    unsupported_map = _registry_unsupported_map(family)
    warned_flags: set[str] = set()

    def _warn_unsupported(flag: str) -> None:
        if flag in warned_flags:
            return
        warned_flags.add(flag)
        hint = _unsupported_hint(family, flag)
        _warn(f"{flag} is not supported for {label}; ignoring it." + (f" {hint}" if hint else ""))

    for key in ENGINE_KEYS:
        if key in _EXEMPT_REGISTRY_KEYS or key in _FAMILY_SUPPORTED_KEYS[family]:
            continue
        if _cfg_present(cfg, key):
            _warn_unsupported("--" + key.replace("_", "-"))

    # Sanitize extra_args: rename alias spellings this family knows, drop `--kv fp16` on Inkling (it would make the
    # Inkling backend reject the launch), and drop flags for first-class options this family does not take so a stray
    # `--pack`/`--kv` in a preset's extra_args is reported instead of silently ignored.
    extra_list = _rename_extra_flags(extra_list, _EXTRA_FLAG_RENAMES.get(family, {}))
    if family == "inkling2":
        extra_list, dropped_kv = _drop_extra_flag_values(extra_list, {"--kv", "--inkling-kv"}, {"fp16", "f16"})
        if dropped_kv:
            _warn(f"--kv {dropped_kv} in extra_args is not supported for {label} (allowed: q8_0, q4_0, f32); dropping it so the engine uses its default q8_0 KV cache.")
            override_val.update({"--kv", "--inkling-kv"})
    extra_list, dropped_extra = _strip_extra_unsupported(extra_list, unsupported_map)
    for flag in dropped_extra:
        _warn_unsupported(flag)
    if extra_list:
        argv.extend(_dedupe_extra_args(_strip_cli_flags(extra_list, override_val, override_bool)))
    return argv, "slenderengine"


def build_engine_argv(cfg: dict[str, Any], bin_dir: str | Path | None = None, *,
                      warn: Callable[[str], None] | None = None) -> tuple[list[str], str]:
    """Build clean engine argv and return (argv, backend_kind) where backend_kind is 'slenderengine' or 'sfnx'.

    `warn` receives user-facing warnings (unsupported family flags, dropped options); when omitted they are printed to
    stderr as `[server] warning: ...`.
    """
    _warn = _make_warn(warn)
    family = detect_model_family(cfg)
    extra_list = _extract_extra_args(cfg.get("extra_args"))
    tp_label = _requested_tp_label(cfg, extra_list)
    if tp_label is not None and family not in (None, "qwen4exp"):
        raise ValueError(
            f"--tp {tp_label} is only supported for Qwen4 / Flash-Next models (tensor parallelism and the Qwen4 split "
            f"dispatcher); {_FAMILY_LABELS.get(family, family)} runs on one GPU. Drop --tp and pick a card with --gpu <id> "
            "if needed."
        )
    if family in _REGISTRY_FAMILIES:
        return _build_registry_argv(cfg, family, Path(bin_dir) if bin_dir else None, _warn)
    pg_plan = plan_prefill_gpu(cfg)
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
            val = str(cfg[key]).strip()
            argv += [flag, val]
            aliases = set(_FLAG_ALIASES.get(flag, {flag}))
            if flag == "--draft" and val.lower() in ("dflash2", "mtp", "auto"):
                # `--draft dflash2` is the selector; a companion `--draft-pack PATH` / `--draft-model PATH` in
                # extra_args is not a duplicate and must survive (only a bare `--draft` in extra_args is overridden).
                # A first-class draft *path* still wins over any --draft-pack / --draft-model in extra_args.
                aliases = {"--draft"}
            override_val_flags.update(aliases)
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
    elif family == "qwen4exp":
        # OOM-safe server default for Qwen4 / Flash-Next: the engine's auto conversation cache can grow to 8 GiB.
        # Pass an explicit cap from the host's real available RAM; an explicit --conversation-cache-mib is untouched,
        # and --park off / --park ssd keep their existing 0 behavior above.
        avail_gib, total_gib = _available_host_ram_gib()
        argv += ["--conversation-cache-mib", str(_safe_conversation_cache_mib(avail_gib, total_gib))]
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
    # ---- Happy-path SSD flags on the legacy Qwen4 / Flash-Next parser ----
    # `--ssd` + `--ssd2` are the two expert directories; map them to the engine's `--ssd-stripe D1,D2`.  An explicit
    # `--ssd-stripe` wins.  A lone `--ssd` has no single-drive meaning for this family, so say so instead of ignoring it.
    ssd_val = _cfg_str(cfg.get("ssd"))
    ssd2_val = _cfg_str(cfg.get("ssd2"))
    stripe_val = _cfg_str(cfg.get("ssd_stripe"))
    if stripe_val:
        argv += ["--ssd-stripe", stripe_val]
        override_val_flags.add("--ssd-stripe")
        if ssd_val or ssd2_val:
            _warn("--ssd/--ssd2 are ignored because --ssd-stripe is set explicitly.")
    elif ssd_val and ssd2_val:
        for lbl, val in (("--ssd", ssd_val), ("--ssd2", ssd2_val)):
            if not Path(val).is_dir():
                raise ValueError(
                    f"{lbl} {val!r} is not a directory: for Qwen4 / Flash-Next dual-SSD striping --ssd and --ssd2 must be "
                    "the two expert directories (each holding experts.bin or the matching GGUF shard files)."
                )
        argv += ["--ssd-stripe", f"{ssd_val},{ssd2_val}"]
        override_val_flags.add("--ssd-stripe")
    elif ssd_val or ssd2_val:
        given = "--ssd" if ssd_val else "--ssd2"
        _warn(f"{given} alone has no effect for Qwen4 / Flash-Next: experts stream from the pack (--pack). "
              "Pass both --ssd <dir1> --ssd2 <dir2> to stripe across two SSDs, or drop it.")
    # New happy-path flags the legacy Qwen4 / Flash-Next parser does not take: warn once and drop.
    for key in _LEGACY_UNSUPPORTED_KEYS:
        if not _cfg_present(cfg, key):
            continue
        flag = "--" + key.replace("_", "-")
        hint = _LEGACY_UNSUPPORTED_HINTS.get(flag, "")
        _warn(f"{flag} is not supported for {_FAMILY_LABELS['qwen4exp']}; ignoring it." + (f" {hint}" if hint else ""))
    if extra_list:
        argv.extend(_dedupe_extra_args(_strip_cli_flags(extra_list, override_val_flags, override_bool_flags)))
    return argv, ("sfnx" if is_split else "slenderengine")
