"""Discover local models, verify shards, and find companion files.

Supports GGUF files/directories, NemoChonk ``params.json`` snapshots, and native
``config.json`` + ``.safetensors`` checkpoints.  The retired ``qwen35moe``
architecture is ignored.
"""
from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

from . import probe

GIB = 1024 ** 3
MIB = 1024 ** 2

# ggml type id -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 40),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}

FILE_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "IQ3_XXS",
    22: "IQ1_S", 23: "IQ4_NL", 24: "IQ3_S", 25: "IQ2_S", 26: "IQ4_XS", 27: "IQ1_M",
    28: "BF16", 29: "Q4_0_4_4", 30: "Q4_0_4_8", 31: "Q4_0_8_8", 32: "TQ1_0", 33: "TQ2_0",
    34: "IQ4_NL_4_4", 35: "IQ4_NL_4_8", 36: "IQ4_NL_4_16", 37: "MXFP4_MOE", 38: "NVFP4",
}

_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.(?P<ext>gguf|safetensors)$", re.I)
_GGUF_ARCH_TO_FAMILY = {
    "qwen4exp": "qwen4exp",
    "inkling2": "inkling2",
    "minicpm5_moe": "minicpm5_moe",
    "gemma4": "gemma4",
}
_IGNORED_ARCHS = {"qwen35moe", "qwen36", "qwen3.6"}


class GgufError(RuntimeError):
    pass


def strip_quotes(path: str | os.PathLike[str]) -> str:
    """Strip whitespace and one or more matching/surrounding quote characters.

    Windows Explorer's "Copy as path" wraps the path in double quotes; pasted answer
    from PowerShell/chat sometimes brings matching single quotes too.  A stray outer
    quote is also removed so a half-copied path does not reach the engine.
    """
    text = str(path).strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if text.startswith(("'", '"')):
        text = text[1:].strip()
    if text.endswith(("'", '"')):
        text = text[:-1].strip()
    return text


def validate_local_path(
    path: str | os.PathLike[str], *, must_exist: bool = False
) -> tuple[Path | None, str]:
    """Return ``(path, error)`` after quote stripping and env/user expansion."""
    text = strip_quotes(path)
    if not text:
        return None, "path is empty"
    expanded = os.path.expandvars(os.path.expanduser(text))
    p = Path(expanded)
    if not p.is_absolute():
        p = Path.cwd() / p
    try:
        p = p.resolve() if p.exists() else p.absolute()
    except OSError:
        p = p.absolute()
    if must_exist and not p.exists():
        return None, f"path does not exist: {p}"
    return p, ""


def _read_u32(f, endian: str) -> int:
    b = f.read(4)
    if len(b) != 4:
        raise GgufError("truncated GGUF")
    return struct.unpack(endian + "I", b)[0]


def _read_u64(f, endian: str) -> int:
    b = f.read(8)
    if len(b) != 8:
        raise GgufError("truncated GGUF")
    return struct.unpack(endian + "Q", b)[0]


def _read_str(f, endian: str) -> str:
    n = _read_u64(f, endian)
    if n > 256 * 1024 * 1024:
        raise GgufError("GGUF string is unreasonably large")
    b = f.read(n)
    if len(b) != n:
        raise GgufError("truncated GGUF")
    return b.decode("utf-8", errors="replace")


def _read_value(f, endian: str, vtype: int, *, skip_arrays: bool = False):
    if vtype == 0:
        b = f.read(1)
        return b[0] if b else 0
    if vtype == 1:
        return struct.unpack("b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack(endian + "H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack(endian + "h", f.read(2))[0]
    if vtype == 4:
        return _read_u32(f, endian)
    if vtype == 5:
        return struct.unpack(endian + "i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack(endian + "f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("?", f.read(1))[0]
    if vtype == 8:
        return _read_str(f, endian)
    if vtype == 9:
        elem_type = _read_u32(f, endian)
        count = _read_u64(f, endian)
        if skip_arrays:
            # Consume what is needed to stay aligned; the value itself is a marker.
            for _ in range(count):
                _read_value(f, endian, elem_type, skip_arrays=True)
            return f"<array {count}>"
        if count > 1_000_000:
            for _ in range(count):
                _read_value(f, endian, elem_type, skip_arrays=True)
            return f"<array {count}>"
        return [_read_value(f, endian, elem_type) for _ in range(count)]
    if vtype == 10:
        return _read_u64(f, endian)
    if vtype == 11:
        return struct.unpack(endian + "q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack(endian + "d", f.read(8))[0]
    raise GgufError(f"unknown GGUF metadata type {vtype}")


def read_gguf(path: str | os.PathLike[str], *, read_tensors: bool = True) -> dict:
    """Read GGUF metadata and tensor shapes/types without reading tensor payloads."""
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise GgufError(f"{p}: not a GGUF file (bad magic)")
        version = _read_u32(f, "<")
        if version not in (2, 3):
            # v1 had a different header; modern models are v2/v3.  Try little-endian v2/v3.
            raise GgufError(f"{p}: unsupported GGUF version {version}")
        endian = "<" if version < 3 else "<"  # GGUF v3 is little-endian on all supported hosts
        tensor_count = _read_u64(f, endian)
        kv_count = _read_u64(f, endian)
        if tensor_count > 10_000_000 or kv_count > 10_000_000:
            raise GgufError(f"{p}: implausible GGUF counts")
        meta: dict = {}
        for _ in range(kv_count):
            key = _read_str(f, endian)
            vtype = _read_u32(f, endian)
            skip = key.startswith("tokenizer.ggml.")
            meta[key] = _read_value(f, endian, vtype, skip_arrays=skip)
        tensors: list[dict] = []
        if read_tensors:
            for _ in range(tensor_count):
                name = _read_str(f, endian)
                n_dims = _read_u32(f, endian)
                dims = [_read_u64(f, endian) for _ in range(n_dims)]
                ttype = _read_u32(f, endian)
                offset = _read_u64(f, endian)
                elements = 1
                for d in dims:
                    elements *= int(d)
                info = GGML_TYPES.get(int(ttype), (f"type{ttype}", 0, 0))
                block, tbytes = info[1], info[2]
                data_bytes = (elements // block) * tbytes if block else 0
                tensors.append(
                    {
                        "name": name,
                        "dims": dims,
                        "elements": elements,
                        "type_id": int(ttype),
                        "type": info[0],
                        "offset": offset,
                        "bytes": data_bytes,
                    }
                )
        return {"path": p, "version": version, "metadata": meta, "tensors": tensors, "file_size": p.stat().st_size}


def _num(meta: dict, *keys: str, default=None):
    for key in keys:
        if key in meta:
            value = meta[key]
            if isinstance(value, (int, float, bool)):
                return value
            if isinstance(value, str):
                try:
                    return int(value)
                except ValueError:
                    try:
                        return float(value)
                    except ValueError:
                        pass
    return default


def _text(meta: dict, *keys: str, default: str = "") -> str:
    for key in keys:
        value = meta.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)):
            return str(value)
    return default


def _shards_for(path: Path) -> list[Path]:
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    total = int(m.group("total"))
    ext = m.group("ext")
    prefix = m.group("prefix")
    out: list[Path] = []
    for i in range(1, total + 1):
        out.append(path.parent / f"{prefix}-{i:05d}-of-{total:05d}.{ext}")
    return out


def _check_shards(path: Path) -> tuple[list[Path], list[str]]:
    shards = _shards_for(path)
    problems: list[str] = []
    for i, shard in enumerate(shards, 1):
        if not shard.is_file():
            problems.append(f"missing shard {i}/{len(shards)}: {shard.name}")
            continue
        try:
            size = shard.stat().st_size
        except OSError:
            problems.append(f"cannot stat shard: {shard}")
            continue
        if size == 0:
            problems.append(f"zero-byte shard: {shard.name}")
            continue
        if not _header_ok(shard):
            problems.append(f"truncated/corrupt shard header: {shard.name}")
    return shards, problems


def _header_ok(path: Path) -> bool:
    try:
        if path.suffix.lower() == ".gguf":
            with open(path, "rb") as fh:
                return fh.read(4) == b"GGUF"
        if path.suffix.lower() == ".safetensors":
            with open(path, "rb") as fh:
                head = fh.read(8)
                if len(head) != 8:
                    return False
                n = struct.unpack("<Q", head)[0]
                if n == 0 or n > 200 * 1024 * 1024 or n > path.stat().st_size - 8:
                    return False
                raw = fh.read(min(n, 1024 * 1024))
                return raw.startswith(b"{")
    except OSError:
        return False
    return False


def read_safetensors_header(path: str | os.PathLike[str]) -> dict:
    p = Path(path)
    with open(p, "rb") as fh:
        head = fh.read(8)
        if len(head) != 8:
            raise GgufError(f"{p}: truncated safetensors header")
        n = struct.unpack("<Q", head)[0]
        if n == 0 or n > 200 * 1024 * 1024 or n > p.stat().st_size - 8:
            raise GgufError(f"{p}: invalid safetensors header length")
        raw = fh.read(n)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise GgufError(f"{p}: invalid safetensors header JSON") from exc
    if not isinstance(doc, dict):
        raise GgufError(f"{p}: safetensors header is not an object")
    return {k: v for k, v in doc.items() if k != "__metadata__" and isinstance(v, dict)}


def _safetensors_dir_headers(directory: Path) -> tuple[dict[str, dict], list[str]]:
    tensors: dict[str, dict] = {}
    problems: list[str] = []
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        return tensors, problems
    index = directory / "consolidated.safetensors.index.json"
    if index.is_file():
        try:
            doc = json.loads(index.read_text(encoding="utf-8"))
            weight_map = doc.get("weight_map", {}) if isinstance(doc, dict) else {}
            named = {str(v) for v in (weight_map or {}).values()}
            for name in sorted(named):
                if not (directory / name).is_file():
                    problems.append(f"missing safetensors shard named by index: {name}")
        except (OSError, ValueError):
            problems.append("cannot read consolidated.safetensors.index.json")
    for f in files:
        if f.stat().st_size == 0:
            problems.append(f"zero-byte safetensors shard: {f.name}")
            continue
        try:
            header = read_safetensors_header(f)
        except (GgufError, OSError) as exc:
            problems.append(str(exc))
            continue
        for name, info in header.items():
            shape = info.get("shape") or []
            offsets = info.get("data_offsets") or [0, 0]
            elements = 1
            for d in shape:
                try:
                    elements *= int(d)
                except (TypeError, ValueError):
                    elements = 0
            tensors[name] = {
                "name": name,
                "dims": shape,
                "elements": elements,
                "dtype": info.get("dtype", ""),
                "bytes": max(0, int(offsets[1]) - int(offsets[0])) if len(offsets) >= 2 else 0,
                "shard": f.name,
            }
    return tensors, problems


def _companions(model_path: Path, model_dir: Path, shards: list[Path], *, embedded_tokenizer: bool = False,
                embedded_mtp: bool = False, metadata: dict | None = None) -> dict:
    dirs: list[Path] = []
    for candidate in (model_dir, model_dir.parent):
        if candidate.is_dir() and candidate not in dirs:
            dirs.append(candidate)
    excluded = {p.resolve() for p in shards}
    try:
        excluded.add(model_path.resolve())
    except OSError:
        excluded.add(model_path)
    drafters: list[str] = []
    vision: list[str] = []
    engram: list[str] = []
    tokenizer: list[str] = []
    model_bits = {model_path.stem.lower(), model_dir.name.lower()}
    for directory in dirs:
        try:
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                resolved = entry.resolve()
            except OSError:
                resolved = entry
            if resolved in excluded:
                continue
            name = entry.name.lower()
            if not (entry.is_file() or entry.is_dir()):
                continue
            # Skip huge pile-of-shards directories unless they look relevant.
            if entry.is_dir() and not any(token in name for token in ("dflash", "dspark", "mtp", "assistant", "draft",
                                                                      "mmproj", "engram", "ple", "tokenizer")):
                continue
            if any(token in name for token in ("dflash2", "dspark", "mtp", "assistant", "draft")):
                if entry.is_file():
                    drafters.append(str(entry))
                elif (entry / "config.json").is_file() or list(entry.glob("*.safetensors")):
                    drafters.append(str(entry))
            if "mmproj" in name and entry.is_file() and name.endswith(".gguf"):
                vision.append(str(entry))
            if ("engram" in name or re.search(r"(^|[^a-z])ple([^a-z]|$)", name)) and entry.is_file() and name.endswith(".gguf"):
                engram.append(str(entry))
            if entry.is_file() and name in ("tekken.json", "tokenizer.json", "tokenizer_config.json"):
                tokenizer.append(str(entry))
            elif entry.is_dir() and name == "tokenizer":
                tokenizer.append(str(entry))
            if embedded_tokenizer and metadata is not None and entry.name.lower() in ("tekken.json", "tokenizer.json"):
                tokenizer.append(str(entry))
    if embedded_tokenizer and str(model_path) not in tokenizer:
        tokenizer.append(f"embedded in {model_path.name}")
    if embedded_mtp:
        drafters.append(f"embedded MTP block(s) in {model_path.name}")
    # de-duplicate, preserving order
    def uniq(items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            if item not in out:
                out.append(item)
        return out

    return {
        "drafter": uniq(drafters),
        "vision": uniq(vision),
        "engram_ple": uniq(engram),
        "tokenizer": uniq(tokenizer),
        "embedded_tokenizer": bool(embedded_tokenizer),
        "embedded_mtp": bool(embedded_mtp),
    }


def _setup_key(family: str, block_count: int, name: str) -> str:
    if family == "qwen4exp":
        if block_count >= 44 or "flash" in name.lower():
            return "flashnext"
        return "qwen4"
    return family


def _quant_from_tensors(tensors: list[dict]) -> str:
    counts: dict[str, int] = {}
    for t in tensors:
        counts[t.get("type", "")] = counts.get(t.get("type", ""), 0) + int(t.get("bytes", 0))
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: kv[1])[0]


def inspect_gguf_model(path: Path) -> dict | None:
    try:
        doc = read_gguf(path)
    except (GgufError, OSError):
        return None
    meta = doc["metadata"]
    arch = str(meta.get("general.architecture", ""))
    if arch.lower() in _IGNORED_ARCHS:
        return None
    # Only the five active families are model candidates.  This also keeps vision
    # projectors (arch "clip") and unrelated tool/model GGUFs out of the picker.
    if arch.lower() not in _GGUF_ARCH_TO_FAMILY:
        return None
    # LoRA adapter GGUFs reuse the base architecture name but are not runnable models.
    if doc["tensors"] and all("lora" in str(t.get("name", "")).lower() for t in doc["tensors"]):
        return None
    family = _GGUF_ARCH_TO_FAMILY[arch.lower()]
    name = str(meta.get("general.name") or path.stem)
    blocks = int(_num(meta, f"{arch}.block_count", "block_count", default=0) or 0)
    ctx = int(_num(meta, f"{arch}.context_length", "context_length", default=0) or 0)
    file_type = _num(meta, "general.file_type", default=None)
    quant = _text(meta, f"{arch}.quantization_version", default="")
    if not quant and isinstance(file_type, (int, float)):
        quant = FILE_TYPES.get(int(file_type), f"file_type_{int(file_type)}")
    if not quant:
        quant = _quant_from_tensors(doc["tensors"])
    shards, problems = _check_shards(path)
    # Metadata lives in shard 1; tensor infos live in every shard.  Combine them so
    # the estimator can price dense weights and experts across a split GGUF.
    all_tensors = list(doc["tensors"])
    for shard in shards:
        try:
            if shard.resolve() != path.resolve() and shard.is_file():
                all_tensors.extend(read_gguf(shard)["tensors"])
        except (GgufError, OSError):
            pass
    doc["tensors"] = all_tensors
    size = sum(s.stat().st_size for s in shards if s.is_file())
    companions = _companions(
        path,
        path.parent,
        shards,
        embedded_tokenizer="tokenizer.ggml.tokens" in meta,
        embedded_mtp=any("nextn" in str(k).lower() or "mtp" in str(k).lower() for k in meta),
        metadata=meta,
    )
    return {
        "path": str(path),
        "family": family,
        "arch": arch,
        "name": name,
        "setup_key": _setup_key(family, blocks, name),
        "kind": "gguf",
        "size_bytes": size,
        "shard_count": len(shards),
        "shards": [str(s) for s in shards],
        "context_length": ctx,
        "block_count": blocks,
        "quant": quant,
        "complete": not problems,
        "problems": problems,
        "companions": companions,
        "metadata": meta,
        "tensors": doc["tensors"],
        "source": "local",
    }


def inspect_nemochonk_dir(directory: Path) -> dict | None:
    params_file = directory / "params.json"
    if not params_file.is_file():
        return None
    try:
        params = json.loads(params_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(params, dict):
        return None
    if "hybrid_layer_pattern" not in params and "gdp" not in params:
        return None
    pattern = str(params.get("hybrid_layer_pattern") or "")
    blocks = len(pattern) if pattern else int(params.get("n_layers", 0) or 0)
    ctx = int(params.get("max_position_embeddings", 0) or 0)
    moe = params.get("moe") if isinstance(params.get("moe"), dict) else {}
    quant = str(moe.get("experts_fake_quant") or "MXFP4").upper()
    shards = sorted(directory.glob("*.safetensors"))
    problems: list[str] = []
    if not shards:
        problems.append("no .safetensors shards found")
    for shard in shards:
        if shard.stat().st_size == 0:
            problems.append(f"zero-byte shard: {shard.name}")
        elif not _header_ok(shard):
            problems.append(f"truncated/corrupt shard header: {shard.name}")
    index = directory / "consolidated.safetensors.index.json"
    if index.is_file():
        try:
            doc = json.loads(index.read_text(encoding="utf-8"))
            named = {str(v) for v in (doc.get("weight_map", {}) or {}).values()}
            for name in sorted(named):
                if not (directory / name).is_file():
                    problems.append(f"missing shard named by index: {name}")
        except (OSError, ValueError):
            problems.append("cannot read consolidated.safetensors.index.json")
    if not (directory / "tekken.json").is_file():
        problems.append("tekken.json missing")
    bank = directory / "nc_experts.bank"
    companions = _companions(
        directory / "params.json",
        directory,
        shards,
        embedded_tokenizer=(directory / "tekken.json").is_file(),
        embedded_mtp=bool(params.get("mtp")),
        metadata=params,
    )
    return {
        "path": str(directory),
        "family": "nemochonk",
        "arch": "nemochonk",
        "name": directory.name,
        "setup_key": "nemochonk",
        "kind": "native_params",
        "size_bytes": sum(s.stat().st_size for s in shards if s.is_file()),
        "shard_count": len(shards),
        "shards": [str(s) for s in shards],
        "context_length": ctx,
        "block_count": blocks,
        "quant": quant,
        "complete": not problems,
        "problems": problems,
        "companions": companions,
        "bank": str(bank) if bank.is_file() else "",
        "params": params,
        "source": "local",
    }


def inspect_native_dir(directory: Path) -> dict | None:
    config_file = directory / "config.json"
    if not config_file.is_file():
        return None
    try:
        cfg = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        return None
    text = " ".join(str(cfg.get(k, "")) for k in ("model_type", "architectures", "model_name", "name")).lower()
    if "inkling" in text or "ink2" in text:
        family = "inkling2"
    elif "gemma" in text or "gemma" in directory.name.lower():
        family = "gemma4"
    elif "minicpm" in text or "minicpm" in directory.name.lower():
        family = "minicpm5_moe"
    elif "qwen" in text or "qwen" in directory.name.lower():
        family = "qwen4exp"
    elif "nemochonk" in text or "mistral" in text:
        family = "nemochonk"
    else:
        family = "unknown_native"
    blocks = int(cfg.get("num_hidden_layers") or cfg.get("n_layers") or 0)
    ctx = int(cfg.get("max_position_embeddings") or cfg.get("max_context") or 0)
    tensors, problems = _safetensors_dir_headers(directory)
    companions = _companions(
        config_file,
        directory,
        shards,
        embedded_tokenizer=False,
        embedded_mtp=False,
        metadata=cfg,
    )
    return {
        "path": str(directory),
        "family": family,
        "arch": str(cfg.get("model_type") or family),
        "name": str(cfg.get("model_name") or cfg.get("_name_or_path") or directory.name).split("/")[-1],
        "setup_key": _setup_key(family, blocks, directory.name),
        "kind": "native_config",
        "size_bytes": sum(s.stat().st_size for s in shards if s.is_file()),
        "shard_count": len(shards),
        "shards": [str(s) for s in shards],
        "context_length": ctx,
        "block_count": blocks,
        "quant": "NVFP4" if "inkling" in text else "",
        "complete": not problems,
        "problems": problems,
        "companions": companions,
        "config": cfg,
        "tensors": tensors,
        "source": "local",
    }


def scan_model_path(path: str | os.PathLike[str], *, source: str = "local") -> dict | None:
    """Inspect one model path (GGUF, NemoChonk dir, or native checkpoint dir)."""
    p, err = validate_local_path(path, must_exist=True)
    if p is None:
        return None
    if p.is_file() and p.suffix.lower() == ".gguf":
        item = inspect_gguf_model(p)
        if item:
            item["source"] = source
        return item
    if p.is_dir():
        item = inspect_nemochonk_dir(p) or inspect_native_dir(p)
        if item:
            item["source"] = source
        return item
    return None


def _scan_directory(directory: Path, *, source: str = "local") -> list[dict]:
    results: list[dict] = []
    if not directory.is_dir():
        return results
    # Directories that are complete model checkpoints.
    for entry in sorted(directory.iterdir()):
        if entry.is_dir():
            item = inspect_nemochonk_dir(entry) or inspect_native_dir(entry)
            if item:
                item["source"] = source
                results.append(item)
    # GGUF files, grouped by split prefix so only shard 1 is listed.
    groups: dict[str, list[Path]] = {}
    for f in sorted(directory.glob("*.gguf")):
        m = _SHARD_RE.match(f.name)
        key = f"{m.group('prefix')}|{m.group('ext')}" if m else f.name
        groups.setdefault(key, []).append(f)
    for _key, files in groups.items():
        m = _SHARD_RE.match(files[0].name)
        if m and m.group("ext").lower() == "gguf":
            total = int(m.group("total"))
            shard1 = directory / f"{m.group('prefix')}-00001-of-{total:05d}.gguf"
            if not shard1.is_file():
                problems = [f"missing shard 1/{total}: {shard1.name}"]
                results.append(
                    {
                        "path": str(shard1),
                        "family": "unknown",
                        "arch": "",
                        "name": m.group("prefix"),
                        "setup_key": "",
                        "kind": "gguf",
                        "size_bytes": sum(s.stat().st_size for s in files),
                        "shard_count": len(files),
                        "shards": [str(s) for s in files],
                        "context_length": 0,
                        "block_count": 0,
                        "quant": "",
                        "complete": False,
                        "problems": problems,
                        "companions": {"drafter": [], "vision": [], "engram_ple": [], "tokenizer": [],
                                       "embedded_tokenizer": False, "embedded_mtp": False},
                        "source": source,
                    }
                )
                continue
            item = inspect_gguf_model(shard1)
        else:
            item = inspect_gguf_model(files[0])
        if item:
            item["source"] = source
            results.append(item)
    return results


def hf_cache_root() -> Path:
    hub = os.environ.get("HF_HUB_CACHE")
    if hub:
        return Path(hub)
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def scan_hf_cache(hub: str | os.PathLike[str] | None = None) -> list[dict]:
    root = Path(hub) if hub else hf_cache_root()
    results: list[dict] = []
    if not root.is_dir():
        return results
    for repo in sorted(root.glob("models--*")):
        snapshots = repo / "snapshots"
        if not snapshots.is_dir():
            continue
        for snapshot in sorted(p for p in snapshots.iterdir() if p.is_dir()):
            for item in _scan_directory(snapshot, source=f"hf_cache:{repo.name}"):
                results.append(item)
    return results


def scan_models(
    roots: list[str | os.PathLike[str]] | None = None,
    *,
    include_hf_cache: bool = True,
    extra_roots: list[str | os.PathLike[str]] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> list[dict]:
    """Discover models from given roots, ./models, the HF cache, and optional extra drives."""
    repo = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    dirs: list[Path] = []
    for item in roots or []:
        p, _err = validate_local_path(item)
        if p is not None:
            dirs.append(p)
    if not roots:
        dirs.append(repo / "models")
    for item in extra_roots or []:
        p, _err = validate_local_path(item)
        if p is not None:
            dirs.append(p)
    results: list[dict] = []
    seen: set[str] = set()
    for d in dirs:
        if d.is_file():
            item = scan_model_path(d)
            if item and item["path"] not in seen:
                seen.add(item["path"])
                results.append(item)
            continue
        for item in _scan_directory(d):
            if item["path"] not in seen:
                seen.add(item["path"])
                results.append(item)
    if include_hf_cache:
        for item in scan_hf_cache():
            if item["path"] not in seen:
                seen.add(item["path"])
                results.append(item)
    return results


def discover_models(*args, **kwargs) -> list[dict]:
    return scan_models(*args, **kwargs)


def model_fit_candidates(models: list[dict], vram_gib: float, ram_gib: float) -> list[dict]:
    """Attach a rough fit field for the Welcome screen without importing the estimator UI."""
    out: list[dict] = []
    for m in models:
        copy = dict(m)
        if vram_gib <= 0:
            copy["fit"] = "unknown"
        elif m.get("family") == "nemochonk":
            copy["fit"] = "streams from SSD; 12 GB + 32 GB RAM" if vram_gib >= 10 and ram_gib >= 28 else "needs more RAM"
        elif m.get("size_bytes", 0) / GIB <= vram_gib * 0.75:
            copy["fit"] = "fits in VRAM"
        elif m.get("size_bytes", 0) / GIB <= vram_gib + ram_gib * 0.6:
            copy["fit"] = "fits with RAM/SSD help"
        else:
            copy["fit"] = "too large for this PC"
        out.append(copy)
    return out
