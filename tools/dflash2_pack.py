#!/usr/bin/env python3
"""Pack a DFlash2 drafter (safetensors) into the engine's DF2P runtime pack file.

Supports both Flash-Next (incoai/Qwen3.8-Flash-Next-DFlash2) and Qwen4-35B-A3B
(RadixArk/Qwen4-35B-A3B-Dflash2, including checkpoints that ship only model.safetensors
without a config.json).

Usage:
    python tools/dflash2_pack.py model.safetensors config.json out.pack [--q4_0] [--q4_0-selector] [--source LABEL] [--target-layers 1,10,19,28,37]
    python tools/dflash2_pack.py model.safetensors out.pack [--config config.json] [--q4_0] [--q4_0-selector] [--source LABEL] [--target-layers 1,10,19,28,37]
    python tools/dflash2_pack.py /path/to/model_dir out.pack [--config config.json] [--q4_0] [--q4_0-selector] [--source LABEL] [--target-layers 1,10,19,28,37]
    python tools/dflash2_pack.py --convert-selector in.pack out.pack      (a finished Q4_0 pack: its bf16 selector codebooks become Q4_0, nothing else changes)

Format (little endian): "DF2P", u32 version (1), u32 index_len, a text index (padded with spaces so the data starts on a 4096 multiple), then
the tensors, each 256-byte aligned at its offset (from the end of the index).  Index lines: "cfg <key> <value>", "t <name> <dtype> <rows>
<cols> <offset> <bytes>" (a matrix [out][in] is rows x cols; a vector or codebook row set is the leading dims folded into rows), "end".
dtypes: "q8_0" (ggml Q8_0 blocks, 34 bytes per 32 values, rows of the weight matrix [out][in] one after the other: what the engine's
multi-column MMVQ reads), "f32" (norms, the two conv base kernels), "q4_0" (--q4_0: ggml Q4_0 blocks, 18 bytes per 32 values, the matrices only; the engine tiles them like Q8_0, see gemm4_kernel in
src/kernels/cuda/dflash2.cu), "bf16" (the selector's two codebooks: only gathered rows are read; with --q4_0-selector they are "q4_0" rows in block order, not tiled).
The matrices' quantization matches ggml's quantize_row_q8_0 (d = amax / 127, q = round(x / d), d stored as fp16); the research harness
(tools/dflash2/q8test.py) measured no acceptance loss from it.
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors package: this runs on the person's PC, where neither is
    installed). The format is a little-endian u64 header length, a JSON header {name: {dtype, shape, data_offsets}}, then the raw data."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def resolve_name(self, name):
        if name in self.header:
            return name
        prefixed = "model." + name
        if prefixed in self.header:
            return prefixed
        raise KeyError(name)

    def has(self, name):
        return name in self.header or ("model." + name) in self.header

    def shape(self, name):
        return list(self.header[self.resolve_name(name)]["shape"])

    def raw(self, name):
        """-> (dtype string, shape, uint8 memmap of the tensor's bytes)"""
        info = self.header[self.resolve_name(name)]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,))

    def get_float32(self, name):
        """-> float32 ndarray (bf16 and f16 tensors are widened exactly)"""
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s" % (name, dtype))

    def get_bf16_bits(self, name):
        dtype, shape, data = self.raw(name)
        if dtype != "BF16":
            raise ValueError("%s: expected BF16, found %s" % (name, dtype))
        return np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()


def load_tensor(f, name):
    """-> float32 ndarray (bf16 tensors are widened exactly)"""
    return f.get_float32(name)


def raw_bf16(f, name):
    return np.ascontiguousarray(f.get_bf16_bits(name))


def quant_q8_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 blocks (fp16 d, 32 int8)"""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / 127.0
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    q = np.rint(b * inv[..., None]).astype(np.int8)       # round half to even; ggml uses roundf (ties are measure-zero for these weights)
    out = np.empty((rows, cols // 32, 34), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 ggml Q4_0 blocks (fp16 d, 16 bytes: value i in the low nibble of byte i, value i + 16 in the high
    nibble).  ggml's quantize_row_q4_0_ref: d = (the value of largest magnitude) / -8, q = min(15, int(x / d + 8.5)); the scale is stored as fp16, q uses the float d."""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def parse_target_layers(spec):
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("--target-layers must be a non-empty comma-separated list of integers")
    return [int(p) for p in parts]


def infer_config_from_safetensors(f, st_path, target_layers_override=None, say=print):
    """Derive DFlash2 geometry directly from safetensors header tensor shapes when config.json is absent.

    Returns a config dict compatible with pack(). Raises ValueError with an actionable message naming
    the missing config.json if required tensors are missing or target_layer_ids cannot be inferred.
    """
    missing_cfg = str(Path(st_path).resolve().parent / "config.json")
    layer_ids = set()
    for name in f.header:
        m = re.match(r"^(?:model\.)?layers\.(\d+)\.self_attn\.q_proj\.weight$", name)
        if m:
            layer_ids.add(int(m.group(1)))
    if not layer_ids:
        raise ValueError(
            f"config.json not found at '{missing_cfg}', and safetensors header lacks "
            "layers.<N>.self_attn.q_proj.weight tensors to infer geometry. "
            "Pass --config <path/to/config.json>."
        )
    num_hidden_layers = max(layer_ids) + 1
    if len(layer_ids) != num_hidden_layers:
        raise ValueError(
            f"config.json not found at '{missing_cfg}', and safetensors layer indices are non-contiguous: {sorted(layer_ids)}"
        )

    required = (
        "fc.weight",
        "norm.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.q_norm.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.attention_conv.base_kernel",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
    )
    absent = [n for n in required if not f.has(n)]
    if absent:
        raise ValueError(
            f"config.json not found at '{missing_cfg}', and safetensors is missing required tensor(s) "
            f"{', '.join(absent)} needed to infer geometry. Pass --config <path/to/config.json>."
        )

    fc_shape = f.shape("fc.weight")
    norm_shape = f.shape("norm.weight")
    q_proj_shape = f.shape("layers.0.self_attn.q_proj.weight")
    k_proj_shape = f.shape("layers.0.self_attn.k_proj.weight")
    q_norm_shape = f.shape("layers.0.self_attn.q_norm.weight")
    gate_shape = f.shape("layers.0.mlp.gate_proj.weight")
    conv_shape = f.shape("layers.0.attention_conv.base_kernel")
    sel_proj_shape = f.shape("candidate_selector.hidden_projection.weight")
    cb_shape = f.shape("candidate_selector.predecessor_codebook")

    hidden_size = int(norm_shape[0])
    head_dim = int(q_norm_shape[0])
    if head_dim <= 0 or q_proj_shape[0] % head_dim != 0 or k_proj_shape[0] % head_dim != 0:
        raise ValueError(
            f"config.json not found at '{missing_cfg}', and attention shapes are incompatible "
            f"(q_proj={q_proj_shape}, k_proj={k_proj_shape}, head_dim={head_dim}). Pass --config <path/to/config.json>."
        )
    if hidden_size <= 0 or fc_shape[0] != hidden_size or fc_shape[1] % hidden_size != 0:
        raise ValueError(
            f"config.json not found at '{missing_cfg}', and fc.weight shape {fc_shape} does not match "
            f"hidden_size={hidden_size}. Pass --config <path/to/config.json>."
        )

    num_attention_heads = int(q_proj_shape[0] // head_dim)
    num_key_value_heads = int(k_proj_shape[0] // head_dim)
    intermediate_size = int(gate_shape[0])
    n_taps = int(fc_shape[1] // hidden_size)
    conv_kernel_size = int(conv_shape[0]) if len(conv_shape) >= 2 else 2
    conv_group_size = int(conv_shape[1]) if len(conv_shape) >= 2 else int(conv_shape[0])
    selector_rank = int(sel_proj_shape[0])
    vocab_size = int(cb_shape[0])

    is_qwen4_35b = (hidden_size == 2048 and n_taps == 5 and vocab_size == 248320)
    taps = parse_target_layers(target_layers_override)

    if taps is not None:
        if len(taps) != n_taps:
            raise ValueError(
                f"--target-layers has {len(taps)} layer(s) ({taps}), but fc.weight expects {n_taps} taps "
                f"(fc.weight={fc_shape}, hidden_size={hidden_size})"
            )
    elif is_qwen4_35b:
        # Qwen4-35B-A3B has 40 layers (0..39); RadixArk/Qwen4-35B-A3B-Dflash2 taps 5 evenly spaced layers.
        taps = [1, 10, 19, 28, 37]
    else:
        raise ValueError(
            f"config.json not found at '{missing_cfg}', and target_layer_ids cannot be inferred automatically for "
            f"this checkpoint geometry (layers={num_hidden_layers}, hidden={hidden_size}, heads={num_attention_heads}, "
            f"kv_heads={num_key_value_heads}, head_dim={head_dim}, inter={intermediate_size}, n_taps={n_taps}, "
            f"vocab={vocab_size}). Provide --config <path/to/config.json> or --target-layers \"l0,l1,...\"."
        )

    cfg = {
        "num_hidden_layers": num_hidden_layers,
        "hidden_size": hidden_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "sliding_window": 2048,
        "rope_theta": 10000000.0 if is_qwen4_35b else 1000000.0,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "is_causal": bool(is_qwen4_35b),
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": conv_group_size,
            "conv_kernel_size": conv_kernel_size,
            "mask_token_id": 248070 if is_qwen4_35b else 0,
            "selector_rank": selector_rank,
            "selector_top_k": 16,
            "target_layer_ids": taps,
            "is_causal": bool(is_qwen4_35b),
        },
    }
    if is_qwen4_35b:
        cfg["source"] = "RadixArk/Qwen4-35B-A3B-Dflash2"
    say(
        "dflash2_pack: config.json not found at %s — derived geometry from safetensors header:\n"
        "  layers=%d hidden=%d heads=%d kv_heads=%d head_dim=%d inter=%d vocab=%d conv=(%d,%d) rank=%d\n"
        "  inferred: taps=%s causal=%s rope_theta=%g mask_token=%d (override with --config / --target-layers / --source)"
        % (
            missing_cfg, num_hidden_layers, hidden_size, num_attention_heads, num_key_value_heads,
            head_dim, intermediate_size, vocab_size, conv_kernel_size, conv_group_size, selector_rank,
            ",".join(str(x) for x in taps), cfg["is_causal"], cfg["rope_theta"],
            cfg["dflash_config"]["mask_token_id"],
        )
    )
    return cfg


def resolve_inputs(src_path, cfg_path=None):
    """Resolve a safetensors file or model directory into (st_path, cfg_path_or_None)."""
    p = Path(src_path)
    if p.is_dir():
        st = p / "model.safetensors"
        if not st.is_file():
            cands = sorted(p.glob("*.safetensors"))
            if len(cands) == 1:
                st = cands[0]
            else:
                raise FileNotFoundError(f"no model.safetensors found in directory '{src_path}'")
        if cfg_path is None:
            sib = p / "config.json"
            if sib.is_file():
                cfg_path = str(sib)
        return str(st), cfg_path
    if cfg_path is None:
        sib = p.parent / "config.json"
        if sib.is_file():
            cfg_path = str(sib)
    return str(p), cfg_path


def pack(st_path, cfg_path, out_path, say=print, q4=False, q4_selector=False,
         source=None, target_layers=None, causal=None, mask_token=None, dry_run=False):
    """Write the engine's runtime file for the drafter in `st_path` (+ optional config.json). Returns bytes written."""
    st_path, resolved_cfg = resolve_inputs(st_path, cfg_path)
    f = SafeTensors(st_path)
    if resolved_cfg is not None:
        if not os.path.isfile(resolved_cfg):
            raise FileNotFoundError(f"config file not found: {resolved_cfg}")
        with open(resolved_cfg, encoding="utf-8") as fh:
            cfg = json.load(fh)
        if "dflash_config" not in cfg or not isinstance(cfg["dflash_config"], dict):
            raise ValueError(f"{resolved_cfg}: missing 'dflash_config' object")
    else:
        cfg = infer_config_from_safetensors(f, st_path, target_layers_override=target_layers, say=say)

    dc = dict(cfg["dflash_config"])
    if target_layers is not None:
        taps_override = parse_target_layers(target_layers)
        fc_shape = f.shape("fc.weight")
        expected_taps = int(fc_shape[1] // cfg["hidden_size"])
        if len(taps_override) != expected_taps:
            raise ValueError(
                f"--target-layers has {len(taps_override)} layer(s) ({taps_override}), "
                f"but fc.weight expects {expected_taps} taps"
            )
        dc["target_layer_ids"] = taps_override
    if mask_token is not None:
        dc["mask_token_id"] = int(mask_token)
    if causal is not None:
        cfg = dict(cfg)
        cfg["is_causal"] = bool(causal)
        dc["is_causal"] = bool(causal)

    L = int(cfg["num_hidden_layers"])
    rope_theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta"))
    is_causal = bool(cfg.get("is_causal") or dc.get("is_causal"))
    if source:
        src_label = source
    elif cfg.get("source"):
        src_label = str(cfg["source"])
    elif cfg.get("_name_or_path"):
        src_label = str(cfg["_name_or_path"])
    elif int(cfg["hidden_size"]) == 2048 and is_causal:
        src_label = "RadixArk/Qwen4-35B-A3B-Dflash2"
    else:
        src_label = "incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744"

    meta = {
        "hidden": cfg["hidden_size"], "layers": L, "heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"], "inter": cfg["intermediate_size"], "window": cfg["sliding_window"], "rope_theta": rope_theta,
        "eps": cfg["rms_norm_eps"], "block": dc["block_size"], "conv_group": dc["conv_group_size"], "conv_kernel": dc["conv_kernel_size"],
        "mask_token": dc["mask_token_id"], "rank": dc["selector_rank"], "top_k": dc["selector_top_k"], "taps": dc["target_layer_ids"],
        "vocab": cfg["vocab_size"], "source": src_label,
    }
    if is_causal:
        meta["causal"] = "true"

    if dry_run:
        say("dry-run metadata: " + json.dumps(meta, sort_keys=True))
        return 0

    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    def mat(name, new=None):
        w = load_tensor(f, name)
        assert w.ndim == 2
        if q4:
            add(new or name, "q4_0", w.shape, quant_q4_0(w))
        else:
            add(new or name, "q8_0", w.shape, quant_q8_0(w))

    def vec(name, new=None):
        w = load_tensor(f, name)
        add(new or name, "f32", w.shape, np.ascontiguousarray(w, np.float32).tobytes())

    mat("fc.weight")
    vec("hidden_norm.weight")
    vec("norm.weight")
    for l in range(L):
        p = "layers.%d." % l
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj", "attention_conv.kernel_projection", "mlp_conv.kernel_projection"):
            mat(p + n + ".weight")
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            vec(p + n + ".weight")
        vec(p + "attention_conv.base_kernel")
        vec(p + "mlp_conv.base_kernel")
    mat("candidate_selector.hidden_projection.weight")
    for n in ("predecessor_codebook", "successor_codebook"):
        if q4_selector:   # --q4_0-selector: ggml Q4_0 rows in block order (NOT tiled): 8 blocks of 18 bytes a row of 256, the community GGUF's selector_* bytes
            w = load_tensor(f, "candidate_selector." + n)
            add("candidate_selector." + n, "q4_0", w.shape, quant_q4_0(w))
            continue
        a = raw_bf16(f, "candidate_selector." + n)
        add("candidate_selector." + n, "bf16", a.shape, a.tobytes())

    # offsets: relative to the end of the (padded) index; 256-byte aligned
    off = 0
    for t in tensors:
        off = (off + 255) & ~255
        t["offset"] = off
        off += t["bytes"]
    lines = []
    for k, v in meta.items():
        if k == "taps":
            v = ",".join(str(x) for x in v)
        lines.append("cfg %s %s" % (k, str(v).replace(" ", "_")))
    for t in tensors:
        sh = t["shape"] + [1] * (2 - len(t["shape"])) if len(t["shape"]) < 2 else t["shape"]
        lines.append("t %s %s %d %d %d %d" % (t["name"], t["dtype"], int(np.prod(sh[:-1])), sh[-1], t["offset"], t["bytes"]))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for t, b in zip(tensors, blobs):
            o.seek(base + t["offset"])
            o.write(b)
    say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), (base + off) / 1e6))
    return base + off


def convert_selector_q4(src_path, dst_path, say=print, rows_per_step=16384):
    """Rewrite a finished DF2P pack with the selector's two codebooks as Q4_0 rows: every other tensor's bytes are carried over unchanged, the two bf16 codebooks
    (tensors `candidate_selector.predecessor_codebook` / `successor_codebook`, [vocab x 256]) are widened exactly to float32 and quantized by quant_q4_0, which is
    ggml's quantize_row_q4_0_ref.  The result is byte-identical to `pack(..., q4=True, q4_selector=True)` from the same safetensors file (and the codebooks are the
    bytes of the community GGUF nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF, selector_predecessor / selector_successor).  Memory stays under ~300 MB: the codebooks go
    through `rows_per_step` rows at a time.  Returns the size written.  Needs only numpy, no network."""
    with open(src_path, "rb") as fh:
        if fh.read(4) != b"DF2P":
            raise ValueError("not a DF2P pack")
        version, index_len = struct.unpack("<II", fh.read(8))
        if version != 1:
            raise ValueError("unknown DF2P version %d" % version)
        index = fh.read(index_len).decode()
        base = 12 + index_len
        cfg_lines, tensors = [], []
        for line in index.split("\n"):
            w = line.split()
            if not w or w[0] == "end":
                continue
            if w[0] == "cfg":
                cfg_lines.append(line)
            elif w[0] == "t":
                tensors.append({"name": w[1], "dtype": w[2], "rows": int(w[3]), "cols": int(w[4]), "offset": int(w[5]), "bytes": int(w[6])})
        books = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
        for t in tensors:
            if t["name"] in books:
                if t["dtype"] != "bf16":
                    raise ValueError("%s is already %s" % (t["name"], t["dtype"]))
                if t["cols"] % 32:
                    raise ValueError("%s: %d columns" % (t["name"], t["cols"]))
        off = 0
        for t in tensors:
            if t["name"] in books:
                t["new_bytes"] = t["rows"] * (t["cols"] // 32) * 18
                t["new_dtype"] = "q4_0"
            else:
                t["new_bytes"], t["new_dtype"] = t["bytes"], t["dtype"]
            off = (off + 255) & ~255
            t["new_offset"] = off
            off += t["new_bytes"]
        lines = list(cfg_lines)
        for t in tensors:
            lines.append("t %s %s %d %d %d %d" % (t["name"], t["new_dtype"], t["rows"], t["cols"], t["new_offset"], t["new_bytes"]))
        lines.append("end")
        js = ("\n".join(lines) + "\n").encode()
        js += b" " * ((-(len(js) + 12)) % 4096)
        with open(dst_path, "wb") as out:
            out.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            new_base = out.tell()
            for t in tensors:
                out.seek(new_base + t["new_offset"])
                fh.seek(base + t["offset"])
                if t["name"] not in books:
                    left = t["bytes"]
                    while left:
                        block = fh.read(min(left, 1 << 24))
                        if not block:
                            raise ValueError("%s: the pack is shorter than its index" % t["name"])
                        out.write(block)
                        left -= len(block)
                    continue
                for r0 in range(0, t["rows"], rows_per_step):
                    n = min(rows_per_step, t["rows"] - r0)
                    raw = np.frombuffer(fh.read(n * t["cols"] * 2), dtype=np.uint16)
                    if raw.size != n * t["cols"]:
                        raise ValueError("%s: the pack is shorter than its index" % t["name"])
                    w = (raw.astype(np.uint32) << 16).view(np.float32).reshape(n, t["cols"])
                    out.write(quant_q4_0(w))
            out.seek(new_base + off)        # the last tensor ends the file (the pack writer's size is base + off too)
            out.truncate(new_base + off)
    say("wrote %s: %d tensors, %.1f MB" % (dst_path, len(tensors), (new_base + off) / 1e6))
    return new_base + off


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 3 and argv[0] == "--convert-selector":
        convert_selector_q4(argv[1], argv[2])
        return
    ap = argparse.ArgumentParser(
        description="Pack a DFlash2 drafter (.safetensors or directory) into a DF2P runtime pack.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("positional", nargs="+",
                    help="Either: <model.safetensors|dir> <out.pack>  OR  <model.safetensors> <config.json> <out.pack>")
    ap.add_argument("--config", default=None,
                    help="Local config.json path (optional if sibling config.json exists or Qwen4-35B-A3B geometry can be inferred)")
    ap.add_argument("--source", default=None,
                    help="Source label stored in DF2P metadata (e.g. RadixArk/Qwen4-35B-A3B-Dflash2)")
    ap.add_argument("--target-layers", default=None,
                    help="Comma-separated target layer IDs to tap (e.g. 1,10,19,28,37)")
    ap.add_argument("--mask-token", type=int, default=None,
                    help="Override dflash_config.mask_token_id")
    causal_grp = ap.add_mutually_exclusive_group()
    causal_grp.add_argument("--causal", dest="causal", action="store_true", default=None,
                            help="Mark drafter block attention as causal (Qwen4 block-input taps)")
    causal_grp.add_argument("--no-causal", dest="causal", action="store_false",
                            help="Mark drafter block attention as non-causal (Flash-Next output taps)")
    ap.add_argument("--q4_0", action="store_true",
                    help="Quantize drafter weight matrices to GGML Q4_0 (~380 MiB total VRAM)")
    ap.add_argument("--q4_0-selector", action="store_true",
                    help="Also quantize selector codebooks to GGML Q4_0 (implies --q4_0)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Parse headers/config and print resolved DF2P metadata without writing the pack")
    args = ap.parse_args(argv)

    pos = args.positional
    if len(pos) == 3:
        st_path, cfg_path, out_path = pos
        if args.config:
            cfg_path = args.config
    elif len(pos) == 2:
        st_path, out_path = pos
        cfg_path = args.config
    else:
        ap.error("expected 2 arguments (<model|dir> <out.pack>) or 3 arguments (<model> <config.json> <out.pack>)")

    try:
        pack(
            st_path,
            cfg_path,
            out_path,
            q4=args.q4_0 or args.q4_0_selector,
            q4_selector=args.q4_0_selector,
            source=args.source,
            target_layers=args.target_layers,
            causal=args.causal,
            mask_token=args.mask_token,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        sys.exit(f"dflash2_pack: error: {exc}")


if __name__ == "__main__":
    main()
