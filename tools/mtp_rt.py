"""tools/mtp_rt.py - build the MTP draft layer's runtime files from an MTP GGUF.

    python tools/mtp_rt.py --gguf <path/to/mtp.gguf> --out <rt_dir> [--experts-fmt auto|q8_0|q4_0|q2_0]

Supports BOTH:
  * Standard llama.cpp `--mtp` standalone GGUFs (e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `blk.<bid>.*` tensors,
    norms already 1+w, merged `nextn.eh_proj` and `hc_*_down_inject` split automatically).
  * Legacy `tools/mtp_pack.py` GGUFs (`mtp.*` tensors, raw GemmaRMSNorm w -> 1+w).

Reads H, FF, NE, HC, LR, NH, NKV, HD dynamically from the GGUF metadata and tensor shapes (no hardcoded geometry).

Writes
  experts.bin   NE routed experts:
                  - native format (`q8_0`, `q4_0`, or passthrough): raw GGUF blocks [gate | up | down] per expert,
                    paired with `experts.fmt` ("q8_0" or "native <gu_type> <d_type>").
                  - legacy planar `q2_0` (2560/640 only, no `experts.fmt`): interleaved gate/up codes, down codes,
                    gate/up fp16 scales, down fp16 scales.
  dense.bin     every other tensor: large projections as Q8_0 (raw passthrough when source is Q8_0, else ggml
                reference rounding); hyper-connection and router weights as BF16; RMSNorm weights as F32 (1+w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile, TensorInfo  # noqa: E402

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_BF16 = 30
GGML_Q2_0 = 42

Q8_NAMES = {
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
}


# ------------------------------------------------------------------ quant / dequant helpers
def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 (uint16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    bf = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    if np.any(is_nan):
        bf = np.where(is_nan, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf)
    return bf


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32, copy=False)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q4_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q4_0_ref: 32-value blocks, fp16 d = signed_max / -8, packed 4-bit nibbles."""
    b = x.reshape(-1, 32).astype(np.float32, copy=False)
    idx = np.abs(b).argmax(axis=1)
    mx = b[np.arange(b.shape[0]), idx][:, None]
    d = mx / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.trunc(b * inv + 8.5), 0, 15).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequant_bytes_to_f32(type_id: int, raw: bytes, n_elems: int) -> np.ndarray:
    """Dequantize a contiguous tensor/slice of `type_id` into float32[n_elems]."""
    if type_id == GGML_F32:
        return np.frombuffer(raw, dtype="<f4", count=n_elems).copy()
    if type_id == GGML_F16:
        return np.frombuffer(raw, dtype="<f2", count=n_elems).astype(np.float32)
    if type_id == GGML_BF16:
        u16 = np.frombuffer(raw, dtype="<u2", count=n_elems)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if type_id == GGML_Q8_0:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        return (b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(-1)[:n_elems]
    if type_id == GGML_Q4_0:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:]
        q = np.concatenate([qs & 15, qs >> 4], axis=1).astype(np.float32)
        return ((q - 8.0) * d).reshape(-1)[:n_elems]
    if type_id == GGML_Q2_0:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = b[:, :2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
        return ((codes - 1.0) * d).reshape(-1)[:n_elems]
    try:
        try:
            from gguf import GGMLQuantizationType as Q, quants
        except ImportError:
            from _paths import add_gguf_py
            add_gguf_py()
            from gguf import GGMLQuantizationType as Q, quants
        qtype = Q(type_id)
        return quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qtype).astype(np.float32, copy=False).reshape(-1)[:n_elems]
    except Exception as exc:
        raise ValueError(f"unsupported ggml type_id {type_id} for float32 dequantization") from exc


def row_bytes_of(type_name: str, cols: int) -> int:
    geom = BLOCK_GEOMETRY.get(type_name)
    if geom is None:
        raise ValueError(f"unknown block geometry for tensor type {type_name!r}")
    blk_elems, blk_bytes = geom
    if cols % blk_elems != 0:
        raise ValueError(f"row width {cols} is not a multiple of block size {blk_elems} for {type_name}")
    return (cols // blk_elems) * blk_bytes


def read_tensor_bytes(fh, data_start: int, t: TensorInfo) -> bytes:
    nbytes = t.expected_bytes()
    if nbytes is None:
        raise ValueError(f"cannot compute byte size for {t.name} ({t.type_name}, shape={t.shape})")
    fh.seek(data_start + t.offset)
    buf = fh.read(nbytes)
    if len(buf) != nbytes:
        raise ValueError(f"short read for {t.name}: got {len(buf)} of {nbytes} bytes")
    return buf


def read_slice_bytes(fh, data_start: int, t: TensorInfo, byte_off: int, nbytes: int) -> bytes:
    fh.seek(data_start + t.offset + byte_off)
    buf = fh.read(nbytes)
    if len(buf) != nbytes:
        raise ValueError(f"short read for {t.name}[+{byte_off}]: got {len(buf)} of {nbytes} bytes")
    return buf


def blob_of_planar_q2_0(gate_raw: bytes, up_raw: bytes, down_raw: bytes, H: int, FF: int) -> bytes:
    """Legacy planar Q2_0 blob: interleaved gate/up codes, down codes, gate/up fp16 scales, down fp16 scales."""
    gb = np.frombuffer(gate_raw, dtype=np.uint8).reshape(FF, H // 64, 18)
    ub = np.frombuffer(up_raw, dtype=np.uint8).reshape(FF, H // 64, 18)
    inter = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
    inter[0::2] = gb
    inter[1::2] = ub
    dnb = np.frombuffer(down_raw, dtype=np.uint8).reshape(H, FF // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    expected = 3 * (H * FF * 18 // 64)
    assert len(out) == expected, (len(out), expected)
    return out


# ------------------------------------------------------------------ tensor format detection & conversion
def resolve_gguf_shards(path: Path) -> list[Path]:
    """Return all shards for a split GGUF (`*-NNNNN-of-MMMMM.gguf`), or `[path]` for a single file."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        return [path]
    prefix, no_s, total_s = m.group(1), m.group(2), m.group(3)
    no, total = int(no_s), int(total_s)
    if total < 1 or no < 1 or no > total:
        return [path]
    shards = [path.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
    if all(s.is_file() for s in shards):
        return shards
    return [path]


def detect_mtp_bid(tens: dict[str, TensorInfo]) -> int | None:
    """Return the block index `bid` for a llama.cpp `blk.<bid>.nextn.*` MTP GGUF, or None for legacy `mtp.*`."""
    for suffix in ("eh_proj", "enorm"):
        for name in tens:
            m = re.match(rf"^blk\.(\d+)\.nextn\.{suffix}\.weight$", name)
            if m:
                return int(m.group(1))
    return None


def meta_int(md: dict, arch: str, suffix: str) -> int | None:
    v = md.get(f"{arch}.{suffix}")
    if isinstance(v, list):
        v = v[-1] if v else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    iv = int(v)
    return iv if iv > 0 else None


def convert_to_f32(t: TensorInfo, raw: bytes, add_one: bool) -> tuple[bytes, str, int, int]:
    arr = dequant_bytes_to_f32(t.type_id, raw, t.elements)
    if add_one:
        arr = arr + np.float32(1.0)
    arr = np.ascontiguousarray(arr, dtype="<f4")
    return arr.tobytes(), "f32", 1, arr.size


def convert_to_bf16(t: TensorInfo, raw: bytes, rows: int, cols: int) -> tuple[bytes, str, int, int]:
    if len(t.shape) == 2:
        assert t.shape == [cols, rows], (t.name, t.shape, [cols, rows])
    else:
        assert t.elements == rows * cols, (t.name, t.shape, rows, cols)
    if t.type_id == GGML_BF16:
        assert len(raw) == rows * cols * 2, (t.name, len(raw), rows, cols)
        return raw, "bf16", rows, cols
    f32 = dequant_bytes_to_f32(t.type_id, raw, rows * cols)
    bf = f32_to_bf16(f32)
    return bf.tobytes(), "bf16", rows, cols


def convert_to_q8_0(t: TensorInfo, raw: bytes, rows: int, cols: int) -> tuple[bytes, str, int, int]:
    if len(t.shape) == 2:
        assert t.shape == [cols, rows], (t.name, t.shape, [cols, rows])
    else:
        assert t.elements == rows * cols, (t.name, t.shape, rows, cols)
    if t.type_id == GGML_Q8_0:
        expected = rows * (cols // 32) * 34
        assert len(raw) == expected, (t.name, len(raw), expected)
        return raw, "q8_0", rows, cols
    f32 = dequant_bytes_to_f32(t.type_id, raw, rows * cols).reshape(rows, cols)
    return q8_0(f32), "q8_0", rows, cols


def convert_expert_proj(src_type_id: int, raw: bytes, rows: int, cols: int, target_fmt: str) -> bytes:
    """Convert one expert projection (rows x cols) to target_fmt ('q8_0', 'q4_0', or 'passthrough')."""
    if target_fmt == "passthrough":
        return raw
    if target_fmt == "q8_0":
        if src_type_id == GGML_Q8_0:
            return raw
        f32 = dequant_bytes_to_f32(src_type_id, raw, rows * cols).reshape(rows, cols)
        return q8_0(f32)
    if target_fmt == "q4_0":
        if src_type_id == GGML_Q4_0:
            return raw
        f32 = dequant_bytes_to_f32(src_type_id, raw, rows * cols).reshape(rows, cols)
        return q4_0(f32)
    raise ValueError(f"unsupported target expert format {target_fmt!r}")


def write_dense_entry(f, lines: list[str], off: int, name: str, kind: str, rows: int, cols: int, raw: bytes) -> int:
    pad = (-off) % 256
    if pad:
        f.write(b"\0" * pad)
        off += pad
    f.write(raw)
    lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
    return off + len(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="source MTP GGUF (llama.cpp --mtp or tools/mtp_pack.py)")
    ap.add_argument("--out", required=True, help="output runtime directory")
    ap.add_argument(
        "--experts-fmt",
        choices=("auto", "q8_0", "q4_0", "q2_0"),
        default="auto",
        help="routed expert output format (default: auto = passthrough native Q8_0/Q4_0 or legacy planar Q2_0)",
    )
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shard_paths = resolve_gguf_shards(Path(a.gguf))
    gfs = [GGUFFile(sp) for sp in shard_paths]
    md = gfs[0].metadata
    arch = str(md.get("general.architecture", "qwen4exp"))
    tens: dict[str, TensorInfo] = {}
    tensor_shard: dict[str, int] = {}
    for si, gfi in enumerate(gfs):
        for t in gfi.tensors:
            tens[t.name] = t
            tensor_shard[t.name] = si
    bid = detect_mtp_bid(tens)

    with ExitStack() as stack:
        fhs = [stack.enter_context(sp.open("rb")) for sp in shard_paths]

        def read_t(t: TensorInfo) -> bytes:
            si = tensor_shard[t.name]
            return read_tensor_bytes(fhs[si], gfs[si].data_start, t)

        def read_t_slice(t: TensorInfo, byte_off: int, nbytes: int) -> bytes:
            si = tensor_shard[t.name]
            return read_slice_bytes(fhs[si], gfs[si].data_start, t, byte_off, nbytes)

        if bid is not None:
            # ---- Standard llama.cpp standalone MTP GGUF (`blk.<bid>.*`, norms already 1+w)
            p = f"blk.{bid}."
            t_enorm = tens[p + "nextn.enorm.weight"]
            t_hnorm = tens[p + "nextn.hnorm.weight"]
            t_eh = tens[p + "nextn.eh_proj.weight"]
            t_dn = tens[p + "ffn_down_exps.weight"]
            t_qnorm = tens[p + "attn_q_norm.weight"]
            t_o = tens[p + "attn_output.weight"]
            t_head_up = tens[p + "nextn.hc_head_up.weight"]

            H = meta_int(md, arch, "embedding_length") or int(t_enorm.shape[0])
            HC = meta_int(md, arch, "hyper_connection.count") or (t_hnorm.elements // H)
            LR = meta_int(md, arch, "hyper_connection.low_rank") or int(t_head_up.shape[0])
            FF = int(t_dn.shape[0])
            NE = int(t_dn.shape[2])
            HD = meta_int(md, arch, "attention.key_length") or int(t_qnorm.shape[0])
            NH = meta_int(md, arch, "attention.head_count") or (int(t_o.shape[0]) // HD)
            if (p + "attn_k.weight") in tens:
                NKV = meta_int(md, arch, "attention.head_count_kv") or (int(tens[p + "attn_k.weight"].shape[1]) // HD)
            else:
                NKV = meta_int(md, arch, "attention.head_count_kv") or 2
            t_sh_dn = tens[p + "ffn_down_shexp.weight"]
            FF_SH = int(t_sh_dn.shape[0])

            # Locate routed experts (separate gate + up, or fused gate_up)
            t_g_exp = tens.get(p + "ffn_gate_exps.weight")
            t_u_exp = tens.get(p + "ffn_up_exps.weight")
            t_gu_exp = tens.get(p + "ffn_gate_up_exps.weight")
            if t_g_exp is not None and t_u_exp is not None:
                assert t_g_exp.shape == [H, FF, NE] and t_u_exp.shape == [H, FF, NE], (t_g_exp.shape, t_u_exp.shape)
                assert t_g_exp.type_id == t_u_exp.type_id, (t_g_exp.type_name, t_u_exp.type_name)
                gu_type_id, gu_type_name = t_g_exp.type_id, t_g_exp.type_name
            elif t_gu_exp is not None:
                assert t_gu_exp.shape == [H, 2 * FF, NE], t_gu_exp.shape
                gu_type_id, gu_type_name = t_gu_exp.type_id, t_gu_exp.type_name
            else:
                raise KeyError(f"missing {p}ffn_gate_exps.weight / {p}ffn_up_exps.weight (or ffn_gate_up_exps.weight)")
            assert t_dn.shape == [FF, H, NE], t_dn.shape
            d_type_id, d_type_name = t_dn.type_id, t_dn.type_name

            # Decide expert output format
            req_fmt = a.experts_fmt
            if req_fmt == "auto":
                if gu_type_id == GGML_Q8_0 and d_type_id == GGML_Q8_0:
                    eff_fmt = "q8_0"
                elif gu_type_id == GGML_Q4_0 and d_type_id == GGML_Q4_0:
                    eff_fmt = "q4_0"
                elif gu_type_id == GGML_Q2_0 and d_type_id == GGML_Q2_0 and H == 2560 and FF == 640:
                    eff_fmt = "q2_0_planar"
                elif gu_type_id not in (GGML_F32, GGML_F16, GGML_BF16) and d_type_id not in (GGML_F32, GGML_F16, GGML_BF16):
                    eff_fmt = "passthrough"
                else:
                    eff_fmt = "q8_0"
            elif req_fmt == "q2_0":
                if gu_type_id != GGML_Q2_0 or d_type_id != GGML_Q2_0:
                    raise ValueError(f"--experts-fmt q2_0 requires Q2_0 source experts (got {gu_type_name}/{d_type_name})")
                eff_fmt = "q2_0_planar" if (H == 2560 and FF == 640) else "passthrough"
            else:
                eff_fmt = req_fmt

            gu_row_src = row_bytes_of(gu_type_name, H)
            d_row_src = row_bytes_of(d_type_name, FF)
            total_exp_bytes = 0
            with open(out / "experts.bin", "wb") as ef:
                for e in range(NE):
                    if t_g_exp is not None and t_u_exp is not None:
                        g_raw = read_t_slice(t_g_exp, e * FF * gu_row_src, FF * gu_row_src)
                        u_raw = read_t_slice(t_u_exp, e * FF * gu_row_src, FF * gu_row_src)
                    else:
                        assert t_gu_exp is not None
                        gu_raw = read_t_slice(t_gu_exp, e * 2 * FF * gu_row_src, 2 * FF * gu_row_src)
                        g_raw, u_raw = gu_raw[: FF * gu_row_src], gu_raw[FF * gu_row_src :]
                    d_raw = read_t_slice(t_dn, e * H * d_row_src, H * d_row_src)

                    if eff_fmt == "q2_0_planar":
                        blob = blob_of_planar_q2_0(g_raw, u_raw, d_raw, H, FF)
                    else:
                        gb = convert_expert_proj(gu_type_id, g_raw, FF, H, eff_fmt)
                        ub = convert_expert_proj(gu_type_id, u_raw, FF, H, eff_fmt)
                        db = convert_expert_proj(d_type_id, d_raw, H, FF, eff_fmt)
                        blob = gb + ub + db
                    ef.write(blob)
                    total_exp_bytes += len(blob)

            fmt_path = out / "experts.fmt"
            if eff_fmt == "q2_0_planar":
                if fmt_path.exists():
                    fmt_path.unlink()
                fmt_desc = "q2_0 (planar)"
            elif eff_fmt == "q8_0":
                fmt_path.write_text("q8_0\n", encoding="utf-8")
                fmt_desc = "q8_0 (native 8 8)"
            elif eff_fmt == "q4_0":
                fmt_path.write_text("native 2 2\n", encoding="utf-8")
                fmt_desc = "q4_0 (native 2 2)"
            else:
                fmt_path.write_text(f"native {gu_type_id} {d_type_id}\n", encoding="utf-8")
                fmt_desc = f"native {gu_type_id} {d_type_id} ({gu_type_name}/{d_type_name})"

            # ---- Dense tensors
            lines: list[str] = []
            off = 0
            with open(out / "dense.bin", "wb") as df:
                def emit_f32(src_name: str, dst_name: str) -> None:
                    nonlocal off
                    t = tens[p + src_name]
                    raw, kind, r, c = convert_to_f32(t, read_t(t), add_one=False)
                    off = write_dense_entry(df, lines, off, dst_name, kind, r, c, raw)

                def emit_bf16(src_name: str, dst_name: str, rows: int, cols: int) -> None:
                    nonlocal off
                    t = tens[p + src_name]
                    raw, kind, r, c = convert_to_bf16(t, read_t(t), rows, cols)
                    off = write_dense_entry(df, lines, off, dst_name, kind, r, c, raw)

                def emit_q8(src_name: str, dst_name: str, rows: int, cols: int) -> None:
                    nonlocal off
                    t = tens[p + src_name]
                    raw, kind, r, c = convert_to_q8_0(t, read_t(t), rows, cols)
                    off = write_dense_entry(df, lines, off, dst_name, kind, r, c, raw)

                # 1. Input norms & split nextn.eh_proj -> fc_embedding + fc_hidden
                emit_f32("nextn.enorm.weight", "pre_fc_norm_embedding.weight")
                emit_f32("nextn.hnorm.weight", "pre_fc_norm_hidden.weight")
                assert t_eh.shape == [2 * H, H], t_eh.shape
                eh_raw = read_t(t_eh)
                if t_eh.type_id == GGML_Q8_0:
                    # Exact byte-level column split of Q8_0 rows [H, 2*H] -> [H, H] + [H, H]
                    half_b = (H // 32) * 34
                    eh_mat = np.frombuffer(eh_raw, dtype=np.uint8).reshape(H, 2 * half_b)
                    fe_raw = np.ascontiguousarray(eh_mat[:, :half_b]).tobytes()
                    fh_raw = np.ascontiguousarray(eh_mat[:, half_b:]).tobytes()
                else:
                    eh_f32 = dequant_bytes_to_f32(t_eh.type_id, eh_raw, H * 2 * H).reshape(H, 2 * H)
                    fe_raw = q8_0(np.ascontiguousarray(eh_f32[:, :H]))
                    fh_raw = q8_0(np.ascontiguousarray(eh_f32[:, H:]))
                off = write_dense_entry(df, lines, off, "fc_embedding.weight", "q8_0", H, H, fe_raw)
                off = write_dense_entry(df, lines, off, "fc_hidden.weight", "q8_0", H, H, fh_raw)

                # 2. Attention & MLP hyper-connections (separate down + inject, or merged down_inject)
                for hc_src, hc_dst in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
                    emit_f32(f"{hc_src}_norm.weight", f"{hc_dst}.hc_norm.weight")
                    emit_bf16(f"{hc_src}_up.weight", f"{hc_dst}.input_mix_weight_up.weight", HC * H, LR)
                    if (p + f"{hc_src}_down.weight") in tens:
                        emit_bf16(f"{hc_src}_down.weight", f"{hc_dst}.input_mix_weight_down.weight", LR, HC * H)
                        emit_bf16(f"{hc_src}_inject.weight", f"{hc_dst}.block_inject_weight.weight", HC, HC * H)
                    elif (p + f"{hc_src}_down_inject.weight") in tens:
                        t_di = tens[p + f"{hc_src}_down_inject.weight"]
                        assert t_di.shape == [HC * H, LR + HC], t_di.shape
                        di_raw = read_t(t_di)
                        if t_di.type_id == GGML_BF16:
                            di_bf = np.frombuffer(di_raw, dtype="<u2").reshape(LR + HC, HC * H)
                        else:
                            di_bf = f32_to_bf16(dequant_bytes_to_f32(t_di.type_id, di_raw, (LR + HC) * HC * H)).reshape(LR + HC, HC * H)
                        dn_raw = np.ascontiguousarray(di_bf[:LR]).tobytes()
                        inj_raw = np.ascontiguousarray(di_bf[LR : LR + HC]).tobytes()
                        off = write_dense_entry(df, lines, off, f"{hc_dst}.input_mix_weight_down.weight", "bf16", LR, HC * H, dn_raw)
                        off = write_dense_entry(df, lines, off, f"{hc_dst}.block_inject_weight.weight", "bf16", HC, HC * H, inj_raw)
                    else:
                        raise KeyError(f"missing {p}{hc_src}_down.weight / {p}{hc_src}_down_inject.weight")

                # 3. Final head mixer hyper-connection
                emit_f32("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight")
                emit_bf16("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", LR, HC * H)
                emit_bf16("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", HC * H, LR)

                # 4. Full-attention QSA projections & Q/K norms
                if (p + "attn_q.weight") in tens:
                    emit_q8("attn_q.weight", "self_attn.q_proj.weight", NH * 2 * HD, H)
                    emit_q8("attn_k.weight", "self_attn.k_proj.weight", NKV * HD, H)
                    emit_q8("attn_v.weight", "self_attn.v_proj.weight", NKV * HD, H)
                else:
                    t_qkv = tens[p + "attn_qkv.weight"]
                    r_q, r_k, r_v = NH * 2 * HD, NKV * HD, NKV * HD
                    assert t_qkv.shape == [H, r_q + r_k + r_v], t_qkv.shape
                    qkv_raw = read_t(t_qkv)
                    if t_qkv.type_id == GGML_Q8_0:
                        rb = (H // 32) * 34
                        q_raw = qkv_raw[: r_q * rb]
                        k_raw = qkv_raw[r_q * rb : (r_q + r_k) * rb]
                        v_raw = qkv_raw[(r_q + r_k) * rb :]
                    else:
                        f32 = dequant_bytes_to_f32(t_qkv.type_id, qkv_raw, (r_q + r_k + r_v) * H).reshape(r_q + r_k + r_v, H)
                        q_raw = q8_0(f32[:r_q])
                        k_raw = q8_0(f32[r_q : r_q + r_k])
                        v_raw = q8_0(f32[r_q + r_k :])
                    off = write_dense_entry(df, lines, off, "self_attn.q_proj.weight", "q8_0", r_q, H, q_raw)
                    off = write_dense_entry(df, lines, off, "self_attn.k_proj.weight", "q8_0", r_k, H, k_raw)
                    off = write_dense_entry(df, lines, off, "self_attn.v_proj.weight", "q8_0", r_v, H, v_raw)
                emit_q8("attn_output.weight", "self_attn.o_proj.weight", H, NH * HD)
                emit_f32("attn_q_norm.weight", "self_attn.q_norm.weight")
                emit_f32("attn_k_norm.weight", "self_attn.k_norm.weight")

                # 5. MoE router & shared expert
                emit_bf16("ffn_gate_inp.weight", "mlp.gate.weight", NE, H)
                emit_bf16("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", 1, H)
                emit_q8("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", FF_SH, H)
                emit_q8("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", FF_SH, H)
                emit_q8("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", H, FF_SH)

            (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(
                f"qwen4exp MTP blk.{bid} (H={H}, FF={FF}, NE={NE}, HC={HC}, LR={LR}, NH={NH}, NKV={NKV}, HD={HD}): "
                f"experts.bin {total_exp_bytes} B [{fmt_desc}], dense.bin {off} B, {len(lines)} tensors -> {out}"
            )
            for l in lines:
                print("  " + l)
            return 0

        # ---- Legacy `tools/mtp_pack.py` GGUF (`mtp.*` tensor names, raw GemmaRMSNorm w -> 1+w)
        t_gu = tens["mtp.layers.0.mlp.experts.gate_up_proj"]
        t_dn = tens["mtp.layers.0.mlp.experts.down_proj"]
        H = int(t_gu.shape[0])
        FF = int(t_dn.shape[0])
        NE = int(t_dn.shape[2])
        assert t_gu.shape == [H, 2 * FF, NE] and t_dn.shape == [FF, H, NE], (t_gu.shape, t_dn.shape)
        HC = tens["mtp.pre_fc_norm_hidden.weight"].elements // H
        LR = int(tens["mtp.hyper_connection_mixer.input_mix_weight_down.weight"].shape[1])
        HD = int(tens["mtp.layers.0.self_attn.q_norm.weight"].shape[0])
        NH = int(tens["mtp.layers.0.self_attn.o_proj.weight"].shape[0]) // HD
        NKV = int(tens["mtp.layers.0.self_attn.k_proj.weight"].shape[1]) // HD

        gu_type_id, gu_type_name = t_gu.type_id, t_gu.type_name
        d_type_id, d_type_name = t_dn.type_id, t_dn.type_name
        req_fmt = a.experts_fmt
        if req_fmt == "auto":
            if gu_type_id == GGML_Q2_0 and d_type_id == GGML_Q2_0 and H == 2560 and FF == 640:
                eff_fmt = "q2_0_planar"
            elif gu_type_id == GGML_Q8_0 and d_type_id == GGML_Q8_0:
                eff_fmt = "q8_0"
            elif gu_type_id == GGML_Q4_0 and d_type_id == GGML_Q4_0:
                eff_fmt = "q4_0"
            elif gu_type_id not in (GGML_F32, GGML_F16, GGML_BF16) and d_type_id not in (GGML_F32, GGML_F16, GGML_BF16):
                eff_fmt = "passthrough"
            else:
                eff_fmt = "q8_0"
        elif req_fmt == "q2_0":
            if gu_type_id != GGML_Q2_0 or d_type_id != GGML_Q2_0:
                raise ValueError(f"--experts-fmt q2_0 requires Q2_0 source experts (got {gu_type_name}/{d_type_name})")
            eff_fmt = "q2_0_planar" if (H == 2560 and FF == 640) else "passthrough"
        else:
            eff_fmt = req_fmt

        gu_row_src = row_bytes_of(gu_type_name, H)
        d_row_src = row_bytes_of(d_type_name, FF)
        total_exp_bytes = 0
        with open(out / "experts.bin", "wb") as ef:
            for e in range(NE):
                gu_raw = read_t_slice(t_gu, e * 2 * FF * gu_row_src, 2 * FF * gu_row_src)
                g_raw, u_raw = gu_raw[: FF * gu_row_src], gu_raw[FF * gu_row_src :]
                d_raw = read_t_slice(t_dn, e * H * d_row_src, H * d_row_src)
                if eff_fmt == "q2_0_planar":
                    blob = blob_of_planar_q2_0(g_raw, u_raw, d_raw, H, FF)
                else:
                    gb = convert_expert_proj(gu_type_id, g_raw, FF, H, eff_fmt)
                    ub = convert_expert_proj(gu_type_id, u_raw, FF, H, eff_fmt)
                    db = convert_expert_proj(d_type_id, d_raw, H, FF, eff_fmt)
                    blob = gb + ub + db
                ef.write(blob)
                total_exp_bytes += len(blob)

        fmt_path = out / "experts.fmt"
        if eff_fmt == "q2_0_planar":
            if fmt_path.exists():
                fmt_path.unlink()
            fmt_desc = "q2_0 (planar)"
        elif eff_fmt == "q8_0":
            fmt_path.write_text("q8_0\n", encoding="utf-8")
            fmt_desc = "q8_0 (native 8 8)"
        elif eff_fmt == "q4_0":
            fmt_path.write_text("native 2 2\n", encoding="utf-8")
            fmt_desc = "q4_0 (native 2 2)"
        else:
            fmt_path.write_text(f"native {gu_type_id} {d_type_id}\n", encoding="utf-8")
            fmt_desc = f"native {gu_type_id} {d_type_id} ({gu_type_name}/{d_type_name})"

        lines = []
        off = 0
        with open(out / "dense.bin", "wb") as df:
            for name, t in tens.items():
                if "experts." in name:
                    continue
                short = name[len("mtp."):] if name.startswith("mtp.") else name
                short = short[len("layers.0."):] if short.startswith("layers.0.") else short
                raw_src = read_t(t)
                if t.type_id == GGML_F32 and len(t.shape) == 1:
                    raw, kind, rows, cols = convert_to_f32(t, raw_src, add_one=True)
                else:
                    cols = int(t.shape[0])
                    rows = int(t.elements // cols)
                    if short in Q8_NAMES:
                        raw, kind, rows, cols = convert_to_q8_0(t, raw_src, rows, cols)
                    else:
                        raw, kind, rows, cols = convert_to_bf16(t, raw_src, rows, cols)
                off = write_dense_entry(df, lines, off, short, kind, rows, cols, raw)
        (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(
            f"mtp.* (H={H}, FF={FF}, NE={NE}, HC={HC}, LR={LR}, NH={NH}, NKV={NKV}, HD={HD}): "
            f"experts.bin {total_exp_bytes} B [{fmt_desc}], dense.bin {off} B, {len(lines)} tensors -> {out}"
        )
        for l in lines:
            print("  " + l)
        return 0


if __name__ == "__main__":
    sys.exit(main())
