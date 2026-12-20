#!/usr/bin/env python3
"""tools/exl3_pack.py - Stream-pack ExLlamaV3 (EXL3) safetensors checkpoints into
SlenderEngine native_experts.txt (v8) + experts.bin (+ optional expert_quants.bin
and companion dense GGUF reconstruction).

Pure Python + NumPy (no PyTorch or safetensors package required).
Works on both Windows and Linux with <200 MiB RAM by reading safetensors headers
lazily and streaming one expert (~1-2 MiB) at a time directly into `experts.bin`.

Usage:
  # Inspect an EXL3 checkpoint directory (fast header-only scan):
  python3 tools/exl3_pack.py --exl3-dir /path/to/Qwen4-35B-A3B-exl3 --inspect-only

  # Pack routed experts into an EXL3 v8 pack directory (pair with existing Qwen4 GGUF + --ple-gguf):
  python3 tools/exl3_pack.py --exl3-dir /path/to/Qwen4-35B-A3B-exl3 --out-dir /path/to/pack_exl3 \
      --dense-template /path/to/Qwen4-35B-A3B-Q8_0.gguf

  # Also reconstruct EXL3 dense layers (attention, GDN, shared experts, lm_head, norms, HC) into a companion GGUF:
  python3 tools/exl3_pack.py --exl3-dir /path/to/Qwen4-35B-A3B-exl3 --out-dir /path/to/pack_exl3 \
      --dense-template /path/to/Qwen4-35B-A3B-Q8_0.gguf --reconstruct-dense /path/to/qwen4_exl3_dense.gguf
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import pathlib
import re
import struct
import sys
import time
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import exl3_ref_parity as EXL3  # noqa: E402
import gguf_reader as GR  # noqa: E402

# ---------------------------------------------------------------------------
# EXL3 Format IDs & Header Packing (matches include/slender/kernels/exl3_common.hpp)
# ---------------------------------------------------------------------------
EXL3_HEADER_MAGIC = b"EXL3"
EXL3_HEADER_VERSION = 1
EXL3_FLAG_SHARED_GU_SUH = 1 << 0

EXL3_TYPE_FROM_BPW_X2: Dict[int, int] = {
    2: 238,   # EXL3_1_0
    3: 239,   # EXL3_1_5
    4: 240,   # EXL3_2_0
    5: 241,   # EXL3_2_5
    6: 242,   # EXL3_3_0
    7: 243,   # EXL3_3_5
    8: 244,   # EXL3_4_0
    10: 245,  # EXL3_5_0
    12: 246,  # EXL3_6_0
    14: 247,  # EXL3_7_0
    16: 248,  # EXL3_8_0
}

EXL3_NAME_FROM_BPW_X2: Dict[int, str] = {
    2: "EXL3_1_0",
    3: "EXL3_1_5",
    4: "EXL3_2_0",
    5: "EXL3_2_5",
    6: "EXL3_3_0",
    7: "EXL3_3_5",
    8: "EXL3_4_0",
    10: "EXL3_5_0",
    12: "EXL3_6_0",
    14: "EXL3_7_0",
    16: "EXL3_8_0",
}

HEADER_STRUCT = struct.Struct("<4sHBB3BB2I3I3I3I2I")
assert HEADER_STRUCT.size == 64

MAX_EXPERT_TIERS = 4


def align_up(x: int, align: int) -> int:
    return (x + align - 1) & ~(align - 1)


def trellis_bytes(K: int, N: int, bpw_x2: int) -> int:
    assert K > 0 and N > 0 and K % 16 == 0 and N % 16 == 0
    return (K // 16) * (N // 16) * (16 * bpw_x2)


@dataclasses.dataclass(frozen=True)
class BlobOffsets:
    suh_off: Tuple[int, int, int]
    svh_off: Tuple[int, int, int]
    gate_off: int
    up_off: int
    down_off: int
    total_bytes: int


def compute_blob_offsets(n_embd: int, n_ff: int, bpw_g_x2: int, bpw_u_x2: int, bpw_d_x2: int) -> BlobOffsets:
    """Exact mirror of `exl3_expert_blob_offsets` in `include/slender/kernels/exl3_common.hpp`."""
    embd_f16 = n_embd * 2
    ff_f16 = n_ff * 2
    cur = 64

    suh0 = cur
    cur = align_up(cur + embd_f16, 64)
    suh1 = cur
    cur = align_up(cur + embd_f16, 64)
    suh2 = cur
    cur = align_up(cur + ff_f16, 64)

    svh0 = cur
    cur = align_up(cur + ff_f16, 64)
    svh1 = cur
    cur = align_up(cur + ff_f16, 64)
    svh2 = cur
    cur = align_up(cur + embd_f16, 256)

    gate_off = cur
    cur = align_up(cur + trellis_bytes(n_embd, n_ff, bpw_g_x2), 256)
    up_off = cur
    cur = align_up(cur + trellis_bytes(n_embd, n_ff, bpw_u_x2), 256)
    down_off = cur
    cur = align_up(cur + trellis_bytes(n_ff, n_embd, bpw_d_x2), 256)
    return BlobOffsets(
        suh_off=(suh0, suh1, suh2),
        svh_off=(svh0, svh1, svh2),
        gate_off=gate_off,
        up_off=up_off,
        down_off=down_off,
        total_bytes=cur,
    )


# ---------------------------------------------------------------------------
# Lazy Multi-Shard Safetensors Reader (header-only in RAM, seek-on-demand)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TensorLoc:
    shard: pathlib.Path
    dtype: str
    shape: Tuple[int, ...]
    file_offset: int
    nbytes: int


class LazySafetensorsRepo:
    def __init__(self, exl3_dir: pathlib.Path):
        self.root = exl3_dir
        self.tensors: Dict[str, TensorLoc] = {}
        self.shards: List[pathlib.Path] = []
        self._handles: Dict[pathlib.Path, BinaryIO] = {}
        self._load_headers()

    def _load_headers(self) -> None:
        idx_path = self.root / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx.get("weight_map", {}).values()))
            # Skip optional MTP or ngram_embedding shards for main model indexing if missing
            shard_paths = []
            for s in shard_names:
                p = self.root / s
                if p.is_file():
                    shard_paths.append(p)
        else:
            shard_paths = sorted(
                p for p in self.root.glob("*.safetensors")
                if p.name != "ngram_embedding.safetensors" and not p.name.startswith("mtp")
            )
        if not shard_paths:
            raise FileNotFoundError(f"No *.safetensors files found in {self.root}")

        for sp in shard_paths:
            # Skip mtp*.safetensors when packing main layers
            if sp.name.startswith("mtp") or sp.name == "ngram_embedding.safetensors":
                continue
            self.shards.append(sp)
            with sp.open("rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                dstart = 8 + hlen
                for name, info in hdr.items():
                    if name == "__metadata__":
                        continue
                    b0, b1 = info["data_offsets"]
                    self.tensors[name] = TensorLoc(
                        shard=sp,
                        dtype=info["dtype"],
                        shape=tuple(info["shape"]),
                        file_offset=dstart + b0,
                        nbytes=b1 - b0,
                    )

    def _handle(self, shard: pathlib.Path) -> BinaryIO:
        fh = self._handles.get(shard)
        if fh is None:
            fh = shard.open("rb")
            self._handles[shard] = fh
        return fh

    def read_bytes(self, name: str) -> bytes:
        loc = self.tensors[name]
        fh = self._handle(loc.shard)
        fh.seek(loc.file_offset)
        raw = fh.read(loc.nbytes)
        if len(raw) != loc.nbytes:
            raise IOError(f"{loc.shard.name}: short read for {name} ({len(raw)} vs {loc.nbytes})")
        return raw

    def read_array(self, name: str) -> np.ndarray:
        loc = self.tensors[name]
        raw = self.read_bytes(name)
        dt = EXL3.ST_DTYPE_MAP[loc.dtype]
        arr = np.frombuffer(raw, dtype=dt).copy()
        return arr.reshape(loc.shape) if loc.shape else arr.reshape(())

    def close(self) -> None:
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()

    def __enter__(self) -> "LazySafetensorsRepo":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Expert Discovery & Analysis
# ---------------------------------------------------------------------------
EXPERT_RE = re.compile(
    r"^(model(?:\.language_model)?\.layers)\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.trellis$"
)


@dataclasses.dataclass
class ExpertInventory:
    prefix_base: str
    n_layers: int
    n_expert: int
    n_embd: int
    n_ff: int
    # (layer, expert) -> (bpw_g_x2, bpw_u_x2, bpw_d_x2, cb_id)
    specs: Dict[Tuple[int, int], Tuple[int, int, int, int]]
    # per layer -> list of unique (bpw_g_x2, bpw_u_x2, bpw_d_x2) sorted descending by blob_bytes
    layer_tiers: List[List[Tuple[int, int, int]]]
    any_multi_tier: bool


def discover_experts(
    repo: LazySafetensorsRepo,
    max_layers: Optional[int] = None,
    max_experts: Optional[int] = None,
) -> ExpertInventory:
    raw_roles: Dict[Tuple[int, int], Dict[str, Tuple[int, int, int, int]]] = collections.defaultdict(dict)
    prefix_base: Optional[str] = None

    for name, loc in repo.tensors.items():
        m = EXPERT_RE.match(name)
        if not m:
            continue
        pbase, l_s, e_s, role = m.group(1), m.group(2), m.group(3), m.group(4)
        l, e = int(l_s), int(e_s)
        if max_layers is not None and l >= max_layers:
            continue
        if max_experts is not None and e >= max_experts:
            continue
        if prefix_base is None:
            prefix_base = pbase
        assert loc.dtype == "I16" and len(loc.shape) == 3, f"{name}: bad trellis {loc.dtype} {loc.shape}"
        kt, nt, w16 = loc.shape
        assert w16 % 8 == 0, f"{name}: trellis width {w16} not divisible by 8"
        bpw_x2 = w16 // 8
        assert bpw_x2 in EXL3_TYPE_FROM_BPW_X2, f"{name}: unsupported bpw_x2={bpw_x2}"
        stem = name[: -len(".trellis")]
        if f"{stem}.mul1" in repo.tensors:
            cb_id = EXL3.CB_MUL1
        elif f"{stem}.mcg" in repo.tensors:
            cb_id = EXL3.CB_MCG
        else:
            cb_id = EXL3.CB_3INST
        raw_roles[(l, e)][role] = (kt * 16, nt * 16, bpw_x2, cb_id)

    if not raw_roles or prefix_base is None:
        raise RuntimeError("No EXL3 routed experts found in safetensors directory")

    layers = sorted({l for l, _ in raw_roles})
    experts = sorted({e for _, e in raw_roles})
    n_layers = max(layers) + 1
    n_expert = max(experts) + 1

    n_embd: Optional[int] = None
    n_ff: Optional[int] = None
    specs: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
    for l in range(n_layers):
        for e in range(n_expert):
            roles = raw_roles.get((l, e))
            if roles is None or set(roles.keys()) != {"gate_proj", "up_proj", "down_proj"}:
                raise RuntimeError(f"Missing expert projection at layer={l}, expert={e}")
            gk, gn, gb, gcb = roles["gate_proj"]
            uk, un, ub, ucb = roles["up_proj"]
            dk, dn, db, dcb = roles["down_proj"]
            assert gk == uk == dn and gn == un == dk, (
                f"Shape mismatch at ({l},{e}): gate=({gk},{gn}) up=({uk},{un}) down=({dk},{dn})"
            )
            assert gcb == ucb == dcb, f"Mixed codebooks inside expert ({l},{e}): {gcb}/{ucb}/{dcb}"
            if n_embd is None:
                n_embd, n_ff = gk, gn
            else:
                assert (n_embd, n_ff) == (gk, gn), f"Geometry mismatch at ({l},{e})"
            specs[(l, e)] = (gb, ub, db, gcb)

    assert n_embd is not None and n_ff is not None
    layer_tiers: List[List[Tuple[int, int, int]]] = []
    any_multi = False
    for l in range(n_layers):
        uniq = sorted(
            {(specs[(l, e)][0], specs[(l, e)][1], specs[(l, e)][2]) for e in range(n_expert)},
            key=lambda t: compute_blob_offsets(n_embd, n_ff, t[0], t[1], t[2]).total_bytes,
            reverse=True,
        )
        if len(uniq) > MAX_EXPERT_TIERS:
            raise RuntimeError(f"Layer {l} has {len(uniq)} distinct bpw tiers (max {MAX_EXPERT_TIERS})")
        if len(uniq) > 1:
            any_multi = True
        layer_tiers.append(uniq)

    return ExpertInventory(
        prefix_base=prefix_base,
        n_layers=n_layers,
        n_expert=n_expert,
        n_embd=n_embd,
        n_ff=n_ff,
        specs=specs,
        layer_tiers=layer_tiers,
        any_multi_tier=any_multi,
    )


def verify_dense_template(gguf_path: pathlib.Path, inv: ExpertInventory) -> None:
    gf = GR.GGUFFile(gguf_path)
    meta = gf.metadata
    arch = meta.get("general.architecture", "unknown")
    g_layers = meta.get(f"{arch}.block_count")
    g_embd = meta.get(f"{arch}.embedding_length")
    g_exp = meta.get(f"{arch}.expert_count")
    g_ff = meta.get(f"{arch}.expert_feed_forward_length")
    print(
        f"Dense template {gguf_path.name}: arch={arch} layers={g_layers} embd={g_embd} "
        f"experts={g_exp} expert_ff={g_ff}"
    )
    if g_layers is not None and int(g_layers) != inv.n_layers:
        print(f"  WARNING: template block_count={g_layers} != EXL3 n_layers={inv.n_layers}")
    if g_embd is not None and int(g_embd) != inv.n_embd:
        raise ValueError(f"Template embedding_length={g_embd} != EXL3 n_embd={inv.n_embd}")
    if g_ff is not None and int(g_ff) != inv.n_ff:
        raise ValueError(f"Template expert_feed_forward_length={g_ff} != EXL3 n_ff={inv.n_ff}")
    if g_exp is not None and int(g_exp) != inv.n_expert:
        print(f"  WARNING: template expert_count={g_exp} != EXL3 n_expert={inv.n_expert}")


# ---------------------------------------------------------------------------
# Streaming Expert Packer -> experts.bin + native_experts.txt (v8)
# ---------------------------------------------------------------------------
def pack_one_expert(
    repo: LazySafetensorsRepo,
    inv: ExpertInventory,
    layer: int,
    expert: int,
) -> bytes:
    gb, ub, db, cb_id = inv.specs[(layer, expert)]
    lay = compute_blob_offsets(inv.n_embd, inv.n_ff, gb, ub, db)
    stem = f"{inv.prefix_base}.{layer}.mlp.experts.{expert}"

    suh_g = repo.read_bytes(f"{stem}.gate_proj.suh")
    suh_u = repo.read_bytes(f"{stem}.up_proj.suh")
    suh_d = repo.read_bytes(f"{stem}.down_proj.suh")
    svh_g = repo.read_bytes(f"{stem}.gate_proj.svh")
    svh_u = repo.read_bytes(f"{stem}.up_proj.svh")
    svh_d = repo.read_bytes(f"{stem}.down_proj.svh")

    tre_g = repo.read_bytes(f"{stem}.gate_proj.trellis")
    tre_u = repo.read_bytes(f"{stem}.up_proj.trellis")
    tre_d = repo.read_bytes(f"{stem}.down_proj.trellis")

    flags = EXL3_FLAG_SHARED_GU_SUH if (suh_g == suh_u) else 0
    hdr = HEADER_STRUCT.pack(
        EXL3_HEADER_MAGIC,
        EXL3_HEADER_VERSION,
        cb_id,
        flags,
        gb,
        ub,
        db,
        0,
        inv.n_embd,
        inv.n_ff,
        lay.gate_off,
        lay.up_off,
        lay.down_off,
        lay.suh_off[0],
        lay.suh_off[1],
        lay.suh_off[2],
        lay.svh_off[0],
        lay.svh_off[1],
        lay.svh_off[2],
        lay.total_bytes,
        0,
    )

    buf = bytearray(lay.total_bytes)
    buf[0:64] = hdr
    buf[lay.suh_off[0] : lay.suh_off[0] + len(suh_g)] = suh_g
    buf[lay.suh_off[1] : lay.suh_off[1] + len(suh_u)] = suh_u
    buf[lay.suh_off[2] : lay.suh_off[2] + len(suh_d)] = suh_d
    buf[lay.svh_off[0] : lay.svh_off[0] + len(svh_g)] = svh_g
    buf[lay.svh_off[1] : lay.svh_off[1] + len(svh_u)] = svh_u
    buf[lay.svh_off[2] : lay.svh_off[2] + len(svh_d)] = svh_d
    buf[lay.gate_off : lay.gate_off + len(tre_g)] = tre_g
    buf[lay.up_off : lay.up_off + len(tre_u)] = tre_u
    buf[lay.down_off : lay.down_off + len(tre_d)] = tre_d
    return bytes(buf)


def pack_experts(repo: LazySafetensorsRepo, inv: ExpertInventory, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    experts_bin = out_dir / "experts.bin"
    native_txt = out_dir / "native_experts.txt"
    quants_bin = out_dir / "expert_quants.bin"

    lines: List[str] = [
        f"# slender native experts v8: layer gu_type d_type offset blob [tier1_gu tier1_d tier1_blob ...] "
        f"(n_expert {inv.n_expert})"
    ]
    tier_classes = bytearray(inv.n_layers * inv.n_expert) if inv.any_multi_tier else None

    t0 = time.monotonic()
    cursor = 0
    shared_suh_count = 0
    with experts_bin.open("wb") as out_f:
        for l in range(inv.n_layers):
            tiers = inv.layer_tiers[l]
            tier_index = {t: i for i, t in enumerate(tiers)}
            layer_off = cursor
            parts: List[str] = [str(l)]
            for ti, (gb, ub, db) in enumerate(tiers):
                gt_id = EXL3_TYPE_FROM_BPW_X2[gb]
                ut_id = EXL3_TYPE_FROM_BPW_X2[ub]
                dt_id = EXL3_TYPE_FROM_BPW_X2[db]
                gu_tok = f"{gt_id}" if gt_id == ut_id else f"{gt_id},{ut_id}"
                bsize = compute_blob_offsets(inv.n_embd, inv.n_ff, gb, ub, db).total_bytes
                if ti == 0:
                    parts.extend([gu_tok, str(dt_id), str(layer_off), str(bsize)])
                else:
                    parts.extend([gu_tok, str(dt_id), str(bsize)])
            lines.append(" ".join(parts))

            for e in range(inv.n_expert):
                gb, ub, db, _ = inv.specs[(l, e)]
                if tier_classes is not None:
                    tier_classes[l * inv.n_expert + e] = tier_index[(gb, ub, db)]
                blob = pack_one_expert(repo, inv, l, e)
                if blob[7] & EXL3_FLAG_SHARED_GU_SUH:
                    shared_suh_count += 1
                out_f.write(blob)
                cursor += len(blob)

            elapsed = time.monotonic() - t0
            rate_mb = (cursor / (1024 * 1024)) / max(elapsed, 1e-6)
            print(
                f"  Layer {l:02d}/{inv.n_layers - 1:02d} packed: {cursor / (1024**3):.2f} GiB "
                f"({rate_mb:.1f} MiB/s)",
                flush=True,
            )

    native_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if tier_classes is not None:
        quants_bin.write_bytes(bytes(tier_classes))
    elif quants_bin.exists():
        quants_bin.unlink()

    print(
        f"Packed {inv.n_layers * inv.n_expert:,} EXL3 experts -> {experts_bin} "
        f"({cursor:,} bytes = {cursor / (1024**3):.3f} GiB), "
        f"shared_gu_suh={shared_suh_count}/{inv.n_layers * inv.n_expert}, "
        f"mixed_tiers={inv.any_multi_tier}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Companion Dense GGUF Reconstruction (Streaming, Low-RAM)
# ---------------------------------------------------------------------------
def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _read_dense_f32(repo: LazySafetensorsRepo, name: str) -> np.ndarray:
    loc = repo.tensors[name]
    arr = repo.read_array(name)
    if loc.dtype == "BF16":
        return _bf16_u16_to_f32(arr)
    return arr.astype(np.float32)


def _reconstruct_exl3_linear_f32(repo: LazySafetensorsRepo, stem: str) -> np.ndarray:
    """Reconstruct EXL3 linear projection as float32 [out_features, in_features] (GGUF/PyTorch row-major)."""
    tre = repo.read_array(f"{stem}.trellis")
    suh = repo.read_array(f"{stem}.suh")
    svh = repo.read_array(f"{stem}.svh")
    if f"{stem}.mul1" in repo.tensors:
        cb_id = EXL3.CB_MUL1
    elif f"{stem}.mcg" in repo.tensors:
        cb_id = EXL3.CB_MCG
    else:
        cb_id = EXL3.CB_3INST
    w_kn = EXL3.exl3_reconstruct_matrix(tre, suh, svh, cb_id)  # (K, N)
    return np.ascontiguousarray(w_kn.T, dtype=np.float32)        # (N, K)


def _gguf_write_raw_metadata_copy(template_gguf: pathlib.Path, out_f: BinaryIO, n_tensors: int) -> None:
    """Copy exact GGUF v3 header + metadata KV section from `template_gguf`, updating `tensor_count`."""
    gf = GR.GGUFFile(template_gguf)
    # Locate end of metadata KV section by re-parsing header bytes up to tensor infos
    with template_gguf.open("rb") as tf:
        magic, ver, _tc, kvc = struct.unpack("<IIQQ", tf.read(24))
        assert magic == GR.GGUF_MAGIC and ver == 3
        # Skip KV section using gguf_reader's exact binary structure
        def skip_str() -> None:
            n = struct.unpack("<Q", tf.read(8))[0]
            tf.seek(n, os.SEEK_CUR)

        fixed_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(vtype: int) -> None:
            if vtype == 8:
                skip_str()
            elif vtype == 9:
                et, cnt = struct.unpack("<IQ", tf.read(12))
                if et in fixed_sz:
                    tf.seek(fixed_sz[et] * cnt, os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                tf.seek(fixed_sz[vtype], os.SEEK_CUR)

        for _ in range(kvc):
            skip_str()
            vt = struct.unpack("<I", tf.read(4))[0]
            skip_val(vt)
        kv_end = tf.tell()
        tf.seek(24)
        kv_bytes = tf.read(kv_end - 24)
    out_f.write(struct.pack("<IIQQ", GR.GGUF_MAGIC, 3, n_tensors, kvc))
    out_f.write(kv_bytes)


def reconstruct_dense_gguf(
    repo: LazySafetensorsRepo,
    inv: ExpertInventory,
    out_gguf: pathlib.Path,
    dense_template: Optional[pathlib.Path],
) -> None:
    """De-quantize EXL3 dense layers into a companion GGUF (F16 2D matrices, F32 1D norms/biases).
    NOTE: `embed_tokens` in turboderp Qwen4 EXL3 uses row-trellis encoding (`embed_tokens.trellis` +
    `signs`); if `--dense-template` is provided, `token_embd.weight` is copied verbatim from the
    template so the companion GGUF is 100% self-contained!
    """
    if dense_template is None or not dense_template.is_file():
        raise ValueError("--reconstruct-dense requires --dense-template <existing_qwen4.gguf> for GGUF metadata & token_embd")

    prefix = inv.prefix_base
    # Build ordered list of (gguf_name, gguf_shape, ggml_type_id, producer_fn)
    # ggml_type_id: 0 = F32, 1 = F16, 30 = BF16
    entries: List[Tuple[str, List[int], int, callable]] = []

    def add_f32(gname: str, shape_gguf: List[int], fn):
        entries.append((gname, shape_gguf, 0, fn))

    def add_f16(gname: str, shape_gguf: List[int], fn):
        entries.append((gname, shape_gguf, 1, fn))

    # 1. token_embd.weight copied from template (since EXL3 embed_tokens uses row-trellis)
    tpl_gf = GR.GGUFFile(dense_template)
    tpl_tmap = {t.name: t for t in tpl_gf.tensors}
    if "token_embd.weight" in tpl_tmap:
        te = tpl_tmap["token_embd.weight"]
        te_bytes = te.expected_bytes()
        assert te_bytes is not None

        def _copy_token_embd(ti=te, nb=te_bytes):
            with dense_template.open("rb") as f:
                f.seek(tpl_gf.data_start + ti.offset)
                return f.read(nb)

        entries.append(("token_embd.weight", list(te.shape), te.type_id, _copy_token_embd))

    # 2. lm_head -> output.weight
    if "lm_head.trellis" in repo.tensors:
        loc = repo.tensors["lm_head.trellis"]
        K_h, N_h = loc.shape[0] * 16, loc.shape[1] * 16
        add_f16("output.weight", [K_h, N_h], lambda: _reconstruct_exl3_linear_f32(repo, "lm_head").astype("<f2").tobytes())

    # 3. Output hyper-connection mixer
    hc_base = "model.language_model.hyper_connection_mixer"
    if f"{hc_base}.hc_norm.weight" in repo.tensors:
        n_hc = repo.tensors[f"{hc_base}.hc_norm.weight"].shape[0]
        add_f32("output_hc_norm.weight", [n_hc], lambda: _read_dense_f32(repo, f"{hc_base}.hc_norm.weight").astype("<f4").tobytes())
        sh_d = repo.tensors[f"{hc_base}.input_mix_weight_down.weight"].shape
        add_f16("output_hc_down.weight", [sh_d[1], sh_d[0]], lambda: _read_dense_f32(repo, f"{hc_base}.input_mix_weight_down.weight").astype("<f2").tobytes())
        sh_u = repo.tensors[f"{hc_base}.input_mix_weight_up.weight"].shape
        add_f16("output_hc_up.weight", [sh_u[1], sh_u[0]], lambda: _read_dense_f32(repo, f"{hc_base}.input_mix_weight_up.weight").astype("<f2").tobytes())

    # 4. Per-layer dense weights
    for l in range(inv.n_layers):
        lp = f"{prefix}.{l}"
        # Hyper-connections (attn + mlp)
        for hf_hc, g_hc in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            hn = f"{lp}.{hf_hc}.hc_norm.weight"
            if hn in repo.tensors:
                n_hc = repo.tensors[hn].shape[0]
                add_f32(f"blk.{l}.{g_hc}_norm.weight", [n_hc], lambda k=hn: _read_dense_f32(repo, k).astype("<f4").tobytes())
                kd = f"{lp}.{hf_hc}.input_mix_weight_down.weight"
                ki = f"{lp}.{hf_hc}.block_inject_weight.weight"
                ku = f"{lp}.{hf_hc}.input_mix_weight_up.weight"
                sh_d = repo.tensors[kd].shape
                sh_i = repo.tensors[ki].shape
                sh_u = repo.tensors[ku].shape
                add_f16(
                    f"blk.{l}.{g_hc}_down_inject.weight",
                    [sh_d[1], sh_d[0] + sh_i[0]],
                    lambda a=kd, b=ki: np.concatenate([_read_dense_f32(repo, a), _read_dense_f32(repo, b)], axis=0).astype("<f2").tobytes(),
                )
                add_f16(f"blk.{l}.{g_hc}_up.weight", [sh_u[1], sh_u[0]], lambda k=ku: _read_dense_f32(repo, k).astype("<f2").tobytes())

        # Router gate + shared expert
        rg = f"{lp}.mlp.gate.weight"
        if rg in repo.tensors:
            sh = repo.tensors[rg].shape
            add_f32(f"blk.{l}.ffn_gate_inp.weight", [sh[1], sh[0]], lambda k=rg: _read_dense_f32(repo, k).astype("<f4").tobytes())
        sg = f"{lp}.mlp.shared_expert_gate.weight"
        if sg in repo.tensors:
            sh = repo.tensors[sg].shape
            add_f32(f"blk.{l}.ffn_gate_inp_shexp.weight", [sh[1], sh[0]], lambda k=sg: _read_dense_f32(repo, k).astype("<f4").tobytes())
        for role, gr in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
            st = f"{lp}.mlp.shared_expert.{role}"
            if f"{st}.trellis" in repo.tensors:
                loc = repo.tensors[f"{st}.trellis"]
                add_f16(f"blk.{l}.{gr}.weight", [loc.shape[0] * 16, loc.shape[1] * 16], lambda s=st: _reconstruct_exl3_linear_f32(repo, s).astype("<f2").tobytes())

        # Linear attention (GDN) layers
        if f"{lp}.linear_attn.in_proj_qkv.trellis" in repo.tensors:
            qkv_s = f"{lp}.linear_attn.in_proj_qkv"
            z_s = f"{lp}.linear_attn.in_proj_z"
            lq = repo.tensors[f"{qkv_s}.trellis"].shape
            lz = repo.tensors[f"{z_s}.trellis"].shape
            add_f16(
                f"blk.{l}.attn_qkv_gate.weight",
                [lq[0] * 16, (lq[1] + lz[1]) * 16],
                lambda a=qkv_s, b=z_s: np.concatenate(
                    [_reconstruct_exl3_linear_f32(repo, a), _reconstruct_exl3_linear_f32(repo, b)], axis=0
                ).astype("<f2").tobytes(),
            )
            out_s = f"{lp}.linear_attn.out_proj"
            lo = repo.tensors[f"{out_s}.trellis"].shape
            add_f16(f"blk.{l}.ssm_out.weight", [lo[0] * 16, lo[1] * 16], lambda s=out_s: _reconstruct_exl3_linear_f32(repo, s).astype("<f2").tobytes())

            kb = f"{lp}.linear_attn.in_proj_b.weight"
            ka = f"{lp}.linear_attn.in_proj_a.weight"
            sb = repo.tensors[kb].shape
            sa = repo.tensors[ka].shape
            add_f16(
                f"blk.{l}.ssm_beta_alpha.weight",
                [sb[1], sb[0] + sa[0]],
                lambda b=kb, a=ka: np.concatenate([_read_dense_f32(repo, b), _read_dense_f32(repo, a)], axis=0).astype("<f2").tobytes(),
            )
            add_f32(f"blk.{l}.ssm_a", [repo.tensors[f"{lp}.linear_attn.A_log"].shape[0]], lambda k=f"{lp}.linear_attn.A_log": (-np.exp(_read_dense_f32(repo, k))).astype("<f4").tobytes())
            add_f32(f"blk.{l}.ssm_dt.bias", [repo.tensors[f"{lp}.linear_attn.dt_bias"].shape[0]], lambda k=f"{lp}.linear_attn.dt_bias": _read_dense_f32(repo, k).astype("<f4").tobytes())
            add_f32(f"blk.{l}.ssm_norm.weight", [repo.tensors[f"{lp}.linear_attn.norm.weight"].shape[0]], lambda k=f"{lp}.linear_attn.norm.weight": _read_dense_f32(repo, k).astype("<f4").tobytes())
            cw_sh = repo.tensors[f"{lp}.linear_attn.conv1d.weight"].shape  # (8192, 1, 4) -> GGUF [4, 8192]
            add_f32(f"blk.{l}.ssm_conv1d.weight", [cw_sh[2], cw_sh[0]], lambda k=f"{lp}.linear_attn.conv1d.weight": _read_dense_f32(repo, k).reshape(cw_sh[0], cw_sh[2]).astype("<f4").tobytes())

        # Full self-attention (QSA) layers
        if f"{lp}.self_attn.q_proj.trellis" in repo.tensors:
            for hf_p, g_p in (
                ("q_proj", "attn_q"),
                ("k_proj", "attn_k"),
                ("v_proj", "attn_v"),
                ("o_proj", "attn_output"),
            ):
                st = f"{lp}.self_attn.{hf_p}"
                ls = repo.tensors[f"{st}.trellis"].shape
                add_f16(f"blk.{l}.{g_p}.weight", [ls[0] * 16, ls[1] * 16], lambda s=st: _reconstruct_exl3_linear_f32(repo, s).astype("<f2").tobytes())
            add_f32(f"blk.{l}.attn_q_norm.weight", [repo.tensors[f"{lp}.self_attn.q_norm.weight"].shape[0]], lambda k=f"{lp}.self_attn.q_norm.weight": _read_dense_f32(repo, k).astype("<f4").tobytes())
            add_f32(f"blk.{l}.attn_k_norm.weight", [repo.tensors[f"{lp}.self_attn.k_norm.weight"].shape[0]], lambda k=f"{lp}.self_attn.k_norm.weight": _read_dense_f32(repo, k).astype("<f4").tobytes())
            idx_st = f"{lp}.self_attn.indexer.index_qk_proj"
            if f"{idx_st}.trellis" in repo.tensors:
                li = repo.tensors[f"{idx_st}.trellis"].shape
                K_i = li[0] * 16
                add_f16(f"blk.{l}.indexer.q_proj.weight", [K_i, 512], lambda s=idx_st: _reconstruct_exl3_linear_f32(repo, s)[:512].astype("<f2").tobytes())
                add_f16(f"blk.{l}.indexer.k_proj.weight", [K_i, 128], lambda s=idx_st: _reconstruct_exl3_linear_f32(repo, s)[512:640].astype("<f2").tobytes())
                add_f32(f"blk.{l}.indexer.q_norm.weight", [128], lambda k=f"{lp}.self_attn.indexer.q_layernorm.weight": _read_dense_f32(repo, k).astype("<f4").tobytes())
                add_f32(f"blk.{l}.indexer.k_norm.weight", [128], lambda k=f"{lp}.self_attn.indexer.k_layernorm.weight": _read_dense_f32(repo, k).astype("<f4").tobytes())

    # Stream GGUF v3 header + tensor infos + aligned tensor payloads
    alignment = tpl_gf.alignment
    type_itemsize = {0: 4, 1: 2, 30: 2}
    offsets: List[int] = []
    cur_off = 0
    for gname, shape_g, tid, _ in entries:
        cur_off = align_up(cur_off, alignment)
        offsets.append(cur_off)
        if tid in type_itemsize:
            nelem = 1
            for d in shape_g:
                nelem *= d
            nb = nelem * type_itemsize[tid]
        else:
            nb = tpl_tmap[gname].expected_bytes()
            assert nb is not None
        cur_off += nb

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with out_gguf.open("wb") as out_f:
        _gguf_write_raw_metadata_copy(dense_template, out_f, len(entries))
        for (gname, shape_g, tid, _), toff in zip(entries, offsets):
            nb_name = gname.encode("utf-8")
            out_f.write(struct.pack("<Q", len(nb_name)))
            out_f.write(nb_name)
            out_f.write(struct.pack("<I", len(shape_g)))
            for d in shape_g:
                out_f.write(struct.pack("<Q", d))
            out_f.write(struct.pack("<IQ", tid, toff))
        pad0 = align_up(out_f.tell(), alignment) - out_f.tell()
        if pad0:
            out_f.write(b"\x00" * pad0)
        data_start = out_f.tell()
        for idx_i, ((gname, _, _, prod), toff) in enumerate(zip(entries, offsets)):
            cur_rel = out_f.tell() - data_start
            if toff > cur_rel:
                out_f.write(b"\x00" * (toff - cur_rel))
            out_f.write(prod())
            if (idx_i + 1) % 50 == 0 or idx_i + 1 == len(entries):
                print(f"  Dense GGUF reconstructed {idx_i + 1}/{len(entries)} tensors...", flush=True)
    print(f"Wrote companion dense GGUF -> {out_gguf} ({out_gguf.stat().st_size / (1024**3):.2f} GiB)", flush=True)


# ---------------------------------------------------------------------------
# Inspection Summary & CLI
# ---------------------------------------------------------------------------
def print_inventory(repo: LazySafetensorsRepo, inv: ExpertInventory) -> None:
    print(f"EXL3 Checkpoint: {repo.root}")
    print(f"  Shards ({len(repo.shards)}): {[s.name for s in repo.shards]}")
    print(f"  Total indexed tensors: {len(repo.tensors):,}")
    print(
        f"  Routed experts: {inv.n_layers} layers x {inv.n_expert} experts = "
        f"{inv.n_layers * inv.n_expert:,} (n_embd={inv.n_embd}, n_ff={inv.n_ff})"
    )
    cbs = collections.Counter(v[3] for v in inv.specs.values())
    print(f"  Codebooks: { {EXL3.CB_NAMES[k]: v for k, v in cbs.items()} }")
    total_bytes = 0
    tier_hist: Dict[Tuple[int, int, int], int] = collections.Counter()
    for (l, e), (gb, ub, db, _) in inv.specs.items():
        tier_hist[(gb, ub, db)] += 1
        total_bytes += compute_blob_offsets(inv.n_embd, inv.n_ff, gb, ub, db).total_bytes
    print("  Expert (gate, up, down) bpw breakdown:")
    for (gb, ub, db), cnt in sorted(tier_hist.items()):
        bs = compute_blob_offsets(inv.n_embd, inv.n_ff, gb, ub, db).total_bytes
        print(f"    ({gb/2:.1f}, {ub/2:.1f}, {db/2:.1f}) bpw -> {cnt:,} experts ({bs:,} B/blob)")
    print(f"  Projected experts.bin size: {total_bytes:,} B ({total_bytes / (1024**3):.3f} GiB)")
    print(f"  Multi-tier mixed per-expert layers: {inv.any_multi_tier}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack ExLlamaV3 (EXL3) safetensors experts into SlenderEngine v8 pack")
    ap.add_argument("--exl3-dir", required=True, type=pathlib.Path, help="Directory with EXL3 safetensors shards")
    ap.add_argument("--out-dir", type=pathlib.Path, help="Output pack directory (experts.bin + native_experts.txt)")
    ap.add_argument("--dense-template", type=pathlib.Path, default=None, help="Optional existing Qwen4 GGUF to verify/copy metadata")
    ap.add_argument("--reconstruct-dense", type=pathlib.Path, default=None, help="Optional output path for reconstructed dense GGUF")
    ap.add_argument("--inspect-only", action="store_true", help="Inspect EXL3 checkpoint headers without writing files")
    ap.add_argument("--max-layers", type=int, default=None, help="Limit layers (for testing)")
    ap.add_argument("--max-experts", type=int, default=None, help="Limit experts per layer (for testing)")
    args = ap.parse_args()

    with LazySafetensorsRepo(args.exl3_dir) as repo:
        inv = discover_experts(repo, max_layers=args.max_layers, max_experts=args.max_experts)
        print_inventory(repo, inv)
        if args.dense_template is not None:
            verify_dense_template(args.dense_template, inv)
        if args.inspect_only:
            return
        if args.out_dir is None:
            ap.error("--out-dir is required unless --inspect-only is set")
        pack_experts(repo, inv, args.out_dir)
        if args.reconstruct_dense is not None:
            reconstruct_dense_gguf(repo, inv, args.reconstruct_dense, args.dense_template)


if __name__ == "__main__":
    main()
