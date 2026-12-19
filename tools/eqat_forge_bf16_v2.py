#!/usr/bin/env python3
"""tools/eqat_forge_bf16_v2.py - True BF16 Sensitivity-Knapsack Asymmetric EfficientQAT v2 Forge.

Upgrades over v1 (tools/eqat_forge_qwen4.py):
  1. Reads TRUE native BF16 weights directly from multi-shard BF16 GGUFs (no Q8_0 double-quantization).
  2. Supports Q6_K (type 14, 210 B/256), Q5_K (type 13, 176 B/256), IQ4_XS (type 23, 136 B/256),
     and IQ3_S (type 21, 110 B/256) with independent per-layer, per-tier (gu_type, d_type).
  3. Exact Error-Delta Sensitivity Knapsack: measures exact per-expert BF16 Hessian-weighted
     output MSE under every candidate tier on GPU, then solves the provably optimal min-cost
     3-tier assignment within each layer group.
  4. Writes tier-ordered STRP v1 profile_corpus.bin (Tier 0 -> Tier 1 -> Tier 2, sorted by
     balanced routing count within each tier) so Stage 4 VRAM pools pack Tier 0 + Tier 1 first.
  5. Streams layers sequentially directly to experts.bin (zero _layer_tmp disk bloat).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import eqat_forge_qwen4 as V1  # noqa: E402

# ---------------------------------------------------------------------------
# GGML Type IDs & Block Sizes
# ---------------------------------------------------------------------------
QK_K = 256
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30

FMT_BSIZE = {
    GGML_TYPE_Q6_K: 210,
    GGML_TYPE_Q5_K: 176,
    GGML_TYPE_IQ4_XS: 136,
    GGML_TYPE_IQ3_S: 110,
}

FMT_NAME = {
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_IQ4_XS: "IQ4_XS",
    GGML_TYPE_IQ3_S: "IQ3_S",
}

SB_PER_ROLE = (512 * 2048) // QK_K  # 4096 superblocks per role per expert


def expert_blob_bytes(gu_type: int, d_type: int) -> int:
    return SB_PER_ROLE * (2 * FMT_BSIZE[gu_type] + FMT_BSIZE[d_type])


# ---------------------------------------------------------------------------
# Candidate Presets (exact per-layer-group asymmetric tier specs)
# ---------------------------------------------------------------------------
# Each group: (name, layer_list, hot_frac, warm_frac, cold_frac, (hot_gu, hot_d), (warm_gu, warm_d), (cold_gu, cold_d))
PRESETS = {
    "2a": {
        "desc": "Candidate 2A (pack_bf16_v2_18g): zero 3-bit down, zero 3-bit on L0-3 & L32-39",
        "groups": [
            ("L0-3",   list(range(0, 4)),   0.30, 0.45, 0.25,
             (GGML_TYPE_Q5_K, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS)),
            ("L4-31",  list(range(4, 32)),  0.20, 0.40, 0.40,
             (GGML_TYPE_Q5_K, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS)),
            ("L32-39", list(range(32, 40)), 0.35, 0.45, 0.20,
             (GGML_TYPE_Q5_K, GGML_TYPE_Q6_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS)),
        ],
    },
    "2b": {
        "desc": "Candidate 2B (pack_bf16_v2_no3bit): ZERO 3-bit anywhere",
        "groups": [
            ("L0-31",  list(range(0, 32)),  0.25, 0.40, 0.35,
             (GGML_TYPE_Q5_K, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS)),
            ("L32-39", list(range(32, 40)), 0.40, 0.40, 0.20,
             (GGML_TYPE_Q5_K, GGML_TYPE_Q6_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K),
             (GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS)),
        ],
    },
}


# ---------------------------------------------------------------------------
# CUDA Shared Library Loader
# ---------------------------------------------------------------------------
CUDA_SO_PATH = "/tmp/eqat_forge_cuda_v2.so"
_CUDA_LIB = None


def get_cuda_lib():
    global _CUDA_LIB
    if _CUDA_LIB is None:
        cu_src = HERE / "eqat_forge_cuda.cu"
        need_build = (not os.path.isfile(CUDA_SO_PATH)) or (
            os.path.getmtime(cu_src) > os.path.getmtime(CUDA_SO_PATH)
        )
        if need_build:
            nvcc = "/data/slenderenginestuff/.cuda12/bin/nvcc"
            if not os.path.isfile(nvcc):
                nvcc = shutil.which("nvcc") or "nvcc"
            print(f"Compiling {cu_src} -> {CUDA_SO_PATH}...", flush=True)
            subprocess.run(
                [nvcc, "-O3", "-arch=sm_120", "-shared", "-Xcompiler", "-fPIC", str(cu_src), "-o", CUDA_SO_PATH],
                check=True,
            )
        lib = ctypes.CDLL(CUDA_SO_PATH)
        lib.eqat_set_device.argtypes = [ctypes.c_int]
        lib.eqat_set_device.restype = ctypes.c_int
        lib.eqat_quantize_f32.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        ]
        lib.eqat_quantize_f32.restype = ctypes.c_int
        lib.eqat_quantize_bf16_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.eqat_quantize_bf16_batch.restype = ctypes.c_int
        _CUDA_LIB = lib
    return _CUDA_LIB


# ---------------------------------------------------------------------------
# Reference Python Q6_K Dequantizer + 0-ULP Verification for ALL 4 Formats
# ---------------------------------------------------------------------------
def py_dequantize_q6_k(raw: np.ndarray) -> np.ndarray:
    B = raw.shape[0]
    out = np.empty((B, 256), dtype=np.float32)
    for b in range(B):
        blk = raw[b]
        ql = blk[0:128]
        qh = blk[128:192]
        sc = blk[192:208].view(np.int8)
        d = np.float32(blk[208:210].view(np.float16)[0])
        for h in range(2):
            qlh = ql[64 * h : 64 * h + 64]
            qhh = qh[32 * h : 32 * h + 32]
            sch = sc[8 * h : 8 * h + 8]
            for l in range(32):
                is_ = l // 16
                q1 = int((qlh[l + 0] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32
                q2 = int((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32
                q3 = int((qlh[l + 0] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32
                q4 = int((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32
                out[b, 128 * h + l + 0] = d * np.float32(sch[is_ + 0]) * np.float32(q1)
                out[b, 128 * h + l + 32] = d * np.float32(sch[is_ + 2]) * np.float32(q2)
                out[b, 128 * h + l + 64] = d * np.float32(sch[is_ + 4]) * np.float32(q3)
                out[b, 128 * h + l + 96] = d * np.float32(sch[is_ + 6]) * np.float32(q4)
    return out


def verify_packers(ggml_lib_path: str) -> None:
    lib = ctypes.CDLL(ggml_lib_path)
    for fn_name in ("dequantize_row_q6_K", "dequantize_row_q5_K", "dequantize_row_iq4_xs", "dequantize_row_iq3_s"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None

    clib = get_cuda_lib()
    assert clib.eqat_set_device(0) == 0

    rng = np.random.default_rng(42)
    n_exp, rows, cols = 4, 16, 256
    B = (n_exp * rows * cols) // 256
    w_f32 = rng.standard_normal((n_exp, rows, cols)).astype(np.float32) * 0.04
    w_f32[0, 0, :] = 0.0
    w_f32[1, 0, ::17] *= 10.0
    bf16_u16 = np.ascontiguousarray((w_f32.view(np.uint32) >> 16).astype(np.uint16))
    w_bf16_f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
    h_cols = np.ascontiguousarray(np.exp(rng.normal(0.0, 1.5, size=(n_exp, cols))).astype(np.float32))
    h_full = np.broadcast_to(h_cols[:, None, :], (n_exp, rows, cols)).copy()

    print(f"=== Verifying ALL 4 BF16->GGML sm_120 CUDA packers against {ggml_lib_path} ===")
    for name, fmt_id, py_dq, c_name, bsize in [
        ("Q6_K",   GGML_TYPE_Q6_K,   py_dequantize_q6_k,      "dequantize_row_q6_K",   210),
        ("Q5_K",   GGML_TYPE_Q5_K,   V1.py_dequantize_q5_k,   "dequantize_row_q5_K",   176),
        ("IQ4_XS", GGML_TYPE_IQ4_XS, V1.py_dequantize_iq4_xs, "dequantize_row_iq4_xs", 136),
        ("IQ3_S",  GGML_TYPE_IQ3_S,  V1.py_dequantize_iq3_s,  "dequantize_row_iq3_s",  110),
    ]:
        out_ap = np.empty((B, bsize), dtype=np.uint8)
        out_rtn = np.empty((B, bsize), dtype=np.uint8)
        mse_ap = np.zeros(n_exp, dtype=np.float64)
        mse_rtn = np.zeros(n_exp, dtype=np.float64)
        rc1 = clib.eqat_quantize_bf16_batch(
            fmt_id, bf16_u16.ctypes.data, h_cols.ctypes.data, out_ap.ctypes.data,
            n_exp, rows, cols, 0, mse_ap.ctypes.data,
        )
        rc2 = clib.eqat_quantize_bf16_batch(
            fmt_id, bf16_u16.ctypes.data, h_cols.ctypes.data, out_rtn.ctypes.data,
            n_exp, rows, cols, 1, mse_rtn.ctypes.data,
        )
        assert rc1 == 0 and rc2 == 0, f"{name}: CUDA rc1={rc1}, rc2={rc2}"

        c_ap = np.empty((B, 256), dtype=np.float32)
        c_rtn = np.empty((B, 256), dtype=np.float32)
        c_fn = getattr(lib, c_name)
        c_fn(out_ap.ctypes.data, c_ap.ctypes.data, B * 256)
        c_fn(out_rtn.ctypes.data, c_rtn.ctypes.data, B * 256)
        py_ap = py_dq(out_ap)

        max_diff = float(np.max(np.abs(c_ap - py_ap)))
        ulp_diff = int(np.max(np.abs(c_ap.view(np.int32) - py_ap.view(np.int32))))
        assert max_diff == 0.0, f"{name}: C vs Python mismatch max_diff={max_diff} ({ulp_diff} ULP)"

        ref_mse_ap = np.sum(
            h_full.astype(np.float64) * (c_ap.reshape(n_exp, rows, cols).astype(np.float64) - w_bf16_f32.astype(np.float64)) ** 2,
            axis=(1, 2),
        )
        rel_err = float(np.max(np.abs(mse_ap - ref_mse_ap) / np.maximum(ref_mse_ap, 1e-30)))
        assert rel_err < 1e-12, f"{name}: GPU wMSE mismatch rel_err={rel_err}"

        tot_ap = float(mse_ap.sum())
        tot_rtn = float(mse_rtn.sum())
        wref = float(np.sum(h_full.astype(np.float64) * w_bf16_f32.astype(np.float64) ** 2))
        snr_ap = 10.0 * math.log10(wref / max(tot_ap, 1e-30))
        snr_rtn = 10.0 * math.log10(wref / max(tot_rtn, 1e-30))
        red = 100.0 * (1.0 - tot_ap / tot_rtn)
        assert tot_ap < tot_rtn, f"{name}: Block-AP did not beat RTN"
        print(
            f"  [{name:6s}] {bsize:3d} B/256 | C vs Py max_diff={max_diff:.1e} ({ulp_diff} ULP) | "
            f"GPU wMSE rel_err={rel_err:.2e} | Block-AP wSNR={snr_ap:5.2f} dB vs RTN={snr_rtn:5.2f} dB (wMSE -{red:5.1f}%)"
        )
    print("ALL 4 NATIVE BF16->GGML sm_120 CUDA PACKERS PASSED 0-ULP VERIFICATION!")


# ---------------------------------------------------------------------------
# Multi-Shard Native BF16 GGUF Reader
# ---------------------------------------------------------------------------
class BF16ShardReader:
    """Indexes native BF16 expert tensors across multiple GGUF shards."""

    def __init__(self, shard_paths: list[str], n_layers: int = 40, n_expert: int = 256):
        self.n_layers = n_layers
        self.n_expert = n_expert
        self._mmaps = []
        self._index: dict[str, tuple[np.memmap, int, int, list[int]]] = {}
        for sp in shard_paths:
            g = G.GGUFFile(sp)
            mm = np.memmap(sp, dtype=np.uint8, mode="r")
            self._mmaps.append(mm)
            for t in g.tensors:
                if "ffn_" in t.name and "_exps.weight" in t.name:
                    assert t.type_id == GGML_TYPE_BF16, f"{t.name}: expected BF16 (30), got {t.type_id}"
                    self._index[t.name] = (mm, g.data_start + t.offset, t.expected_bytes(), t.shape)
        # Verify all 40 layers x 3 roles are present
        for l in range(n_layers):
            for role in ("gate", "up", "down"):
                name = f"blk.{l}.ffn_{role}_exps.weight"
                assert name in self._index, f"Missing BF16 tensor {name} in shards {shard_paths}"

    def get_role_bf16(self, layer: int, role: str) -> np.ndarray:
        """Return uint16 view of shape [n_expert, rows * cols] for (layer, role)."""
        name = f"blk.{layer}.ffn_{role}_exps.weight"
        mm, off, nb, shape = self._index[name]
        # shape is [cols, rows, n_expert] -> C-contiguous order is [n_expert, rows, cols]
        arr_u16 = np.frombuffer(mm, dtype=np.uint16, count=nb // 2, offset=off)
        return arr_u16.reshape(self.n_expert, shape[1] * shape[0])


# ---------------------------------------------------------------------------
# Exact Per-Expert BF16 Hessian-Weighted MSE & Energy Table Computation
# ---------------------------------------------------------------------------
def compute_bf16_sensitivity(
    reader: BF16ShardReader,
    h_gu: np.ndarray,
    h_dn: np.ndarray,
    counts: np.ndarray,
    out_npz: str,
    n_layers: int = 40,
    n_expert: int = 256,
) -> dict[str, np.ndarray]:
    """Compute exact BF16 Hessian-weighted per-expert MSE for all needed formats on GPU 0."""
    clib = get_cuda_lib()
    assert clib.eqat_set_device(0) == 0

    all_fmts = [GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S]
    fmt_to_idx = {f: i for i, f in enumerate(all_fmts)}
    roles = [("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512)]

    # mse[role_idx, fmt_idx, layer, expert], energy[role_idx, layer, expert]
    mse = np.full((3, len(all_fmts), n_layers, n_expert), np.nan, dtype=np.float64)
    energy = np.zeros((3, n_layers, n_expert), dtype=np.float64)

    t0 = time.time()
    print("=== Computing Exact BF16 Hessian-Weighted Sensitivity Table on GPU 0 ===", flush=True)
    for l in range(n_layers):
        tl = time.time()
        # Only evaluate the formats actually used on layer l across presets 2a & 2b
        if l >= 32:
            gu_fmts = (GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS)
            dn_fmts = (GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS)
        elif l < 4:
            gu_fmts = (GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS)
            dn_fmts = (GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS)
        else:
            gu_fmts = (GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S)
            dn_fmts = (GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS)

        for r_idx, (role, rows, cols) in enumerate(roles):
            bf16_all = reader.get_role_bf16(l, role)  # [256, rows*cols] uint16
            h_src_all = h_gu[l] if role != "down" else h_dn[l]  # [256, cols] float32
            fmts_needed = gu_fmts if role != "down" else dn_fmts

            # Compute exact Hessian-weighted BF16 weight energy ||W||_H^2 per expert in 64-expert chunks
            E_CHUNK = 64
            for i0 in range(0, n_expert, E_CHUNK):
                i1 = min(i0 + E_CHUNK, n_expert)
                nb_e = i1 - i0
                raw_chunk = np.ascontiguousarray(bf16_all[i0:i1])
                h_chunk = np.ascontiguousarray(h_src_all[i0:i1], dtype=np.float32)

                # Energy in float64: sum_c h_c * (sum_r W[r,c]^2)
                w_f32 = (raw_chunk.astype(np.uint32) << 16).view(np.float32).reshape(nb_e, rows, cols)
                col_e = np.sum(w_f32.astype(np.float64) ** 2, axis=1)  # [nb_e, cols]
                energy[r_idx, l, i0:i1] = np.sum(col_e * h_chunk.astype(np.float64), axis=1)
                del w_f32, col_e

                for fmt in fmts_needed:
                    mse_chunk = np.zeros(nb_e, dtype=np.float64)
                    rc = clib.eqat_quantize_bf16_batch(
                        fmt, raw_chunk.ctypes.data, h_chunk.ctypes.data, None,
                        nb_e, rows, cols, 0, mse_chunk.ctypes.data,
                    )
                    assert rc == 0, f"Layer {l} {role} fmt={fmt}: CUDA rc={rc}"
                    mse[r_idx, fmt_to_idx[fmt], l, i0:i1] = mse_chunk

        if (l + 1) % 4 == 0 or l == n_layers - 1:
            print(f"  Scored layer {l:2d}/39 in {time.time() - tl:.2f}s (elapsed {time.time() - t0:.1f}s)", flush=True)

    np.savez(
        out_npz,
        mse=mse,
        energy=energy,
        counts=counts,
        fmts=np.array(all_fmts, dtype=np.int32),
    )
    print(f"Saved exact BF16 sensitivity table -> {out_npz} ({time.time() - t0:.1f}s)", flush=True)
    return {"mse": mse, "energy": energy, "counts": counts, "fmts": np.array(all_fmts, dtype=np.int32)}


# ---------------------------------------------------------------------------
# Exact Min-Cost 3-Tier Knapsack Assignment
# ---------------------------------------------------------------------------
def solve_exact_3tier_assignment(
    E0: np.ndarray, E1: np.ndarray, E2: np.ndarray, n_hot: int, n_cold: int
) -> np.ndarray:
    """Globally optimal 3-tier assignment minimizing sum_i E_{tier[i]}[i]
    subject to |{tier == 0}| = n_hot, |{tier == 2}| = n_cold.
    """
    N = len(E0)
    assert 0 <= n_hot and 0 <= n_cold and n_hot + n_cold <= N
    tier = np.ones(N, dtype=np.uint8)

    # Greedy initialization: top n_hot by (E1 - E0), then bottom n_cold of remaining by (E2 - E1)
    gain_hot = E1 - E0
    hot_idx = np.argsort(-gain_hot, kind="mergesort")[:n_hot]
    tier[hot_idx] = 0

    rem = np.where(tier == 1)[0]
    pen_cold = E2[rem] - E1[rem]
    cold_idx = rem[np.argsort(pen_cold, kind="mergesort")[:n_cold]]
    tier[cold_idx] = 2

    # Exact 2-swap and 3-cycle optimality polish (provably globally optimal for partition matroid!)
    for _ in range(10000):
        improved = False
        idx0 = np.where(tier == 0)[0]
        idx1 = np.where(tier == 1)[0]
        idx2 = np.where(tier == 2)[0]

        # 2-swap (0 <-> 1)
        if len(idx0) > 0 and len(idx1) > 0:
            i0 = idx0[np.argmin(E1[idx0] - E0[idx0])]
            i1 = idx1[np.argmax(E1[idx1] - E0[idx1])]
            delta = (E1[i0] + E0[i1]) - (E0[i0] + E1[i1])
            if delta < -1e-12:
                tier[i0], tier[i1] = 1, 0
                improved = True
                continue

        # 2-swap (1 <-> 2)
        if len(idx1) > 0 and len(idx2) > 0:
            i2 = idx2[np.argmax(E2[idx2] - E1[idx2])]
            i1 = idx1[np.argmin(E2[idx1] - E1[idx1])]
            delta = (E1[i2] + E2[i1]) - (E2[i2] + E1[i1])
            if delta < -1e-12:
                tier[i2], tier[i1] = 1, 2
                improved = True
                continue

        # 2-swap (0 <-> 2)
        if len(idx0) > 0 and len(idx2) > 0:
            i0 = idx0[np.argmin(E2[idx0] - E0[idx0])]
            i2 = idx2[np.argmax(E2[idx2] - E0[idx2])]
            delta = (E2[i0] + E0[i2]) - (E0[i0] + E2[i2])
            if delta < -1e-12:
                tier[i0], tier[i2] = 2, 0
                improved = True
                continue

        # 3-cycles (0->1->2->0 and 0->2->1->0)
        if len(idx0) > 0 and len(idx1) > 0 and len(idx2) > 0:
            # Cycle A: i0:0->1, i1:1->2, i2:2->0
            i0 = idx0[np.argmin(E1[idx0] - E0[idx0])]
            i1 = idx1[np.argmin(E2[idx1] - E1[idx1])]
            i2 = idx2[np.argmin(E0[idx2] - E2[idx2])]
            delta_a = (E1[i0] - E0[i0]) + (E2[i1] - E1[i1]) + (E0[i2] - E2[i2])
            if delta_a < -1e-12:
                tier[i0], tier[i1], tier[i2] = 1, 2, 0
                improved = True
                continue
            # Cycle B: i0:0->2, i2:2->1, i1:1->0
            j0 = idx0[np.argmin(E2[idx0] - E0[idx0])]
            j2 = idx2[np.argmin(E1[idx2] - E2[idx2])]
            j1 = idx1[np.argmin(E0[idx1] - E1[idx1])]
            delta_b = (E2[j0] - E0[j0]) + (E1[j2] - E2[j2]) + (E0[j1] - E1[j1])
            if delta_b < -1e-12:
                tier[j0], tier[j2], tier[j1] = 2, 1, 0
                improved = True
                continue

        if not improved:
            break

    assert int((tier == 0).sum()) == n_hot and int((tier == 2).sum()) == n_cold
    return tier


def assign_tiers_for_preset(
    preset_name: str,
    sens: dict[str, np.ndarray],
    n_layers: int = 40,
    n_expert: int = 256,
) -> tuple[np.ndarray, dict, list[tuple[int, int]]]:
    """Compute exact sensitivity-knapsack tier map [40, 256] and tier-ordered profile."""
    preset = PRESETS[preset_name]
    mse = sens["mse"]
    energy = sens["energy"]
    counts = sens["counts"]
    fmts = list(sens["fmts"])
    fmt_to_idx = {int(f): i for i, f in enumerate(fmts)}

    cls = np.ones((n_layers, n_expert), dtype=np.uint8)
    gain_hot_map = np.zeros((n_layers, n_expert), dtype=np.float64)
    pen_cold_map = np.zeros((n_layers, n_expert), dtype=np.float64)
    report = {"preset": preset_name, "desc": preset["desc"], "groups": {}}

    # Per-layer reference energy Z_role(l) = mean_e ||W_role(l, e)||_H^2
    Z = np.maximum(np.mean(energy, axis=2), 1e-12)  # [3, 40]
    layer_mean_cnt = np.maximum(np.mean(counts, axis=1), 1e-6)  # [40]

    for gname, layers, hot_f, warm_f, cold_f, hot_t, warm_t, cold_t in preset["groups"]:
        G_n = len(layers) * n_expert
        n_hot = int(round(hot_f * G_n))
        n_cold = int(round(cold_f * G_n))
        n_warm = G_n - n_hot - n_cold

        E = np.zeros((3, len(layers), n_expert), dtype=np.float64)
        for ti, (gu_t, d_t) in enumerate((hot_t, warm_t, cold_t)):
            fi_gu = fmt_to_idx[gu_t]
            fi_d = fmt_to_idx[d_t]
            for li, l in enumerate(layers):
                # Relative output error per activation, with 1.5x weight on down_proj (direct residual write)
                rel = (
                    mse[0, fi_gu, l] / Z[0, l]
                    + mse[1, fi_gu, l] / Z[1, l]
                    + 1.5 * mse[2, fi_d, l] / Z[2, l]
                )
                # Empirical-Bayes smoothed routing weight (15% uniform prior protects OOD specialists)
                eff_freq = (counts[l] + 0.15 * layer_mean_cnt[l]) / (1.15 * layer_mean_cnt[l])
                E[ti, li] = eff_freq * rel

        E0_f = E[0].reshape(-1)
        E1_f = E[1].reshape(-1)
        E2_f = E[2].reshape(-1)
        tier_flat = solve_exact_3tier_assignment(E0_f, E1_f, E2_f, n_hot, n_cold)
        tier_2d = tier_flat.reshape(len(layers), n_expert)

        # Compare exact knapsack vs naive frequency-only baseline with identical (n_hot, n_warm, n_cold)
        cnt_flat = counts[layers].reshape(-1)
        freq_order = np.argsort(-cnt_flat, kind="mergesort")
        tier_freq = np.ones(G_n, dtype=np.uint8)
        tier_freq[freq_order[:n_hot]] = 0
        tier_freq[freq_order[G_n - n_cold :]] = 2

        err_knap = float(np.sum(np.where(tier_flat == 0, E0_f, np.where(tier_flat == 1, E1_f, E2_f))))
        err_freq = float(np.sum(np.where(tier_freq == 0, E0_f, np.where(tier_freq == 1, E1_f, E2_f))))
        err_all_warm = float(np.sum(E1_f))
        err_all_cold = float(np.sum(E2_f))
        knap_vs_freq_pct = 100.0 * (1.0 - err_knap / max(err_freq, 1e-30))

        for li, l in enumerate(layers):
            cls[l] = tier_2d[li]
            gain_hot_map[l] = E[1, li] - E[0, li]
            pen_cold_map[l] = E[2, li] - E[1, li]

        hot_per_l = (tier_2d == 0).sum(axis=1)
        cold_per_l = (tier_2d == 2).sum(axis=1)
        tot_c = float(cnt_flat.sum())
        cov_hot = float(cnt_flat[tier_flat == 0].sum()) / max(tot_c, 1.0)
        cov_hw = float(cnt_flat[tier_flat <= 1].sum()) / max(tot_c, 1.0)

        report["groups"][gname] = {
            "layers": [layers[0], layers[-1]],
            "counts_tier": [n_hot, n_warm, n_cold],
            "formats": {
                "hot": [FMT_NAME[hot_t[0]], FMT_NAME[hot_t[1]]],
                "warm": [FMT_NAME[warm_t[0]], FMT_NAME[warm_t[1]]],
                "cold": [FMT_NAME[cold_t[0]], FMT_NAME[cold_t[1]]],
            },
            "per_layer_hot_min_med_max": [int(hot_per_l.min()), int(np.median(hot_per_l)), int(hot_per_l.max())],
            "per_layer_cold_min_med_max": [int(cold_per_l.min()), int(np.median(cold_per_l)), int(cold_per_l.max())],
            "traffic_cov_hot_pct": round(100.0 * cov_hot, 2),
            "traffic_cov_hot_warm_pct": round(100.0 * cov_hw, 2),
            "err_knapsack": err_knap,
            "err_freq_only": err_freq,
            "err_all_warm": err_all_warm,
            "err_all_cold": err_all_cold,
            "knapsack_vs_freq_reduction_pct": round(knap_vs_freq_pct, 2),
        }
        print(
            f"  [{preset_name}:{gname:6s}] hot={n_hot:4d} ({FMT_NAME[hot_t[0]]}/{FMT_NAME[hot_t[1]]}) "
            f"warm={n_warm:4d} ({FMT_NAME[warm_t[0]]}/{FMT_NAME[warm_t[1]]}) "
            f"cold={n_cold:4d} ({FMT_NAME[cold_t[0]]}/{FMT_NAME[cold_t[1]]}) | "
            f"Knapsack vs FreqOnly wMSE -{knap_vs_freq_pct:4.1f}% | "
            f"Traffic cov: T0={100*cov_hot:.1f}%, T0+T1={100*cov_hw:.1f}%",
            flush=True,
        )

    # Build tier-ordered profile_corpus.bin: Tier 0 first (by balanced count), then Tier 1, then Tier 2
    ranked: list[tuple[int, int]] = []
    for t_id in (0, 1, 2):
        items = []
        for l in range(n_layers):
            for e in range(n_expert):
                if cls[l, e] == t_id:
                    tie = gain_hot_map[l, e] if t_id == 0 else pen_cold_map[l, e]
                    items.append((float(counts[l, e]), float(tie), l, e))
        items.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        ranked.extend((l, e) for _, _, l, e in items)

    assert len(ranked) == n_layers * n_expert
    return cls, report, ranked


# ---------------------------------------------------------------------------
# Streaming Single-GPU BF16 Asymmetric v7 Pack Forger (zero _layer_tmp bloat!)
# ---------------------------------------------------------------------------
def forge_preset_pack(
    preset_name: str,
    reader: BF16ShardReader,
    h_gu: np.ndarray,
    h_dn: np.ndarray,
    sens: dict[str, np.ndarray],
    dense_pack: str,
    out_dir: str,
    rtn: bool = False,
    n_layers: int = 40,
    n_expert: int = 256,
) -> dict:
    clib = get_cuda_lib()
    assert clib.eqat_set_device(0) == 0

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Forging BF16 v2 Pack [{preset_name}] -> {out} ===", flush=True)
    cls, report, ranked = assign_tiers_for_preset(preset_name, sens, n_layers, n_expert)

    # Map each layer -> [(hot_gu, hot_d), (warm_gu, warm_d), (cold_gu, cold_d)]
    layer_tier_fmts: dict[int, list[tuple[int, int]]] = {}
    for _, layers, _, _, _, hot_t, warm_t, cold_t in PRESETS[preset_name]["groups"]:
        for l in layers:
            layer_tier_fmts[l] = [hot_t, warm_t, cold_t]

    # Hardlink dense metadata from UD-Q4_K_M pack_q4 (identical dense weights, zero extra disk!)
    dp = pathlib.Path(dense_pack)
    for fname in ("dense.bin", "index.txt", "conversions.json", "compat-bf16.json"):
        src_f = dp / fname
        dst_f = out / fname
        if src_f.is_file() and not dst_f.exists():
            try:
                os.link(src_f, dst_f)
            except OSError:
                shutil.copy2(src_f, dst_f)
    tok_src = dp / "tokenizer"
    tok_dst = out / "tokenizer"
    if tok_src.is_dir() and not tok_dst.exists():
        shutil.copytree(tok_src, tok_dst)

    # Stream layers 0..39 sequentially directly into experts.bin.tmp (zero _layer_tmp disk peak!)
    t_all = time.time()
    lines = []
    off = 0
    exp_tmp = out / "experts.bin.tmp"
    tier_bytes_total = [0, 0, 0]

    with open(exp_tmp, "wb") as fo:
        for l in range(n_layers):
            tl = time.time()
            tf = layer_tier_fmts[l]  # [(h_gu, h_d), (w_gu, w_d), (c_gu, c_d)]
            b_hot = expert_blob_bytes(tf[0][0], tf[0][1])
            b_warm = expert_blob_bytes(tf[1][0], tf[1][1])
            b_cold = expert_blob_bytes(tf[2][0], tf[2][1])
            lines.append(
                f"{l} {tf[0][0]} {tf[0][1]} {off} {b_hot} "
                f"{tf[1][0]} {tf[1][1]} {b_warm} "
                f"{tf[2][0]} {tf[2][1]} {b_cold}"
            )

            bf16_roles = {r: reader.get_role_bf16(l, r) for r in ("gate", "up", "down")}
            cls_l = cls[l]
            q_blobs: list[bytes | None] = [None] * n_expert

            for tier_id in (0, 1, 2):
                e_ids = np.where(cls_l == tier_id)[0]
                if len(e_ids) == 0:
                    continue
                gu_fmt, d_fmt = tf[tier_id]
                E_CHUNK = 64
                for i0 in range(0, len(e_ids), E_CHUNK):
                    batch_e = e_ids[i0 : i0 + E_CHUNK]
                    nb_e = len(batch_e)
                    role_out = {}
                    for role, rows, cols, fmt in [
                        ("gate", 512, 2048, gu_fmt),
                        ("up",   512, 2048, gu_fmt),
                        ("down", 2048, 512, d_fmt),
                    ]:
                        raw_slice = np.ascontiguousarray(bf16_roles[role][batch_e])
                        h_src = np.ascontiguousarray(
                            h_gu[l, batch_e] if role != "down" else h_dn[l, batch_e],
                            dtype=np.float32,
                        )
                        out_arr = np.empty((nb_e, SB_PER_ROLE * FMT_BSIZE[fmt]), dtype=np.uint8)
                        rc = clib.eqat_quantize_bf16_batch(
                            fmt, raw_slice.ctypes.data, h_src.ctypes.data, out_arr.ctypes.data,
                            nb_e, rows, cols, 1 if rtn else 0, None,
                        )
                        assert rc == 0, f"Layer {l} tier {tier_id} {role}: CUDA rc={rc}"
                        role_out[role] = out_arr
                    for k, e in enumerate(batch_e):
                        blob = (
                            role_out["gate"][k].tobytes()
                            + role_out["up"][k].tobytes()
                            + role_out["down"][k].tobytes()
                        )
                        q_blobs[int(e)] = blob

            layer_bytes = 0
            for e in range(n_expert):
                b = q_blobs[e]
                assert b is not None
                fo.write(b)
                layer_bytes += len(b)
                tier_bytes_total[int(cls_l[e])] += len(b)

            expected = (
                int((cls_l == 0).sum()) * b_hot
                + int((cls_l == 1).sum()) * b_warm
                + int((cls_l == 2).sum()) * b_cold
            )
            assert layer_bytes == expected, f"Layer {l}: wrote {layer_bytes} B != expected {expected} B"
            off += layer_bytes

            if (l + 1) % 8 == 0 or l == n_layers - 1:
                print(
                    f"  [{preset_name}] layer {l:2d}/39 forged in {time.time() - tl:.2f}s "
                    f"(elapsed {time.time() - t_all:.1f}s, written {off / 2**30:.3f} GiB)",
                    flush=True,
                )

        fo.flush()
        os.fsync(fo.fileno())

    exp_tmp.replace(out / "experts.bin")

    # Write expert_quants.bin
    qtmp = out / "expert_quants.bin.tmp"
    qtmp.write_bytes(cls.tobytes())
    qtmp.replace(out / "expert_quants.bin")

    # Write native_experts.txt v7
    mode_str = "RTN-control" if rtn else "BF16-EfficientQAT-v2"
    head = (
        f"# slender native experts v7: layer gu_type d_type offset blob_bytes "
        f"warm_gu_type warm_d_type warm_blob_bytes cold_gu_type cold_d_type cold_blob_bytes "
        f"(n_expert {n_expert}, total {off}; {mode_str} preset={preset_name})\n"
    )
    ntmp = out / "native_experts.txt.tmp"
    ntmp.write_text(head + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    ntmp.replace(out / "native_experts.txt")

    # Write tier-ordered STRP v1 profile_corpus.bin (Tier 0 -> Tier 1 -> Tier 2)
    V1.write_strp_profile(str(out / "profile_corpus.bin"), ranked, n_layers, n_expert)

    # Save detailed forge metadata report
    report["total_routed_bytes"] = off
    report["total_routed_gib"] = round(off / (2**30), 4)
    report["tier_counts"] = [int((cls == 0).sum()), int((cls == 1).sum()), int((cls == 2).sum())]
    report["tier_gib"] = [round(b / (2**30), 4) for b in tier_bytes_total]
    report["forge_seconds"] = round(time.time() - t_all, 2)
    (out / "forge_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"FORGE COMPLETE [{preset_name}] in {time.time() - t_all:.1f}s!\n"
        f"  experts.bin : {off / 2**30:.3f} GiB ({off:,} B)\n"
        f"  Tier 0 (hot): {report['tier_counts'][0]:4d} experts ({report['tier_gib'][0]:.3f} GiB)\n"
        f"  Tier 1 (wrm): {report['tier_counts'][1]:4d} experts ({report['tier_gib'][1]:.3f} GiB)\n"
        f"  Tier 2 (cld): {report['tier_counts'][2]:4d} experts ({report['tier_gib'][2]:.3f} GiB)\n"
        f"  profile     : {out / 'profile_corpus.bin'} (Tier 0 -> Tier 1 -> Tier 2)",
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser(description="True BF16 Sensitivity-Knapsack Asymmetric EfficientQAT v2 Forge")
    ap.add_argument("--verify-packers", action="store_true", help="0-ULP verify Q6_K/Q5_K/IQ4_XS/IQ3_S against libggml-base.so")
    ap.add_argument("--ggml-lib", default="/data/slenderenginestuff/llama.cpp/build/bin/libggml-base.so")
    ap.add_argument("--bf16-shards", nargs="+", help="BF16 GGUF shard paths covering layers 0..39")
    ap.add_argument("--imatrix", help="Balanced 6-domain per-expert imatrix GGUF")
    ap.add_argument("--sensitivity-cache", help="Path to save/load exact BF16 sensitivity .npz table")
    ap.add_argument("--dense-pack", default="/data/models/qwen4-35b-a3b-ud-q4km/pack_q4")
    ap.add_argument("--preset", choices=["2a", "2b"], help="Single preset to forge")
    ap.add_argument("--out", help="Output pack directory (for --preset)")
    ap.add_argument("--out-root", help="Output root directory (for --forge-both: creates pack_bf16_v2_18g and pack_bf16_v2_no3bit)")
    ap.add_argument("--forge-both", action="store_true", help="Forge BOTH Candidate 2A and Candidate 2B sequentially on GPU 0")
    ap.add_argument("--rtn", action="store_true", help="Build RTN control instead of Block-AP")
    args = ap.parse_args()

    if args.verify_packers:
        verify_packers(args.ggml_lib)
        if not args.preset and not args.forge_both:
            return

    assert args.bf16_shards and args.imatrix, "--bf16-shards and --imatrix are required for forging"
    print(f"Loading balanced imatrix from {args.imatrix}...", flush=True)
    h_gu, h_dn, counts = V1.load_imatrix_gguf(args.imatrix, 40, 256)
    visited = int((counts > 0).sum())
    print(
        f"  Visited experts: {visited}/10240 ({100.0 * visited / 10240:.2f}%), "
        f"total routed calls: {int(counts.sum()):,}, "
        f"min/med/max count: {int(counts.min())}/{int(np.median(counts))}/{int(counts.max())}",
        flush=True,
    )

    reader = BF16ShardReader(args.bf16_shards, 40, 256)

    cache_path = args.sensitivity_cache or (
        str(pathlib.Path(args.out_root or args.out) / "bf16_sensitivity_v2.npz")
    )
    if os.path.isfile(cache_path):
        print(f"Loading cached BF16 sensitivity table from {cache_path}...", flush=True)
        d = np.load(cache_path)
        sens = {k: d[k] for k in d.files}
    else:
        pathlib.Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        sens = compute_bf16_sensitivity(reader, h_gu, h_dn, counts, cache_path, 40, 256)

    if args.forge_both:
        assert args.out_root, "--out-root is required with --forge-both"
        root = pathlib.Path(args.out_root)
        forge_preset_pack("2a", reader, h_gu, h_dn, sens, args.dense_pack, str(root / "pack_bf16_v2_18g"), args.rtn)
        forge_preset_pack("2b", reader, h_gu, h_dn, sens, args.dense_pack, str(root / "pack_bf16_v2_no3bit"), args.rtn)
    elif args.preset:
        assert args.out, "--out is required with --preset"
        forge_preset_pack(args.preset, reader, h_gu, h_dn, sens, args.dense_pack, args.out, args.rtn)


if __name__ == "__main__":
    main()
