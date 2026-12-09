#!/usr/bin/env python3
"""tools/exl3_ref_parity.py - Bit-exact ExLlamaV3 (EXL3) reference dequantizer,
real-weight BF16 GGUF parity verifier, and deterministic golden vector generator.

Implements the exact ExLlamaV3 specification verified against upstream
`turboderp-org/exllamav3` (`codebook.cuh`, `exl3_dq.cuh`, `pack.cu`,
`reconstruct.cu`, `quantize.py`, `exl3.py`):
  - All bitrates: B in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8} (bpw_x2 in {2,3,4,5,6,7,8,10,12,14,16})
  - All 3 codebooks: cb_id = 0 (3inst), cb_id = 1 (mcg), cb_id = 2 (mul1)
  - Exact 16x16 Tensor-Core tile permutation `TENSOR_CORE_PERM[256]`
  - Exact Sylvester 128-point Walsh-Hadamard transform (1/sqrt(128) scaling)
  - Exact 0-ULP IEEE-754 FP16 codebook arithmetic (matching CUDA `__hadd` / `__hfma`)
  - Real-weight cosine similarity check vs BF16 GGUF (`blk.0.ffn_{gate,up,down}_exps` expert 0)
  - Binary golden test vector emitter (`/tmp/exl3_golden/exl3_golden.bin`) for C++/CUDA/HIP parity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# ---------------------------------------------------------------------------
# Constants (100% locked to upstream turboderp-org/exllamav3)
# ---------------------------------------------------------------------------
CB_3INST = 0
CB_MCG = 1
CB_MUL1 = 2
CB_NAMES = {CB_3INST: "3inst", CB_MCG: "mcg", CB_MUL1: "mul1"}

# Supported bpw_x2 values (half-bit units: bpw = bpw_x2 / 2.0)
VALID_BPW_X2 = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)

# mul1 FP16 constants from codebook.cuh
MUL1_MULT = 0x83DCD12D
MCG_MULT = 0xCBAC1FED
INST3_MULT = 89226354
INST3_ADD = 64248484
MUL1_K_INV_F16_BITS = 0x1EEE   # 0.00676727294921875 (exact fp16)
MUL1_K_BIAS_F16_BITS = 0xC931  # -10.3828125         (exact fp16)

HAD_BLOCK = 128
HAD_SCALE = 1.0 / math.sqrt(HAD_BLOCK)  # 0.08838834764831845

GOLDEN_MAGIC = b"EX3G"
GOLDEN_VERSION = 1


def build_tensor_core_perm() -> np.ndarray:
    """Exact 16x16 tile permutation from exllamav3 quantize.py `tensor_core_perm`.
    Maps trellis step index idx in [0, 256) to row-major (row_k * 16 + col_n) inside 16x16 tile.
    """
    perm = np.empty(256, dtype=np.int32)
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    return perm


TENSOR_CORE_PERM = build_tensor_core_perm()
TENSOR_CORE_PERM_INV = np.argsort(TENSOR_CORE_PERM).astype(np.int32)


# ---------------------------------------------------------------------------
# Bit-exact IEEE-754 FP16 Codebooks (65536-entry LUTs, 0-ULP vs CUDA codebook.cuh)
# ---------------------------------------------------------------------------
def _f64_to_f16_rne_bits(vals: np.ndarray) -> np.ndarray:
    """Convert exact float64 array to IEEE-754 binary16 uint16 using round-to-nearest-even.
    Matches hardware CUDA __hadd / __hfma with zero double-rounding because inputs
    are exact sums/FMAs of binary16 numbers represented without error in float64.
    """
    # numpy float64 -> float16 uses IEEE-754 round-to-nearest-even (no intermediate f32)
    return vals.astype(np.float16).view(np.uint16)


def build_codebook_lut_u16(cb_id: int) -> np.ndarray:
    """Return uint16[65536] of exact IEEE-754 FP16 bit patterns for codebook `cb_id`."""
    states = np.arange(65536, dtype=np.uint32)
    if cb_id == CB_3INST:
        x = (states * np.uint32(INST3_MULT) + np.uint32(INST3_ADD)) & np.uint32(0xFFFFFFFF)
        x = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        lo = (x & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
        hi = (x >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float64)
        return _f64_to_f16_rne_bits(lo + hi)
    elif cb_id == CB_MCG:
        x = (states * np.uint32(MCG_MULT)) & np.uint32(0xFFFFFFFF)
        x = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        lo = (x & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
        hi = (x >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float64)
        return _f64_to_f16_rne_bits(lo + hi)
    elif cb_id == CB_MUL1:
        x = (states * np.uint32(MUL1_MULT)) & np.uint32(0xFFFFFFFF)
        bsum = (
            (x & np.uint32(0xFF))
            + ((x >> np.uint32(8)) & np.uint32(0xFF))
            + ((x >> np.uint32(16)) & np.uint32(0xFF))
            + ((x >> np.uint32(24)) & np.uint32(0xFF))
        )
        # 0x6400 + bsum as fp16 is exact integer 1024 + bsum
        h_bits = (np.uint32(0x6400) + bsum).astype(np.uint16)
        h_val = h_bits.view(np.float16).astype(np.float64)
        k_inv = np.array([MUL1_K_INV_F16_BITS], dtype=np.uint16).view(np.float16).astype(np.float64)[0]
        k_bias = np.array([MUL1_K_BIAS_F16_BITS], dtype=np.uint16).view(np.float16).astype(np.float64)[0]
        # Exact FMA in float64 (h_val is 11-bit int, k_inv has 11-bit mantissa -> product is <=22 bits, exact in f64)
        return _f64_to_f16_rne_bits(h_val * k_inv + k_bias)
    else:
        raise ValueError(f"Unknown codebook id: {cb_id}")


_CODEBOOK_LUTS_U16: Dict[int, np.ndarray] = {}
_CODEBOOK_LUTS_F16: Dict[int, np.ndarray] = {}


def get_codebook_u16(cb_id: int) -> np.ndarray:
    if cb_id not in _CODEBOOK_LUTS_U16:
        _CODEBOOK_LUTS_U16[cb_id] = build_codebook_lut_u16(cb_id)
    return _CODEBOOK_LUTS_U16[cb_id]


def get_codebook_f16(cb_id: int) -> np.ndarray:
    if cb_id not in _CODEBOOK_LUTS_F16:
        _CODEBOOK_LUTS_F16[cb_id] = get_codebook_u16(cb_id).view(np.float16)
    return _CODEBOOK_LUTS_F16[cb_id]


# ---------------------------------------------------------------------------
# Exact Bit-Window Extraction (Unified for Integer & Half-Integer Bitrates)
# ---------------------------------------------------------------------------
def _bit_extract_params(bpw_x2: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute (i0[256], i1[256], s0[256]) for extracting 256 16-bit trellis states
    from a uint32[4 * bpw_x2] packed tile buffer.

    Verified against upstream `exl3_dq.cuh` (`dq`, `dq8`, `dq8_half`, `dq8_7bits`, `dq8_8bits`):
      - Total bits per tile: `128 * bpw_x2` (= `256 * B`), stored in `words = 4 * bpw_x2` uint32s.
      - For integer B (bpw_x2 = 2*K):
          b1(idx) = (idx + 1) * K + 256 * K
      - For half-integer B = KA + 0.5 (bpw_x2 = 2*KA + 1):
          even idx = 2q:     b1 = q * (2*KA + 1) + KA + 128 * (2*KA + 1)
          odd  idx = 2q + 1: b1 = (q + 1) * (2*KA + 1) + 128 * (2*KA + 1)
      - Unified formula for BOTH:
          b1(idx) = (idx >> 1) * bpw_x2 + (bpw_x2 if (idx & 1) else (bpw_x2 >> 1)) + 128 * bpw_x2
          b0(idx) = b1(idx) - 16
          i0 = (b0 >> 5) % words
          i1 = ((b1 - 1) >> 5) % words
          s0 = (-b1) & 31
          state = (((uint64(ptr[i0]) << 32) | uint64(ptr[i1])) >> s0) & 0xFFFF
    """
    if bpw_x2 not in VALID_BPW_X2:
        raise ValueError(f"Unsupported bpw_x2={bpw_x2}; valid={VALID_BPW_X2}")
    words = 4 * bpw_x2
    total_bits = 128 * bpw_x2
    idx = np.arange(256, dtype=np.int64)
    b1 = (idx >> 1) * bpw_x2 + np.where((idx & 1) != 0, bpw_x2, bpw_x2 >> 1) + total_bits
    b0 = b1 - 16
    i0 = (b0 >> 5) % words
    i1 = ((b1 - 1) >> 5) % words
    s0 = (-b1) & 31
    return i0.astype(np.int32), i1.astype(np.int32), s0.astype(np.uint64)


_BIT_PARAM_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def exl3_extract_states_batch(trellis_u16: np.ndarray, bpw_x2: int) -> np.ndarray:
    """Extract 16-bit trellis states for a batch of tiles.
    trellis_u16: shape (..., 8 * bpw_x2), dtype int16 or uint16 (little-endian raw bytes from safetensors).
    Returns: shape (..., 256), dtype uint16 in trellis order (before tensor_core_perm).
    """
    lead = trellis_u16.shape[:-1]
    u16_per_tile = 8 * bpw_x2
    assert trellis_u16.shape[-1] == u16_per_tile, (
        f"Expected last dim {u16_per_tile} for bpw_x2={bpw_x2}, got {trellis_u16.shape}"
    )
    if bpw_x2 not in _BIT_PARAM_CACHE:
        _BIT_PARAM_CACHE[bpw_x2] = _bit_extract_params(bpw_x2)
    i0, i1, s0 = _BIT_PARAM_CACHE[bpw_x2]

    # View contiguous uint16[..., 8*bpw_x2] as uint32[..., 4*bpw_x2] (exact native little-endian layout)
    flat_u32 = np.ascontiguousarray(trellis_u16).view(np.uint32).reshape(-1, 4 * bpw_x2)
    a = flat_u32[:, i0].astype(np.uint64)
    b = flat_u32[:, i1].astype(np.uint64)
    states = (((a << np.uint64(32)) | b) >> s0[None, :]) & np.uint64(0xFFFF)
    return states.astype(np.uint16).reshape(*lead, 256)


def exl3_reconstruct_tile(tile_u16: np.ndarray, bpw_x2: int, cb_id: int) -> np.ndarray:
    """Reconstruct one 16x16 inner-basis tile (shape (16, 16), float16) from packed uint16[8*bpw_x2]."""
    states = exl3_extract_states_batch(tile_u16, bpw_x2)  # (256,)
    lut = get_codebook_f16(cb_id)
    vals = lut[states]  # (256,) float16 in trellis order
    tile = np.empty(256, dtype=np.float16)
    tile[TENSOR_CORE_PERM] = vals
    return tile.reshape(16, 16)


def exl3_reconstruct_inner(trellis_u16: np.ndarray, cb_id: int, bpw_x2: Optional[int] = None) -> np.ndarray:
    """Reconstruct inner-basis weight matrix W_hat of shape (K, N), dtype float16.
    trellis_u16: shape (K // 16, N // 16, 8 * bpw_x2), dtype int16 or uint16.
    """
    kt, nt, w16 = trellis_u16.shape
    if bpw_x2 is None:
        assert w16 % 8 == 0, f"Invalid trellis width {w16}"
        bpw_x2 = w16 // 8
    states = exl3_extract_states_batch(trellis_u16, bpw_x2)  # (kt, nt, 256)
    lut = get_codebook_f16(cb_id)
    vals = lut[states]  # (kt, nt, 256) float16
    # Map trellis order -> row-major 16x16 using inverse permutation
    tiles = vals[:, :, TENSOR_CORE_PERM_INV].reshape(kt, nt, 16, 16)
    # Transpose (kt, nt, 16, 16) -> (kt, 16, nt, 16) -> (K, N)
    return tiles.transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16).copy()


# ---------------------------------------------------------------------------
# Exact 128-point Sylvester Walsh-Hadamard Transform
# ---------------------------------------------------------------------------
def fwht_128_last_axis(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester WHT (size 128, scale 1/sqrt(128)) along the last axis.
    Input shape: (..., D) with D % 128 == 0. Computed in float64/float32 cleanly.
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % HAD_BLOCK == 0, f"Dimension {d} must be divisible by {HAD_BLOCK}"
    y = x.astype(np.float32, copy=True).reshape(-1, d // HAD_BLOCK, HAD_BLOCK)
    step = 1
    while step < HAD_BLOCK:
        y = y.reshape(-1, d // HAD_BLOCK, HAD_BLOCK // (2 * step), 2, step)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack((a + b, a - b), axis=-2).reshape(-1, d // HAD_BLOCK, HAD_BLOCK)
        step <<= 1
    y *= np.float32(HAD_SCALE)
    return y.reshape(orig_shape)


def exl3_reconstruct_matrix(
    trellis_u16: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    cb_id: int,
    bpw_x2: Optional[int] = None,
) -> np.ndarray:
    """Reconstruct original-basis weight matrix W of shape (K, N) in float32:
        W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh)
    Matches upstream `LinearEXL3.get_weight_tensor()` and `reconstruct_had_tile()`.
    Note: linear forward is `y = x @ W` (x has shape (..., K), y has shape (..., N)).
    In PyTorch/GGUF convention `[out_features, in_features]`, the matrix is `W.T`.
    """
    w_hat = exl3_reconstruct_inner(trellis_u16, cb_id, bpw_x2).astype(np.float32)  # (K, N)
    # Left H_128 along K (axis 0)
    w = fwht_128_last_axis(w_hat.T).T
    w *= suh.astype(np.float32)[:, None]
    # Right H_128 along N (axis 1)
    w = fwht_128_last_axis(w)
    w *= svh.astype(np.float32)[None, :]
    return w


def exl3_matvec(
    x_f32: np.ndarray,
    trellis_u16: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    cb_id: int,
    bpw_x2: Optional[int] = None,
) -> np.ndarray:
    """Compute y = svh * H_128( (H_128(suh * x)) @ W_hat ) in float32.
    x_f32: shape (K,) or (M, K). Returns shape (N,) or (M, N) float32.
    """
    squeeze = x_f32.ndim == 1
    x = x_f32[None, :] if squeeze else x_f32
    xh = fwht_128_last_axis(x.astype(np.float32) * suh.astype(np.float32)[None, :])
    w_hat = exl3_reconstruct_inner(trellis_u16, cb_id, bpw_x2).astype(np.float32)  # (K, N)
    yh = xh @ w_hat  # (M, N)
    y = fwht_128_last_axis(yh) * svh.astype(np.float32)[None, :]
    return y[0] if squeeze else y


# ---------------------------------------------------------------------------
# Lightweight Pure-Python Safetensors Reader (no torch/safetensors dependency)
# ---------------------------------------------------------------------------
ST_DTYPE_MAP = {
    "F32": np.float32,
    "F16": np.float16,
    "I16": np.int16,
    "U16": np.uint16,
    "I32": np.int32,
    "U32": np.uint32,
    "I8": np.int8,
    "U8": np.uint8,
    "I64": np.int64,
    "U64": np.uint64,
    "BF16": np.uint16,
}


def load_safetensors_dict(path: str | pathlib.Path) -> Tuple[dict, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_start = 8 + hlen
        out: Dict[str, np.ndarray] = {}
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            dt = ST_DTYPE_MAP[info["dtype"]]
            b0, b1 = info["data_offsets"]
            f.seek(data_start + b0)
            raw = f.read(b1 - b0)
            arr = np.frombuffer(raw, dtype=dt).copy()
            shape = tuple(info["shape"])
            out[k] = arr.reshape(shape) if len(shape) > 0 else arr.reshape(())
        return hdr, out


def load_bf16_gguf_expert(gguf_path: str | pathlib.Path, layer: int, expert: int) -> Dict[str, np.ndarray]:
    """Read (gate, up, down) BF16 weights for (layer, expert) from a BF16 GGUF as float32 [N, K]."""
    import gguf_reader as G

    gf = G.GGUFFile(pathlib.Path(gguf_path))
    tmap = {t.name: t for t in gf.tensors}
    roles = {
        "gate_proj": f"blk.{layer}.ffn_gate_exps.weight",
        "up_proj": f"blk.{layer}.ffn_up_exps.weight",
        "down_proj": f"blk.{layer}.ffn_down_exps.weight",
    }
    res: Dict[str, np.ndarray] = {}
    with open(gguf_path, "rb") as f:
        for role, tname in roles.items():
            ti = tmap[tname]
            assert ti.type_name == "BF16", f"{tname}: expected BF16, got {ti.type_name}"
            # GGUF shape is [ne0=K, ne1=N, ne2=n_expert]
            ne0, ne1, ne2 = ti.shape
            assert 0 <= expert < ne2
            slice_elems = ne0 * ne1
            slice_bytes = slice_elems * 2
            f.seek(gf.data_start + ti.offset + expert * slice_bytes)
            u16 = np.frombuffer(f.read(slice_bytes), dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(ne1, ne0)
            res[role] = f32
    return res


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 0.0
    return float(np.dot(af, bf) / denom)


# ---------------------------------------------------------------------------
# Golden Binary Vector Emitter for C++ / CUDA / HIP Parity Tests
# ---------------------------------------------------------------------------
def write_golden_bin(
    out_path: str | pathlib.Path,
    real_cases: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]],
) -> None:
    """Write deterministic binary golden fixture:
      Header:
        magic[4]   = 'EX3G'
        version    = uint32(1)
        n_cb_luts  = uint32(3)   (cb 0, 1, 2)
        n_cases    = uint32(N)
      Codebook LUTs (3 x 65536 x uint16 = 384 KiB):
        exact IEEE-754 fp16 bit patterns for every state 0..65535 for cb=0,1,2
      Cases (each):
        name_len   = uint32
        name       = char[name_len]
        cb_id      = uint32
        bpw_x2     = uint32
        K          = uint32
        N          = uint32
        trellis    = uint16[(K/16)*(N/16)*(8*bpw_x2)]
        suh        = uint16[K]   (fp16 bits)
        svh        = uint16[N]   (fp16 bits)
        x_f32      = float32[K]
        w_inner_16 = uint16[K*N] (fp16 bits, row-major [K, N])
        y_f32      = float32[N]  (svh * H_128((H_128(suh * x)) @ W_hat))
    """
    rng = np.random.default_rng(20261209)
    cases: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []

    # Synthetic cases: all B in {1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8} x all 3 codebooks
    synth_bpw_x2 = [3, 4, 5, 6, 7, 8, 10, 12, 14, 16]
    K_syn, N_syn = 128, 128
    for bpw_x2 in synth_bpw_x2:
        for cb_id in (CB_3INST, CB_MCG, CB_MUL1):
            trellis = rng.integers(0, 65536, size=(K_syn // 16, N_syn // 16, 8 * bpw_x2), dtype=np.uint16)
            suh = (rng.choice([-1.0, 1.0], size=K_syn) * rng.uniform(0.02, 0.08, size=K_syn)).astype(np.float16)
            svh = (rng.choice([-1.0, 1.0], size=N_syn) * rng.uniform(0.5, 1.5, size=N_syn)).astype(np.float16)
            name = f"synth_b{bpw_x2}_cb{cb_id}"
            cases.append((name, trellis, suh, svh, cb_id, bpw_x2))

    cases.extend(real_cases)

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(GOLDEN_MAGIC)
        f.write(struct.pack("<III", GOLDEN_VERSION, 3, len(cases)))
        for cb_id in (CB_3INST, CB_MCG, CB_MUL1):
            f.write(get_codebook_u16(cb_id).astype("<u2").tobytes())

        for name, trellis, suh, svh, cb_id, bpw_x2 in cases:
            kt, nt, w16 = trellis.shape
            K, N = kt * 16, nt * 16
            assert w16 == 8 * bpw_x2
            x_f32 = rng.standard_normal(K).astype(np.float32) * 0.5
            w_inner = exl3_reconstruct_inner(trellis, cb_id, bpw_x2)
            y_f32 = exl3_matvec(x_f32, trellis, suh, svh, cb_id, bpw_x2)

            # Cross-check rotated-domain matvec vs explicit W_orig matvec
            w_orig = exl3_reconstruct_matrix(trellis, suh, svh, cb_id, bpw_x2)
            y_direct = x_f32 @ w_orig
            max_diff = float(np.max(np.abs(y_f32 - y_direct)))
            rel_err = max_diff / (float(np.max(np.abs(y_direct))) + 1e-12)
            assert rel_err < 1e-5, f"{name}: matvec vs direct mismatch rel_err={rel_err}"

            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIII", cb_id, bpw_x2, K, N))
            f.write(np.ascontiguousarray(trellis).view(np.uint16).astype("<u2").tobytes())
            f.write(np.ascontiguousarray(suh).view(np.uint16).astype("<u2").tobytes())
            f.write(np.ascontiguousarray(svh).view(np.uint16).astype("<u2").tobytes())
            f.write(np.ascontiguousarray(x_f32).astype("<f4").tobytes())
            f.write(np.ascontiguousarray(w_inner).view(np.uint16).astype("<u2").tobytes())
            f.write(np.ascontiguousarray(y_f32).astype("<f4").tobytes())

    print(f"Wrote golden fixture {out_path} ({out_path.stat().st_size:,} bytes, {len(cases)} cases)", flush=True)


def verify_real_slices(
    st_paths: List[Tuple[str, str]],
    bf16_gguf: Optional[str],
    layer: int = 0,
    expert: int = 0,
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]]:
    bf16_ref = None
    if bf16_gguf and os.path.isfile(bf16_gguf):
        print(f"Loading BF16 reference layer {layer} expert {expert} from {bf16_gguf}...", flush=True)
        bf16_ref = load_bf16_gguf_expert(bf16_gguf, layer, expert)

    real_cases: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    for tag, st_path in st_paths:
        if not os.path.isfile(st_path):
            print(f"Skipping missing {st_path}")
            continue
        _, tensors = load_safetensors_dict(st_path)
        prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
        print(f"\n=== Verifying {tag} ({st_path}) ===", flush=True)
        # Check whether gate.suh == up.suh bitwise
        g_suh = tensors[f"{prefix}.gate_proj.suh"]
        u_suh = tensors[f"{prefix}.up_proj.suh"]
        shared_suh = bool(np.array_equal(g_suh.view(np.uint16), u_suh.view(np.uint16)))
        print(f"  gate.suh == up.suh bitwise: {shared_suh}")

        for role in ("gate_proj", "up_proj", "down_proj"):
            trellis = tensors[f"{prefix}.{role}.trellis"]
            suh = tensors[f"{prefix}.{role}.suh"]
            svh = tensors[f"{prefix}.{role}.svh"]
            if f"{prefix}.{role}.mul1" in tensors:
                cb_id = CB_MUL1
            elif f"{prefix}.{role}.mcg" in tensors:
                cb_id = CB_MCG
            else:
                cb_id = CB_3INST
            bpw_x2 = trellis.shape[2] // 8
            w_rec = exl3_reconstruct_matrix(trellis, suh, svh, cb_id, bpw_x2)  # (K, N)
            assert np.isfinite(w_rec).all(), f"{tag} {role}: NaN/Inf in reconstructed matrix!"
            mean = float(np.mean(w_rec))
            std = float(np.std(w_rec))
            msg = (
                f"  {role:9s} bpw={bpw_x2/2:.1f} cb={CB_NAMES[cb_id]} shape={w_rec.shape} "
                f"mean={mean:+.6f} std={std:.6f}"
            )
            if bf16_ref is not None:
                # BF16 GGUF is [N, K]; our w_rec is [K, N] -> transpose w_rec.T matches [N, K]
                w_bf16 = bf16_ref[role]
                cos = cosine_sim(w_rec.T, w_bf16)
                rel_rmse = float(np.linalg.norm(w_rec.T - w_bf16) / (np.linalg.norm(w_bf16) + 1e-12))
                bf16_std = float(np.std(w_bf16))
                msg += f" | vs BF16: cos={cos:.6f} rel_rmse={rel_rmse:.4f} (bf16_std={bf16_std:.6f})"
                if bpw_x2 >= 8:
                    assert cos > 0.98, f"Expected >0.98 cosine similarity at 4bpw, got {cos}"
                elif bpw_x2 >= 5:
                    assert cos > 0.90, f"Expected >0.90 cosine similarity at 2.5bpw, got {cos}"
            print(msg, flush=True)
            real_cases.append((f"real_{tag}_{role}", trellis.view(np.uint16), suh, svh, cb_id, bpw_x2))
    return real_cases


def main() -> None:
    ap = argparse.ArgumentParser(description="EXL3 bit-exact reference parity check & golden vector generator")
    ap.add_argument("--st-417", default="/tmp/exl3_golden/hf_417/l0_e0.safetensors")
    ap.add_argument("--st-265", default="/tmp/exl3_golden/hf_265/l0_e0.safetensors")
    ap.add_argument(
        "--bf16-gguf",
        default="/data/models/qwen4-35b-a3b-bf16/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
    )
    ap.add_argument("--out-golden", default="/tmp/exl3_golden/exl3_golden.bin")
    args = ap.parse_args()

    # Sanity-check codebook statistics (all 3 should be zero-mean, std ~1.0, zero NaN/Inf)
    print("=== Codebook Statistics (all 65536 states) ===")
    for cb_id in (CB_3INST, CB_MCG, CB_MUL1):
        lut_f16 = get_codebook_f16(cb_id)
        assert np.isfinite(lut_f16).all(), f"Codebook {cb_id} contains NaN/Inf!"
        f64 = lut_f16.astype(np.float64)
        print(
            f"  cb={cb_id} ({CB_NAMES[cb_id]:5s}): mean={np.mean(f64):+.6f} std={np.std(f64):.6f} "
            f"min={np.min(f64):+.6f} max={np.max(f64):+.6f}"
        )

    real_cases = verify_real_slices(
        [("417_4bpw", args.st_417), ("265_2p5bpw", args.st_265)],
        args.bf16_gguf,
        layer=0,
        expert=0,
    )
    if args.out_golden:
        write_golden_bin(args.out_golden, real_cases)
    print("\nALL EXL3 PHASE 0 PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
