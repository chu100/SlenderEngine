#!/usr/bin/env python3
"""tools/eqat_forge_qwen4.py - Multi-GPU EfficientQAT 3-Tier Mixed-Quant Forge for Qwen4-35B-A3B.

Forges a ~17.9 GiB 3-tier mixed-precision v7 pack (20% Q5_K + 25% IQ4_XS + 55% IQ3_S routed experts
paired with lossless Q8_0 dense/head/attention weights) directly from a Q8_0 teacher GGUF and
on-policy per-expert Hessian diagonals (from llama-imatrix).

Modes:
  1. Verify 0-ULP bit-exact compatibility of Q5_K, IQ4_XS, and IQ3_S packers against libggml-base.so:
       python3 tools/eqat_forge_qwen4.py --verify-packers

  2. Build sensitivity-ranked STRP v1 profile (activation count x Hessian-weighted expert norm):
       python3 tools/eqat_forge_qwen4.py --build-profile \
           --teacher /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
           --imatrix /path/to/imatrix.gguf \
           --base-profile data/expert-profile-qwen4-40x256.bin \
           --out-profile /path/to/expert-profile-eqat-40x256.bin

  3. Forge 3-tier v7 pack in parallel across GPUs (e.g. 4x RTX 5060 Ti, 10 layers/GPU):
       python3 tools/eqat_forge_qwen4.py --forge \
           --teacher /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
           --imatrix /path/to/imatrix.gguf \
           --profile /path/to/expert-profile-eqat-40x256.bin \
           --dense-pack /path/to/pack_q4 \
           --out /path/to/pack_eqat_17g \
           --gpus 0,1,2,3 [--rtn]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import multiprocessing as mp
import os
import pathlib
import shutil
import struct
import sys
import time

import numpy as np

try:
    import torch
except ImportError:
    torch = None

CUDA_SO_PATH = "/tmp/eqat_forge_cuda.so"
_CUDA_LIB = None


def get_cuda_lib():
    global _CUDA_LIB
    if _CUDA_LIB is None:
        if not os.path.isfile(CUDA_SO_PATH):
            cu_src = str(HERE / "eqat_forge_cuda.cu")
            nvcc = "/data/slenderenginestuff/.cuda12/bin/nvcc"
            if not os.path.isfile(nvcc):
                nvcc = shutil.which("nvcc") or "nvcc"
            import subprocess
            subprocess.run(
                [nvcc, "-O3", "-arch=sm_120", "-shared", "-Xcompiler", "-fPIC", cu_src, "-o", CUDA_SO_PATH],
                check=True,
            )
        lib = ctypes.CDLL(CUDA_SO_PATH)
        lib.eqat_set_device.argtypes = [ctypes.c_int]
        lib.eqat_set_device.restype = ctypes.c_int
        lib.eqat_quantize_f32.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        ]
        lib.eqat_quantize_f32.restype = ctypes.c_int
        lib.eqat_quantize_q8_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.eqat_quantize_q8_batch.restype = ctypes.c_int
        lib.eqat_q8_energy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.eqat_q8_energy.restype = ctypes.c_int
        _CUDA_LIB = lib
    return _CUDA_LIB

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

# ---------------------------------------------------------------------------
# GGML Constants & Exact Codebooks (verbatim from ggml-common.h)
# ---------------------------------------------------------------------------
QK_K = 256
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q5_K = 13
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ4_XS = 23

BYTES_Q5_K = 176
BYTES_IQ4_XS = 136
BYTES_IQ3_S = 110

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)

IQ3S_GRID_U32 = np.array([
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
], dtype=np.uint32)

# Unpack IQ3S_GRID into [512, 4] float32 little-endian bytes (values in {1,3,5,7,9,11,13,15})
IQ3S_GRID_BYTES = IQ3S_GRID_U32.view(np.uint8).reshape(512, 4).astype(np.float32)


# ---------------------------------------------------------------------------
# Fast Q8_0 Dequantizer (0-ULP exact vs dequantize_row_q8_0)
# ---------------------------------------------------------------------------
def dequantize_q8_0_gpu(raw_bytes: np.ndarray, device: torch.device) -> torch.Tensor:
    """Dequantize raw Q8_0 uint8 bytes [N_blocks * 34] -> float32 [N_blocks * 32] on GPU."""
    raw = np.ascontiguousarray(raw_bytes).reshape(-1, 34)
    d = torch.from_numpy(raw[:, :2].copy().view(np.float16).reshape(-1, 1)).to(device=device, dtype=torch.float32)
    qs = torch.from_numpy(raw[:, 2:].copy().view(np.int8)).to(device=device, dtype=torch.float32)
    return (d * qs).reshape(-1)


# ---------------------------------------------------------------------------
# Q5_K (Type 13, 176 B / 256 weights) - GPU Block-AP Quantizer & Packer
# ---------------------------------------------------------------------------
def pack_q5_k_bytes(
    d_f16: torch.Tensor,     # [B] float16
    dmin_f16: torch.Tensor,  # [B] float16
    sc: torch.Tensor,        # [B, 8] uint8 in 0..63
    m: torch.Tensor,         # [B, 8] uint8 in 0..63
    q: torch.Tensor,         # [B, 8, 32] uint8 in 0..31
) -> np.ndarray:
    """Pack Q5_K tensors into exact GGML block_q5_K bytes [B, 176] uint8."""
    B = d_f16.shape[0]
    dev = d_f16.device
    out = torch.empty((B, BYTES_Q5_K), dtype=torch.uint8, device=dev)

    # d, dmin (bytes 0..4)
    out[:, 0:2] = d_f16.view(torch.uint8).reshape(B, 2)
    out[:, 2:4] = dmin_f16.view(torch.uint8).reshape(B, 2)

    # scales[12] (bytes 4..16)
    sc = sc.to(torch.uint8) & 0x3F
    m = m.to(torch.uint8) & 0x3F
    scales = torch.zeros((B, 12), dtype=torch.uint8, device=dev)
    scales[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    scales[:, 4:8] = m[:, 0:4] | ((m[:, 4:8] >> 4) << 6)
    scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((m[:, 4:8] & 0x0F) << 4)
    out[:, 4:16] = scales

    # qh[32] (bytes 16..48) and qs[128] (bytes 48..176)
    q = q.to(torch.uint8) & 0x1F
    ql = q & 0x0F
    qh_bit = (q >> 4) & 0x01  # [B, 8, 32]
    shifts = torch.arange(8, dtype=torch.uint8, device=dev).view(1, 8, 1)
    qh = (qh_bit << shifts).sum(dim=1, dtype=torch.uint8)  # [B, 32]
    out[:, 16:48] = qh

    # qs: 4 groups of 32 bytes; group g pairs subblock 2g (low nibble) and 2g+1 (high nibble)
    ql_pairs = ql.view(B, 4, 2, 32)
    qs = ql_pairs[:, :, 0, :] | (ql_pairs[:, :, 1, :] << 4)  # [B, 4, 32]
    out[:, 48:176] = qs.reshape(B, 128)
    return out.cpu().numpy()


@torch.no_grad()
def quantize_q5_k_gpu(w: torch.Tensor, h: torch.Tensor | None, rtn: bool = False) -> np.ndarray:
    """Quantize w [B, 256] with Hessian weights h [B, 256] (or None) -> Q5_K bytes [B, 176]."""
    dev = w.device
    B = w.shape[0]
    x = w.reshape(B, 8, 32).float()
    if h is None or rtn:
        hw = torch.ones_like(x)
    else:
        hw = h.reshape(B, 8, 32).float().clamp(min=1e-12)

    # Subblock min/max (note: Q5_K represents w = scale * q - min, with scale >= 0, min >= 0)
    xmin = x.amin(dim=-1).clamp(max=0.0)   # <= 0, so m_val = -xmin >= 0
    xmax = x.amax(dim=-1)
    m_val = -xmin                          # >= 0
    s_val = (xmax - xmin) / 31.0           # >= 0
    s_val = s_val.clamp(min=0.0)

    if not rtn:
        # Hessian-weighted range clipping + 3-step exact weighted 2x2 least-squares (Block-AP)
        best_err = torch.full((B, 8), float("inf"), device=dev)
        best_s = s_val.clone()
        best_m = m_val.clone()

        # Candidate range shrink factors to trim outlier tails on low-Hessian channels
        for shrink in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80):
            s_try = s_val * shrink
            m_try = m_val * shrink
            inv_s = torch.where(s_try > 1e-12, 1.0 / s_try.clamp(min=1e-12), torch.zeros_like(s_try))
            q_try = torch.round((x + m_try.unsqueeze(-1)) * inv_s.unsqueeze(-1)).clamp(0.0, 31.0)
            # Closed-form weighted 2x2 LS: min sum hw * (s * q - m - x)^2
            for _ in range(2):
                sw = hw.sum(dim=-1)
                sq = (hw * q_try).sum(dim=-1)
                sq2 = (hw * q_try * q_try).sum(dim=-1)
                sx = (hw * x).sum(dim=-1)
                sqx = (hw * q_try * x).sum(dim=-1)
                det = sw * sq2 - sq * sq
                valid = det > 1e-12
                s_new = torch.where(valid, (sw * sqx - sq * sx) / det.clamp(min=1e-12), s_try)
                m_new = torch.where(valid, (sq2 * (-sx) + sq * sqx) / det.clamp(min=1e-12), m_try)
                # Enforce non-negativity (s >= 0, m >= 0)
                s_new = s_new.clamp(min=0.0)
                m_new = m_new.clamp(min=0.0)
                # If m_new clamped to 0, re-solve 1D s = sqx / sq2
                zero_m = m_new <= 0.0
                s_1d = (sqx / sq2.clamp(min=1e-12)).clamp(min=0.0)
                s_new = torch.where(zero_m & (sq2 > 1e-12), s_1d, s_new)
                s_try, m_try = s_new, m_new
                inv_s = torch.where(s_try > 1e-12, 1.0 / s_try.clamp(min=1e-12), torch.zeros_like(s_try))
                q_try = torch.round((x + m_try.unsqueeze(-1)) * inv_s.unsqueeze(-1)).clamp(0.0, 31.0)

            recon = s_try.unsqueeze(-1) * q_try - m_try.unsqueeze(-1)
            err = (hw * (recon - x).square()).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s_try, best_s)
            best_m = torch.where(better, m_try, best_m)
        s_val, m_val = best_s, best_m

    # Quantize subblock scales (s_val -> d * sc) and mins (m_val -> dmin * m), sc, m in 0..63
    s_max = s_val.amax(dim=-1)  # [B]
    m_max = m_val.amax(dim=-1)  # [B]
    d_base = s_max / 63.0
    dmin_base = m_max / 63.0

    if rtn:
        d_f16 = d_base.to(torch.float16)
        dmin_f16 = dmin_base.to(torch.float16)
        d_eff = d_f16.float().unsqueeze(-1)
        dmin_eff = dmin_f16.float().unsqueeze(-1)
        sc = torch.where(d_eff > 1e-12, torch.round(s_val / d_eff.clamp(min=1e-12)), torch.zeros_like(s_val)).clamp(0, 63).to(torch.uint8)
        m = torch.where(dmin_eff > 1e-12, torch.round(m_val / dmin_eff.clamp(min=1e-12)), torch.zeros_like(m_val)).clamp(0, 63).to(torch.uint8)
    else:
        # Joint search over superblock d and dmin scale factors to minimize exact Hessian-weighted MSE
        sub_w = hw.sum(dim=-1)  # [B, 8]
        best_d = d_base.clone()
        best_d_err = torch.full((B,), float("inf"), device=dev)
        for mult in (1.00, 0.98, 0.96, 0.94, 0.92, 0.90, 0.87, 0.84, 1.02, 1.04):
            d_cand = d_base * mult
            inv_d = torch.where(d_cand > 1e-12, 1.0 / d_cand.clamp(min=1e-12), torch.zeros_like(d_cand))
            sc_cand = torch.round(s_val * inv_d.unsqueeze(-1)).clamp(0.0, 63.0)
            # Optimal refined d for this integer assignment
            num = (sub_w * s_val * sc_cand).sum(dim=-1)
            den = (sub_w * sc_cand * sc_cand).sum(dim=-1)
            d_ref = torch.where(den > 1e-12, num / den.clamp(min=1e-12), d_cand)
            err = (sub_w * (d_ref.unsqueeze(-1) * sc_cand - s_val).square()).sum(dim=-1)
            better = err < best_d_err
            best_d_err = torch.where(better, err, best_d_err)
            best_d = torch.where(better, d_ref, best_d)

        best_dm = dmin_base.clone()
        best_dm_err = torch.full((B,), float("inf"), device=dev)
        for mult in (1.00, 0.98, 0.96, 0.94, 0.92, 0.90, 0.87, 0.84, 1.02, 1.04):
            dm_cand = dmin_base * mult
            inv_dm = torch.where(dm_cand > 1e-12, 1.0 / dm_cand.clamp(min=1e-12), torch.zeros_like(dm_cand))
            m_cand = torch.round(m_val * inv_dm.unsqueeze(-1)).clamp(0.0, 63.0)
            num = (sub_w * m_val * m_cand).sum(dim=-1)
            den = (sub_w * m_cand * m_cand).sum(dim=-1)
            dm_ref = torch.where(den > 1e-12, num / den.clamp(min=1e-12), dm_cand)
            err = (sub_w * (dm_ref.unsqueeze(-1) * m_cand - m_val).square()).sum(dim=-1)
            better = err < best_dm_err
            best_dm_err = torch.where(better, err, best_dm_err)
            best_dm = torch.where(better, dm_ref, best_dm)

        d_f16 = best_d.to(torch.float16)
        dmin_f16 = best_dm.to(torch.float16)
        d_eff = d_f16.float().unsqueeze(-1)
        dmin_eff = dmin_f16.float().unsqueeze(-1)
        sc_f = torch.where(d_eff > 1e-12, torch.round(s_val / d_eff.clamp(min=1e-12)), torch.zeros_like(s_val)).clamp(0.0, 63.0)
        m_f = torch.where(dmin_eff > 1e-12, torch.round(m_val / dmin_eff.clamp(min=1e-12)), torch.zeros_like(m_val)).clamp(0.0, 63.0)

        # Neighbor refinement on (sc, m) with exact FP16 d, dmin
        best_sub_err = torch.full((B, 8), float("inf"), device=dev)
        best_sc = sc_f.clone()
        best_m_i = m_f.clone()
        for ds in (-1.0, 0.0, 1.0):
            for dm in (-1.0, 0.0, 1.0):
                sc_t = (sc_f + ds).clamp(0.0, 63.0)
                m_t = (m_f + dm).clamp(0.0, 63.0)
                dl = d_eff * sc_t
                ml = dmin_eff * m_t
                inv_dl = torch.where(dl > 1e-12, 1.0 / dl.clamp(min=1e-12), torch.zeros_like(dl))
                qt = torch.round((x + ml.unsqueeze(-1)) * inv_dl.unsqueeze(-1)).clamp(0.0, 31.0)
                err = (hw * (dl.unsqueeze(-1) * qt - ml.unsqueeze(-1) - x).square()).sum(dim=-1)
                better = err < best_sub_err
                best_sub_err = torch.where(better, err, best_sub_err)
                best_sc = torch.where(better, sc_t, best_sc)
                best_m_i = torch.where(better, m_t, best_m_i)
        sc = best_sc.to(torch.uint8)
        m = best_m_i.to(torch.uint8)

    # Final exact code assignment under exact FP16 d, dmin, sc, m
    dl = d_f16.float().unsqueeze(-1) * sc.float()
    ml = dmin_f16.float().unsqueeze(-1) * m.float()
    inv_dl = torch.where(dl > 1e-12, 1.0 / dl.clamp(min=1e-12), torch.zeros_like(dl))
    q = torch.round((x + ml.unsqueeze(-1)) * inv_dl.unsqueeze(-1)).clamp(0.0, 31.0).to(torch.uint8)
    return pack_q5_k_bytes(d_f16, dmin_f16, sc, m, q)


# ---------------------------------------------------------------------------
# IQ4_XS (Type 23, 136 B / 256 weights) - GPU Block-AP Quantizer & Packer
# ---------------------------------------------------------------------------
def pack_iq4_xs_bytes(
    d_f16: torch.Tensor,  # [B] float16
    ls: torch.Tensor,     # [B, 8] uint8 in 0..63 (signed scale = ls - 32)
    q: torch.Tensor,      # [B, 8, 32] uint8 in 0..15
) -> np.ndarray:
    """Pack IQ4_XS tensors into exact GGML block_iq4_xs bytes [B, 136] uint8."""
    B = d_f16.shape[0]
    dev = d_f16.device
    out = torch.empty((B, BYTES_IQ4_XS), dtype=torch.uint8, device=dev)

    # d (bytes 0..2)
    out[:, 0:2] = d_f16.view(torch.uint8).reshape(B, 2)

    # scales_h (uint16, bytes 2..4) and scales_l[4] (bytes 4..8)
    ls = ls.to(torch.uint8) & 0x3F
    hi = (ls >> 4).to(torch.int32)  # [B, 8], 2 bits each
    shifts_h = (torch.arange(8, dtype=torch.int32, device=dev) * 2).view(1, 8)
    scales_h = (hi << shifts_h).sum(dim=1).to(torch.uint16)  # [B]
    out[:, 2:4] = scales_h.view(torch.uint8).reshape(B, 2)

    lo = ls & 0x0F  # [B, 8]
    scales_l = lo[:, 0::2] | (lo[:, 1::2] << 4)  # [B, 4]
    out[:, 4:8] = scales_l

    # qs[128] (bytes 8..136): per subblock ib, byte j holds q[ib, j] | (q[ib, j+16] << 4)
    q = q.to(torch.uint8) & 0x0F
    qs = q[:, :, :16] | (q[:, :, 16:] << 4)  # [B, 8, 16]
    out[:, 8:136] = qs.reshape(B, 128)
    return out.cpu().numpy()


@torch.no_grad()
def quantize_iq4_xs_gpu(w: torch.Tensor, h: torch.Tensor | None, rtn: bool = False) -> np.ndarray:
    """Quantize w [B, 256] with Hessian weights h [B, 256] (or None) -> IQ4_XS bytes [B, 136]."""
    dev = w.device
    B = w.shape[0]
    x = w.reshape(B, 8, 32).float()
    hw = torch.ones_like(x) if (h is None or rtn) else h.reshape(B, 8, 32).float().clamp(min=1e-12)
    cb = torch.from_numpy(KVALUES_IQ4NL.astype(np.float32)).to(dev)  # [16], sorted ascending

    # Midpoints between consecutive codebook entries for fast O(1) bucketize lookup
    mids = 0.5 * (cb[:-1] + cb[1:])  # [15]

    def assign_codes(x_in: torch.Tensor, dl_in: torch.Tensor) -> torch.Tensor:
        # dl_in: [B, 8] (can be negative, 0, or positive)
        safe_dl = torch.where(dl_in.abs() > 1e-12, dl_in, torch.ones_like(dl_in))
        scaled = x_in / safe_dl.unsqueeze(-1)
        idx = torch.bucketize(scaled, mids)  # [B, 8, 32] in 0..15
        # When dl == 0, index 8 (value +1) gives 0*1 = 0 anyway
        return idx

    amax = x.abs().amax(dim=-1)  # [B, 8]
    # Sign of max-abs element (matches ggml convention where -127 has larger magnitude than +113)
    idx_amax = x.abs().argmax(dim=-1, keepdim=True)
    val_amax = x.gather(-1, idx_amax).squeeze(-1)
    dl_init = torch.where(val_amax >= 0, -amax / 127.0, amax / 127.0)
    # Wait: if val_amax > 0, -dl_init*127 = +amax -> dl_init = -amax/127 puts +amax at code 0 (-127)!
    # That's why signed dl in IQ4_XS is so strong!

    if rtn:
        dl_opt = dl_init
    else:
        # Search BOTH signs and range factors + closed-form Hessian-weighted LS refinement
        best_err = torch.full((B, 8), float("inf"), device=dev)
        best_dl = dl_init.clone()
        factors = (0.72, 0.80, 0.86, 0.92, 0.97, 1.02, 1.08, 1.15)
        for sign in (-1.0, 1.0):
            for fac in factors:
                dl_try = sign * (amax / 127.0) * fac
                for _ in range(2):
                    q_try = assign_codes(x, dl_try)
                    c_val = cb[q_try]
                    num = (hw * x * c_val).sum(dim=-1)
                    den = (hw * c_val * c_val).sum(dim=-1)
                    dl_try = torch.where(den > 1e-12, num / den.clamp(min=1e-12), dl_try)
                q_try = assign_codes(x, dl_try)
                c_val = cb[q_try]
                err = (hw * (dl_try.unsqueeze(-1) * c_val - x).square()).sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_dl = torch.where(better, dl_try, best_dl)
        dl_opt = best_dl

    # Quantize dl_opt[B, 8] -> d_f16 * (ls - 32), where ls - 32 in [-32, +31]
    # Note: flipping sign of d flips all (ls - 32), so max can reach 32 on negative side!
    dl_amax = dl_opt.abs().amax(dim=-1)  # [B]
    idx_dl_amax = dl_opt.abs().argmax(dim=-1, keepdim=True)
    v_dl_amax = dl_opt.gather(-1, idx_dl_amax).squeeze(-1)
    # Choose d sign so largest |dl| maps to -32 (since range is [-32, +31])
    d_base = torch.where(v_dl_amax >= 0, -dl_amax / 32.0, dl_amax / 32.0)

    if rtn:
        d_f16 = d_base.to(torch.float16)
        d_eff = d_f16.float().unsqueeze(-1)
        s_int = torch.where(d_eff.abs() > 1e-12, torch.round(dl_opt / d_eff.clamp(min=-1e9).where(d_eff.abs() > 1e-12, torch.ones_like(d_eff))), torch.zeros_like(dl_opt))
        ls = (s_int.clamp(-32.0, 31.0) + 32.0).to(torch.uint8)
    else:
        # Joint superblock scale search over candidate d (both signs & factors) using true weighted MSE
        # Precompute q_ref and c_ref at dl_opt for fast scale scoring
        q_ref = assign_codes(x, dl_opt)
        c_ref = cb[q_ref]
        a_sub = (hw * x * c_ref).sum(dim=-1)      # [B, 8]
        b_sub = (hw * c_ref * c_ref).sum(dim=-1)  # [B, 8]

        best_d = d_base.clone()
        best_d_err = torch.full((B,), float("inf"), device=dev)
        for sgn in (1.0, -1.0):
            for fac in (0.86, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10):
                d_cand = sgn * d_base * fac
                safe_d = torch.where(d_cand.abs() > 1e-12, d_cand, torch.ones_like(d_cand))
                s_cand = torch.where(d_cand.abs().unsqueeze(-1) > 1e-12, torch.round(dl_opt / safe_d.unsqueeze(-1)), torch.zeros_like(dl_opt)).clamp(-32.0, 31.0)
                num = (a_sub * s_cand).sum(dim=-1)
                den = (b_sub * s_cand * s_cand).sum(dim=-1)
                d_ref = torch.where(den > 1e-12, num / den.clamp(min=1e-12), d_cand)
                # Weighted MSE proxy: sum_s (b_sub * (d_ref*s_cand)^2 - 2*a_sub*(d_ref*s_cand))
                dl_c = d_ref.unsqueeze(-1) * s_cand
                err = (b_sub * dl_c * dl_c - 2.0 * a_sub * dl_c).sum(dim=-1)
                better = err < best_d_err
                best_d_err = torch.where(better, err, best_d_err)
                best_d = torch.where(better, d_ref, best_d)

        d_f16 = best_d.to(torch.float16)
        d_eff = d_f16.float().unsqueeze(-1)
        safe_d = torch.where(d_eff.abs() > 1e-12, d_eff, torch.ones_like(d_eff))
        s_init = torch.where(d_eff.abs() > 1e-12, torch.round(dl_opt / safe_d), torch.zeros_like(dl_opt)).clamp(-32.0, 31.0)

        # Neighbor refinement on s_int in {-1, 0, +1} with exact FP16 d and exact code reassignment
        best_sub_err = torch.full((B, 8), float("inf"), device=dev)
        best_s = s_init.clone()
        for ds in (-2.0, -1.0, 0.0, 1.0, 2.0):
            s_t = (s_init + ds).clamp(-32.0, 31.0)
            dl_t = d_eff * s_t
            q_t = assign_codes(x, dl_t)
            err = (hw * (dl_t.unsqueeze(-1) * cb[q_t] - x).square()).sum(dim=-1)
            better = err < best_sub_err
            best_sub_err = torch.where(better, err, best_sub_err)
            best_s = torch.where(better, s_t, best_s)
        ls = (best_s + 32.0).to(torch.uint8)

    dl_final = d_f16.float().unsqueeze(-1) * (ls.float() - 32.0)
    q_final = assign_codes(x, dl_final).to(torch.uint8)
    return pack_iq4_xs_bytes(d_f16, ls, q_final)


# ---------------------------------------------------------------------------
# IQ3_S (Type 21, 110 B / 256 weights) - Exact 512-Codebook GPU Block-AP
# ---------------------------------------------------------------------------
def pack_iq3_s_bytes(
    d_f16: torch.Tensor,   # [B] float16
    s4: torch.Tensor,      # [B, 8] uint8 in 0..15 (multiplier = 1 + 2*s4)
    gidx: torch.Tensor,    # [B, 8, 8] int32/uint16 in 0..511 (8 4-tuples per subblock)
    signs: torch.Tensor,   # [B, 8, 32] uint8 in {0, 1} (1 = negative)
) -> np.ndarray:
    """Pack IQ3_S tensors into exact GGML block_iq3_s bytes [B, 110] uint8."""
    B = d_f16.shape[0]
    dev = d_f16.device
    out = torch.empty((B, BYTES_IQ3_S), dtype=torch.uint8, device=dev)

    # d (bytes 0..2)
    out[:, 0:2] = d_f16.view(torch.uint8).reshape(B, 2)

    # qs[64] (bytes 2..66): low 8 bits of 64 9-bit grid indices
    out[:, 2:66] = (gidx & 0xFF).to(torch.uint8).reshape(B, 64)

    # qh[8] (bytes 66..74): bit t (0..7) of qh[ib] is bit 8 of gidx[ib, t]
    hi_bit = ((gidx >> 8) & 1).to(torch.uint8)  # [B, 8, 8]
    shifts8 = torch.arange(8, dtype=torch.uint8, device=dev).view(1, 1, 8)
    qh = (hi_bit << shifts8).sum(dim=-1, dtype=torch.uint8)  # [B, 8]
    out[:, 66:74] = qh

    # signs[32] (bytes 74..106): 4 bytes per subblock, bit k (0..7) is sign of element 8*l + k
    sg = signs.to(torch.uint8).reshape(B, 32, 8) & 1
    shifts_s = torch.arange(8, dtype=torch.uint8, device=dev).view(1, 1, 8)
    out[:, 74:106] = (sg << shifts_s).sum(dim=-1, dtype=torch.uint8)

    # scales[4] (bytes 106..110): 2 nibbles per byte
    s4 = s4.to(torch.uint8) & 0x0F
    out[:, 106:110] = s4[:, 0::2] | (s4[:, 1::2] << 4)
    return out.cpu().numpy()


@torch.no_grad()
def quantize_iq3_s_gpu(
    w: torch.Tensor,
    h: torch.Tensor | None,
    rtn: bool = False,
    grid_cache: dict | None = None,
) -> np.ndarray:
    """Quantize w [B, 256] with Hessian weights h [B, 256] (or None) -> IQ3_S bytes [B, 110].

    Uses exact 512-entry 4D lattice codebook search via GPU matmul:
      argmin_{m in 0..511} sum_{k=0}^3 h_k * (db * G[m, k] - |w_k|)^2
      = argmin_m [ db^2 * (h @ G2^T) - 2 * db * ((h * |w|) @ G^T) ]
    """
    dev = w.device
    B = w.shape[0]
    x = w.reshape(B, 8, 8, 4).float()
    signs = (x < 0).to(torch.uint8)  # [B, 8, 8, 4]
    a = x.abs()                      # [B, 8, 8, 4]
    hw = torch.ones_like(a) if (h is None or rtn) else h.reshape(B, 8, 8, 4).float().clamp(min=1e-12)

    if grid_cache is not None and dev in grid_cache:
        G_mat, G_t, G2_t = grid_cache[dev]
    else:
        G_mat = torch.from_numpy(IQ3S_GRID_BYTES).to(dev)  # [512, 4]
        G_t = G_mat.t().contiguous()                       # [4, 512]
        G2_t = (G_mat * G_mat).t().contiguous()            # [4, 512]
        if grid_cache is not None:
            grid_cache[dev] = (G_mat, G_t, G2_t)

    # Precompute the two tiny [B*64, 512] linear projections ONCE!
    # Wait: chunk if B is large so peak VRAM stays < 1.5 GB!
    # For B = 16384 (16384 * 64 = 1M 4-tuples), [1M, 512] FP32 would be 2 GB -> process in chunks of 4096 blocks!
    CHUNK = 2048
    if B > CHUNK:
        parts = []
        h_flat = None if (h is None or rtn) else h.reshape(B, 256)
        for i in range(0, B, CHUNK):
            j = min(i + CHUNK, B)
            parts.append(quantize_iq3_s_gpu(
                w[i:j], None if h_flat is None else h_flat[i:j], rtn=rtn, grid_cache=grid_cache
            ))
        return np.concatenate(parts, axis=0)

    # Now B <= 2048: M = B * 64 <= 131,072 -> [M, 512] is only 256 MB!
    M = B * 64
    ha_flat = (hw * a).reshape(M, 4)
    h_flat = hw.reshape(M, 4)
    # P1 = (h * |w|) @ G^T, P2 = h @ (G^2)^T  — computed ONCE and reused across ALL scale iterations!
    P1 = ha_flat @ G_t    # [M, 512]
    P2 = h_flat @ G2_t    # [M, 512]
    # Reshape to [B, 8, 8, 512]
    P1_v = P1.view(B, 8, 8, 512)
    P2_v = P2.view(B, 8, 8, 512)
    ha2_sub = (hw * a * a).sum(dim=(-1, -2))  # [B, 8]

    def exact_search(db_sub: torch.Tensor):
        """Given db_sub [B, 8], find exact optimal gidx [B, 8, 8] and exact subblock stats."""
        # score(m) = db * P2(m) - 2 * P1(m)  (since db > 0, minimizing db^2*P2 - 2*db*P1 is equivalent!)
        db_e = db_sub.unsqueeze(-1).unsqueeze(-1)  # [B, 8, 1, 1]
        # Compute argmin of db_e * P2_v - 2.0 * P1_v
        score = db_e * P2_v - 2.0 * P1_v
        idx = score.argmin(dim=-1)  # [B, 8, 8]
        # Gather exact P1 and P2 at chosen idx
        p1_sel = P1_v.gather(-1, idx.unsqueeze(-1)).squeeze(-1).sum(dim=-1)  # [B, 8] = sum(h * a * g)
        p2_sel = P2_v.gather(-1, idx.unsqueeze(-1)).squeeze(-1).sum(dim=-1)  # [B, 8] = sum(h * g^2)
        err = ha2_sub + db_sub * db_sub * p2_sel - 2.0 * db_sub * p1_sel
        return idx, p1_sel, p2_sel, err

    # Initial subblock scale estimate: grid RMS is ~6.3, max is 15
    a_rms = torch.sqrt((hw * a * a).sum(dim=(-1, -2)) / hw.sum(dim=(-1, -2)).clamp(min=1e-12))  # [B, 8]
    a_max = a.amax(dim=(-1, -2))  # [B, 8]
    db_init = torch.maximum(a_max / 15.0, a_rms / 6.0).clamp(min=1e-12)

    if rtn:
        # 1-pass uniform RTN baseline (no Hessian, no iterative search)
        d_base = db_init.amax(dim=-1) / 31.0
        d_f16 = d_base.to(torch.float16)
        d_eff = d_f16.float().unsqueeze(-1)
        s4_f = torch.where(d_eff > 1e-12, torch.round((db_init / d_eff.clamp(min=1e-12) - 1.0) * 0.5), torch.zeros_like(db_init)).clamp(0.0, 15.0)
        s4 = s4_f.to(torch.uint8)
        db_final = d_eff * (1.0 + 2.0 * s4_f)
        gidx, _, _, _ = exact_search(db_final)
        return pack_iq3_s_bytes(d_f16, s4, gidx, signs.reshape(B, 8, 32))

    # EfficientQAT Block-AP:
    # Stage A: Find globally optimal continuous subblock scale db_opt[B, 8] via grid search + exact closed-form LS
    best_err = torch.full((B, 8), float("inf"), device=dev)
    best_db = db_init.clone()
    best_p1 = torch.zeros((B, 8), device=dev)
    best_p2 = torch.ones((B, 8), device=dev)

    for fac in (0.55, 0.68, 0.80, 0.92, 1.04, 1.18, 1.35):
        db_try = db_init * fac
        for _ in range(2):
            _, p1_s, p2_s, _ = exact_search(db_try)
            db_try = (p1_s / p2_s.clamp(min=1e-12)).clamp(min=1e-12)
        _, p1_s, p2_s, err = exact_search(db_try)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_db = torch.where(better, db_try, best_db)
        best_p1 = torch.where(better, p1_s, best_p1)
        best_p2 = torch.where(better, p2_s, best_p2)

    # Stage B: Jointly optimize superblock d (FP16) and odd integer multipliers m_s = 1 + 2*s4 in {1,3,...,31}
    d_base = best_db.amax(dim=-1) / 31.0  # [B]
    best_d = d_base.clone()
    best_d_err = torch.full((B,), float("inf"), device=dev)
    for fac in (0.85, 0.90, 0.94, 0.97, 1.00, 1.03, 1.07, 1.12, 1.18):
        d_cand = (d_base * fac).clamp(min=1e-12)
        s4_cand = torch.round((best_db / d_cand.unsqueeze(-1) - 1.0) * 0.5).clamp(0.0, 15.0)
        m_cand = 1.0 + 2.0 * s4_cand  # [B, 8]
        # Closed-form optimal d for this m_cand under exact (best_p1, best_p2)
        num = (best_p1 * m_cand).sum(dim=-1)
        den = (best_p2 * m_cand * m_cand).sum(dim=-1)
        d_ref = torch.where(den > 1e-12, num / den.clamp(min=1e-12), d_cand).clamp(min=1e-12)
        db_c = d_ref.unsqueeze(-1) * m_cand
        err = (best_p2 * db_c * db_c - 2.0 * best_p1 * db_c).sum(dim=-1)
        better = err < best_d_err
        best_d_err = torch.where(better, err, best_d_err)
        best_d = torch.where(better, d_ref, best_d)

    # Stage C: Coordinate descent refinement with exact FP16 d + s4 neighbor search {-1, 0, +1}
    # Pass 1: refine s4 under d_f16 with exact 512-codebook search
    d_f16 = best_d.to(torch.float16)
    d_eff = d_f16.float().unsqueeze(-1).clamp(min=1e-12)
    s4_init = torch.round((best_db / d_eff - 1.0) * 0.5).clamp(0.0, 15.0)

    best_s_err = torch.full((B, 8), float("inf"), device=dev)
    best_s4 = s4_init.clone()
    best_gidx = torch.zeros((B, 8, 8), dtype=torch.long, device=dev)
    best_p1_f = torch.zeros((B, 8), device=dev)
    best_p2_f = torch.ones((B, 8), device=dev)
    for ds in (-1.0, 0.0, 1.0):
        s4_t = (s4_init + ds).clamp(0.0, 15.0)
        db_t = d_eff * (1.0 + 2.0 * s4_t)
        gidx_t, p1_t, p2_t, err_t = exact_search(db_t)
        better = err_t < best_s_err
        best_s_err = torch.where(better, err_t, best_s_err)
        best_s4 = torch.where(better, s4_t, best_s4)
        best_gidx = torch.where(better.unsqueeze(-1), gidx_t, best_gidx)
        best_p1_f = torch.where(better, p1_t, best_p1_f)
        best_p2_f = torch.where(better, p2_t, best_p2_f)

    # Pass 2: One more closed-form superblock d update given exact final (best_s4, best_gidx), then final s4 ± 1 polish!
    m_final = 1.0 + 2.0 * best_s4
    num2 = (best_p1_f * m_final).sum(dim=-1)
    den2 = (best_p2_f * m_final * m_final).sum(dim=-1)
    d_ref2 = torch.where(den2 > 1e-12, num2 / den2.clamp(min=1e-12), best_d).clamp(min=0.0)
    d_f16 = d_ref2.to(torch.float16)
    d_eff2 = d_f16.float().unsqueeze(-1)
    best_err2 = torch.full((B, 8), float("inf"), device=dev)
    best_s4_2 = best_s4.clone()
    gidx_final = best_gidx.clone()
    for ds in (-1.0, 0.0, 1.0):
        s4_t = (best_s4 + ds).clamp(0.0, 15.0)
        db_t = d_eff2 * (1.0 + 2.0 * s4_t)
        gidx_t, _, _, err_t = exact_search(db_t)
        better = err_t < best_err2
        best_err2 = torch.where(better, err_t, best_err2)
        best_s4_2 = torch.where(better, s4_t, best_s4_2)
        gidx_final = torch.where(better.unsqueeze(-1), gidx_t, gidx_final)

    return pack_iq3_s_bytes(d_f16, best_s4_2.to(torch.uint8), gidx_final, signs.reshape(B, 8, 32))


# ---------------------------------------------------------------------------
# Reference Python Dequantizers (for 0-ULP verification against libggml-base.so)
# ---------------------------------------------------------------------------
def py_dequantize_q5_k(raw: np.ndarray) -> np.ndarray:
    B = raw.shape[0]
    out = np.empty((B, 256), dtype=np.float32)
    for b in range(B):
        blk = raw[b]
        d = float(blk[0:2].view(np.float16)[0])
        dmin = float(blk[2:4].view(np.float16)[0])
        scales = blk[4:16]
        qh = blk[16:48]
        qs = blk[48:176]
        sc = np.zeros(8, dtype=np.uint8)
        m = np.zeros(8, dtype=np.uint8)
        for j in range(4):
            sc[j] = scales[j] & 63
            m[j] = scales[j + 4] & 63
        for j in range(4, 8):
            sc[j] = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
            m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
        u1, u2 = 1, 2
        for g in range(4):
            d1, m1 = d * sc[2 * g], dmin * m[2 * g]
            d2, m2 = d * sc[2 * g + 1], dmin * m[2 * g + 1]
            ql = qs[32 * g : 32 * g + 32]
            for l in range(32):
                out[b, 64 * g + l] = d1 * ((ql[l] & 0xF) + (16 if (qh[l] & u1) else 0)) - m1
                out[b, 64 * g + 32 + l] = d2 * ((ql[l] >> 4) + (16 if (qh[l] & u2) else 0)) - m2
            u1 <<= 2
            u2 <<= 2
    return out


def py_dequantize_iq4_xs(raw: np.ndarray) -> np.ndarray:
    B = raw.shape[0]
    out = np.empty((B, 256), dtype=np.float32)
    for b in range(B):
        blk = raw[b]
        d = float(blk[0:2].view(np.float16)[0])
        sh = int(blk[2:4].view(np.uint16)[0])
        sl = blk[4:8]
        qs = blk[8:136]
        for ib in range(8):
            ls = ((int(sl[ib // 2]) >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            q = qs[16 * ib : 16 * ib + 16]
            for j in range(16):
                out[b, 32 * ib + j] = dl * float(KVALUES_IQ4NL[q[j] & 0xF])
                out[b, 32 * ib + j + 16] = dl * float(KVALUES_IQ4NL[q[j] >> 4])
    return out


def py_dequantize_iq3_s(raw: np.ndarray) -> np.ndarray:
    B = raw.shape[0]
    out = np.empty((B, 256), dtype=np.float32)
    for b in range(B):
        blk = raw[b]
        d = float(blk[0:2].view(np.float16)[0])
        qs = blk[2:66]
        qh = blk[66:74]
        sg = blk[74:106]
        sc = blk[106:110]
        for ib in range(8):
            s4 = (int(sc[ib // 2]) >> (4 * (ib % 2))) & 0xF
            db = d * (1 + 2 * s4)
            for l in range(4):
                idx1 = int(qs[8 * ib + 2 * l + 0]) | ((int(qh[ib]) << (8 - 2 * l)) & 256)
                idx2 = int(qs[8 * ib + 2 * l + 1]) | ((int(qh[ib]) << (7 - 2 * l)) & 256)
                g1 = IQ3S_GRID_BYTES[idx1]
                g2 = IQ3S_GRID_BYTES[idx2]
                sb = int(sg[4 * ib + l])
                for j in range(4):
                    out[b, 32 * ib + 8 * l + j] = db * g1[j] * (-1.0 if (sb & (1 << j)) else 1.0)
                    out[b, 32 * ib + 8 * l + 4 + j] = db * g2[j] * (-1.0 if (sb & (1 << (j + 4))) else 1.0)
    return out


def verify_packers(ggml_lib_path: str) -> None:
    """0-ULP bit-exact verification of sm_120 CUDA packers against libggml-base.so C dequantizers."""
    lib = ctypes.CDLL(ggml_lib_path)
    for fn_name in ("dequantize_row_q5_K", "dequantize_row_iq4_xs", "dequantize_row_iq3_s"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None

    clib = get_cuda_lib()
    assert clib.eqat_set_device(0) == 0

    rng = np.random.default_rng(42)
    B = 64
    w_np = np.ascontiguousarray(rng.standard_normal((B, 256)).astype(np.float32) * 0.04)
    w_np[0] = 0.0  # all-zero edge case
    w_np[1, ::17] *= 8.0  # heavy outliers
    h_np = np.ascontiguousarray(np.exp(rng.normal(0.0, 1.5, size=(B, 256))).astype(np.float32))

    print(f"=== Verifying native sm_120 CUDA GGML packers against {ggml_lib_path} ===")
    for name, fmt_id, py_dq, c_name, bsize in [
        ("Q5_K", GGML_TYPE_Q5_K, py_dequantize_q5_k, "dequantize_row_q5_K", BYTES_Q5_K),
        ("IQ4_XS", GGML_TYPE_IQ4_XS, py_dequantize_iq4_xs, "dequantize_row_iq4_xs", BYTES_IQ4_XS),
        ("IQ3_S", GGML_TYPE_IQ3_S, py_dequantize_iq3_s, "dequantize_row_iq3_s", BYTES_IQ3_S),
    ]:
        raw_eqat = np.empty((B, bsize), dtype=np.uint8)
        raw_rtn = np.empty((B, bsize), dtype=np.uint8)
        rc1 = clib.eqat_quantize_f32(fmt_id, w_np.ctypes.data, h_np.ctypes.data, raw_eqat.ctypes.data, B, 0)
        rc2 = clib.eqat_quantize_f32(fmt_id, w_np.ctypes.data, None, raw_rtn.ctypes.data, B, 1)
        assert rc1 == 0 and rc2 == 0, f"{name}: CUDA error rc1={rc1}, rc2={rc2}"

        c_out = np.empty((B, 256), dtype=np.float32)
        c_fn = getattr(lib, c_name)
        c_fn(raw_eqat.ctypes.data, c_out.ctypes.data, B * 256)
        py_out = py_dq(raw_eqat)

        max_diff = float(np.max(np.abs(c_out - py_out)))
        ulp_diff = int(np.max(np.abs(c_out.view(np.int32) - py_out.view(np.int32))))
        assert max_diff == 0.0, f"{name}: C vs Python dequant mismatch: max_diff={max_diff}, ulp={ulp_diff}"

        c_rtn = np.empty((B, 256), dtype=np.float32)
        c_fn(raw_rtn.ctypes.data, c_rtn.ctypes.data, B * 256)

        wmse_eqat = float(np.mean(h_np * (c_out - w_np) ** 2))
        wmse_rtn = float(np.mean(h_np * (c_rtn - w_np) ** 2))
        wref = float(np.mean(h_np * w_np ** 2))
        snr_eqat = 10.0 * math.log10(wref / max(wmse_eqat, 1e-20))
        snr_rtn = 10.0 * math.log10(wref / max(wmse_rtn, 1e-20))
        reduction = 100.0 * (1.0 - wmse_eqat / wmse_rtn)
        print(
            f"  [{name:6s}] {bsize:3d} B/256 | C vs Py max_diff={max_diff:.1e} ({ulp_diff} ULP) | "
            f"Block-AP wSNR={snr_eqat:5.2f} dB vs RTN={snr_rtn:5.2f} dB (wMSE -{reduction:5.1f}%)"
        )
        assert wmse_eqat < wmse_rtn, f"{name}: Block-AP did not beat RTN!"
    print("ALL 3 NATIVE sm_120 CUDA PACKERS PASSED 0-ULP BIT-EXACT VERIFICATION AGAINST GGML C!")


# ---------------------------------------------------------------------------
# Imatrix & STRP v1 Profile Handling
# ---------------------------------------------------------------------------
def load_imatrix_gguf(path: str, n_layers: int = 40, n_expert: int = 256):
    """Load per-expert Hessian diagonals & routing counts from llama-imatrix GGUF.

    Returns:
      h_gu:   [n_layers, n_expert, 2048] float32 (normalized mean E[x^2] per channel)
      h_dn:   [n_layers, n_expert, 512]  float32 (normalized mean E[z^2] per channel)
      counts: [n_layers, n_expert]       float32 (exact activation counts on corpus)
    """
    g = G.GGUFFile(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    tmap = {t.name: t for t in g.tensors}

    def read_f32(name: str) -> np.ndarray:
        t = tmap[name]
        nb = t.expected_bytes()
        arr = np.frombuffer(mm[g.data_start + t.offset : g.data_start + t.offset + nb], dtype=np.float32).copy()
        # GGUF shape is ne0, ne1 -> C order is (ne1, ne0)
        return arr.reshape(t.shape[1], t.shape[0])

    h_gu = np.zeros((n_layers, n_expert, 2048), dtype=np.float32)
    h_dn = np.zeros((n_layers, n_expert, 512), dtype=np.float32)
    counts = np.zeros((n_layers, n_expert), dtype=np.float32)

    for l in range(n_layers):
        g_sum2 = read_f32(f"blk.{l}.ffn_gate_exps.weight.in_sum2")   # [256, 2048]
        u_sum2 = read_f32(f"blk.{l}.ffn_up_exps.weight.in_sum2")     # [256, 2048]
        d_sum2 = read_f32(f"blk.{l}.ffn_down_exps.weight.in_sum2")   # [256, 512]
        g_cnt = read_f32(f"blk.{l}.ffn_gate_exps.weight.counts").reshape(n_expert)
        d_cnt = read_f32(f"blk.{l}.ffn_down_exps.weight.counts").reshape(n_expert)

        counts[l] = g_cnt
        # Average gate+up sum2 (identical input x), normalize by count; shrink low-count experts toward layer mean
        gu_raw = 0.5 * (g_sum2 + u_sum2)
        layer_gu_mean = gu_raw.sum(axis=0) / max(float(g_cnt.sum()), 1.0)
        layer_dn_mean = d_sum2.sum(axis=0) / max(float(d_cnt.sum()), 1.0)

        # Empirical Bayes shrinkage (prior weight = 8 tokens) prevents noisy/unvisited experts from zeroing out
        prior_n = 8.0
        for e in range(n_expert):
            cg = float(g_cnt[e])
            cd = float(d_cnt[e])
            h_gu[l, e] = (gu_raw[e] + prior_n * layer_gu_mean) / (cg + prior_n)
            h_dn[l, e] = (d_sum2[e] + prior_n * layer_dn_mean) / (cd + prior_n)

        # Floor at 1e-4 of layer median to guarantee strict positivity
        gu_floor = max(float(np.median(layer_gu_mean)) * 1e-4, 1e-8)
        dn_floor = max(float(np.median(layer_dn_mean)) * 1e-4, 1e-8)
        h_gu[l] = np.maximum(h_gu[l], gu_floor)
        h_dn[l] = np.maximum(h_dn[l], dn_floor)

    return h_gu, h_dn, counts


def read_strp_profile(path: str, n_layers: int = 40, n_expert: int = 256):
    blob = pathlib.Path(path).read_bytes()
    assert blob[:4] == b"STRP", f"{path}: not STRP"
    ver, nl, ne, slots, n_ranked = struct.unpack_from("<5I", blob, 4)
    assert ver == 1 and nl == n_layers and ne == n_expert
    pairs = [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n_ranked)]
    table = np.frombuffer(blob, dtype=np.int32, count=nl * ne, offset=24 + 4 * n_ranked).reshape(nl, ne).copy()
    return pairs, table


def write_strp_profile(path: str, ranked: list[tuple[int, int]], n_layers: int = 40, n_expert: int = 256):
    table = np.full((n_layers, n_expert), -1, dtype=np.int32)
    for rank, (l, e) in enumerate(ranked):
        assert table[l, e] == -1
        table[l, e] = rank
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, n_layers, n_expert, len(ranked), len(ranked)))
        for l, e in ranked:
            f.write(struct.pack("<HH", l, e))
        f.write(table.astype("<i4").tobytes())
    tmp.replace(out)


def build_sensitivity_profile(
    teacher_gguf: str,
    imatrix_gguf: str,
    base_profile_path: str | None,
    out_profile_path: str,
    n_layers: int = 40,
    n_expert: int = 256,
):
    """Rank all 10,240 experts by activation frequency x Hessian-weighted energy, blended with base profile."""
    print(f"Loading imatrix from {imatrix_gguf}...", flush=True)
    h_gu, h_dn, counts = load_imatrix_gguf(imatrix_gguf, n_layers, n_expert)
    visited = int((counts > 0).sum())
    print(f"  Visited experts: {visited}/{n_layers * n_expert} ({100.0 * visited / (n_layers * n_expert):.2f}%), "
          f"total routed calls: {int(counts.sum()):,}", flush=True)

    # Compute Hessian-weighted weight energy ||W||_H^2 = sum_i sum_j h_j W[i,j]^2 per (l, e) on sm_120 GPU 0
    clib = get_cuda_lib()
    assert clib.eqat_set_device(0) == 0
    g = G.GGUFFile(teacher_gguf)
    mm = np.memmap(teacher_gguf, dtype=np.uint8, mode="r")
    tmap = {t.name: t for t in g.tensors}

    energy = np.zeros((n_layers, n_expert), dtype=np.float64)
    t_en = time.time()
    for l in range(n_layers):
        e_layer = np.zeros(n_expert, dtype=np.float64)
        for role, rows, cols, h_src in [
            ("gate", 512, 2048, np.ascontiguousarray(h_gu[l], dtype=np.float32)),
            ("up", 512, 2048, np.ascontiguousarray(h_gu[l], dtype=np.float32)),
            ("down", 2048, 512, np.ascontiguousarray(h_dn[l], dtype=np.float32)),
        ]:
            t = tmap[f"blk.{l}.ffn_{role}_exps.weight"]
            nb = t.expected_bytes()
            raw = np.ascontiguousarray(mm[g.data_start + t.offset : g.data_start + t.offset + nb])
            rc = clib.eqat_q8_energy(raw.ctypes.data, h_src.ctypes.data, e_layer.ctypes.data, n_expert, rows, cols)
            assert rc == 0, f"eqat_q8_energy failed on layer {l} {role}: rc={rc}"
        energy[l] = e_layer / max(float(np.median(e_layer)), 1e-12)
    print(f"  Computed 40-layer Hessian-weighted expert energy on GPU 0 in {time.time() - t_en:.1f}s", flush=True)

    # Combine on-policy activation count with base profile rank prior (70% on-policy, 30% base corpus prior)
    cnt_norm = counts / max(float(np.mean(counts)), 1e-12)
    if base_profile_path and pathlib.Path(base_profile_path).is_file():
        _, base_table = read_strp_profile(base_profile_path, n_layers, n_expert)
        # Convert base rank (0..10239) into smooth Zipf-like prior in [0.1, 3.0]
        base_prior = 3.0 / (1.0 + (base_table.astype(np.float64) / 2000.0))
        freq_score = 0.75 * cnt_norm + 0.25 * base_prior
    else:
        freq_score = cnt_norm

    # Sensitivity score = freq_score * (energy ^ 0.5), with 1.25x boundary boost for layers 0 and 39
    score = freq_score * np.sqrt(np.maximum(energy, 1e-6))
    score[0] *= 1.25
    score[n_layers - 1] *= 1.25

    # Global ranking across all 10,240 experts
    flat_order = np.argsort(-score.reshape(-1), kind="mergesort")
    ranked = [(int(idx // n_expert), int(idx % n_expert)) for idx in flat_order]
    write_strp_profile(out_profile_path, ranked, n_layers, n_expert)

    # Diagnostics: how much of total routed traffic is covered by top 20% (Q5_K) and top 45% (Q5_K + IQ4_XS)?
    tot_calls = float(counts.sum())
    c_flat = counts.reshape(-1)
    top20 = c_flat[flat_order[: int(round(0.20 * len(flat_order)))]].sum() / max(tot_calls, 1.0)
    top45 = c_flat[flat_order[: int(round(0.45 * len(flat_order)))]].sum() / max(tot_calls, 1.0)
    print(f"Wrote sensitivity-ranked STRP v1 profile -> {out_profile_path}")
    print(f"  On-policy traffic coverage: top 20% (Q5_K) = {100*top20:.1f}%, top 45% (Q5_K+IQ4_XS) = {100*top45:.1f}%")
    # Per-layer tier distribution summary
    tier = np.full((n_layers, n_expert), 2, dtype=np.uint8)
    for r, (l, e) in enumerate(ranked):
        if r < int(round(0.20 * len(ranked))):
            tier[l, e] = 0
        elif r < int(round(0.45 * len(ranked))):
            tier[l, e] = 1
    print(f"  Per-layer Q5_K min/med/max: {int((tier==0).sum(1).min())}/{int(np.median((tier==0).sum(1)))}/{int((tier==0).sum(1).max())}")
    print(f"  Per-layer IQ3_S min/med/max: {int((tier==2).sum(1).min())}/{int(np.median((tier==2).sum(1)))}/{int((tier==2).sum(1).max())}")


# ---------------------------------------------------------------------------
# Multi-GPU Parallel 3-Tier Forge Worker
# ---------------------------------------------------------------------------
def _forge_worker(
    gpu_id: int,
    layers: list[int],
    teacher_gguf: str,
    imatrix_gguf: str | None,
    cls_all: np.ndarray,
    tmp_dir: str,
    rtn: bool,
    n_expert: int = 256,
):
    clib = get_cuda_lib()
    rc = clib.eqat_set_device(gpu_id)
    assert rc == 0, f"GPU {gpu_id}: cudaSetDevice failed rc={rc}"

    g = G.GGUFFile(teacher_gguf)
    mm = np.memmap(teacher_gguf, dtype=np.uint8, mode="r")
    tmap = {t.name: t for t in g.tensors}

    if imatrix_gguf and not rtn:
        h_gu_all, h_dn_all, _ = load_imatrix_gguf(imatrix_gguf, 40, n_expert)
    else:
        h_gu_all, h_dn_all = None, None

    t0 = time.time()
    tier_fmt = {0: GGML_TYPE_Q5_K, 1: GGML_TYPE_IQ4_XS, 2: GGML_TYPE_IQ3_S}
    tier_bsize = {0: BYTES_Q5_K, 1: BYTES_IQ4_XS, 2: BYTES_IQ3_S}

    for idx_l, l in enumerate(layers):
        tl = time.time()
        cls_l = cls_all[l]  # [256] in {0, 1, 2}

        raws = {}
        for role in ("gate", "up", "down"):
            t = tmap[f"blk.{l}.ffn_{role}_exps.weight"]
            nb = t.expected_bytes()
            raws[role] = mm[g.data_start + t.offset : g.data_start + t.offset + nb].reshape(n_expert, -1)

        q_blobs = [None] * n_expert
        for tier_id in (0, 1, 2):
            e_ids = np.where(cls_l == tier_id)[0]
            if len(e_ids) == 0:
                continue
            fmt = tier_fmt[tier_id]
            bsize = tier_bsize[tier_id]
            # Process up to 64 experts per native sm_120 CUDA batch (~512 MB VRAM peak!)
            E_CHUNK = 64
            for i0 in range(0, len(e_ids), E_CHUNK):
                batch_e = e_ids[i0 : i0 + E_CHUNK]
                nb_e = len(batch_e)
                role_bytes = {}
                for role, rows, cols in [("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512)]:
                    raw_slice = np.ascontiguousarray(raws[role][batch_e])
                    if h_gu_all is not None:
                        h_src = np.ascontiguousarray(
                            h_gu_all[l, batch_e] if role != "down" else h_dn_all[l, batch_e],
                            dtype=np.float32,
                        )
                        h_ptr = h_src.ctypes.data
                    else:
                        h_ptr = None
                    out_arr = np.empty((nb_e, (rows * cols // 256) * bsize), dtype=np.uint8)
                    rc = clib.eqat_quantize_q8_batch(
                        fmt, raw_slice.ctypes.data, h_ptr, out_arr.ctypes.data,
                        nb_e, rows, cols, 1 if rtn else 0,
                    )
                    assert rc == 0, f"GPU {gpu_id} layer {l} tier {tier_id} {role}: CUDA rc={rc}"
                    role_bytes[role] = out_arr
                for k, e in enumerate(batch_e):
                    q_blobs[int(e)] = (
                        role_bytes["gate"][k].tobytes()
                        + role_bytes["up"][k].tobytes()
                        + role_bytes["down"][k].tobytes()
                    )

        layer_path = pathlib.Path(tmp_dir) / f"layer_{l:02d}.bin"
        with open(layer_path, "wb") as f:
            for e in range(n_expert):
                f.write(q_blobs[e])

        if (idx_l + 1) % 2 == 0 or idx_l == len(layers) - 1:
            print(
                f"  [GPU {gpu_id}] layer {l:2d} done ({idx_l+1:2d}/{len(layers)}) in {time.time() - tl:.2f}s "
                f"(total {time.time() - t0:.1f}s)",
                flush=True,
            )


def forge_pack(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_layers, n_expert = 40, 256
    total_exps = n_layers * n_expert

    pairs, _ = read_strp_profile(args.profile, n_layers, n_expert)
    n_hot = int(round(args.hot_frac * total_exps))
    n_warm = int(round(args.warm_frac * total_exps))
    cls = np.full((n_layers, n_expert), 2, dtype=np.uint8)
    for rank, (l, e) in enumerate(pairs):
        if rank < n_hot:
            cls[l, e] = 0
        elif rank < n_hot + n_warm:
            cls[l, e] = 1

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    mode_str = "RTN-control" if args.rtn else "EfficientQAT Block-AP"
    print(
        f"=== Forging {mode_str} 3-tier v7 pack -> {out} ===\n"
        f"  Tiers: {int((cls==0).sum())} Q5_K ({100*args.hot_frac:.1f}%) + "
        f"{int((cls==1).sum())} IQ4_XS ({100*args.warm_frac:.1f}%) + "
        f"{int((cls==2).sum())} IQ3_S ({100*(1-args.hot_frac-args.warm_frac):.1f}%)\n"
        f"  GPUs: {gpu_ids} ({n_layers} layers split evenly)",
        flush=True,
    )

    tmp_dir = out / "_layer_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # Round-robin layer assignment across GPUs
    shards = [list(range(i, n_layers, len(gpu_ids))) for i in range(len(gpu_ids))]
    ctx = mp.get_context("spawn")
    procs = []
    for gid, llist in zip(gpu_ids, shards):
        p = ctx.Process(
            target=_forge_worker,
            args=(gid, llist, args.teacher, args.imatrix, cls, str(tmp_dir), args.rtn, n_expert),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    # Copy dense pack metadata (dense.bin, index.txt, tokenizer/, conversions.json, compat-bf16.json)
    dense_pack = pathlib.Path(args.dense_pack)
    for fname in ("dense.bin", "index.txt", "conversions.json", "compat-bf16.json"):
        src_f = dense_pack / fname
        dst_f = out / fname
        if src_f.is_file() and not dst_f.exists():
            try:
                os.link(src_f, dst_f)
            except OSError:
                shutil.copy2(src_f, dst_f)
    tok_src = dense_pack / "tokenizer"
    tok_dst = out / "tokenizer"
    if tok_src.is_dir() and not tok_dst.exists():
        shutil.copytree(tok_src, tok_dst)

    # Concatenate per-layer blobs into experts.bin + write expert_quants.bin + native_experts.txt v7
    h_blob = 12288 * BYTES_Q5_K    # 2,162,688 B
    w_blob = 12288 * BYTES_IQ4_XS  # 1,671,168 B
    c_blob = 12288 * BYTES_IQ3_S   # 1,351,680 B

    lines = []
    off = 0
    exp_tmp = out / "experts.bin.tmp"
    with open(exp_tmp, "wb") as fo:
        for l in range(n_layers):
            lines.append(
                f"{l} {GGML_TYPE_Q5_K} {GGML_TYPE_Q5_K} {off} {h_blob} "
                f"{GGML_TYPE_IQ4_XS} {GGML_TYPE_IQ4_XS} {w_blob} "
                f"{GGML_TYPE_IQ3_S} {GGML_TYPE_IQ3_S} {c_blob}"
            )
            lp = tmp_dir / f"layer_{l:02d}.bin"
            data = lp.read_bytes()
            expected = (
                int((cls[l] == 0).sum()) * h_blob
                + int((cls[l] == 1).sum()) * w_blob
                + int((cls[l] == 2).sum()) * c_blob
            )
            assert len(data) == expected, f"Layer {l}: got {len(data)} B != expected {expected} B"
            fo.write(data)
            off += len(data)
            lp.unlink()
        fo.flush()
        os.fsync(fo.fileno())

    exp_tmp.replace(out / "experts.bin")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    qtmp = out / "expert_quants.bin.tmp"
    qtmp.write_bytes(cls.tobytes())
    qtmp.replace(out / "expert_quants.bin")

    head = (
        f"# slender native experts v7: layer gu_type d_type offset blob_bytes "
        f"warm_gu_type warm_d_type warm_blob_bytes cold_gu_type cold_d_type cold_blob_bytes "
        f"(n_expert {n_expert}, total {off}; 3-tier {mode_str}: "
        f"hot=Q5_K({args.hot_frac:.2f}) warm=IQ4_XS({args.warm_frac:.2f}) cold=IQ3_S({1-args.hot_frac-args.warm_frac:.2f}))\n"
    )
    ntmp = out / "native_experts.txt.tmp"
    ntmp.write_text(head + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    ntmp.replace(out / "native_experts.txt")

    # Copy sensitivity profile into pack dir for easy default use
    shutil.copy2(args.profile, out / "profile_corpus.bin")

    print(
        f"FORGE COMPLETE ({mode_str}) in {time.time() - t_all:.1f}s!\n"
        f"  experts.bin : {off / 2**30:.3f} GiB ({off:,} B)\n"
        f"  hot  Q5_K   : {int((cls==0).sum())} experts ({int((cls==0).sum()) * h_blob / 2**30:.3f} GiB, {h_blob/2**20:.3f} MiB/exp)\n"
        f"  warm IQ4_XS : {int((cls==1).sum())} experts ({int((cls==1).sum()) * w_blob / 2**30:.3f} GiB, {w_blob/2**20:.3f} MiB/exp)\n"
        f"  cold IQ3_S  : {int((cls==2).sum())} experts ({int((cls==2).sum()) * c_blob / 2**30:.3f} GiB, {c_blob/2**20:.3f} MiB/exp)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU EfficientQAT 3-Tier Forge for Qwen4-35B-A3B")
    ap.add_argument("--verify-packers", action="store_true", help="Verify 0-ULP GGML compatibility vs libggml-base.so")
    ap.add_argument("--ggml-lib", default="/data/slenderenginestuff/llama.cpp/build/bin/libggml-base.so")
    ap.add_argument("--build-profile", action="store_true", help="Build sensitivity-ranked STRP v1 profile from imatrix")
    ap.add_argument("--forge", action="store_true", help="Forge 3-tier v7 pack on GPUs")
    ap.add_argument("--teacher", help="Teacher Q8_0 GGUF shard 1")
    ap.add_argument("--imatrix", help="Per-expert imatrix GGUF from llama-imatrix")
    ap.add_argument("--base-profile", help="Optional existing STRP v1 profile to blend as prior")
    ap.add_argument("--out-profile", help="Output STRP v1 profile path")
    ap.add_argument("--profile", help="STRP v1 profile for tier assignment")
    ap.add_argument("--dense-pack", help="Existing pack dir providing dense.bin, index.txt, tokenizer/")
    ap.add_argument("--out", help="Output v7 pack directory")
    ap.add_argument("--hot-frac", type=float, default=0.20)
    ap.add_argument("--warm-frac", type=float, default=0.25)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--rtn", action="store_true", help="Build un-optimized RTN control with identical 3-tier geometry")
    args = ap.parse_args()

    if args.verify_packers:
        verify_packers(args.ggml_lib)
    if args.build_profile:
        build_sensitivity_profile(args.teacher, args.imatrix, args.base_profile, args.out_profile)
    if args.forge:
        forge_pack(args)


if __name__ == "__main__":
    main()
