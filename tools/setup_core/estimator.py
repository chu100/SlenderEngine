"""Metadata-driven VRAM/RAM/KV/expert estimates and honest per-model cards.

The KV numbers here are encoded from the engine's headers and measured geometry:

* Qwen4-35B-A3B (40L, 10 QSA layers) / Flash-Next (48L, 12 QSA layers): Q8_0/int8
  cell = 1,056 B per QSA layer-token (kv_q8.hpp), NVFP4 = 576 B (kv_nvfp4.hpp),
  GDN recurrent + conv state from plan.hpp's state_bytes.
* NemoChonk: 8 sparse MQA blocks, each 256-D FP8 K/V + FP8 scales + 128-D FP8
  indexer key + FP32 indexer scale = 660 B/layer/token, 8 layers = 5,280 B/token
  (nc_forward.cu's allocations); 32 GDP blocks fixed state.
* Inkling 2 Mini: 40 SWA rings of 1,024 cells, 8 full slots, KVROW=1024; PagedSparseKV
  full pool in pinned host RAM at its default q8_q4 format (inkling2_gpu.cu).
* MiniCPM5: fixed Q8_0, 28 layers x 2 KV heads x 128 = 272 B per K/V row, K+V = 544 B
  per layer-token, 15,232 B/token.
* Gemma 4: 25 SWA rings of 1,024 cells (8 heads x 256), 5 global k_eq_v layers
  (2 heads x 512, V only) plus the 4 KiB/token derived-key scratch; q8_0 default.

Dense/trunk/embedding/head/expert byte counts come from the selected model's real
tensor metadata when available.  Documented fallback constants are used only when a
model is not on disk or its file has no tensor table.
"""
from __future__ import annotations

import platform
from pathlib import Path

from . import scanner

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024

# Documented fallbacks (GiB) used only when no tensor metadata is available.
FALLBACK = {
    "qwen4exp": {"dense": 3.0, "embed": 0.45, "head": 0.45, "experts": 18.0},
    "nemochonk": {"dense": 5.0, "embed": 1.5, "head": 1.5, "experts": 47_915_728_896 / GIB},
    "inkling2": {"dense": 1.9, "embed": 0.0, "head": 0.0, "experts": 13.07},
    "minicpm5_moe": {"dense": 2.0, "embed": 0.0, "head": 0.0, "experts": 12.0},
    "gemma4": {"dense": 3.0, "embed": 0.0, "head": 0.0, "experts": 12.0},
}

FAMILY_ALIASES = {
    "qwen4": "qwen4exp",
    "flashnext": "qwen4exp",
    "qwen4exp": "qwen4exp",
    "nemochonk": "nemochonk",
    "inkling2": "inkling2",
    "minicpm5": "minicpm5_moe",
    "minicpm5_moe": "minicpm5_moe",
    "gemma4": "gemma4",
}

FAMILY_TITLES = {
    "qwen4exp": "Qwen4-35B-A3B / Qwen3.8-Flash-Next",
    "nemochonk": "NemoChonk-Nano-95B-A7B",
    "inkling2": "Inkling-2-Mini",
    "minicpm5_moe": "MiniCPM5-15B-A2.5B",
    "gemma4": "Gemma 4 26B-A4B",
}

MAX_CONTEXT = {
    "qwen4exp": 1_048_576,
    "nemochonk": 1_048_576,
    "inkling2": 262_144,
    "minicpm5_moe": 524_288,
    "gemma4": 262_144,
}

DEFAULT_CONTEXT = {
    "qwen4exp": 262_144,
    "nemochonk": 4096,
    "inkling2": 262_144,
    "minicpm5_moe": 32_768,
    "gemma4": 65_536,
}

DEFAULT_PRECISION = {
    "qwen4exp": "q8_0",
    "nemochonk": "fp8",
    "inkling2": "q8_0",
    "minicpm5_moe": "q8_0",
    "gemma4": "q8_0",
}

PRECISION_CHOICES = {
    "qwen4exp": ["q8_0", "nvfp4", "fp16", "f32", "q4_0"],
    "nemochonk": ["fp8"],
    "inkling2": ["q8_0", "q4_0", "f32"],
    "minicpm5_moe": ["q8_0"],
    "gemma4": ["q8_0", "fp8", "fp16", "f32"],
}

PACK_REQUIREMENT = {
    "qwen4exp": "opt-in",
    "nemochonk": "required",
    "inkling2": "not required",
    "minicpm5_moe": "not required",
    "gemma4": "not required",
}

FAMILY_CARDS: dict[str, dict] = {
    "qwen4exp": {
        "title": "Qwen4-35B-A3B / Qwen3.8-Flash-Next",
        "kv_need_worry": (
            "Only the full-attention QSA layers grow with context. Qwen4-35B-A3B has 10 QSA layers out of 40; "
            "Flash-Next has 12 out of 48. The other 30 / 36 Gated DeltaNet layers keep a fixed recurrent state. "
            "QSA is sparse attention, and --kv-resident (default 32K where supported) keeps recent KV in VRAM "
            "while older KV can live in pinned RAM."
        ),
        "works_today": [
            "Natively trained for NVFP4 KV (--kv nvfp4; a separate format from integer q4_0). q8_0 / int8 is the safe alternative and the setup default.",
            "QSA sparse attention, static GDN state, and --kv-resident KV streaming work today.",
            "Context up to 1,048,576 for the families that advertise it; the setup presets use 262,144 for Flash-Next and Qwen4 by GPU tier.",
            "In-process vision, MTP, DFlash2 and DSpark depending on the model; NemoChonk has none of these on Day 0.",
        ],
        "planned": [
            "No kernel/format change is promised in this prep pass; the numbers in this card are the current engine paths.",
        ],
        "defaults": "KV: q8_0/int8 (nvfp4 is natively trained and opt-in in the engine). Setup pack: opt-in for SSD streaming or DFlash2.",
        "pack": "Full qwen4 pack (iq_pack / experts.bin) is opt-in for SSD offloading or DFlash2. Direct GGUF loading is the default when the model fits in VRAM+RAM.",
    },
    "nemochonk": {
        "title": "NemoChonk-Nano-95B-A7B",
        "kv_need_worry": (
            "KV is fixed FP8 E4M3 sparse MQA plus the FP8 indexer: 5,280 B/token for the 8 DSA layers. The 32 GDP "
            "blocks have fixed recurrent state, so there is no growing KV to page in those layers. At 32K the "
            "growing KV is 165 MiB; 128K is 660 MiB; 262K is 1.29 GiB; 1M is about 5.16 GiB. That 1M figure is "
            "above a 12 GB card's comfort zone; keep to 64K-128K today."
        ),
        "works_today": [
            "Sparse MQA, FP8 KV + FP8 indexer, MXFP4 routed experts streamed from a 4K-aligned NVMe bank through pinned RAM into VRAM slots.",
            "Required bank: nc_experts.bank, exactly 47,915,728,896 bytes (44.625 GiB) for the real 95B; nc_pack_bank builds it from the snapshot.",
            "--host-embed frees about 1.50 GiB of VRAM (auto-ON when free VRAM is below 10.5 GiB).",
            "RAM cache auto-sizes as clamp(available RAM - 10 GiB, 0, 8 GiB). Dual-SSD reads split even/odd experts by expert_id & 1.",
            "Day-0 measured on a 12 GB card: greedy, about 2.6-3.0 tok/s decode; one slot, text only.",
        ],
        "planned": [
            "RAM KV paging is not wired yet. Keep context <= 64K-128K on a 12 GB card for now.",
            "The checkpoint's ~1.75 GiB depth-3 MTP head is not wired yet; setup/TUI skips it automatically.",
            "Chunked/batched prefill, speculative decode and vision are not wired on this path.",
        ],
        "defaults": "KV: fixed fp8. Setup pack: required (47,915,728,896 B bank).",
        "pack": "nc_experts.bank is required for 4K-aligned NVMe streaming on 12 GB-class cards; setup checks free space and runs nc_pack_bank when it is missing or the wrong size.",
    },
    "inkling2": {
        "kv_need_worry": (
            "The 40 sliding-window slots use fixed rings capped at 1,024 tokens; only the 8 full-attention slots grow. "
            "With --sparse-kv, PagedSparseKV keeps the whole full-attention KV pool in pinned host RAM and pulls only "
            "the active top-K pages plus sink/tail and the index into VRAM."
        ),
        "works_today": [
            "SWA ring KV modes: q8_0 (default), q4_0, f32. fp16 is not supported.",
            "The full sparse store defaults to K q8_0 / V q4_0 (--inkling-sparse-kv-fmt q8_q4), independent of the SWA ring mode.",
            "PagedSparseKV host pool + VRAM top-K working set, sink/tail tiers and INT8 page index work today.",
            "DSpark speculative decoding is the native speedup; setup writes --drafter auto --spec 8.",
        ],
        "planned": [
            "fp16 KV remains unsupported; no promise of it in this pass.",
        ],
        "defaults": "KV: q8_0 default (q4_0/f32 available). Setup pack: no pack required.",
        "pack": "No pack required: run directly from the native checkpoint directory or a GGUF.",
    },
    "minicpm5_moe": {
        "kv_need_worry": (
            "KV is fixed Q8_0 on the GPU path: 28 layers x 2 KV heads x 128, a 272-byte row per K/V, so K+V is "
            "15,232 B/token. That is about 476 MiB at 32K, 1.86 GiB at 128K, 3.72 GiB at 262K and 7.44 GiB at "
            "524K. Keep the context where the KV fits beside the weights."
        ),
        "works_today": [
            "Fixed Q8_0 KV cache; 28 layers x 2 KV heads x 128 (272 B/row) and max context 524,288.",
            "Q4_K_M/IQ4_XS on 4-8 GB cards and Q8_0 on 12-16 GB cards; DSpark (--drafter auto --spec 8).",
            "All 25 GGML quant types are supported on the GPU/CPU paths.",
        ],
        "planned": [
            "There is no alternate KV precision switch on this path today; Q8_0 is the fixed format.",
        ],
        "defaults": "KV: fixed q8_0. Setup pack: no pack required.",
        "pack": "No pack required: run directly from the GGUF.",
    },
    "gemma4": {
        "kv_need_worry": (
            "The 25 sliding-window layers are fixed rings (1,024 cells; 106.25 MiB at q8_0 past 1K). Only the 5 "
            "global k_eq_v layers grow with context; they store V only, with K derived per read. The global KV "
            "plus the 4 KiB/token kderived scratch live in VRAM today."
        ),
        "works_today": [
            "KV types: q8_0 (default), fp8, fp16 and f32; max context 256K.",
            "25 SWA rings + 5 global k_eq_v layers and the derived-key scratch; Gemma 4's 1,024 MiB VRAM reserve floor is enforced by the engine.",
            "In-process vision (--mmproj, 0 MiB at rest) and the Gemma 4 Assistant MTP drafter (--mtp).",
        ],
        "planned": [
            "PagedSparseKV offload of the 5 global layers + kderived to RAM is planned next; today they stay in VRAM.",
            "No claim that the global layers are paged today.",
        ],
        "defaults": "KV: q8_0 default. Setup pack: no pack required.",
        "pack": "No pack required: run directly from the GGUF.",
    },
}


def _norm_family(family: str | None, path: str | None = None) -> str:
    key = (family or "").lower()
    if key in FAMILY_ALIASES:
        return FAMILY_ALIASES[key]
    if path:
        try:
            item = scanner.scan_model_path(path)
            if item and item.get("family") in FAMILY_ALIASES:
                return FAMILY_ALIASES[item["family"]]
        except Exception:
            pass
    return key or "qwen4exp"


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b if b else 0


def _scalar_int(value, default: int) -> int:
    """Metadata ints are usually scalars; a per-layer list uses the caller's default here."""
    if isinstance(value, list):
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _gib(num_bytes: int | float) -> float:
    return float(num_bytes) / GIB


# ----------------------------------------------------------------------------------------------------------------
# Geometry helpers (metadata when the file is available)
# ----------------------------------------------------------------------------------------------------------------

def _model_geometry(model: dict | None, family: str) -> dict:
    model = model or {}
    meta = model.get("metadata") or {}
    params = model.get("params") or {}
    cfg = model.get("config") or {}
    g: dict = {}

    if family == "qwen4exp":
        blocks = int(model.get("block_count") or meta.get("qwen4exp.block_count") or 40)
        g.update(
            n_layers=blocks,
            qsa_interval=4,
            n_qsa_layers=blocks // 4,
            n_kv_heads=_scalar_int(meta.get("qwen4exp.attention.head_count_kv", 2), 2),
            head_dim=_scalar_int(meta.get("qwen4exp.attention.key_length", 256), 256),
            n_expert=_scalar_int(meta.get("qwen4exp.expert_count", 256 if blocks <= 40 else 512),
                                 256 if blocks <= 40 else 512),
            n_expert_used=_scalar_int(meta.get("qwen4exp.expert_used_count", 8 if blocks <= 40 else 10),
                                      8 if blocks <= 40 else 10),
            ssm_state_size=_scalar_int(meta.get("qwen4exp.ssm.state_size", 128), 128),
            ssm_k_heads=_scalar_int(meta.get("qwen4exp.ssm.group_count", 16), 16),
            ssm_v_heads=_scalar_int(meta.get("qwen4exp.ssm.time_step_rank", 32 if blocks <= 40 else 48),
                                    32 if blocks <= 40 else 48),
            ssm_d_conv=_scalar_int(meta.get("qwen4exp.ssm.conv_kernel", 4), 4),
            ssm_conv_channels=_scalar_int(meta.get("qwen4exp.ssm.conv_channels", 8192 if blocks <= 40 else 10240),
                                          8192 if blocks <= 40 else 10240),
            idx_dim=_scalar_int(meta.get("qwen4exp.attention.indexer.key_length", 128), 128),
            idx_block=_scalar_int(meta.get("qwen4exp.attention.indexer.block_size", 4), 4),
            max_context=int(model.get("context_length") or meta.get("qwen4exp.context_length") or 1_048_576),
        )
        g["n_gdn_layers"] = g["n_layers"] - g["n_qsa_layers"]
    elif family == "nemochonk":
        pattern = str(params.get("hybrid_layer_pattern") or "")
        blocks = len(pattern) if pattern else int(params.get("n_layers") or model.get("block_count") or 72)
        n_gdp = pattern.count("M") if pattern else 32
        n_sparse = pattern.count("*") if pattern else 8
        n_moe = pattern.count("E") if pattern else 28
        moe = params.get("moe") if isinstance(params.get("moe"), dict) else {}
        gdp = params.get("gdp") if isinstance(params.get("gdp"), dict) else {}
        dsa = params.get("dsa") if isinstance(params.get("dsa"), dict) else {}
        g.update(
            n_layers=blocks,
            n_gdp_blocks=n_gdp,
            n_sparse_blocks=n_sparse,
            n_moe_blocks=n_moe,
            head_dim=int(params.get("head_dim") or 256),
            hidden=int(params.get("dim") or params.get("hidden_size") or 3072),
            num_q_heads=int(params.get("n_heads") or params.get("num_q_heads") or 16),
            num_kv_heads=int(params.get("n_kv_heads") or params.get("num_kv_heads") or 1),
            num_experts=int(moe.get("num_experts") or 512),
            top_k=int(moe.get("num_experts_per_tok") or 10),
            gdp_heads=int(gdp.get("n_qk_heads") or gdp.get("n_v_heads") or 24),
            gdp_qk_head_dim=int(gdp.get("qk_head_dim") or 128),
            gdp_v_head_dim=int(gdp.get("v_head_dim") or 64),
            gdp_householder=int(gdp.get("num_householder") or 3),
            gdp_conv_kernel=int(gdp.get("conv_kernel_size") or 4),
            dsa_heads=int(dsa.get("n_heads") or 4),
            dsa_head_dim=int(dsa.get("head_dim") or 128),
            idx_dim=int(dsa.get("head_dim") or 128),
            max_context=int(params.get("max_position_embeddings") or 1_048_576),
            vocab=int(params.get("vocab_size") or 262144),
            n_layers_total=int(params.get("n_layers") or blocks),
        )
        g["n_gdp_blocks"] = n_gdp
    elif family == "inkling2":
        g.update(
            n_layers=48,
            n_phys_layers=24,
            n_swa_layers=40,
            n_full_layers=8,
            n_q_heads=24,
            n_kv_heads=8,
            head_dim=128,
            kvrow=8 * 128,
            window=1024,
            max_context=int(model.get("context_length") or 262_144),
            n_expert=128,
            top_k=8,
        )
    elif family == "minicpm5_moe":
        blocks = int(model.get("block_count") or meta.get("minicpm5_moe.block_count") or 28)
        leading_dense = int(meta.get("minicpm5_moe.leading_dense_block_count", 1))
        g.update(
            n_layers=blocks,
            leading_dense=leading_dense,
            n_kv_heads=int(meta.get("minicpm5_moe.attention.head_count_kv", 2)),
            head_dim=int(meta.get("minicpm5_moe.attention.key_length", 128)),
            n_expert=int(meta.get("minicpm5_moe.expert_count", 160)),
            n_expert_used=int(meta.get("minicpm5_moe.expert_used_count", 16)),
            n_q_heads=int(meta.get("minicpm5_moe.attention.head_count", 32)),
            max_context=int(model.get("context_length") or meta.get("minicpm5_moe.context_length") or 524_288),
            vocab=int(meta.get("minicpm5_moe.vocab_size", 130560)),
        )
    elif family == "gemma4":
        blocks = int(model.get("block_count") or meta.get("gemma4.block_count") or 30)
        pattern = meta.get("gemma4.attention.sliding_window_pattern")
        kv_per_layer = meta.get("gemma4.attention.head_count_kv")
        if isinstance(pattern, list) and pattern:
            n_swa = sum(1 for item in pattern if item)
        else:
            n_swa = _scalar_int(meta.get("gemma4.attention.sliding_window_layers", max(0, blocks - 5)), max(0, blocks - 5))
        if n_swa <= 0 or n_swa > blocks:
            n_swa = max(0, blocks - 5)
        kv_swa, kv_full = 8, 2
        if isinstance(kv_per_layer, list) and kv_per_layer and isinstance(pattern, list) and len(pattern) == len(kv_per_layer):
            for item, is_swa in zip(kv_per_layer, pattern):
                if is_swa:
                    kv_swa = _scalar_int(item, kv_swa)
                    break
            for item, is_swa in zip(kv_per_layer, pattern):
                if not is_swa:
                    kv_full = _scalar_int(item, kv_full)
                    break
        elif not isinstance(kv_per_layer, list):
            kv_swa = _scalar_int(kv_per_layer, 8)
        g.update(
            n_layers=blocks,
            n_swa_layers=n_swa,
            n_full_layers=blocks - n_swa,
            swa_window=1024,
            n_kv_swa=kv_swa,
            hd_swa=_scalar_int(meta.get("gemma4.attention.key_length_swa", 256), 256),
            n_kv_full=kv_full,
            hd_full=_scalar_int(meta.get("gemma4.attention.key_length", 512), 512),
            n_expert=_scalar_int(meta.get("gemma4.expert_count", 128), 128),
            n_expert_used=_scalar_int(meta.get("gemma4.expert_used_count", 8), 8),
            max_context=int(model.get("context_length") or meta.get("gemma4.context_length") or 262_144),
            kderived_per_token=4096,
            reserve_mib=1024,
        )
    return g


# ----------------------------------------------------------------------------------------------------------------
# KV formulas
# ----------------------------------------------------------------------------------------------------------------

def _qwen_kv_bytes(g: dict, ctx: int, precision: str) -> tuple[int, int]:
    n_kv = int(g.get("n_kv_heads", 2))
    hd = int(g.get("head_dim", 256))
    layers = int(g.get("n_qsa_layers", 10))
    if precision in ("nvfp4", "fp4"):
        per_layer = n_kv * (hd // 16) * 9 * 2
    elif precision in ("q8_0", "q8", "int8", "i8"):
        per_layer = n_kv * hd * 2 + n_kv * (hd // 64) * 2 * 2
    elif precision in ("fp16", "f16"):
        per_layer = 2 * n_kv * hd * 2
    elif precision in ("f32", "fp32"):
        per_layer = 2 * n_kv * hd * 4
    elif precision in ("q4_0", "q4"):
        per_layer = n_kv * (hd // 32) * 18 * 2
    else:
        raise ValueError(f"unsupported Qwen4 KV precision: {precision}")
    kv = per_layer * layers * ctx
    # QSA indexer keys are FP32, one 128-wide key per 4 tokens per QSA layer (qsa.hpp).
    idx_dim = int(g.get("idx_dim", 128))
    idx_block = max(1, int(g.get("idx_block", 4)))
    indexer = layers * (idx_dim * 4) * _cdiv(ctx, idx_block)
    return kv, indexer


def _qwen_gdn_state_bytes(g: dict) -> int:
    n_gdn = int(g.get("n_gdn_layers", int(g.get("n_layers", 40)) - int(g.get("n_qsa_layers", 10))))
    per_layer = (
        int(g.get("ssm_state_size", 128))
        * int(g.get("ssm_v_heads", 32))
        * int(g.get("ssm_state_size", 128))
        * 4
        + (int(g.get("ssm_d_conv", 4)) - 1) * int(g.get("ssm_conv_channels", 8192)) * 4
    )
    return n_gdn * per_layer


def _nemochonk_kv_bytes(g: dict, ctx: int) -> tuple[int, int]:
    hd = int(g.get("head_dim", 256))
    scale_blocks = _cdiv(hd, 128)
    idx_dim = int(g.get("idx_dim", 128))
    per_sparse = (
        2 * hd  # FP8 K + FP8 V
        + 2 * scale_blocks * 4  # FP32 scales, K and V
        + idx_dim  # FP8 indexer key
        + 4  # FP32 indexer key scale
    )
    kv = int(g.get("n_sparse_blocks", 8)) * per_sparse * ctx
    gdp_blocks = int(g.get("n_gdp_blocks", 32))
    heads = int(g.get("gdp_heads", 24))
    qk = int(g.get("gdp_qk_head_dim", 128))
    vd = int(g.get("gdp_v_head_dim", 64))
    hh = int(g.get("gdp_householder", 3))
    conv_dim = heads * qk + heads * hh * qk + heads * hh * vd
    conv_state = conv_dim * max(0, int(g.get("gdp_conv_kernel", 4)) - 1) * 4
    state = gdp_blocks * (heads * vd * qk * 4 + conv_state)
    return kv, state


def _inkling_row_bytes(mode: str, values: int = 1024) -> int:
    mode = (mode or "q8_0").lower()
    if mode in ("q8_0", "q8"):
        return (values // 32) * 34
    if mode in ("q4_0", "q4"):
        return (values // 32) * 18
    if mode == "nvfp4":
        return (values // 128) * 80
    if mode in ("f32", "fp32"):
        return values * 4
    if mode in ("fp16", "f16"):
        raise ValueError("Inkling 2 KV does not support fp16; use q8_0, q4_0 or f32")
    raise ValueError(f"unsupported Inkling 2 KV precision: {mode}")


def _inkling_plan(g: dict, ctx: int, precision: str, sparse: bool, sparse_format: str) -> dict:
    row_ring = _inkling_row_bytes(precision, int(g.get("kvrow", 1024)))
    ring_cap = min(ctx, int(g.get("window", 1024)))
    swa_fixed = int(g.get("n_swa_layers", 40)) * 2 * row_ring * ring_cap
    max_tokens = max(ctx, 48 * 1024)
    page_size = 64
    if sparse:
        fmt = (sparse_format or "q8_q4").lower()
        if fmt == "q8_q4":
            k_mode, v_mode = "q8_0", "q4_0"
        elif fmt == "q8_q8":
            k_mode, v_mode = "q8_0", "q8_0"
        elif fmt == "q4_q4":
            k_mode, v_mode = "q4_0", "q4_0"
        elif fmt == "nvfp4":
            k_mode, v_mode = "nvfp4", "nvfp4"
        elif fmt == "f32":
            k_mode, v_mode = "f32", "f32"
        else:
            raise ValueError(f"unsupported Inkling sparse KV format: {sparse_format}")
        k_row = _inkling_row_bytes(k_mode, int(g.get("kvrow", 1024)))
        v_row = _inkling_row_bytes(v_mode, int(g.get("kvrow", 1024)))
        page_bytes = page_size * (k_row + v_row)
        pages = max_tokens // page_size
        host_pool = int(g.get("n_full_layers", 8)) * pages * page_bytes
        sink_pages = 512 // page_size
        tail_pages = 2048 // page_size
        hot_per_layer = (512 * MIB) // max(1, int(g.get("n_full_layers", 8)))
        hot_slots = min(hot_per_layer // page_bytes, pages) if page_bytes else 0
        ranked = (16384 // page_size) if 16384 else pages
        prefill_all = max(1, _cdiv(65536, page_size))
        union = max(ranked, min(prefill_all, 256)) + sink_pages + tail_pages
        top_k_pages = min(union, pages)
        max_union = min(top_k_pages, pages)
        index_per_page = ((2 * (int(g.get("n_kv_heads", 8)) * int(g.get("head_dim", 128))) + 40 + 31) // 32) * 32
        index = pages * index_per_page
        hot_tables = hot_slots * 9
        vram_store = int(g.get("n_full_layers", 8)) * (
            (sink_pages + tail_pages + hot_slots + max_union) * page_bytes + index + hot_tables + 8
        )
        return {
            "bytes": swa_fixed,
            "swa_bytes": swa_fixed,
            "host_pool_bytes": host_pool,
            "vram_store_bytes": vram_store,
            "precision": f"ring {precision}; full store {k_mode}/{v_mode}",
            "note": "PagedSparseKV keeps the full-attention pool in pinned host RAM; VRAM holds sink/tail/hot/top-K scratch/index.",
            "sparse": True,
        }
    # Dense full-attention caches in VRAM (no sparse offload).
    full_row = _inkling_row_bytes(precision, int(g.get("kvrow", 1024)))
    full_vram = int(g.get("n_full_layers", 8)) * 2 * full_row * ctx
    return {
        "bytes": swa_fixed,
        "swa_bytes": swa_fixed,
        "host_pool_bytes": 0,
        "vram_store_bytes": full_vram,
        "precision": f"ring/full {precision}",
        "note": "Full-attention slots live in VRAM when --sparse-kv is off.",
        "sparse": False,
    }


def _minicpm_kv_bytes(g: dict, ctx: int) -> int:
    row_bytes = int(g.get("n_kv_heads", 2)) * int(g.get("head_dim", 128)) // 32 * 34
    return int(g.get("n_layers", 28)) * 2 * row_bytes * ctx


def _gemma4_kv_bytes(g: dict, ctx: int, precision: str) -> dict:
    def row(n: int, hd: int) -> int:
        if precision == "q8_0":
            return (n * hd // 32) * 34
        if precision == "fp8":
            return n * hd
        if precision == "fp16":
            return n * hd * 2
        if precision == "f32":
            return n * hd * 4
        raise ValueError(f"unsupported Gemma 4 KV precision: {precision}")

    swa_cap = min(ctx, 1024)
    swa = int(g.get("n_swa_layers", 25)) * 2 * row(int(g.get("n_kv_swa", 8)), int(g.get("hd_swa", 256))) * swa_cap
    global_bytes = int(g.get("n_full_layers", 5)) * row(int(g.get("n_kv_full", 2)), int(g.get("hd_full", 512))) * ctx
    kderived = int(g.get("kderived_per_token", 4096)) * ctx
    return {
        "bytes": global_bytes + kderived,  # growing KV; SWA is fixed past its window
        "swa_fixed_bytes": swa,
        "global_bytes": global_bytes,
        "kderived_bytes": kderived,
        "vr_total_bytes": swa + global_bytes + kderived,
        "precision": precision,
        "note": "Today the 5 global k_eq_v layers + kderived scratch live in VRAM; PagedSparseKV offload to RAM is planned next.",
    }


def estimate_kv(
    family: str,
    ctx: int,
    precision: str | None = None,
    *,
    geometry: dict | None = None,
    sparse_kv: bool = True,
    sparse_format: str = "q8_q4",
) -> dict:
    """Pure KV/state estimate for one family at ``ctx`` tokens."""
    fam = FAMILY_ALIASES.get((family or "").lower(), family)
    g = geometry or {}
    prec = (precision or DEFAULT_PRECISION.get(fam, "q8_0")).lower()
    out: dict = {
        "family": fam,
        "ctx": int(ctx),
        "precision": prec,
        "bytes": 0,
        "gib": 0.0,
        "state_bytes": 0,
        "state_gib": 0.0,
        "indexer_bytes": 0,
        "indexer_gib": 0.0,
        "notes": [],
    }
    if fam == "qwen4exp":
        kv, indexer = _qwen_kv_bytes(g, int(ctx), prec)
        state = _qwen_gdn_state_bytes(g)
        out.update(bytes=kv, indexer_bytes=indexer, state_bytes=state,
                   gib=round(_gib(kv), 3), indexer_gib=round(_gib(indexer), 3), state_gib=round(_gib(state), 3))
        out["total_kv_gib"] = round(_gib(kv + indexer), 3)
        out["bytes_per_token"] = kv // max(1, int(ctx))
    elif fam == "nemochonk":
        if prec not in ("fp8", "auto"):
            raise ValueError("NemoChonk KV is fixed FP8 E4M3; only fp8 is supported")
        kv, state = _nemochonk_kv_bytes(g, int(ctx))
        out.update(bytes=kv, gib=round(_gib(kv), 3), state_bytes=state, state_gib=round(_gib(state), 3),
                   precision="fp8", bytes_per_token=5280 if int(ctx) else 0)
        out["bytes_per_token"] = kv // max(1, int(ctx))
    elif fam == "inkling2":
        plan = _inkling_plan(g, int(ctx), prec, sparse_kv, sparse_format)
        out.update(bytes=plan["bytes"], gib=round(_gib(plan["bytes"]), 3), swa_bytes=plan["swa_bytes"],
                   swa_gib=round(_gib(plan["swa_bytes"]), 3),
                   host_pool_bytes=plan["host_pool_bytes"], host_pool_gib=round(_gib(plan["host_pool_bytes"]), 3),
                   vram_store_bytes=plan["vram_store_bytes"], vram_store_gib=round(_gib(plan["vram_store_bytes"]), 3),
                   precision=plan["precision"], notes=[plan["note"]])
        out["total_vram_kv_bytes"] = plan["swa_bytes"] + plan["vram_store_bytes"]
        out["total_vram_kv_gib"] = round(_gib(out["total_vram_kv_bytes"]), 3)
    elif fam == "minicpm5_moe":
        if prec not in ("q8_0", "q8", "auto"):
            raise ValueError("MiniCPM5 KV is fixed Q8_0; only q8_0 is supported")
        kv = _minicpm_kv_bytes(g, int(ctx))
        out.update(bytes=kv, gib=round(_gib(kv), 3), precision="q8_0", bytes_per_token=15_232,
                   total_kv_gib=round(_gib(kv), 3))
        out["bytes_per_token"] = kv // max(1, int(ctx))
    elif fam == "gemma4":
        plan = _gemma4_kv_bytes(g, int(ctx), prec)
        out.update(
            bytes=plan["bytes"],
            gib=round(_gib(plan["bytes"]), 3),
            swa_fixed_bytes=plan["swa_fixed_bytes"],
            swa_fixed_gib=round(_gib(plan["swa_fixed_bytes"]), 3),
            global_bytes=plan["global_bytes"],
            global_gib=round(_gib(plan["global_bytes"]), 3),
            kderived_bytes=plan["kderived_bytes"],
            kderived_gib=round(_gib(plan["kderived_bytes"]), 3),
            total_vram_kv_bytes=plan["vr_total_bytes"],
            total_vram_kv_gib=round(_gib(plan["vr_total_bytes"]), 3),
            precision=prec,
            notes=[plan["note"]],
        )
    else:
        raise ValueError(f"unknown model family for KV estimate: {family}")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Weight / expert byte accounting
# ----------------------------------------------------------------------------------------------------------------

def _is_expert_tensor(name: str) -> bool:
    low = name.lower()
    if "shared" in low:
        return False
    return (
        ".experts." in low
        or "_exps" in low
        or "experts_" in low
        or low.startswith("experts.")
        or "routed_experts" in low
    ) and not any(tag in low for tag in ("router", "gate_inp", "gate.weight"))


def _is_embed_tensor(name: str) -> bool:
    low = name.lower()
    return any(tag in low for tag in ("tok_embeddings", "token_embd", "embed_tokens", "word_embeddings")) and \
        "norm" not in low


def _is_head_tensor(name: str) -> bool:
    low = name.lower()
    return low.endswith("output.weight") or "lm_head" in low or low.endswith("output_weight")


def _weights_from_tensors(
    model: dict, family: str, *, host_embed: bool | None = None
) -> dict | None:
    tensors = model.get("tensors") or []
    if not tensors:
        return None
    meta = model.get("metadata") or {}
    qscale_bases = set()
    for t in tensors:
        name = str(t.get("name", ""))
        if name.endswith(".qscale_weight"):
            qscale_bases.add(name[: -len(".qscale_weight")])
    dense = embed = head = experts = 0
    expert_count = 0
    for t in tensors:
        name = str(t.get("name", ""))
        low = name.lower()
        elements = int(t.get("elements", 0) or 0)
        nbytes = int(t.get("bytes", 0) or 0)
        if not name:
            continue
        if family == "nemochonk":
            # The routed experts live in the bank, not in the loaded trunk.
            if _is_expert_tensor(name):
                continue
            if any(tag in low for tag in ("read_logit", "write_logit", "retention_logit", "router_biases")):
                continue
            if low.endswith(".qscale_weight"):
                continue
            if _is_embed_tensor(name):
                embed += elements * 2
                continue
            if _is_head_tensor(name):
                head += elements * 2
                continue
            if name in qscale_bases:
                dense += int(elements * 1.03125)
            else:
                dense += elements * 2 if elements else nbytes
            continue
        if _is_expert_tensor(name):
            experts += nbytes
            continue
        if _is_embed_tensor(name):
            embed += nbytes
            continue
        if _is_head_tensor(name):
            head += nbytes
            continue
        dense += nbytes
    # Count experts from geometry (the tensors are packed differently per family).
    if family == "nemochonk":
        expert_count = 0
    elif family == "qwen4exp":
        expert_count = int(meta.get("qwen4exp.expert_count", 256 if int(model.get("block_count") or 40) <= 40 else 512)) * \
            int(model.get("block_count") or 40)
    elif family == "minicpm5_moe":
        blocks = int(model.get("block_count") or 28)
        lead = int(meta.get("minicpm5_moe.leading_dense_block_count", 1))
        expert_count = max(0, blocks - lead) * int(meta.get("minicpm5_moe.expert_count", 160))
    elif family == "gemma4":
        expert_count = int(model.get("block_count") or 30) * int(meta.get("gemma4.expert_count", 128))
    elif family == "inkling2":
        expert_count = 24 * 128
    return {
        "dense_bytes": dense,
        "embed_bytes": embed,
        "head_bytes": head,
        "experts_bytes": experts,
        "expert_count": expert_count,
        "source": "tensors",
    }


def _weights_fallback(model: dict | None, family: str, g: dict, host_embed: bool) -> dict:
    fb = FALLBACK.get(family, FALLBACK["qwen4exp"])
    dense = fb["dense"] * GIB
    embed = fb["embed"] * GIB
    head = fb["head"] * GIB
    experts = fb["experts"] * GIB
    if family == "nemochonk":
        bank = model.get("bank") if model else None
        if bank:
            try:
                experts = Path(bank).stat().st_size
            except OSError:
                pass
        if not (model and model.get("params")):
            experts = 47_915_728_896
    # If a file is present but has no tensor table, let its on-disk size inform the
    # fallback split (MoE experts dominate most of these files).
    if model and model.get("size_bytes") and family != "nemochonk":
        total = float(model["size_bytes"])
        if total > 0:
            ratio = {
                "qwen4exp": 0.78,
                "inkling2": 0.85,
                "minicpm5_moe": 0.82,
                "gemma4": 0.80,
            }.get(family, 0.75)
            experts = total * ratio
            dense = total * (1 - ratio) * 0.55
            embed = total * (1 - ratio) * 0.20
            head = total * (1 - ratio) * 0.20
    if family == "qwen4exp" and int(g.get("n_layers", 40)) <= 40:
        # Qwen4-35B-A3B: keep the fallback in the right ballpark.
        pass
    if family == "nemochonk":
        count = int(g.get("n_moe_blocks", 28)) * int(g.get("num_experts", 512))
    elif family == "qwen4exp":
        count = int(g.get("n_layers", 40)) * int(g.get("n_expert", 256))
    elif family == "inkling2":
        count = 24 * 128
    elif family == "minicpm5_moe":
        count = max(0, int(g.get("n_layers", 28)) - int(g.get("leading_dense", 1))) * int(g.get("n_expert", 160))
    else:
        count = int(g.get("n_layers", 30)) * int(g.get("n_expert", 128))
    return {
        "dense_bytes": int(dense),
        "embed_bytes": int(embed),
        "head_bytes": int(head),
        "experts_bytes": int(experts),
        "expert_count": max(1, count),
        "source": "fallback",
    }


def _max_experts_in_vram(experts_bytes: int, expert_count: int, available_bytes: int) -> tuple[int, int]:
    if expert_count <= 0 or available_bytes <= 0 or experts_bytes <= 0:
        return 0, experts_bytes
    avg = experts_bytes / expert_count
    count = min(expert_count, int(available_bytes // avg))
    return max(0, count), avg


# ----------------------------------------------------------------------------------------------------------------
# Public estimate
# ----------------------------------------------------------------------------------------------------------------

def estimate_model(
    path: str | None = None,
    *,
    family: str | None = None,
    ctx: int | None = None,
    precision: str | None = None,
    vram_gib: float = 0.0,
    free_vram_gib: float | None = None,
    ram_gib: float = 0.0,
    available_ram_gib: float | None = None,
    host_embed: bool | None = None,
    reserve_mib: int | None = None,
    workspace_mib: int = 256,
    sparse_kv: bool = True,
    sparse_format: str = "q8_q4",
    host_embed_threshold_gib: float = 10.5,
) -> dict:
    """Estimate a full run: dense/head, KV, experts in VRAM/RAM/SSD, and fit badge."""
    model = None
    if path:
        try:
            model = scanner.scan_model_path(path)
        except Exception:
            model = None
    fam = _norm_family(family or (model or {}).get("setup_key") or (model or {}).get("family"), path)
    if fam not in FAMILY_CARDS:
        raise ValueError(f"unknown model family: {family}")
    g = _model_geometry(model, fam)
    ctx_val = int(ctx or (model or {}).get("context_length") or DEFAULT_CONTEXT.get(fam, 4096))
    max_ctx = min(int(g.get("max_context", MAX_CONTEXT.get(fam, 1_048_576))), MAX_CONTEXT.get(fam, 1_048_576))
    if ctx_val <= 0:
        ctx_val = DEFAULT_CONTEXT.get(fam, 4096)
    ctx_capped = min(ctx_val, max_ctx)
    prec = (precision or DEFAULT_PRECISION.get(fam, "q8_0")).lower()
    if fam == "nemochonk" and prec not in ("fp8", "auto"):
        raise ValueError("NemoChonk KV is fixed FP8; use fp8")
    if prec == "auto":
        prec = DEFAULT_PRECISION.get(fam, "q8_0")
    kv = estimate_kv(fam, ctx_capped, prec, geometry=g, sparse_kv=sparse_kv, sparse_format=sparse_format)

    free_for_auto = float(free_vram_gib) if free_vram_gib is not None else float(vram_gib or 0.0)
    if fam == "nemochonk":
        host_auto = free_for_auto < host_embed_threshold_gib if free_for_auto > 0 else True
        host_on = host_auto if host_embed is None else bool(host_embed)
    else:
        host_on = bool(host_embed)
    weights = _weights_from_tensors(model or {}, fam, host_embed=host_on)
    if weights is None or (weights["dense_bytes"] == 0 and weights["embed_bytes"] == 0 and weights["head_bytes"] == 0):
        weights = _weights_fallback(model, fam, g, host_on)
    elif fam == "nemochonk" and weights["experts_bytes"] == 0:
        # The bank is not a safetensors tensor; the exact real-95B bank size is the contract.
        bank = (model or {}).get("bank")
        if bank:
            try:
                weights["experts_bytes"] = Path(bank).stat().st_size
            except OSError:
                weights["experts_bytes"] = 47_915_728_896
        else:
            weights["experts_bytes"] = 47_915_728_896
    expert_count = max(1, int(weights["expert_count"] or 1))
    if fam == "nemochonk":
        # The real contract: 28 MoE blocks x 512 experts.
        if int(g.get("n_moe_blocks", 28)) == 28 and int(g.get("num_experts", 512)) == 512:
            weights["experts_bytes"] = 47_915_728_896
            expert_count = 28 * 512
    experts_total = int(weights["experts_bytes"])
    avg_expert = experts_total / expert_count if expert_count else 0.0

    reserve = int(
        reserve_mib
        if reserve_mib is not None
        else g.get("reserve_mib", 1024 if platform.system() == "Windows" or fam in ("gemma4", "nemochonk") else 512)
    )
    reserve_bytes = reserve * MIB
    workspace_bytes = int(workspace_mib) * MIB

    dense_bytes = int(weights["dense_bytes"])
    embed_total_bytes = int(weights["embed_bytes"])
    embed_bytes = 0 if host_on else embed_total_bytes
    embed_host_bytes = embed_total_bytes if host_on else 0
    head_bytes = int(weights["head_bytes"])
    state_bytes = int(kv.get("state_bytes", 0))
    kv_vram_bytes = int(kv.get("total_vram_kv_bytes", kv["bytes"]))
    kv_ram_bytes = int(kv.get("host_pool_bytes", 0))
    if fam == "inkling2" and kv.get("sparse", True):
        kv_ram_bytes = int(kv.get("host_pool_bytes", 0))
    # NemoChonk RAM cache budget: clamp(available RAM - 10 GiB, 0, 8 GiB).
    available_ram = float(available_ram_gib if available_ram_gib is not None else (ram_gib * 0.60 if ram_gib else 0.0))
    if fam == "nemochonk":
        ram_cache_gib = max(0.0, min(8.0, available_ram - 10.0)) if available_ram > 0 else 0.0
    else:
        ram_cache_gib = 0.0
    ram_cache_bytes = int(ram_cache_gib * GIB)

    vram_total_bytes = int(float(vram_gib) * GIB)
    fixed_vram = dense_bytes + embed_bytes + head_bytes + kv_vram_bytes + state_bytes
    available_for_experts = vram_total_bytes - fixed_vram - reserve_bytes - workspace_bytes if vram_total_bytes > 0 else 0
    experts_vram_count = 0
    if vram_total_bytes > 0 and experts_total > 0:
        experts_vram_count = min(expert_count, max(0, int(available_for_experts // avg_expert))) if available_for_experts > 0 else 0
    experts_vram_bytes = int(experts_vram_count * avg_expert)
    experts_ram_count = 0
    experts_ram_bytes = 0
    if fam == "nemochonk" and ram_cache_bytes > 0:
        experts_ram_count = min(expert_count - experts_vram_count, int(ram_cache_bytes // avg_expert)) if avg_expert else 0
        experts_ram_bytes = int(experts_ram_count * avg_expert)
    elif experts_vram_count < expert_count:
        # Non-Nemo families spill experts to host RAM when the RAM budget allows.
        available_ram_for_experts = max(0, int((available_ram * GIB) - 4 * GIB))
        experts_ram_count = min(expert_count - experts_vram_count, int(available_ram_for_experts // avg_expert)) if avg_expert else 0
        experts_ram_bytes = int(experts_ram_count * avg_expert)
    experts_ssd_bytes = max(0, experts_total - experts_vram_bytes - experts_ram_bytes)

    total_vram_bytes = fixed_vram + experts_vram_bytes + reserve_bytes + workspace_bytes
    vram_remaining = vram_total_bytes - total_vram_bytes if vram_total_bytes else 0
    total_ram_bytes = int(embed_host_bytes + kv_ram_bytes + experts_ram_bytes)
    total_ram_gib = _gib(total_ram_bytes)

    if vram_total_bytes <= 0:
        fit_level = "unknown"
        fit_badge = "Unknown GPU - estimate only"
    elif total_vram_bytes <= vram_total_bytes and experts_vram_count >= expert_count:
        fit_level = "full_vram"
        fit_badge = "Fits fully in VRAM"
    elif fixed_vram + reserve_bytes + workspace_bytes > vram_total_bytes:
        fit_level = "too_tight"
        fit_badge = "Does not fit in VRAM at this context"
    elif fam == "nemochonk":
        fit_level = "streaming"
        fit_badge = "Runs on 12 GB-class GPUs with NVMe streaming" if float(vram_gib) >= 10 else "Needs a larger GPU + NVMe streaming"
    elif experts_vram_count > 0:
        fit_level = "partial"
        fit_badge = "Fits with RAM/SSD expert overflow"
    else:
        fit_level = "streaming"
        fit_badge = "Needs RAM/SSD expert streaming"

    pct = (100.0 * experts_vram_count / expert_count) if expert_count else 0.0
    notes: list[str] = list(kv.get("notes", []))
    if host_on and fam == "nemochonk":
        notes.append("host_embed is ON: the 1.50 GiB BF16 token embedding stays in host RAM (auto-ON below 10.5 GiB free VRAM).")
    if fam == "nemochonk":
        notes.append("RAM cache auto-size: clamp(available RAM - 10 GiB, 0, 8 GiB).")
        notes.append("RAM KV paging is not wired yet; keep context <= 64K-128K on a 12 GB card.")
        notes.append("The checkpoint's ~1.75 GiB depth-3 MTP head is not wired yet; it is skipped automatically.")
    if fam == "gemma4":
        notes.append("Today the 5 global k_eq_v layers + kderived scratch live in VRAM; PagedSparseKV offload to RAM is planned next.")
    if fam == "inkling2" and kv.get("sparse", True):
        notes.append("Inkling sparse KV keeps the full-attention pool in pinned host RAM; only active top-K/sink/tail/index live in VRAM.")

    card = explainer_card(fam)
    return {
        "family": fam,
        "title": FAMILY_TITLES.get(fam, fam),
        "path": path,
        "ctx": ctx_val,
        "ctx_used": ctx_capped,
        "ctx_capped": ctx_capped != ctx_val,
        "max_context": max_ctx,
        "precision": prec,
        "kv": kv,
        "kv_gib": round(_gib(kv["bytes"]), 3),
        "kv_total_vram_gib": round(_gib(kv_vram_bytes), 3),
        "kv_ram_gib": round(_gib(kv_ram_bytes), 3),
        "state_gib": round(state_bytes / GIB, 3),
        "dense_gib": round(dense_bytes / GIB, 3),
        "embedding_gib": round(embed_bytes / GIB, 3),
        "head_gib": round(head_bytes / GIB, 3),
        "weights_source": weights["source"],
        "host_embed": host_on if fam == "nemochonk" else None,
        "experts": {
            "total_count": expert_count,
            "vram_count": experts_vram_count,
            "vram_pct": round(pct, 2),
            "vram_gib": round(_gib(experts_vram_bytes), 3),
            "ram_count": experts_ram_count,
            "ram_gib": round(_gib(experts_ram_bytes), 3),
            "ssd_gib": round(_gib(experts_ssd_bytes), 3),
            "total_gib": round(_gib(experts_total), 3),
            "avg_expert_mib": round(avg_expert / MIB, 3),
            "ram_cache_gib": round(ram_cache_gib, 2),
        },
        "disk_pack_gib": round(_gib(experts_total), 3),
        "disk_pack_bytes": experts_total,
        "reserve_mib": reserve,
        "workspace_mib": workspace_mib,
        "vram_total_gib": round(float(vram_gib), 2),
        "vram_needed_gib": round(total_vram_bytes / GIB, 3),
        "vram_remaining_gib": round(vram_remaining / GIB, 3),
        "ram_total_gib": round(float(ram_gib), 2),
        "ram_needed_gib": round(total_ram_gib, 3),
        "fit_level": fit_level,
        "fit_badge": fit_badge,
        "card": card,
        "notes": notes,
        "pack_requirement": PACK_REQUIREMENT.get(fam, "not required"),
    }


def explainer_card(family: str) -> dict:
    fam = FAMILY_ALIASES.get((family or "").lower(), family)
    card = dict(FAMILY_CARDS.get(fam, FAMILY_CARDS["qwen4exp"]))
    card["family"] = fam
    card["context_choices"] = [c for c in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
                              if c <= MAX_CONTEXT.get(fam, 1_048_576)]
    card["precision_choices"] = PRECISION_CHOICES.get(fam, [DEFAULT_PRECISION.get(fam, "q8_0")])
    card["default_context"] = DEFAULT_CONTEXT.get(fam, 4096)
    card["max_context"] = MAX_CONTEXT.get(fam, 1_048_576)
    card["pack_requirement"] = PACK_REQUIREMENT.get(fam, "not required")
    return card


def plain_fit_readout(estimates: list[dict]) -> list[str]:
    """One-line plain-English fit summary per model for `slender_setup.py --check`."""
    lines: list[str] = []
    for est in estimates:
        kv_gib = est.get("kv_gib", 0)
        ctx = est.get("ctx_used", est.get("ctx", 0))
        lines.append(
            f"{est.get('title')}: {est.get('fit_badge')} "
            f"(~{est.get('vram_needed_gib', 0):.2f} GiB VRAM at {ctx // 1024}K, KV {kv_gib:.2f} GiB; "
            f"experts in VRAM {est.get('experts', {}).get('vram_pct', 0):.0f}% "
            f"= {est.get('experts', {}).get('vram_gib', 0):.2f} GiB)"
        )
    return lines
