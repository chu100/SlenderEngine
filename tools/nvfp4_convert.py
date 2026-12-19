"""tools/nvfp4_convert.py - a ModelOpt NVFP4 Qwen3.8-Flash-Next / Qwen4-35B-A3B checkpoint -> a GGUF Slender can pack.

    python tools/nvfp4_convert.py --model <ModelOpt NVFP4 dir> --outfile <model.gguf> [--dense-quant q6_K|q8_0]

This is llama.cpp's own converter (third_party/llama.cpp at the commit setup.py pins), run with the type policy
Slender's engine needs. The converter already repacks ModelOpt NVFP4 experts into ggml's block_nvfp4 without loss
(tools/nvfp4_verify.py proves it bit for bit) and writes each expert's weight_scale_2 as a separate F32 tensor
`blk.N.ffn_{gate,up,down}_exps.scale`, one value per expert. What it does not know is Slender's layout:

  * the small projections the residual, router, GDN, QSA and PLE kernels read as BF16 (iq_pack.BF16_PROJECTIONS)
    must be BF16 - the converter would otherwise write routers and indexer projections as F32, which iq_pack
    refuses, and the rest as the --outtype;
  * everything the engine serves natively on GPU (attention, ssm_out, shared experts, output) goes to --dense-quant:
    `q6_K` by default on Qwen4-35B-A3B (`n_embd == 2048`), saving ~325 MiB VRAM + ~340 MB/tok of decode read
    bandwidth over `q8_0` so NVFP4 beats UD-Q4_K_M on both RTX 5060 Ti 16 GB and RTX 4070 Ti 12 GB, and `q8_0` by
    default on other models (e.g. Qwen3.8-Flash-Next, `n_embd == 2560`). Pass `--dense-quant q6_K` or `q8_0` to
    override explicitly;
  * token_embd stays Q8_0 (host-RAM lookup only, zero VRAM/decode-bandwidth cost);
  * the 51.2B-parameter PLE n-gram table is left out. The engine only reads it as IQ4_NL (ngram.cpp), and
    dequantizing the checkpoint's FP8 copy would need ~205 GB of RAM. The abliteration did not touch this table,
    so the engine is pointed at ISTA-DASLab's IQ4_NL shard 2 with --ple-gguf. The PLE hash constants and the
    row width still come from this checkpoint and are written into the metadata.

The MTP head is dropped here as llama.cpp does; tools/mtp_pack.py packs it separately.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

ENGINE = pathlib.Path(__file__).resolve().parents[1]
LLAMA = ENGINE / "third_party" / "llama.cpp"
sys.path.insert(0, str(LLAMA / "gguf-py"))
sys.path.insert(0, str(LLAMA))

import gguf  # noqa: E402
from conversion import qwen4exp as Q4  # noqa: E402

T = gguf.GGMLQuantizationType

# Slender reads these as BF16 (tools/iq_pack.py BF16_PROJECTIONS + BF16_OUTPUT, and the routers).
BF16_SUFFIXES = (
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ssm_alpha.weight", "ssm_beta.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
    "ple_value.weight", "ple_key.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
    "output_hc_down.weight", "output_hc_up.weight",
)
F16_SUFFIXES = ("ple_conv1d.weight",)
Q8_NAMES = {"token_embd.weight", "output.weight"}
DENSE_QUANT_CHOICES = ("q6_K", "q8_0")
A3B_N_EMBD = 2048

dropped_ple: list[str] = []


def detect_n_embd(model_dir: pathlib.Path) -> int | None:
    """Read hidden_size (n_embd) from config.json (handles both plain and VL text_config schemas)."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    val = tc.get("hidden_size") if isinstance(tc, dict) else None
    return int(val) if isinstance(val, int) else None


def resolve_dense_quant(requested: str | None, n_embd: int | None) -> tuple[str, bool]:
    """Return (dense_quant, auto_selected). Defaults to q6_K for Qwen4-35B-A3B (n_embd == 2048), else q8_0."""
    if requested is not None:
        if requested not in DENSE_QUANT_CHOICES:
            raise ValueError("unsupported --dense-quant %r (expected one of %s)" % (requested, DENSE_QUANT_CHOICES))
        return requested, False
    if n_embd == A3B_N_EMBD:
        return "q6_K", True
    return "q8_0", True


def install_policy(dense_quant: str = "q8_0", n_embd: int | None = None) -> None:
    if dense_quant not in DENSE_QUANT_CHOICES:
        raise ValueError("unsupported dense_quant %r (expected one of %s)" % (dense_quant, DENSE_QUANT_CHOICES))
    dense_type = T.Q6_K if dense_quant == "q6_K" else T.Q8_0
    cls = Q4.Qwen4ExpTextModel
    base_force = cls.tensor_force_quant

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if n_dims >= 2:
            if new_name.endswith(BF16_SUFFIXES):
                return T.BF16
            if new_name.endswith(F16_SUFFIXES):
                return T.F16
            if new_name == "token_embd.weight":
                return T.Q8_0
            if new_name == "output.weight":
                return dense_type
        base_q = base_force(self, name, new_name, bid, n_dims)
        if base_q is not None:
            return base_q
        if n_dims >= 2 and dense_quant == "q6_K":
            # Never override routed NVFP4 experts or 1D/conv/scale tensors.
            if "_exps." not in new_name and not new_name.endswith(
                ("ssm_conv1d.weight", "conv1d.weight", ".scale", ".input_scale")
            ):
                # Qwen3.8-Flash-Next (n_embd=2560) shared expert down has K=640 (not a multiple of Q6_K's 256).
                if new_name.endswith("ffn_down_shexp.weight") and n_embd == 2560:
                    return T.Q8_0
                return T.Q6_K
        return None

    def place_ple_shard(self, data_torch, name):
        # Record the shard so the parts check in prepare_tensors still holds, and the row width for the
        # metadata; write nothing - the table comes from the IQ4_NL PLE GGUF at run time.
        idx = int(name.rsplit("shard_", 1)[1].split(".", 1)[0])
        self._ple_shards[idx] = name
        self._ple_row_dim = int(data_torch.shape[-1])
        dropped_ple.append(name)
        return []

    cls.tensor_force_quant = tensor_force_quant
    cls._place_ple_shard = place_ple_shard


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the ModelOpt NVFP4 checkpoint directory")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--dense-quant", choices=DENSE_QUANT_CHOICES, default=None,
                    help="dense trunk quant (q6_K or q8_0; default: q6_K for Qwen4-35B-A3B n_embd=2048, q8_0 otherwise)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    model = pathlib.Path(a.model)
    out = pathlib.Path(a.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_embd = detect_n_embd(model)
    dense_quant, auto_picked = resolve_dense_quant(a.dense_quant, n_embd)
    src_note = "auto" if auto_picked else "explicit"
    if dense_quant == "q6_K":
        print(
            "nvfp4_convert: dense trunk = q6_K (%s, n_embd=%s) -- saves ~325 MiB VRAM + ~340 MB/tok decode read "
            "on Qwen4-35B-A3B vs q8_0 so NVFP4 beats UD-Q4_K_M on RTX 5060 Ti 16 GB and RTX 4070 Ti 12 GB "
            "(pass --dense-quant q8_0 to keep Q8_0 dense)." % (src_note, n_embd if n_embd is not None else "unknown"),
            flush=True,
        )
    elif n_embd == A3B_N_EMBD:
        print(
            "nvfp4_convert: dense trunk = q8_0 (explicit, n_embd=2048) -- note: default q6_K saves ~325 MiB VRAM + "
            "~340 MB/tok decode read on Qwen4-35B-A3B.",
            flush=True,
        )
    else:
        print(
            "nvfp4_convert: dense trunk = q8_0 (%s, n_embd=%s; pass --dense-quant q6_K for smaller dense trunk)."
            % (src_note, n_embd if n_embd is not None else "unknown"),
            flush=True,
        )

    install_policy(dense_quant=dense_quant, n_embd=n_embd)
    import convert_hf_to_gguf as C  # noqa: E402  (after the policy is installed on the class)

    # Keep llama.cpp's --outtype at q8_0 (convert_hf_to_gguf does not accept q6_K as --outtype);
    # dense Q6_K selection is applied per-tensor in tensor_force_quant above.
    argv = [str(model), "--outtype", "q8_0", "--outfile", str(out)]
    if a.dry_run:
        argv.append("--dry-run")
    sys.argv = ["convert_hf_to_gguf.py"] + argv
    t0 = time.time()
    rc = C.main()
    took = time.time() - t0

    try:   # a release bundle ships the converter's files without git: its COMMIT file names the commit
        commit = subprocess.run(["git", "-C", str(LLAMA), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    if not commit and (LLAMA / "COMMIT").exists():
        commit = (LLAMA / "COMMIT").read_text(encoding="utf-8").strip()
    q8_kept = ["token_embd.weight"] if dense_quant == "q6_K" else sorted(Q8_NAMES)
    manifest = {
        "source": str(model),
        "n_embd": n_embd,
        "llama_cpp_commit": commit,
        "policy": {
            "bf16": list(BF16_SUFFIXES),
            "f16": list(F16_SUFFIXES),
            "q8_0": q8_kept,
            "dense_quant": dense_quant,
            "dense_quant_auto": auto_picked,
            "default_2d": dense_quant.upper(),
            "experts": "NVFP4 (lossless repack) + per-expert F32 .scale",
        },
        "ple_table": {"written": False, "shards_dropped": len(dropped_ple),
                      "use": "--ple-gguf with an IQ4_NL per_layer_token_embd (ISTA-DASLab shard 2)"},
        "mtp": "dropped here; pack with tools/mtp_pack.py",
        "seconds": round(took, 1),
    }
    if not a.dry_run:
        out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("nvfp4_convert: done in %.0f s, dense_quant=%s, PLE shards dropped: %d" % (took, dense_quant, len(dropped_ple)))
    return rc or 0


if __name__ == "__main__":
    raise SystemExit(main())
