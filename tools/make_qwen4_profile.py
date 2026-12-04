"""tools/make_qwen4_profile.py - generate and validate the Qwen4-35B-A3B 40x256 expert profile (`STRP` v1).

Produces `data/expert-profile-qwen4-40x256.bin` in SlenderEngine's `STRP` v1 binary format:
  - 4-byte magic: `b"STRP"`
  - 5x uint32 little-endian header: `(version=1, n_layers=40, n_expert=256, slots=10240, n_ranked=10240)`
  - `n_ranked` pairs of `(uint16 layer, uint16 expert)` little-endian (40,960 bytes)
  - `n_layers * n_expert` `int32` rank table little-endian (`table[layer * n_expert + expert] = rank`, 40,960 bytes)
  Total: 81,944 bytes.

Supports two workflows:
  1. Converting a Basalt open `.prof` routing profile (e.g., `basalt/data/profiles/qwen4exp-40x256.prof`,
     which uses the same 5x uint32 header + pairs + rank table layout without the 4-byte `STRP` magic):
       python3 tools/make_qwen4_profile.py --from-prof /path/to/qwen4exp-40x256.prof \
           --out data/expert-profile-qwen4-40x256.bin
  2. Building or refining a 40x256 profile from SlenderEngine `--dump-routing` trace files (with optional
     `--base`, `--reorder`, `--no-base`, and `--pack DIR` for frequency/byte ranking on mixed-quant packs):
       python3 tools/make_qwen4_profile.py trace1.bin trace2.bin --reorder \
           --out data/expert-profile-qwen4-40x256.bin
  3. Verifying an existing `STRP` v1 profile without modifying it:
       python3 tools/make_qwen4_profile.py --verify data/expert-profile-qwen4-40x256.bin

Attribution:
  When generated via `--from-prof` from Basalt's `data/profiles/qwen4exp-40x256.prof`, the calibrated
  40x256 expert ranking is derived from Basalt's open Qwen4-35B-A3B routing profile data.
"""
import argparse
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_LAYER, N_EXPERT = 40, 256
MAGIC, VERSION = b"STRP", 1


def read_pack_blob_bytes(pack_dir, n_layer=N_LAYER):
    """Read per-layer expert blob sizes in bytes from `<pack_dir>/native_experts.txt`."""
    p = Path(pack_dir)
    path = p if p.is_file() else (p / "native_experts.txt")
    if not path.is_file() and (p / "pack" / "native_experts.txt").is_file():
        path = p / "pack" / "native_experts.txt"
    if not path.is_file():
        raise SystemExit(f"{pack_dir}: native_experts.txt not found")
    blob_bytes = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            raise SystemExit(f"{path}: malformed line: {line}")
        layer, b = int(parts[0]), int(parts[4])
        if b <= 0:
            raise SystemExit(f"{path}: non-positive blob_bytes for layer {layer}: {b}")
        blob_bytes[layer] = b
    missing = [l for l in range(n_layer) if l not in blob_bytes]
    if missing:
        raise SystemExit(f"{path}: missing blob_bytes for layer(s) {missing[:5]}")
    return blob_bytes


def read_basalt_prof(path, n_layer=N_LAYER, n_expert=N_EXPERT):
    """Read a Basalt `.prof` routing profile (20-byte `<5I` header + `<HH` pairs + `<i` rank table)."""
    blob = Path(path).read_bytes()
    if len(blob) < 20:
        raise SystemExit(f"{path}: file too short ({len(blob)} bytes) for Basalt .prof header")
    if blob[:4] == MAGIC:
        raise SystemExit(f"{path}: starts with STRP magic; pass it via --base instead of --from-prof")
    ver, nl, ne, slots, n_ranked = struct.unpack_from("<5I", blob, 0)
    if ver != 1:
        raise SystemExit(f"{path}: unsupported .prof version {ver} (expected 1)")
    if (nl, ne) != (n_layer, n_expert):
        raise SystemExit(f"{path}: geometry {nl}x{ne} does not match expected {n_layer}x{n_expert}")
    if n_ranked > slots:
        raise SystemExit(f"{path}: n_ranked ({n_ranked}) > slots ({slots})")
    pairs_end = 20 + 4 * n_ranked
    if len(blob) < pairs_end:
        raise SystemExit(f"{path}: truncated ranked pairs ({len(blob)} < {pairs_end})")
    pairs = [struct.unpack_from("<HH", blob, 20 + 4 * i) for i in range(n_ranked)]
    # Validate rank table if present
    table_end = pairs_end + 4 * nl * ne
    if len(blob) >= table_end:
        table = struct.unpack_from(f"<{nl * ne}i", blob, pairs_end)
        for rank, (l, e) in enumerate(pairs):
            if not (0 <= l < nl and 0 <= e < ne):
                raise SystemExit(f"{path}: pair {rank} = ({l}, {e}) out of range")
            if table[l * ne + e] != rank:
                raise SystemExit(
                    f"{path}: rank table mismatch at ({l}, {e}): table={table[l * ne + e]}, expected={rank}"
                )
    return pairs


def read_strp_profile(path, n_layer=N_LAYER, n_expert=N_EXPERT):
    """Read and strictly validate a SlenderEngine `STRP` v1 profile file."""
    blob = Path(path).read_bytes()
    if len(blob) < 24:
        raise SystemExit(f"{path}: file too short ({len(blob)} bytes) for STRP header")
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: missing STRP magic")
    ver, nl, ne, slots, n_ranked = struct.unpack_from("<5I", blob, 4)
    if ver != VERSION:
        raise SystemExit(f"{path}: version {ver} != {VERSION}")
    if (nl, ne) != (n_layer, n_expert):
        raise SystemExit(f"{path}: geometry {nl}x{ne}, expected {n_layer}x{n_expert}")
    if n_ranked > slots:
        raise SystemExit(f"{path}: n_ranked ({n_ranked}) > slots ({slots})")
    expected_bytes = 24 + 4 * n_ranked + 4 * nl * ne
    if len(blob) != expected_bytes:
        raise SystemExit(f"{path}: size {len(blob)} B != expected {expected_bytes} B")
    pairs = [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n_ranked)]
    table = struct.unpack_from(f"<{nl * ne}i", blob, 24 + 4 * n_ranked)

    seen = set()
    for rank, (l, e) in enumerate(pairs):
        if not (0 <= l < nl and 0 <= e < ne):
            raise SystemExit(f"{path}: pair {rank} = ({l}, {e}) out of range [0..{nl - 1}]x[0..{ne - 1}]")
        if (l, e) in seen:
            raise SystemExit(f"{path}: duplicate pair ({l}, {e}) at rank {rank}")
        seen.add((l, e))
        if table[l * ne + e] != rank:
            raise SystemExit(
                f"{path}: rank table mismatch at ({l}, {e}): table={table[l * ne + e]}, expected={rank}"
            )
    unranked = sum(1 for v in table if v == -1)
    if len(seen) + unranked != nl * ne:
        raise SystemExit(f"{path}: rank table entries inconsistent (ranked={len(seen)}, unranked={unranked})")
    return pairs, table, (ver, nl, ne, slots, n_ranked)


def read_trace(path, n_layer=N_LAYER, n_expert=N_EXPERT):
    """Read SlenderEngine `--dump-routing` trace: (layer, k, k*int32 ids, k*float32 weights)."""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        if k < 0 or off + 8 * k > len(blob):
            break
        for e in struct.unpack_from(f"<{k}i", blob, off):
            if 0 <= layer < n_layer and 0 <= e < n_expert:
                freq[(layer, e)] += 1
        off += 8 * k
    return freq


def write_strp_profile(path, ranked, n_layer=N_LAYER, n_expert=N_EXPERT):
    """Write a complete `STRP` v1 profile file atomically."""
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (layer, e) in enumerate(ranked):
        if not (0 <= layer < n_layer and 0 <= e < n_expert):
            raise SystemExit(f"pair ({layer}, {e}) out of range for {n_layer}x{n_expert}")
        if table[layer][e] != -1:
            raise SystemExit(f"duplicate pair ({layer}, {e}) at rank {slot}")
        table[layer][e] = slot
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(MAGIC + struct.pack("<5I", VERSION, n_layer, n_expert, len(ranked), len(ranked)))
        for layer, e in ranked:
            f.write(struct.pack("<HH", layer, e))
        for layer in range(n_layer):
            f.write(struct.pack(f"<{n_expert}i", *table[layer]))
    tmp.replace(out)


def rank_profile(base_pairs, trace_freq, n_layer=N_LAYER, n_expert=N_EXPERT,
                 no_base=False, reorder=False, layer_blob_bytes=None):
    """Assemble full 40x256 ranking from base pairs, trace frequencies, and balanced layer-interleaved fill."""
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for l, e in pairs:
            p = (int(l), int(e))
            if 0 <= p[0] < n_layer and 0 <= p[1] < n_expert and p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    if layer_blob_bytes is not None:
        trace_pairs = [
            p for p, _ in sorted(
                trace_freq.items(),
                key=lambda kv: (-(kv[1] / float(layer_blob_bytes[kv[0][0]])), -kv[1], kv[0]),
            )
        ]
    else:
        trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]

    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_expert) for layer in range(n_layer)), "fill")
    return ranked, counts


def verify_and_report(path, n_layer=N_LAYER, n_expert=N_EXPERT):
    pairs, _table, (ver, nl, ne, slots, n_ranked) = read_strp_profile(path, n_layer, n_expert)
    total = n_layer * n_expert
    if n_ranked != total or slots != total:
        raise SystemExit(f"{path}: expected full {total} ranked pairs/slots, got n_ranked={n_ranked}, slots={slots}")
    size = Path(path).stat().st_size
    print(
        f"VERIFIED {path}: STRP v{ver}, {nl}x{ne}, slots={slots}, n_ranked={n_ranked}, "
        f"size={size} B, 0 duplicates, 0 rank-table mismatches, top-5={pairs[:5]}"
    )


def main():
    ap = argparse.ArgumentParser(description="Generate or verify the Qwen4-35B-A3B 40x256 STRP v1 expert profile.")
    ap.add_argument("traces", nargs="*", help="optional SlenderEngine --dump-routing trace files")
    ap.add_argument("--from-prof", default=None,
                    help="convert a Basalt 40x256 .prof file (e.g. basalt/data/profiles/qwen4exp-40x256.prof)")
    ap.add_argument("--base", default=None, help="existing STRP v1 40x256 profile to use as base ranking")
    ap.add_argument("--no-base", action="store_true", help="ignore any base profile; rank from traces + fill")
    ap.add_argument("--reorder", action="store_true",
                    help="rank trace pairs before base pairs (base and fill follow)")
    ap.add_argument("--pack", default=None,
                    help="pack directory with native_experts.txt to rank trace pairs by count / blob_bytes")
    ap.add_argument("--out", default=str(ROOT / "data" / "expert-profile-qwen4-40x256.bin"),
                    help="output STRP v1 profile path")
    ap.add_argument("--verify", default=None, metavar="PATH",
                    help="validate an existing STRP v1 40x256 profile and exit")
    args = ap.parse_args()

    if args.verify:
        verify_and_report(args.verify, N_LAYER, N_EXPERT)
        return

    base_pairs = []
    if not args.no_base:
        if args.from_prof:
            base_pairs = read_basalt_prof(args.from_prof, N_LAYER, N_EXPERT)
        elif args.base:
            base_pairs, _, _ = read_strp_profile(args.base, N_LAYER, N_EXPERT)
        elif not args.traces:
            default_out = Path(args.out)
            if default_out.is_file():
                base_pairs, _, _ = read_strp_profile(default_out, N_LAYER, N_EXPERT)

    freq = defaultdict(int)
    for t in args.traces:
        for p, c in read_trace(t, N_LAYER, N_EXPERT).items():
            freq[p] += c

    layer_blob_bytes = read_pack_blob_bytes(args.pack, N_LAYER) if args.pack else None
    ranked, counts = rank_profile(
        base_pairs, freq, N_LAYER, N_EXPERT,
        no_base=args.no_base, reorder=args.reorder, layer_blob_bytes=layer_blob_bytes,
    )
    write_strp_profile(args.out, ranked, N_LAYER, N_EXPERT)
    pairs_back, _, _ = read_strp_profile(args.out, N_LAYER, N_EXPERT)
    assert pairs_back == ranked, "round-trip mismatch"
    print(
        f"wrote {args.out}: {len(ranked)} ranked pairs ({N_LAYER}x{N_EXPERT}, "
        f"{counts['base']} from base, {counts['trace']} from traces, {counts['fill']} filled)"
    )
    verify_and_report(args.out, N_LAYER, N_EXPERT)


if __name__ == "__main__":
    main()
