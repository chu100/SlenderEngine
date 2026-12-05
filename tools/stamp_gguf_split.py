#!/usr/bin/env python3
"""Stamp GGUF split metadata keys (split.no, split.count, split.tensors.count) in-place.

Unlike Unsloth's set_split.py—which hardcodes GGUF value type 2 (UINT16) and skips
split.tensors.count (typically type 5 / INT32)—this tool parses the GGUF header KV table
properly, respects each key's actual on-disk GGUF scalar type, checks integer bounds,
and patches only the header value bytes in-place (instant even on 20+ GB files).

Common usage (swapping an Unsloth Qwen4 engram/*.gguf_file into shard 2):
    python3 tools/stamp_gguf_split.py \\
        Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \\
        --from-shard1 Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

Or with explicit numbers (1-based --shard, or 0-based --split-no):
    python3 tools/stamp_gguf_split.py target.gguf --shard 2 --count 2 --tensors 912
    python3 tools/stamp_gguf_split.py target.gguf --inspect
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# type_id -> (name, struct_fmt, min_val, max_val)
INT_TYPES: dict[int, tuple[str, str, int, int]] = {
    GGUF_TYPE_UINT8: ("UINT8", "<B", 0, (1 << 8) - 1),
    GGUF_TYPE_INT8: ("INT8", "<b", -(1 << 7), (1 << 7) - 1),
    GGUF_TYPE_UINT16: ("UINT16", "<H", 0, (1 << 16) - 1),
    GGUF_TYPE_INT16: ("INT16", "<h", -(1 << 15), (1 << 15) - 1),
    GGUF_TYPE_UINT32: ("UINT32", "<I", 0, (1 << 32) - 1),
    GGUF_TYPE_INT32: ("INT32", "<i", -(1 << 31), (1 << 31) - 1),
    GGUF_TYPE_UINT64: ("UINT64", "<Q", 0, (1 << 64) - 1),
    GGUF_TYPE_INT64: ("INT64", "<q", -(1 << 63), (1 << 63) - 1),
}

SCALAR_SIZES: dict[int, int] = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}

SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")


@dataclass(frozen=True)
class KvSlot:
    key: str
    value_type: int
    type_name: str
    offset: int
    size: int
    value: int


def _read_exact(fh, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"unexpected EOF while reading {n} bytes from GGUF header")
    return buf


def _read_u32(fh) -> int:
    return struct.unpack("<I", _read_exact(fh, 4))[0]


def _read_u64(fh) -> int:
    return struct.unpack("<Q", _read_exact(fh, 8))[0]


def _read_str(fh) -> str:
    n = _read_u64(fh)
    return _read_exact(fh, n).decode("utf-8", errors="replace")


def _skip_value(fh, vt: int) -> None:
    if vt == GGUF_TYPE_STRING:
        n = _read_u64(fh)
        fh.seek(n, 1)
    elif vt == GGUF_TYPE_ARRAY:
        et = _read_u32(fh)
        count = _read_u64(fh)
        if et == GGUF_TYPE_STRING:
            for _ in range(count):
                n = _read_u64(fh)
                fh.seek(n, 1)
        elif et in SCALAR_SIZES:
            fh.seek(SCALAR_SIZES[et] * count, 1)
        else:
            for _ in range(count):
                _skip_value(fh, et)
    elif vt in SCALAR_SIZES:
        fh.seek(SCALAR_SIZES[vt], 1)
    else:
        raise ValueError(f"unsupported GGUF metadata value type {vt}")


def scan_split_keys(path: Path) -> dict[str, KvSlot]:
    """Parse a GGUF header and return byte offsets + typed values for split.* keys."""
    slots: dict[str, KvSlot] = {}
    with path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (bad magic {magic!r})")
        version = _read_u32(fh)
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version} (expected 2 or 3)")
        _n_tensors = _read_u64(fh)
        n_kv = _read_u64(fh)

        for _ in range(n_kv):
            key = _read_str(fh)
            vt = _read_u32(fh)
            if key in SPLIT_KEYS:
                if vt not in INT_TYPES:
                    raise ValueError(f"{path}: key {key!r} has non-integer GGUF type {vt}")
                type_name, fmt, _lo, _hi = INT_TYPES[vt]
                off = fh.tell()
                size = struct.calcsize(fmt)
                val = struct.unpack(fmt, _read_exact(fh, size))[0]
                slots[key] = KvSlot(key=key, value_type=vt, type_name=type_name,
                                    offset=off, size=size, value=val)
            else:
                _skip_value(fh, vt)
    return slots


def stamp_split_keys(
    path: Path,
    *,
    split_no: int | None = None,
    split_count: int | None = None,
    split_tensors_count: int | None = None,
    dry_run: bool = False,
) -> dict[str, tuple[KvSlot, int]]:
    """Patch requested split.* keys in-place. Returns key -> (old_slot, new_value)."""
    slots = scan_split_keys(path)
    requested: dict[str, int] = {}
    if split_no is not None:
        requested["split.no"] = split_no
    if split_count is not None:
        requested["split.count"] = split_count
    if split_tensors_count is not None:
        requested["split.tensors.count"] = split_tensors_count

    missing = [k for k in requested if k not in slots]
    if missing:
        raise ValueError(f"{path}: missing required GGUF metadata key(s): {', '.join(missing)}")

    updates: dict[str, tuple[KvSlot, int]] = {}
    for key, new_val in requested.items():
        slot = slots[key]
        type_name, fmt, lo, hi = INT_TYPES[slot.value_type]
        if not (lo <= new_val <= hi):
            raise ValueError(f"{path}: {key}={new_val} does not fit in {type_name} [{lo}, {hi}]")
        updates[key] = (slot, new_val)

    if not dry_run and updates:
        with path.open("r+b") as fh:
            for key, (slot, new_val) in updates.items():
                _, fmt, _, _ = INT_TYPES[slot.value_type]
                fh.seek(slot.offset)
                fh.write(struct.pack(fmt, new_val))
            fh.flush()

    return updates


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stamp split.no, split.count, and split.tensors.count in a GGUF file in-place."
    )
    ap.add_argument("target", type=Path, help="GGUF shard file to inspect or patch in-place")
    ap.add_argument("--from-shard1", type=Path, default=None,
                    help="Read split.count and split.tensors.count from shard 1 (defaults --shard to split.count)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--shard", type=int, default=None,
                     help="1-based shard index (e.g. 2 for -00002-of-00002.gguf; writes split.no = shard - 1)")
    grp.add_argument("--split-no", type=int, default=None,
                     help="0-based raw GGUF split.no value (e.g. 1 for -00002-of-00002.gguf)")
    ap.add_argument("--count", type=int, default=None, help="Total shard count (split.count)")
    ap.add_argument("--tensors", type=int, default=None, help="Total tensor count across all shards (split.tensors.count)")
    ap.add_argument("--inspect", action="store_true", help="Print current split.* keys and exit without modifying")
    ap.add_argument("--dry-run", action="store_true", help="Validate and show planned edits without writing")
    args = ap.parse_args(argv)

    if not args.target.is_file():
        print(f"error: target file not found: {args.target}", file=sys.stderr)
        return 2

    if args.inspect:
        slots = scan_split_keys(args.target)
        print(f"{args.target}:")
        if not slots:
            print("  (no split.* keys found)")
        for key in SPLIT_KEYS:
            if key in slots:
                s = slots[key]
                print(f"  {s.key:<22s} = {s.value:<8d} (type={s.type_name}, offset={s.offset})")
        return 0

    split_count = args.count
    split_tensors = args.tensors
    split_no = args.split_no
    if args.shard is not None:
        if args.shard < 1:
            print("error: --shard is 1-based and must be >= 1", file=sys.stderr)
            return 2
        split_no = args.shard - 1

    if args.from_shard1 is not None:
        if not args.from_shard1.is_file():
            print(f"error: shard 1 file not found: {args.from_shard1}", file=sys.stderr)
            return 2
        ref = scan_split_keys(args.from_shard1)
        if "split.count" not in ref:
            print(f"error: {args.from_shard1} has no split.count key", file=sys.stderr)
            return 2
        if split_count is None:
            split_count = ref["split.count"].value
        if split_tensors is None and "split.tensors.count" in ref:
            split_tensors = ref["split.tensors.count"].value
        if split_no is None:
            split_no = split_count - 1

    if split_no is None and split_count is None and split_tensors is None:
        ap.error("specify --from-shard1, --inspect, or at least one of --shard / --split-no / --count / --tensors")

    if split_count is not None and split_count < 1:
        print("error: --count must be >= 1", file=sys.stderr)
        return 2
    if split_no is not None and split_no < 0:
        print("error: --split-no must be >= 0", file=sys.stderr)
        return 2
    if split_no is not None and split_count is not None and split_no >= split_count:
        print(f"error: split.no ({split_no}) must be < split.count ({split_count})", file=sys.stderr)
        return 2

    try:
        updates = stamp_split_keys(
            args.target,
            split_no=split_no,
            split_count=split_count,
            split_tensors_count=split_tensors,
            dry_run=args.dry_run,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    verb = "would patch" if args.dry_run else "patched"
    print(f"{verb} {args.target}:")
    for key in SPLIT_KEYS:
        if key in updates:
            slot, new_val = updates[key]
            print(f"  {key:<22s} {slot.value} -> {new_val} ({slot.type_name} @ offset {slot.offset})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
