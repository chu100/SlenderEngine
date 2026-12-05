#!/usr/bin/env python3
"""Unit tests for tools/stamp_gguf_split.py (mixed GGUF scalar types: UINT16 + INT32)."""

from __future__ import annotations

import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stamp_gguf_split as S


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_minimal_gguf(path: Path, kvs: list[tuple[str, int, bytes]], tail: bytes = b"PAYLOAD123456789") -> None:
    """Write a minimal valid GGUF v3 file with exact typed metadata KVs and trailing bytes."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)            # version 3
    buf += struct.pack("<Q", 0)            # n_tensors = 0
    buf += struct.pack("<Q", len(kvs))     # n_kv
    for key, vt, raw in kvs:
        buf += _pack_str(key)
        buf += struct.pack("<I", vt)
        buf += raw
    buf += tail
    path.write_bytes(bytes(buf))


class StampGgufSplitTests(unittest.TestCase):
    def _make_unsloth_pair(self, root: Path) -> tuple[Path, Path]:
        # Replicates Unsloth Qwen4-35B-A3B exact key types:
        # split.no / split.count = UINT16 (type 2), split.tensors.count = INT32 (type 5)!
        s1 = root / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        engram = root / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"
        write_minimal_gguf(s1, [
            ("general.architecture", S.GGUF_TYPE_STRING, _pack_str("qwen4exp")),
            ("split.no", S.GGUF_TYPE_UINT16, struct.pack("<H", 0)),
            ("split.count", S.GGUF_TYPE_UINT16, struct.pack("<H", 2)),
            ("split.tensors.count", S.GGUF_TYPE_INT32, struct.pack("<i", 912)),
        ])
        write_minimal_gguf(engram, [
            ("general.name", S.GGUF_TYPE_STRING, _pack_str("engram-q8_0")),
            ("dummy.arr", S.GGUF_TYPE_ARRAY,
             struct.pack("<IQ", S.GGUF_TYPE_UINT32, 3) + struct.pack("<3I", 10, 20, 30)),
            ("split.no", S.GGUF_TYPE_UINT16, struct.pack("<H", 0)),
            ("split.count", S.GGUF_TYPE_UINT16, struct.pack("<H", 1)),
            ("split.tensors.count", S.GGUF_TYPE_INT32, struct.pack("<i", 882)),
        ], tail=b"ENGRAM_BYTES_UNCHANGED")
        return s1, engram

    def test_from_shard1_patches_uint16_and_int32_preserving_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1, engram = self._make_unsloth_pair(root)
            orig_size = engram.stat().st_size

            # Inspect works without writing
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = S.main([str(engram), "--inspect"])
            self.assertEqual(rc, 0)
            self.assertIn("INT32", out.getvalue())
            self.assertIn("882", out.getvalue())

            # Dry-run leaves file untouched
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = S.main([str(engram), "--from-shard1", str(s1), "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertEqual(S.scan_split_keys(engram)["split.tensors.count"].value, 882)

            # Real patch updates all three keys with exact types and keeps tail untouched
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = S.main([str(engram), "--from-shard1", str(s1)])
            self.assertEqual(rc, 0, out.getvalue())
            self.assertEqual(engram.stat().st_size, orig_size)
            self.assertTrue(engram.read_bytes().endswith(b"ENGRAM_BYTES_UNCHANGED"))

            after = S.scan_split_keys(engram)
            self.assertEqual(after["split.no"].value, 1)
            self.assertEqual(after["split.no"].type_name, "UINT16")
            self.assertEqual(after["split.count"].value, 2)
            self.assertEqual(after["split.count"].type_name, "UINT16")
            self.assertEqual(after["split.tensors.count"].value, 912)
            self.assertEqual(after["split.tensors.count"].type_name, "INT32")

    def test_explicit_shard_and_bounds_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, engram = self._make_unsloth_pair(root)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = S.main([str(engram), "--shard", "2", "--count", "3", "--tensors", "1024"])
            self.assertEqual(rc, 0)
            after = S.scan_split_keys(engram)
            self.assertEqual(after["split.no"].value, 1)
            self.assertEqual(after["split.count"].value, 3)
            self.assertEqual(after["split.tensors.count"].value, 1024)

            # Out-of-range for UINT16 split.count is rejected cleanly
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = S.main([str(engram), "--shard", "1", "--count", "70000"])
            self.assertEqual(rc, 1)
            self.assertIn("does not fit in UINT16", err.getvalue())


if __name__ == "__main__":
    unittest.main()
