"""The GEN keys `server/engine.py` can send an sFNX split engine, against the keys `src/split/tools/sfnx.cpp`'s `parse_gen` accepts.

A key the split engine does not know ends the request with "GEN: unknown key ...". Every key in `server.engine.SFNX_KEYS`
must be accepted by `parse_gen`, and keys exclusive to the main engine (`pen_from`, `logprobs`, `logit_bias`, `pin`) must be
filtered out by `format_sampling_kv(..., backend="sfnx")`."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from server.engine import ENGINE_KEYS, SFNX_KEYS, format_sampling_kv

ROOT = Path(__file__).resolve().parents[2]


def parser_keys() -> set[str]:
    text = (ROOT / "src" / "split" / "tools" / "sfnx.cpp").read_text(encoding="utf-8")
    body = text.split("static GenReq parse_gen", 1)[-1] if "static GenReq parse_gen" in text else text
    return set(re.findall(r'k == "(\w+)"', body))


class SplitGenKeys(unittest.TestCase):
    def test_every_sfnx_key_the_server_sends_is_accepted_by_parse_gen(self):
        parser = parser_keys()
        self.assertEqual(sorted(SFNX_KEYS - parser), [], "a key in server.engine.SFNX_KEYS is not accepted by sfnx.cpp parse_gen")
        for must in ("temperature", "top_p", "top_k", "min_p", "penalty_last_n", "seed", "keep", "ckpt", "img_keys"):
            self.assertIn(must, SFNX_KEYS)
            self.assertIn(must, parser)

    def test_engine_only_keys_are_dropped_for_sfnx_and_kept_for_slenderengine(self):
        params = {
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": 42,
            "keep": 100,
            "pen_from": 99,
            "logprobs": 3,
            "logit_bias": "5:1.0",
            "pin": 1,
        }
        sfnx_kv = format_sampling_kv(params, backend="sfnx")
        sfnx_names = {tok.split("=", 1)[0] for tok in sfnx_kv}
        self.assertTrue(sfnx_names <= SFNX_KEYS)
        for dropped in ("pen_from", "logprobs", "logit_bias", "pin"):
            self.assertNotIn(dropped, sfnx_names)

        main_kv = format_sampling_kv(params, backend="slenderengine")
        main_names = {tok.split("=", 1)[0] for tok in main_kv}
        self.assertTrue(main_names <= ENGINE_KEYS)
        for kept in ("pen_from", "logprobs", "logit_bias", "pin"):
            self.assertIn(kept, main_names)


if __name__ == "__main__":
    unittest.main()
