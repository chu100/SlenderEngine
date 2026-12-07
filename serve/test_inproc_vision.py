"""serve/test_inproc_vision.py - end-to-end tests for in-process vision (`INFO vision=inproc`)
across Qwen4 and Gemma 4 mock engines, plus `--lora` forwarding in `serve/server.py` `engine_args()`.

    python3 -m unittest serve.test_inproc_vision -v
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import threading
import unittest
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    Service,
    StrataEngine,
    engine_args,
    serve,
    should_use_inproc_vision,
)
from serve.split import SplitConfigError, check_cfg, split_spec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _make_1x1_png() -> bytes:
    """Build a valid 1x1 RGB PNG in pure stdlib (no Pillow dependency)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


TINY_PNG = _make_1x1_png()
TINY_PNG_B64 = "data:image/png;base64," + base64.b64encode(TINY_PNG).decode("ascii")
TINY_PNG_KEY = hashlib.sha256(TINY_PNG).hexdigest()[:16]


MOCK_ENGINE_SCRIPT = f"""#!{sys.executable}
import json, os, sys

# StrataEngine invokes [exe, "--serve", *args]
args = [a for a in sys.argv[1:] if a != "--serve"]
log_path = args[0]
info_line = args[1]
reply_ids = [int(x) for x in args[2].split(",") if x]

sys.stdout.write(info_line + "\\n")
sys.stdout.write("READY 4096 stop\\n")
sys.stdout.flush()

for raw in sys.stdin:
    line = raw.rstrip("\\r\\n")
    if not line or line == "STOP":
        continue
    if line == "QUIT":
        break
    if line.startswith("GENI ") or line.startswith("GEN "):
        parts = line.split(" ")
        media_spec = None
        exists = []
        if line.startswith("GENI "):
            # GENI <max_new> [k=v ...] <media_spec> <ids>
            media_spec = parts[-2]
            exists = [os.path.isfile(p) for p in media_spec.split("|")]
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({{"line": line, "media_spec": media_spec, "exists": exists}}) + "\\n")
        for tid in reply_ids:
            sys.stdout.write(f"T {{tid}}\\n")
        sys.stdout.write(f"DONE {{len(reply_ids)}} 10 1.0 1.0 stop 0 0 0 0 0 0 0 0.0 10 0\\n")
        sys.stdout.flush()
    else:
        sys.stdout.write("ERR unexpected command\\n")
        sys.stdout.flush()
"""


class Gemma4ByteTokenizer(ByteTokenizer):
    SPECIALS = [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|think|>",
        "<|image>",
        "<|image|>",
        "<image|>",
    ]


GEMMA4_VISION_TEMPLATE = """\
{%- for m in messages -%}
{{- '<|turn>' + m.role + '\\n' -}}
{%- if m.content is string -%}
{{- m.content -}}
{%- elif m.content is iterable -%}
{%- for part in m.content -%}
{%- if part.type == 'text' -%}
{{- part.text -}}
{%- elif part.type == 'image' -%}
{{- '<|image><image|>' -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<turn|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|turn>model\\n<|channel>thought\\n<channel|>' -}}
{%- endif -%}
"""


def _http_json(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class InProcVisionEndToEndTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.script = self.tmp / "mock_inproc_engine.py"
        self.script.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")
        os.chmod(self.script, 0o755)
        self._teardowns = []

    def tearDown(self):
        for fn in reversed(self._teardowns):
            try:
                fn()
            except Exception:
                pass
        self._td.cleanup()

    def _start_stack(self, *, tok, tmpl: ChatTemplate, info_line: str, reply_text: str,
                     model_arch: str | None = None, model_name: str = "test-model"):
        log_path = self.tmp / f"geni-{model_arch or 'qwen'}.jsonl"
        reply_ids = tok.encode(reply_text)
        reply_arg = ",".join(str(x) for x in reply_ids)
        engine = StrataEngine(
            str(self.script),
            [str(log_path), info_line, reply_arg],
            cwd=str(self.tmp),
        )
        self._teardowns.append(engine.close)
        svc = Service(engine, tok, tmpl, model_name=model_name, vision=None)
        if model_arch:
            svc.model_arch = model_arch
        self._teardowns.append(lambda: svc.vision.close() if svc.vision and hasattr(svc.vision, "close") else None)
        srv = serve(svc, "127.0.0.1", 0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        self._teardowns.append(lambda: (srv.shutdown(), srv.server_close(), th.join(timeout=5)))
        return engine, svc, f"http://127.0.0.1:{port}", log_path

    def test_qwen4_inproc_vision_chat_completions_status_and_cleanup(self):
        tok = ByteTokenizer()
        tmpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        engine, svc, base_url, log_path = self._start_stack(
            tok=tok,
            tmpl=tmpl,
            info_line="INFO logit_bias=1 context=4096 vision=inproc image_token_id=248056",
            reply_text="</think>A red pixel.",
            model_arch=None,
            model_name="qwen4-test",
        )

        self.assertEqual(engine.info.get("vision"), "inproc")
        self.assertIsNotNone(svc.vision_inproc)

        # /v1/status must advertise images=True
        st_code, st_body = _http_json(f"{base_url}/v1/status")
        self.assertEqual(st_code, 200)
        self.assertTrue(st_body["images"])

        # POST /v1/chat/completions with 1x1 base64 PNG
        code, body = _http_json(f"{base_url}/v1/chat/completions", {
            "model": "qwen4-test",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this?"},
                    {"type": "image_url", "image_url": {"url": TINY_PNG_B64}},
                ],
            }],
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "A red pixel.")

        # Verify exact GENI command logged by the mock engine
        records = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        geni_line = rec["line"]
        self.assertTrue(geni_line.startswith("GENI "), geni_line)

        # img_keys=<16-hex>
        m_key = re.search(r"\bimg_keys=([0-9a-f]{16})\b", geni_line)
        self.assertIsNotNone(m_key, geni_line)
        self.assertEqual(m_key.group(1), TINY_PNG_KEY)

        # temp PNG existed during GENI and was cleaned up after request
        media_path = rec["media_spec"]
        self.assertTrue(media_path.endswith(".png"), media_path)
        self.assertEqual(rec["exists"], [True])
        self.assertFalse(os.path.exists(media_path), f"temp PNG leaked: {media_path}")

        # Prompt IDs must carry exactly 1 <|image_pad|> right after <|vision_start|>
        ids = [int(x) for x in geni_line.split(" ")[-1].split(",")]
        vs_id = tok.encode("<|vision_start|>", parse_special=True)[0]
        pad_id = tok.encode("<|image_pad|>", parse_special=True)[0]
        self.assertEqual(ids.count(pad_id), 1)
        pad_idx = ids.index(pad_id)
        self.assertGreater(pad_idx, 0)
        self.assertEqual(ids[pad_idx - 1], vs_id)

    def test_gemma4_inproc_vision_without_vision_flag_and_cleanup(self):
        tok = Gemma4ByteTokenizer()
        g4_path = self.tmp / "gemma4_vision.jinja"
        g4_path.write_text(GEMMA4_VISION_TEMPLATE, encoding="utf-8")
        tmpl = ChatTemplate(g4_path)

        engine, svc, base_url, log_path = self._start_stack(
            tok=tok,
            tmpl=tmpl,
            info_line="INFO vision=inproc",
            reply_text="Red dot.",
            model_arch="gemma4",
            model_name="gemma4-test",
        )

        # Verify should_use_inproc_vision works for Gemma 4 with NO --vision in args!
        cfg_no_vision_flag = {"args": ["--serve"], "arch": "gemma4"}
        self.assertTrue(should_use_inproc_vision(cfg_no_vision_flag, engine=engine, ext_vision=False))
        self.assertEqual(engine.info.get("vision"), "inproc")

        # /v1/status must advertise images=True
        st_code, st_body = _http_json(f"{base_url}/v1/status")
        self.assertEqual(st_code, 200)
        self.assertTrue(st_body["images"])

        # POST /v1/chat/completions with 1x1 base64 PNG
        code, body = _http_json(f"{base_url}/v1/chat/completions", {
            "model": "gemma4-test",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe:"},
                    {"type": "image_url", "image_url": {"url": TINY_PNG_B64}},
                ],
            }],
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "Red dot.")

        # Verify exact GENI command logged by the mock engine
        records = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(records), 1)
        rec = records[0]
        geni_line = rec["line"]
        self.assertTrue(geni_line.startswith("GENI "), geni_line)

        m_key = re.search(r"\bimg_keys=([0-9a-f]{16})\b", geni_line)
        self.assertIsNotNone(m_key, geni_line)
        self.assertEqual(m_key.group(1), TINY_PNG_KEY)

        media_path = rec["media_spec"]
        self.assertTrue(media_path.endswith(".png"), media_path)
        self.assertEqual(rec["exists"], [True])
        self.assertFalse(os.path.exists(media_path), f"temp PNG leaked: {media_path}")

        # Prompt IDs must carry <|image|> placeholder inside <|image> ... <image|>
        ids = [int(x) for x in geni_line.split(" ")[-1].split(",")]
        boi_id = tok.encode("<|image>", parse_special=True)[0]
        pad_id = tok.encode("<|image|>", parse_special=True)[0]
        eoi_id = tok.encode("<image|>", parse_special=True)[0]
        self.assertEqual(ids.count(pad_id), 1)
        pad_idx = ids.index(pad_id)
        self.assertEqual(ids[pad_idx - 1], boi_id)
        self.assertEqual(ids[pad_idx + 1], eoi_id)


class LoraForwardingTests(unittest.TestCase):
    def test_engine_args_forwards_lora_posix_and_windows_paths(self):
        cfg = {
            "args": ["--serve", "--model", "base.gguf"],
            "lora": ["path.gguf:0.5", r"C:\path\lora.gguf:1.0"],
        }
        out = engine_args(cfg, announce=False)
        pairs = [(out[i], out[i + 1]) for i in range(len(out) - 1) if out[i] == "--lora"]
        self.assertEqual(
            pairs,
            [("--lora", "path.gguf:0.5"), ("--lora", r"C:\path\lora.gguf:1.0")],
        )

    def test_engine_args_forwards_lora_string_and_dict_and_deduplicates(self):
        out_str = engine_args({"args": ["--serve"], "lora": "path.gguf:0.5"}, announce=False)
        self.assertIn("--lora", out_str)
        self.assertEqual(out_str[out_str.index("--lora") + 1], "path.gguf:0.5")

        out_dict = engine_args(
            {
                "args": ["--serve", "--lora", "path.gguf:0.5"],
                "lora": ["path.gguf:0.5", {"path": r"C:\path\lora.gguf", "scale": 1.0}],
            },
            announce=False,
        )
        pairs = [(out_dict[i], out_dict[i + 1]) for i in range(len(out_dict) - 1) if out_dict[i] == "--lora"]
        self.assertEqual(
            pairs,
            [("--lora", "path.gguf:0.5"), ("--lora", r"C:\path\lora.gguf:1.0")],
        )

    def test_split_cfg_checks_lora_parity(self):
        cfg_ok = {
            "args": ["--serve"],
            "lora": ["path.gguf:0.5"],
            "split_serve": {"prefill_gpu": 0, "decode_gpu": 1},
        }
        check_cfg(cfg_ok, split_spec(cfg_ok))

        cfg_mismatch = {
            "args": ["--serve"],
            "split_serve": {
                "prefill_gpu": 0,
                "decode_gpu": 1,
                "prefill_args": ["--lora", "path.gguf:0.5"],
                "decode_args": [],
            },
        }
        with self.assertRaises(SplitConfigError):
            check_cfg(cfg_mismatch, split_spec(cfg_mismatch))


if __name__ == "__main__":
    unittest.main()
