"""Tests for Analytics /v1/live (recent + active requests, no prefill spikes), POST /v1/cancel, and _watch_client hardening."""

from __future__ import annotations

import json
from pathlib import Path
import select
import socket
import subprocess
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

from serve import server

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine(server.MockEngine):
    """MockEngine with configurable prefill_tok_s_mean, progress, reused, and last timings."""

    def __init__(self, tok, script="hello world", delay=0.0):
        super().__init__(tok, script, delay_s=delay)
        self.progress = None
        self.progress_ms = 0.0
        self.reused = 0
        self.prefill_tok_s_mean = None
        self.last = None


class AnalyticsLiveAndCancelTest(unittest.TestCase):
    def _make_server(self, script="hello world", delay=0.0):
        tok = server.ByteTokenizer()
        eng = FakeEngine(tok, script=script, delay=delay)
        svc = server.Service(eng, tok,
                             server.ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        http = server.serve(svc, port=0)
        return eng, svc, http, http.server_address[1]

    def test_live_view_includes_recent_requests_with_exact_fresh_prefill(self):
        eng, svc, http, port = self._make_server()
        try:
            with svc.status_lock:
                svc.history.append({
                    "id": "req_cached",
                    "time": 1700000000.0,
                    "duration_s": 2.5,
                    "finish": "stop",
                    "prompt_tokens": 25000,
                    "reused": 24000,
                    "prompt_read": 1000,
                    "output_tokens": 120,
                    "prompt_ms": 200.0,      # 1,000 fresh tok / 0.2s = 5,000 tok/s (NOT 25,000/0.2 = 125,000!)
                    "decode_ms": 1000.0,
                    "decode_tok_s": 120.0,
                    "hit_rate": 0.92,
                    "drafts_accepted": 60,
                    "drafts_offered": 80,
                })
                svc.history.append({
                    "id": "req_full_cache",
                    "time": 1700000010.0,
                    "duration_s": 1.0,
                    "finish": "stop",
                    "prompt_tokens": 10000,
                    "reused": 10000,
                    "prompt_read": 0,
                    "output_tokens": 50,
                    "prompt_ms": 5.0,
                    "decode_ms": 500.0,
                    "decode_tok_s": 100.0,
                    "hit_rate": 0.95,
                    "drafts_accepted": None,
                    "drafts_offered": None,
                })
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/live") as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["active"], [])
            reqs = data["requests"]
            self.assertEqual(len(reqs), 2)
            # Newest first
            self.assertEqual(reqs[0]["id"], "req_full_cache")
            self.assertEqual(reqs[0]["prompt_fresh"], 0)
            self.assertIsNone(reqs[0]["prefill_tok_s"])
            self.assertEqual(reqs[1]["id"], "req_cached")
            self.assertEqual(reqs[1]["prompt_fresh"], 1000)
            self.assertEqual(reqs[1]["reused"], 24000)
            self.assertEqual(reqs[1]["prefill_tok_s"], 5000.0)
        finally:
            http.shutdown()
            http.server_close()

    def test_post_v1_cancel_stops_active_request(self):
        eng, svc, http, port = self._make_server()
        try:
            c1 = threading.Event()
            c1._strata_request_id = "req_stuck"
            c2 = threading.Event()
            c2._strata_request_id = "req_other"
            with svc.status_lock:
                svc.active_cancels.update({c1, c2})
            # Targeted cancel by id
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/cancel",
                data=json.dumps({"id": "req_stuck"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["cancelled"], 1)
            self.assertTrue(c1.is_set())
            self.assertFalse(c2.is_set())
            # Cancel all remaining
            req_all = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/cancel",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_all) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["cancelled"], 2)
            self.assertTrue(c2.is_set())
        finally:
            http.shutdown()
            http.server_close()

    def test_watch_client_survives_blocking_error_and_detects_disconnect_behind_trailing_byte(self):
        eng, svc, http, port = self._make_server(script="A" * 200, delay=0.05)
        try:
            # Verify _watch_client cancels even if select/recv transiently raises BlockingIOError
            # and even if an extra CRLF byte arrived after the POST body before the client closed.
            body = json.dumps({"model": "m", "stream": False, "max_tokens": 200,
                               "messages": [{"role": "user", "content": "hi"}],
                               "reasoning_effort": "none"}).encode("utf-8")
            raw_req = (f"POST /v1/chat/completions HTTP/1.0\r\n"
                       f"Host: 127.0.0.1:{port}\r\n"
                       f"Content-Type: application/json\r\n"
                       f"Content-Length: {len(body)}\r\n\r\n").encode("ascii") + body + b"\r\n"

            calls = {"n": 0}
            real_select = select.select

            def flaky_select(r, w, x, t):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise BlockingIOError("transient EAGAIN")
                return real_select(r, w, x, t)

            with mock.patch.object(server.select, "select", side_effect=flaky_select):
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                s.sendall(raw_req)
                time.sleep(0.25)
                s.close()  # client drops while request is generating (after sending trailing \r\n!)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and svc.client_disconnect_cancels == 0:
                    time.sleep(0.05)
                self.assertGreaterEqual(svc.client_disconnect_cancels, 1,
                                        "disconnect watcher must survive BlockingIOError and detect EOF behind trailing bytes")
        finally:
            http.shutdown()
            http.server_close()

    def test_analytics_js_no_prefill_spike_and_tracks_this_prompt(self):
        js_path = ROOT / "serve" / "web2" / "analytics.js"
        # Syntax check first
        chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)
        # Functional check: verify analytics.js does not use noisy (prompt_read - prevRead.read) / dt poll deltas
        src = js_path.read_text(encoding="utf-8")
        self.assertNotIn("prevRead", src)
        self.assertIn("live.prefill_tok_s_mean", src)
        self.assertIn("renderRequests", src)
        self.assertIn("v1/cancel", src)


if __name__ == "__main__":
    unittest.main()
