"""Tests for Gemma 4 <|tool_response> stop token and MiniCPM5/Inkling-2 pre-tokenizers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from server.chat import ChatFormatter, _load_hf_tokenizer_json
from server.engine import AsyncEngineSupervisor
from tools.slender_tokenizer import BYTE_TO_UNICODE, Tokenizer

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")


def _build_gemma4_tokenizer() -> Tokenizer:
    tokens: list[str] = [BYTE_TO_UNICODE[b] for b in range(256)]
    types: list[int] = [1] * 256
    specials = [
        ("<eos>", 3),
        ("<|bos|>", 3),
        ("<|turn>", 3),
        ("<turn|>", 3),
        ("<|channel>thought", 4),
        ("<channel|>", 4),
        ("<|tool_call>", 4),
        ("<tool_call|>", 4),
        ("<|tool_response>", 4),
        ("<tool_response|>", 4),
    ]
    for lit, ty in specials:
        tokens.append(lit)
        types.append(ty)
    special_ids = {
        "tokenizer.ggml.eos_token_id": tokens.index("<eos>"),
        "tokenizer.ggml.eot_token_id": tokens.index("<turn|>"),
        "tokenizer.ggml.bos_token_id": tokens.index("<|bos|>"),
    }
    return Tokenizer(tokens, [], token_types=types, pre="gemma4", special_ids=special_ids, model="gemma4")


def test_gemma4_stops_on_tool_response_without_changing_turn_id():
    tok = _build_gemma4_tokenizer()
    fmt = ChatFormatter(tok, arch="gemma4")
    assert fmt.family == "gemma4"
    assert fmt.turn_id == tok.ids["<turn|>"]
    assert tok.ids["<turn|>"] in fmt.eos_ids
    assert tok.ids["<|tool_response>"] in fmt.eos_ids


@pytest.mark.asyncio
async def test_gemma4_engine_stops_before_hallucinated_tool_result():
    tok = _build_gemma4_tokenizer()
    fmt = ChatFormatter(tok, arch="gemma4")
    reply_ids = (
        [tok.ids["<|tool_call>"], tok.ids[BYTE_TO_UNICODE[ord("x")]], tok.ids["<tool_call|>"]]
        + [tok.ids["<|tool_response>"], tok.ids[BYTE_TO_UNICODE[ord("F")]]]
    )
    reply_arg = ",".join(str(i) for i in reply_ids)
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=1024", f"--reply-tokens={reply_arg}", f"--eos-id={tok.ids['<turn|>']}",
        ],
        formatter_override=fmt,
    )
    emitted: list[int] = []
    done_reason = None
    try:
        async for ev in eng.generate([tok.ids["<|bos|>"]], max_tokens=16, sampling={"temp": 0.0}):
            if ev.kind == "token" and ev.token_id is not None:
                emitted.append(ev.token_id)
            elif ev.kind == "done":
                done_reason = ev.finish_reason
    finally:
        await eng.unload()

    assert done_reason == "stop"
    assert tok.ids["<|tool_response>"] not in emitted
    assert tok.ids[BYTE_TO_UNICODE[ord("F")]] not in emitted
    assert emitted == reply_ids[:3]


def test_minicpm5_and_inkling2_pretokenizer_digit_splits(tmp_path: Path):
    base_tokens = [BYTE_TO_UNICODE[b] for b in range(256)]
    types = [1] * 256

    tok_qwen = Tokenizer(base_tokens, [], token_types=types, pre="qwen35", model="gpt2")
    tok_mcpm = Tokenizer(base_tokens, [], token_types=types, pre="minicpm5", model="gpt2")
    tok_ink2 = Tokenizer(base_tokens, [], token_types=types, pre="inkling2", model="gpt2")

    assert tok_qwen._split("17") == ["1", "7"]
    assert tok_mcpm._split("17") == ["17"]
    assert tok_mcpm._split("12345") == ["123", "45"]
    assert tok_ink2._split("17") == ["17"]
    assert tok_ink2._split("12345") == ["123", "45"]

    # Verify server/chat.py HF tokenizer.json loader propagates minicpm5 and inkling2 pre-tokenizer names.
    hf_doc = {
        "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(base_tokens)}, "merges": []},
        "added_tokens": [{"id": 256, "content": "<|message_model|>", "special": True}],
    }
    tj = tmp_path / "tokenizer.json"
    tj.write_text(json.dumps(hf_doc), encoding="utf-8")

    loaded_mcpm = _load_hf_tokenizer_json(tj, arch="minicpm5_moe")
    assert loaded_mcpm is not None and loaded_mcpm.pre == "minicpm5"
    assert loaded_mcpm._split("17") == ["17"]

    loaded_ink2 = _load_hf_tokenizer_json(tj, arch="")
    assert loaded_ink2 is not None and loaded_ink2.pre == "inkling2"
    assert loaded_ink2._split("12345") == ["123", "45"]
