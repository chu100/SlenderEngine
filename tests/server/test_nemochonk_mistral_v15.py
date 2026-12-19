"""Focused tests for NemoChonk / Mistral v15: Tekken v15 tokenizer, chat template, and [THINK] parsing.

The real checks run against the snapshot's ``tekken.json`` (read-only): exact Prompt A / Prompt B token IDs,
lossless round trips, the Mistral v15 chat layout, and the ``[THINK]...[/THINK]`` split into reasoning vs
visible answer.  Tests that need the real vocabulary skip cleanly when the snapshot is not on this machine
(point at it with ``NEMOCHONK_SNAPSHOT`` / ``TEKKEN_SNAPSHOT`` / ``TEKKEN_JSON``, or the standard Hugging
Face cache under ``~/.cache/huggingface/hub``).

The Prompt A / Prompt B IDs below are the verified values from ``nemochonk-work/phase2b/prompt_ids.json``
(and mistral-common 1.13.1 + tiktoken 0.14.0); they are hardcoded so this test is self-contained.

Run::

    python -m pytest tests/server/test_nemochonk_mistral_v15.py -v
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

from server.app import ServerConfig, create_app
from server.chat import (
    MISTRAL_V15_DEFAULT_EFFORT,
    MISTRAL_V15_EFFORTS,
    ChatFormatter,
    normalize_mistral_v15_effort,
    render_mistral_v15_prompt,
)
from server.engine import AsyncEngineSupervisor
from server.parsers import OutputParser
from tools.slender_tokenizer import TekkenTokenizer, open_tokenizer

MODEL_REPO_DIR = "models--mistralai--NemoChonk-Nano-95B-A7B-Preview"

# Verified Prompt A / Prompt B (reasoning_effort "low", no system prompt).
PROMPT_A = (
    '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
    "[INST]What is 2 + 2? Answer in one short sentence.[/INST]"
)
PROMPT_B = (
    '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
    "[INST]Write a 3-line haiku about GPUs.[/INST]"
)
PROMPT_A_IDS = [
    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460,
    1032, 1050, 1677, 1032, 1050, 1063, 7639, 1320, 2906, 9210, 32276, 1046, 4,
]
PROMPT_B_IDS = [
    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 19089, 1263,
    1032, 1051, 20328, 3000, 27832, 3309, 213296, 1046, 4,
]
# Verified special-token IDs for this snapshot (tekken.json special_tokens ranks).
SPECIAL_IDS = {
    "<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4,
    "[SYSTEM_PROMPT]": 17, "[/SYSTEM_PROMPT]": 18,
    "[THINK]": 34, "[/THINK]": 35,
    "[MODEL_SETTINGS]": 36, "[/MODEL_SETTINGS]": 37,
}
QUESTION_A = "What is 2 + 2? Answer in one short sentence."
QUESTION_B = "Write a 3-line haiku about GPUs."


def _find_snapshot() -> Path | None:
    """Locate the NemoChonk snapshot without baking a machine-specific path into the repo."""
    for env in ("NEMOCHONK_SNAPSHOT", "TEKKEN_SNAPSHOT"):
        value = os.environ.get(env)
        if value and (Path(value) / "tekken.json").is_file():
            return Path(value)
    single = os.environ.get("TEKKEN_JSON")
    if single and Path(single).is_file():
        return Path(single).parent
    hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if not hub:
        hf_home = os.environ.get("HF_HOME")
        hub = str(Path(hf_home) / "hub") if hf_home else str(Path.home() / ".cache" / "huggingface" / "hub")
    snapshots = Path(hub) / MODEL_REPO_DIR / "snapshots"
    if snapshots.is_dir():
        for snap in sorted(snapshots.iterdir()):
            if (snap / "tekken.json").is_file():
                return snap
    return None


@pytest.fixture(scope="module")
def snapshot() -> Path:
    snap = _find_snapshot()
    if snap is None:
        pytest.skip(
            "NemoChonk snapshot/tekken.json not present (set NEMOCHONK_SNAPSHOT or TEKKEN_JSON); "
            "tokenizer/chat tests need the real tekken.json"
        )
    return snap


@pytest.fixture(scope="module")
def tok(snapshot: Path) -> TekkenTokenizer:
    return TekkenTokenizer(snapshot / "tekken.json")


@pytest.fixture(scope="module")
def fmt(tok: TekkenTokenizer) -> ChatFormatter:
    return ChatFormatter(tok)


# --------------------------------------------------------------------------- tokenizer: exact Tekken v15

def test_special_token_map_and_tokenizer_shape(tok: TekkenTokenizer, snapshot: Path):
    assert tok.version == "v15"
    assert tok.num_special_tokens == 1000
    assert tok.num_regular_tokens == 261144
    assert tok.vocab_size == 262144
    assert tok.model == "tekken" and tok.is_tekken
    assert tok.add_bos_token is False
    assert {lit: tok.special_to_id[lit] for lit in SPECIAL_IDS} == SPECIAL_IDS
    assert all(tok.special_by_id[tid] == lit for lit, tid in SPECIAL_IDS.items())
    # Auto-detection: the snapshot directory, the tekken.json file itself, and open_tokenizer all agree.
    assert open_tokenizer(snapshot) is not None and isinstance(open_tokenizer(snapshot), TekkenTokenizer)
    assert isinstance(open_tokenizer(snapshot / "tekken.json"), TekkenTokenizer)
    assert isinstance(TekkenTokenizer.from_dir(snapshot), TekkenTokenizer)


def test_prompt_a_and_b_exact_ids_and_roundtrip(tok: TekkenTokenizer):
    got_a = tok.encode(PROMPT_A)
    assert got_a == PROMPT_A_IDS and len(got_a) == 29
    got_b = tok.encode(PROMPT_B)
    assert got_b == PROMPT_B_IDS and len(got_b) == 25
    assert tok.decode(got_a) == PROMPT_A
    assert tok.decode(got_b) == PROMPT_B
    assert tok.decode([int(x) for x in got_a]) == PROMPT_A      # decode accepts numeric strings too

    # Optional cross-check against the reference file when it is pointed at explicitly.
    ref = os.environ.get("NEMOCHONK_PROMPT_IDS_JSON")
    if ref and Path(ref).is_file():
        doc = json.loads(Path(ref).read_text(encoding="utf-8"))
        assert doc["prompt_a"]["token_ids"] == PROMPT_A_IDS
        assert doc["prompt_b"]["token_ids"] == PROMPT_B_IDS


def test_encode_ordinary_does_not_match_specials(tok: TekkenTokenizer):
    text = "plain [INST] text"
    ordinary = tok.encode_ordinary(text)
    assert tok.encode(text) != ordinary
    assert tok.encode(text) == tok.encode_ordinary("plain ") + [SPECIAL_IDS["[INST]"]] + tok.encode_ordinary(" text")
    assert SPECIAL_IDS["[INST]"] not in ordinary
    assert tok.decode(ordinary) == text
    assert tok.encode(text, parse_special=False) == ordinary


@pytest.mark.parametrize("text", [
    "",
    "Hello, world!",
    PROMPT_A,
    PROMPT_B,
    "<s>[INST]Hello[/INST]",
    "<s>[THINK]reasoning here[/THINK][INST]Answer[/INST]</s>",
    "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}"
    "[/MODEL_SETTINGS][INST]Hi[/INST]",
    "<s></s>[INST][/INST][THINK][/THINK][MODEL_SETTINGS][/MODEL_SETTINGS]",
    "caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00fcber",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01 \u0645\u0631\u062d\u0628\u0627 \u041f\u0440\u0438\u0432\u0435\u0442 \u0928\u092e\u0938\u094d\u0924\u0947",
    "emoji \U0001f600\U0001f680\U0001f9e0 and \u2764\ufe0f",
    "combining e\u0301 a\u0308 o\u0302",
    "line1\nline2\r\nline3\tand  two  spaces",
    "control\x00\x01\x02char and \x7f",
    "1234567890 3.14159 -42 0xdeadbeef",
    "def foo(x: int = 3) -> str:\n    return f'{x}'\n",
    "don't can't won't it's I'm we've they'd",
    "nonbreaking\u00a0space and ideographic\u3000space and thin\u2009space",
    "x" * 300,
    "The quick brown fox jumps over the lazy dog. " * 5,
    "literal specials in text: <s> [INST] [THINK] [/THINK] [MODEL_SETTINGS] </s>",
])
def test_roundtrip_decode_encode(tok: TekkenTokenizer, text: str):
    assert tok.decode(tok.encode(text)) == text


def test_decode_joins_regular_token_bytes_and_keeps_specials(tok: TekkenTokenizer):
    # Byte tokens are IDs 1000..1255; a 2-byte UTF-8 character split across two tokens decodes once the bytes
    # are joined (KEEP policy: regular runs are concatenated as bytes, specials stay literal).
    c3, a9 = 1000 + 0xC3, 1000 + 0xA9
    assert tok.token_bytes(c3) == b"\xc3" and tok.token_bytes(a9) == b"\xa9"
    assert tok.decode([c3, a9]) == "\u00e9"
    assert tok.decode([c3, 34, a9]) == "\ufffd[THINK]\ufffd"
    assert tok.decode([1, 3, 4]) == "<s>[INST][/INST]"
    assert tok.decode([34, 35]) == "[THINK][/THINK]"
    assert tok.decode([0]) == "<unk>"
    assert tok.token_bytes(34) == b"[THINK]"
    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])
    with pytest.raises(ValueError):
        tok.token_bytes(-1)


# --------------------------------------------------------------------------- chat template rendering

def test_chat_template_no_system_is_prompt_a_and_prompt_b():
    msgs_a = [{"role": "user", "content": QUESTION_A}]
    assert render_mistral_v15_prompt(msgs_a, reasoning_effort="low") == PROMPT_A
    assert render_mistral_v15_prompt([{"role": "user", "content": QUESTION_B}], reasoning_effort="low") == PROMPT_B
    # Default = high, no [SYSTEM_PROMPT] block when there is no system message.
    default_prompt = render_mistral_v15_prompt(msgs_a)
    assert default_prompt == (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        "[INST]What is 2 + 2? Answer in one short sentence.[/INST]"
    )
    assert "[SYSTEM_PROMPT]" not in default_prompt


@pytest.mark.parametrize("effort", list(MISTRAL_V15_EFFORTS))
def test_chat_template_effort_low_high_max(effort: str):
    prompt = render_mistral_v15_prompt([{"role": "user", "content": "Hi"}], reasoning_effort=effort)
    assert prompt == (
        f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS][INST]Hi[/INST]'
    )


def test_chat_template_with_system_prompt():
    prompt = render_mistral_v15_prompt(
        [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}],
        reasoning_effort="low",
    )
    assert prompt == (
        "<s>[SYSTEM_PROMPT]You are terse.[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Hi[/INST]'
    )
    # Content parts (OpenAI-style list) flatten to their text as well.
    parts_prompt = render_mistral_v15_prompt(
        [{"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": " there"}]}],
        reasoning_effort="low",
    )
    assert parts_prompt.endswith("[INST]Hi there[/INST]")


def test_chat_template_effort_normalization_and_validation():
    assert MISTRAL_V15_EFFORTS == ("low", "high", "max")
    assert MISTRAL_V15_DEFAULT_EFFORT == "high"
    assert normalize_mistral_v15_effort(None) == "high"
    assert normalize_mistral_v15_effort("") == "high"
    assert normalize_mistral_v15_effort("low") == "low"
    assert normalize_mistral_v15_effort("HIGH") == "high"
    assert normalize_mistral_v15_effort("max") == "max"
    assert normalize_mistral_v15_effort("minimal") == "low"
    assert normalize_mistral_v15_effort("medium") == "high"
    assert normalize_mistral_v15_effort("xhigh") == "max"
    assert normalize_mistral_v15_effort("none") == "low"
    with pytest.raises(ValueError, match="reasoning_effort"):
        normalize_mistral_v15_effort("bogus")


def test_chat_template_multiturn_history():
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "second"},
    ]
    assert render_mistral_v15_prompt(msgs, reasoning_effort="low") == (
        "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
        "[INST]first[/INST]one</s>[INST]second[/INST]"
    )
    # add_generation_prompt=False closes a trailing assistant turn with </s>; True leaves it open to continue.
    hist = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert render_mistral_v15_prompt(hist, add_generation_prompt=False).endswith("[INST]q[/INST]a</s>")
    assert render_mistral_v15_prompt(hist, add_generation_prompt=True).endswith("[INST]q[/INST]a")


# --------------------------------------------------------------------------- ChatFormatter wiring

def test_chat_formatter_mistral_family_and_prompt_a(fmt: ChatFormatter, tok: TekkenTokenizer, snapshot: Path):
    assert fmt.family == "mistral"
    assert fmt.arch == "nemochonk"
    assert fmt.think_style == "mistral"
    assert fmt.reasoning_efforts == ["low", "high", "max"]
    assert fmt.default_reasoning_effort == "high"
    assert fmt.eos_ids == [SPECIAL_IDS["</s>"], SPECIAL_IDS["[INST]"]]
    assert fmt.turn_id == SPECIAL_IDS["</s>"]

    user = [{"role": "user", "content": QUESTION_A}]
    ids, images, meta = fmt.format_prompt(user, reasoning_effort="low")
    assert images == []
    assert meta["prompt_text"] == PROMPT_A
    assert meta["think_style"] == "mistral"
    assert meta["think_prefilled"] is False
    assert meta["thinking"] is True
    assert ids == PROMPT_A_IDS

    # Default effort is high; rendered text -> exact encode agrees for every effort.
    ids_hi, _, meta_hi = fmt.format_prompt(user)
    assert '"reasoning_effort": "high"' in meta_hi["prompt_text"]
    assert ids_hi == tok.encode(meta_hi["prompt_text"])
    ids_max, _, meta_max = fmt.format_prompt(user, reasoning_effort="max")
    assert '"reasoning_effort": "max"' in meta_max["prompt_text"]
    assert ids_max == tok.encode(meta_max["prompt_text"])

    # System prompt path.
    sys_ids, _, sys_meta = fmt.format_prompt(
        [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}],
        reasoning_effort="low",
    )
    assert sys_meta["prompt_text"] == (
        "<s>[SYSTEM_PROMPT]You are terse.[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Hi[/INST]'
    )
    assert sys_ids == tok.encode(sys_meta["prompt_text"])

    # enable_thinking=False without an explicit effort maps to low (the format has no off switch).
    _, _, off_meta = fmt.format_prompt(user, enable_thinking=False)
    assert '"reasoning_effort": "low"' in off_meta["prompt_text"]

    with pytest.raises(ValueError, match="reasoning_effort"):
        fmt.format_prompt(user, reasoning_effort="bogus")

    # from_model auto-detects tekken.json from the snapshot directory and from a file inside it.
    from_dir = ChatFormatter.from_model(snapshot)
    assert from_dir.family == "mistral" and from_dir.arch == "nemochonk"
    got_ids, _, got_meta = from_dir.format_prompt(user, reasoning_effort="low")
    assert got_ids == PROMPT_A_IDS and got_meta["prompt_text"] == PROMPT_A
    ckpt_file = next(iter(sorted(snapshot.glob("*.safetensors"))), None)
    if ckpt_file is not None:
        from_file = ChatFormatter.from_model(ckpt_file)
        assert from_file.family == "mistral"
        assert from_file.format_prompt(user, reasoning_effort="low")[0] == PROMPT_A_IDS


def test_chat_formatter_protects_literals_in_message_text(fmt: ChatFormatter, tok: TekkenTokenizer):
    content = "Literal [INST] and [THINK] and <s> text"
    ids, _, meta = fmt.format_prompt([{"role": "user", "content": content}], reasoning_effort="high")
    prompt = meta["prompt_text"]
    assert prompt.endswith(f"[INST]{content}[/INST]")
    start = prompt.index(content)
    # Only the template's structural tags are special tokens; the same literals inside the user text are plain.
    assert ids == tok.encode(prompt, plain=[(start, start + len(content))])
    assert ids.count(SPECIAL_IDS["[INST]"]) == 1
    assert ids.count(SPECIAL_IDS["<s>"]) == 1
    assert SPECIAL_IDS["[THINK]"] not in ids
    assert tok.decode(ids) == prompt


def test_chat_formatter_incremental_turns_match_plain_encode(fmt: ChatFormatter, tok: TekkenTokenizer):
    first = [{"role": "user", "content": "first question " * 20}]
    ids1, _, meta1 = fmt.format_prompt(first)
    second = first + [{"role": "assistant", "content": "first answer"}, {"role": "user", "content": "second?"}]
    ids2, _, meta2 = fmt.format_prompt(second)
    assert meta2["prompt_text"] == meta1["prompt_text"] + "first answer</s>[INST]second?[/INST]"
    assert ids2 == tok.encode(meta2["prompt_text"])
    assert ids2[:len(ids1)] == ids1
    assert fmt.encoder.last_reused > 0                    # the PromptEncoder reused the shared prefix


# --------------------------------------------------------------------------- [THINK] ... [/THINK] parsing

def _parser_from_meta(meta: dict) -> OutputParser:
    """Build the parser exactly as server/api_openai.py does from format_prompt's meta."""
    return OutputParser(
        think_style=meta["think_style"], tool_format=meta["tool_format"],
        thinking=meta["thinking"], think_prefilled=meta["think_prefilled"], tools=meta["tools"],
    )


def _collect(events) -> tuple[str, str]:
    reasoning = "".join(e.text for e in events if e.kind == "thinking")
    content = "".join(e.text for e in events if e.kind == "content")
    return reasoning, content


def test_think_tags_split_reasoning_from_visible_answer(fmt: ChatFormatter):
    _, _, meta = fmt.format_prompt([{"role": "user", "content": QUESTION_A}], reasoning_effort="high")
    reply = "[THINK]I should add 2 and 2. That is 4.[/THINK]\nThe answer is 4."
    parser = _parser_from_meta(meta)
    thinking, content = _collect(parser.feed(reply) + parser.finish())
    assert thinking == "I should add 2 and 2. That is 4."
    assert content == "The answer is 4."
    assert "[THINK]" not in content and "[/THINK]" not in content


def test_think_tags_streaming_matches_one_shot(fmt: ChatFormatter):
    reply = "[THINK]Let me count: 1, 2, 3, 4.\nFour items.[/THINK]\nThere are four items."
    one = _collect(_parser_from_meta(fmt.format_prompt([{"role": "user", "content": "count"}])[2]).feed(reply))
    for size in (1, 2, 3, 7, 16):
        events = []
        parser = OutputParser(think_style="mistral", tool_format="mistral", thinking=True, think_prefilled=False)
        for i in range(0, len(reply), size):
            events.extend(parser.feed(reply[i:i + size]))
        events.extend(parser.finish())
        assert _collect(events) == one, f"chunk size {size}"
    thinking, content = one
    assert thinking == "Let me count: 1, 2, 3, 4.\nFour items."
    assert content == "There are four items."


def test_think_tags_outside_text_is_visible():
    parser = OutputParser(think_style="mistral", tool_format="mistral", thinking=True, think_prefilled=False)
    thinking, content = _collect(parser.feed("Before\n[THINK]hidden[/THINK]\nAfter") + parser.finish())
    assert thinking == "hidden"
    assert content == "Before\nAfter"


def test_think_tags_missing_or_unclosed_are_graceful():
    # Unclosed [THINK]: everything is reasoning, no visible answer, no exception.
    parser = OutputParser(think_style="mistral", tool_format="mistral", thinking=True, think_prefilled=False)
    thinking, content = _collect(parser.feed("[THINK]only reasoning so far") + parser.finish())
    assert thinking == "only reasoning so far"
    assert content == ""

    # No tags at all: visible content only (the model answered without a reasoning block).
    parser = OutputParser(think_style="mistral", tool_format="mistral", thinking=True, think_prefilled=False)
    thinking, content = _collect(parser.feed("The answer is 4.") + parser.finish())
    assert thinking == ""
    assert content == "The answer is 4."

    # Closed reasoning with no answer yet.
    parser = OutputParser(think_style="mistral", tool_format="mistral", thinking=True, think_prefilled=False)
    thinking, content = _collect(parser.feed("[THINK]reasoning[/THINK]") + parser.finish())
    assert thinking == "reasoning"
    assert content == ""

    # A stray [/THINK] outside a thinking block stays visible text rather than being dropped or raising.
    parser = OutputParser(think_style="mistral", tool_format="mistral", thinking=True, think_prefilled=False)
    thinking, content = _collect(parser.feed("answer [/THINK] still answer") + parser.finish())
    assert thinking == ""
    assert content == "answer [/THINK] still answer"


# --------------------------------------------------------------------------- API fields, end to end

@pytest.mark.asyncio
async def test_mistral_think_split_reaches_openai_anthropic_and_responses_fields(
    tok: TekkenTokenizer, fmt: ChatFormatter, tmp_path: Path,
):
    """Mock-engine end to end (no GPU): [THINK] text lands in the reasoning field, not the answer.

    The engine subprocess is tests/server/mock_engine.py, the same fake C++ `--serve` the other server tests
    use; the prompt is encoded by the real Tekken tokenizer through ChatFormatter.
    """
    reasoning = "I add 2 and 2 to get 4."
    answer = "The answer is 4."
    reply = f"[THINK]{reasoning}[/THINK]\n{answer}"
    reply_csv = ",".join(str(i) for i in tok.encode(reply))
    log_file = tmp_path / "engine.log"
    mock_engine = str(Path(__file__).resolve().parent / "mock_engine.py")
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[
            sys.executable, "-u", mock_engine, "--serve",
            f"--reply-tokens={reply_csv}", f"--eos-id={SPECIAL_IDS['</s>']}", f"--log-file={log_file}",
        ],
        formatter_override=fmt,
    )
    app = create_app(ServerConfig(
        presets_file=str(tmp_path / "presets.json"), web_dir=None, engine_override=eng,
        media_work_dir=str(tmp_path / "media"),
    ))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # OpenAI /v1/chat/completions: reasoning_content vs content, and the wire prompt is Prompt A.
            r = await client.post("/v1/chat/completions", json={
                "model": "nemochonk", "messages": [{"role": "user", "content": QUESTION_A}],
                "reasoning_effort": "low", "max_tokens": 64,
            })
            assert r.status_code == 200, r.text
            data = r.json()
            msg = data["choices"][0]["message"]
            assert msg["reasoning_content"] == reasoning
            assert msg["content"] == answer
            assert data["choices"][0]["finish_reason"] == "stop"
            assert data["usage"]["prompt_tokens"] == len(PROMPT_A_IDS)
            assert ",".join(str(i) for i in PROMPT_A_IDS) in log_file.read_text(encoding="utf-8")

            # OpenAI streaming: the same split arrives as reasoning_content / content deltas.
            async with client.stream("POST", "/v1/chat/completions", json={
                "model": "nemochonk", "stream": True, "messages": [{"role": "user", "content": QUESTION_A}],
                "reasoning_effort": "low", "max_tokens": 64,
            }) as resp:
                assert resp.status_code == 200
                chunks = [line async for line in resp.aiter_lines() if line.startswith("data: ")]
            assert chunks[-1] == "data: [DONE]"
            parsed = [json.loads(c[6:]) for c in chunks[:-1]]
            reas = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in parsed)
            cont = "".join(c["choices"][0]["delta"].get("content", "") for c in parsed)
            assert reas == reasoning and cont == answer

            # Anthropic /v1/messages: thinking block then text block.
            r = await client.post("/v1/messages", json={
                "model": "nemochonk", "max_tokens": 64, "messages": [{"role": "user", "content": QUESTION_A}],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
            })
            assert r.status_code == 200, r.text
            content = r.json()["content"]
            assert {"type": "thinking", "thinking": reasoning} in content
            assert {"type": "text", "text": answer} in content

            # Codex /v1/responses: a reasoning summary item plus a message output item.
            r = await client.post("/v1/responses", json={
                "model": "nemochonk", "input": QUESTION_A, "reasoning": {"effort": "low"}, "max_output_tokens": 64,
            })
            assert r.status_code == 200, r.text
            output = r.json()["output"]
            reason_items = [i for i in output if i.get("type") == "reasoning"]
            assert reason_items and reason_items[0]["summary"] == [{"type": "summary_text", "text": reasoning}]
            msg_items = [i for i in output if i.get("type") == "message"]
            assert msg_items and msg_items[0]["content"] == [{"type": "output_text", "text": answer}]
    finally:
        await eng.unload()
