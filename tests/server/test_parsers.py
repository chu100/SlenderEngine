"""Tests for server/parsers.py: Qwen & Gemma 4 thinking/tool parsing, code fences, UTF-8, StopHoldback."""
from __future__ import annotations

from server.parsers import Detokenizer, OutputParser, StopHoldback


def _run_char_by_char(parser: OutputParser, text: str):
    events = []
    for ch in text:
        events.extend(parser.feed(ch))
    events.extend(parser.finish())
    return events


def test_qwen_think_and_xml_tool_call_streaming():
    tools = [{
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "metric": {"type": "boolean"},
                "tags": {"type": "array"},
            },
        },
    }]
    text = (
        "<think>Let me check the weather.</think>\n"
        "Sure! "
        "<tool_call><function=get_weather>"
        "<parameter=city>Paris</parameter>"
        "<parameter=days>3</parameter>"
        "<parameter=metric>true</parameter>"
        "<parameter=tags>[\"rain\", \"wind\"]</parameter>"
        "</function></tool_call>"
    )
    parser = OutputParser(think_style="think", tool_format="qwen", thinking=True, tools=tools)
    events = _run_char_by_char(parser, text)

    thinking = "".join(e.text for e in events if e.kind == "thinking")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [e.tool_call for e in events if e.kind == "tool_call" and e.tool_call]

    assert thinking == "Let me check the weather."
    assert content == "Sure! "
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Paris", "days": 3, "metric": True, "tags": ["rain", "wind"]}


def test_qwen_json_in_tool_call_fallback():
    text = '<tool_call>{"name": "search", "arguments": {"q": "cuda", "limit": 5,}}</tool_call>'
    parser = OutputParser(think_style="think", tool_format="qwen", thinking=False)
    events = _run_char_by_char(parser, text)
    calls = [e.tool_call for e in events if e.kind == "tool_call" and e.tool_call]
    assert len(calls) == 1
    assert calls[0].name == "search"
    assert calls[0].arguments == {"q": "cuda", "limit": 5}


def test_gemma4_thought_and_tool_call():
    text = (
        '<|channel>thought\nNeed to look up the file.<channel|>\n'
        'Checking now.\n'
        '<|tool_call>call:read_file{path:<|"|>src/main.cpp<|"|>,lines:[1,50],strict:true,meta:{a:<|"|>b<|"|>}}<tool_call|>'
    )
    parser = OutputParser(think_style="gemma4", tool_format="gemma4", thinking=True)
    events = _run_char_by_char(parser, text)

    thinking = "".join(e.text for e in events if e.kind == "thinking")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [e.tool_call for e in events if e.kind == "tool_call" and e.tool_call]

    assert thinking == "Need to look up the file."
    assert content == "Checking now.\n"
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "src/main.cpp", "lines": [1, 50], "strict": True, "meta": {"a": "b"}}


def test_tags_inside_markdown_code_fences_and_inline_backticks_ignored():
    text = (
        "Here is an example: `<think>not thinking</think>` and `<tool_call><function=x></function></tool_call>`.\n"
        "```xml\n"
        "<think>fenced</think>\n"
        "<tool_call><function=fake><parameter=a>1</parameter></function></tool_call>\n"
        "```\n"
        "Done."
    )
    parser = OutputParser(think_style="think", tool_format="qwen", thinking=True)
    events = parser.feed(text) + parser.finish()
    assert not any(e.kind == "thinking" for e in events)
    assert not any(e.kind == "tool_call" for e in events)
    assert "".join(e.text for e in events if e.kind == "content") == text


def test_detokenizer_split_utf8_multibyte():
    rocket = "🚀".encode("utf-8")  # 4 bytes
    cjk = "你好".encode("utf-8")   # 6 bytes
    vocab = {
        0: rocket[:2],
        1: rocket[2:],
        2: cjk[:1],
        3: cjk[1:4],
        4: cjk[4:],
    }
    detok = Detokenizer(lambda tid: vocab[tid])
    out = [detok.feed(i) for i in range(5)] + [detok.finish()]
    assert "".join(out) == "🚀你好"
    assert out[0] == ""
    assert out[1] == "🚀"


def test_stop_holdback_never_leaks_partial_stop():
    hold = StopHoldback(["<|END|>", "STOP_NOW"])
    emitted = []
    matched = None
    for ch in "Hello world<|END|>trailing":
        chunk, m = hold.feed(ch)
        if chunk:
            emitted.append(chunk)
        if m is not None:
            matched = m
            break
    assert "".join(emitted) == "Hello world"
    assert matched == "<|END|>"

    # Unmatched partial prefix flushes cleanly at end of stream
    hold2 = StopHoldback(["STOP_NOW"])
    e2 = []
    for ch in "Almost STOP_":
        chunk, m = hold2.feed(ch)
        assert m is None
        e2.append(chunk)
    assert "".join(e2) == "Almost "
    assert hold2.flush() == "STOP_"
