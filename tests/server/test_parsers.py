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


def test_inkling2_thinking_content_oneshot_and_streaming():
    sample = (
        "<|message_model|><|content_thinking|>The user asks 17*4. ... Final only 68.<|end_message|>"
        "<|message_model|><|content_text|>68<|end_message|>"
    )
    for style in ("inkling", "inkling2"):
        # One-shot
        p1 = OutputParser(think_style=style, tool_format=style, thinking=True)
        ev1 = p1.feed(sample) + p1.finish()
        reas1 = "".join(e.text for e in ev1 if e.kind == "thinking")
        cont1 = "".join(e.text for e in ev1 if e.kind == "content")
        assert reas1 == "The user asks 17*4. ... Final only 68."
        assert cont1 == "68"
        assert "<|" not in reas1 and "<|" not in cont1

        # Character-by-character streaming
        p2 = OutputParser(think_style=style, tool_format=style, thinking=True)
        ev2 = _run_char_by_char(p2, sample)
        reas2 = "".join(e.text for e in ev2 if e.kind == "thinking")
        cont2 = "".join(e.text for e in ev2 if e.kind == "content")
        assert reas2 == "The user asks 17*4. ... Final only 68."
        assert cont2 == "68"
        assert "<|" not in reas2 and "<|" not in cont2


def test_inkling2_tool_calls_and_end_sampling_cutoff():
    # Inkling native <|content_invoke_tool_json|> + trailing <|content_model_end_sampling|> + bogus next turn
    sample1 = (
        "<|message_model|><|content_thinking|>Checking weather.<|end_message|>\n"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>"
        "<|content_model_end_sampling|><|message_user|><|content_text|>hallucinated<|end_message|>"
    )
    p1 = OutputParser(think_style="inkling2", tool_format="inkling2", thinking=True)
    ev1 = _run_char_by_char(p1, sample1)
    assert "".join(e.text for e in ev1 if e.kind == "thinking") == "Checking weather."
    assert "".join(e.text for e in ev1 if e.kind == "content") == ""
    calls1 = [e.tool_call for e in ev1 if e.kind == "tool_call" and e.tool_call]
    assert len(calls1) == 1
    assert calls1[0].name == "get_weather"
    assert calls1[0].arguments == {"city": "Tokyo"}

    # <|content_tool_call|> variant
    sample2 = (
        "<|message_model|><|content_tool_call|>{\"name\":\"calc\",\"arguments\":{\"expr\":\"17*4\"}}<|end_message|>"
    )
    p2 = OutputParser(think_style="inkling2", tool_format="inkling2", thinking=True)
    ev2 = _run_char_by_char(p2, sample2)
    calls2 = [e.tool_call for e in ev2 if e.kind == "tool_call" and e.tool_call]
    assert len(calls2) == 1
    assert calls2[0].name == "calc"
    assert calls2[0].arguments == {"expr": "17*4"}
    assert "".join(e.text for e in ev2 if e.kind == "content") == ""


def test_qwen_tool_call_emitted_before_think_close_still_surfaces():
    sample = (
        "Let me edit that file now."
        "<tool_call><function=edit_file><parameter=path>/tmp/a.py</parameter></function></tool_call>"
    )
    # One-shot (thinking prefilled, i.e. generation prompt already opened <think>)
    p1 = OutputParser(thinking=True, think_prefilled=True)
    ev1 = p1.feed(sample) + p1.finish()
    assert "".join(e.text for e in ev1 if e.kind == "thinking") == "Let me edit that file now."
    calls1 = [e.tool_call for e in ev1 if e.kind == "tool_call" and e.tool_call]
    assert len(calls1) == 1
    assert calls1[0].name == "edit_file"
    assert calls1[0].arguments == {"path": "/tmp/a.py"}

    # Character-by-character streaming
    p2 = OutputParser(thinking=True, think_prefilled=True)
    ev2 = _run_char_by_char(p2, sample)
    assert "".join(e.text for e in ev2 if e.kind == "thinking") == "Let me edit that file now."
    calls2 = [e.tool_call for e in ev2 if e.kind == "tool_call" and e.tool_call]
    assert len(calls2) == 1
    assert calls2[0].name == "edit_file"
    assert calls2[0].arguments == {"path": "/tmp/a.py"}
