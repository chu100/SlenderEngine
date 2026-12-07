"""Inkling 2 Mini's chat output: the end of a turn and the thinking/answer split (MR-7b chat report).

Inkling 2 writes a turn as typed blocks, each one opened by the model header and a content marker and closed by
`<|end_message|>`, and it ends the whole turn with `<|content_model_end_sampling|>` (id 200006):

    <|message_model|><|content_thinking|>...<|end_message|>
    <|message_model|><|content_text|>...<|end_message|>
    <|content_model_end_sampling|>

Two things went wrong in the chat page: the engine was never told that 200006 ends the reply (its tokenizer.json names
it the GGUF way, "tokenizer.ggml.eos_token_id", and end_token_ids looked for "eos"), so the model wrote turn after turn
until max_tokens; and the server knew only Qwen's `<think>` / `<tool_call>` text, so the markers were shown in the answer
and the thinking was the answer.

    python -m unittest serve.test_inkling -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import serve.inkling as inkling
from serve.frontend import ChatTemplate
from serve.inkling import InklingOutputParser, to_inkling_force, tool_block_text  # noqa: F401 (re-exported for the tests' readers)
from serve.server import (ByteTokenizer, MockEngine, Service, end_token_ids, declared_eos_ids, one_token_id,
                          openai_chunks, openai_collect)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST  # noqa: E402

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]

#: Every marker Inkling 2 Mini's tokenizer has as a CONTROL token (its token_type.json, type 3).  `<|im_end|>` is NOT
#: one of them: the tokenizer has no such token and splits it into pieces, which the stop ids must not include.
SPECIALS = [(inkling.END_OF_TEXT, 3), (inkling.MESSAGE_USER, 3), (inkling.MESSAGE_MODEL, 3),
            (inkling.MESSAGE_SYSTEM, 3), (inkling.MESSAGE_TOOL, 3), (inkling.CONTENT_TEXT, 3),
            (inkling.CONTENT_IMAGE, 3), (inkling.CONTENT_END_SAMPLING, 3), (inkling.CONTENT_THINKING, 3),
            (inkling.END_MESSAGE, 3), (inkling.CONTENT_TOOL_ERROR, 3), (inkling.CONTENT_XML, 3),
            (inkling.BEGIN_OF_TEXT, 3), (inkling.CONTENT_INVOKE_TOOL_JSON, 3), (inkling.CONTENT_INVOKE_TOOL_TEXT, 3),
            ("<|unused_200054|>", 3)]
END_SAMPLING = [i for i, (s, _) in enumerate(SPECIALS) if s == inkling.CONTENT_END_SAMPLING][0]
END_OF_TEXT_ID = [i for i, (s, _) in enumerate(SPECIALS) if s == inkling.END_OF_TEXT][0]


def inkling_tokenizer() -> ST.Tokenizer:
    """The model's shape: its markers are single CONTROL tokens, `<|im_end|>` and `<|endoftext|>`'s sibling markers are
    not, and the special ids carry the GGUF names the exported tokenizer.json has."""
    b2u = ST.bytes_to_unicode()
    tokens = [s for s, _ in SPECIALS] + [b2u[b] for b in range(256)]
    types = [t for _, t in SPECIALS] + [1] * 256
    return ST.Tokenizer(tokens, [], types, "qwen35",
                        {"tokenizer.ggml.eos_token_id": END_SAMPLING,
                         "tokenizer.ggml.eot_token_id": END_SAMPLING,
                         "tokenizer.ggml.padding_token_id": END_OF_TEXT_ID})


class InklingEngine(MockEngine):
    """A scripted completion that ends its turn with `<|content_model_end_sampling|>`, as the model does."""

    def __init__(self, tok, script, max_context: int = 32768):
        super().__init__(tok, script, max_context=max_context)
        end = tok.encode(inkling.CONTENT_END_SAMPLING, parse_special=True)
        self.scripts = [tok.encode(x, parse_special=True) + end for x in
                        ([script] if isinstance(script, str) else script)]
        self.script = self.scripts[0]


#: The reply as it came back from run-inkling.bat (the second turn is what the missing stop token let through).
REPORTED = ("<|message_model|><|content_thinking|>The user just said hello. I should greet them and say what I can "
            "do.<|end_message|><|message_model|><|content_text|>Hello! How can I help you today?<|end_message|>"
            "<|content_model_end_sampling|><|content_model_end_sampling|>"
            "<|message_model|><|content_thinking|>The user said hello again...<|end_message|>"
            "<|message_model|><|content_text|>Hi again!<|end_message|><|content_model_end_sampling|>")
THINKING = "The user just said hello. I should greet them and say what I can do."
ANSWER = "Hello! How can I help you today?"
MARKERS = sorted(inkling.MARKERS)


def every_split(text: str):
    """The text whole, at every two-way split, one character at a time, and in random pieces."""
    yield [text]
    for i in range(1, len(text)):
        yield [text[:i], text[i:]]
    yield list(text)
    import random
    rng = random.Random(20261129)
    for _ in range(20):
        pieces, i = [], 0
        while i < len(text):
            n = rng.randint(1, 23)
            pieces.append(text[i:i + n])
            i += n
        yield pieces


def run_parser(text: str, chunks=None, **kwargs):
    parser = InklingOutputParser(**kwargs)
    events = []
    for chunk in chunks if chunks is not None else [text]:
        events += parser.feed(chunk)
    events += parser.finish()
    return parser, events


def joined(events) -> dict:
    out: dict[str, str] = {}
    for ev in events:
        key = "tool" if ev.kind.startswith("tool") else ev.kind
        out[key] = out.get(key, "") + (ev.text or "")
    return out


def calls(events):
    return [(ev.call.name, ev.call.arguments) for ev in events if ev.kind == "tool_call"]


class StopTokens(unittest.TestCase):
    """The ids that end a reply: Inkling 2's own end marker, Qwen's and DeepSeek's unchanged."""

    def setUp(self):
        self.tok = inkling_tokenizer()

    def test_the_end_of_turn_marker_is_one_token(self):
        self.assertEqual(self.tok.encode(inkling.CONTENT_END_SAMPLING, parse_special=True), [END_SAMPLING])
        # `<|endoftext|>` exists too, and is the pack's padding token: it is not the turn's end
        self.assertEqual(self.tok.encode(inkling.END_OF_TEXT, parse_special=True), [END_OF_TEXT_ID])

    def test_the_gguf_special_id_names_are_read(self):
        # the real pack's tokenizer.json: {"tokenizer.ggml.eos_token_id": 200006, ...} - there is no "eos" key
        self.assertEqual(declared_eos_ids(self.tok), {END_SAMPLING})
        self.assertEqual(end_token_ids(self.tok), {END_SAMPLING, END_OF_TEXT_ID})

    def test_the_pieces_of_im_end_are_not_stop_ids(self):
        # Inkling has no <|im_end|> token: a stop id made of its pieces would end the reply at the first 'im' or '|'
        pieces = set(self.tok.encode("<|im_end|>", parse_special=True))
        self.assertGreater(len(pieces), 1)
        self.assertFalse(end_token_ids(self.tok) & pieces)

    def test_a_service_serving_inkling_stops_on_the_end_marker(self):
        svc = Service(InklingEngine(self.tok, "x"), self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.set_family("inkling2")
        self.addCleanup(serve_inkling_family, None)
        self.assertIn(END_SAMPLING, svc.stop_ids)
        self.assertEqual(svc.stop_ids, {END_SAMPLING, END_OF_TEXT_ID})
        self.assertIs(svc.parser_cls, InklingOutputParser)

    def test_a_pack_without_special_ids_still_stops_on_the_marker(self):
        b2u = ST.bytes_to_unicode()
        tokens = [s for s, _ in SPECIALS] + [b2u[b] for b in range(256)]
        types = [t for _, t in SPECIALS] + [1] * 256
        tok = ST.Tokenizer(tokens, [], types, "qwen35", None)
        svc = Service(InklingEngine(tok, "x"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.set_family("inkling2")
        self.addCleanup(serve_inkling_family, None)
        self.assertIn(END_SAMPLING, svc.stop_ids)

    def test_qwen_is_unchanged(self):
        tok = ByteTokenizer()
        self.assertEqual(end_token_ids(tok),
                         set(tok.encode("<|im_end|>", parse_special=True)) |
                         set(tok.encode("<|endoftext|>", parse_special=True)))
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.set_family(None)
        self.addCleanup(serve_inkling_family, None)
        self.assertEqual(svc.stop_ids, end_token_ids(tok))

    def test_deepseek_is_unchanged(self):
        # DeepSeek's tokenizer splits <|im_end|> and <|endoftext|> into pieces, and names its end token "eos" (1)
        from serve.test_stop_holdback import EOS, SPECIALS
        b2u = ST.bytes_to_unicode()
        tok = ST.Tokenizer([s for s, _ in SPECIALS] + [b2u[b] for b in range(256)], [],
                           [t for _, t in SPECIALS] + [1] * 256, "deepseek3", {"bos": 0, "eos": EOS})
        self.assertEqual(end_token_ids(tok), {EOS})
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.set_family("deepseek41")
        self.addCleanup(serve_inkling_family, None)
        self.assertEqual(svc.stop_ids, {EOS})


def serve_inkling_family(family):
    import serve.frontend as frontend
    frontend.use_family(family)


class ReportedTurn(unittest.TestCase):
    """The reply from the chat report: the thinking goes to reasoning, the text to content, no marker either side."""

    def test_the_whole_reply_splits(self):
        parser, events = run_parser(REPORTED, thinking=True)
        got = joined(events)
        self.assertEqual(got.get("reasoning", "").strip(), THINKING)
        self.assertEqual(got.get("content", ""), ANSWER)
        for marker in MARKERS:
            self.assertNotIn(marker, got.get("reasoning", "") + got.get("content", ""))

    def test_the_split_is_the_same_at_every_chunking(self):
        expected = joined(run_parser(REPORTED, thinking=True)[1])
        for chunks in every_split(REPORTED):
            with self.subTest(chunks=len(chunks)):
                self.assertEqual(joined(run_parser(REPORTED, chunks=chunks, thinking=True)[1]), expected)

    def test_a_second_turn_after_the_end_marker_is_dropped(self):
        parser, events = run_parser(REPORTED, thinking=True)
        text = "".join(ev.text or "" for ev in events)
        self.assertNotIn("Hi again", text)
        self.assertNotIn("hello again", text)
        self.assertTrue(parser.clean)              # nothing held back at the end either

    def test_no_marker_is_ever_sent_while_streaming(self):
        # every character sent as it arrives: the markers are consumed, never handed to the client, even in pieces
        parser = InklingOutputParser(thinking=True)
        sent = ""
        for ch in REPORTED:
            for ev in parser.feed(ch):
                sent += ev.text or ""
                for marker in MARKERS:
                    self.assertNotIn(marker, sent)
                for prefix in (marker[:k] for k in range(2, len(marker))):
                    self.assertFalse(sent.endswith(prefix), (prefix, sent[-32:]))
        for ev in parser.finish():
            sent += ev.text or ""
        for marker in MARKERS:
            self.assertNotIn(marker, sent)


class Blocks(unittest.TestCase):
    """Each block of the format on its own."""

    def test_a_text_block_without_a_thinking_block_is_the_answer(self):
        parser, events = run_parser("<|message_model|><|content_text|>hi<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"content": "hi"})

    def test_a_bare_answer_is_the_answer(self):
        _parser, events = run_parser("just an answer", thinking=True)
        self.assertEqual(joined(events), {"content": "just an answer"})

    def test_text_before_any_marker_is_the_answer(self):
        _parser, events = run_parser("first line\n<|message_model|><|content_text|>second<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"content": "first line\nsecond"})

    def test_thinking_then_two_text_blocks(self):
        _parser, events = run_parser(
            "<|message_model|><|content_thinking|>why<|end_message|>"
            "<|message_model|><|content_text|>one<|end_message|>"
            "<|message_model|><|content_text|>two<|end_message|>", thinking=True)
        got = joined(events)
        self.assertEqual(got.get("reasoning", "").strip(), "why")
        self.assertEqual(got.get("content"), "onetwo")

    def test_the_second_end_marker_of_a_doubled_stop_is_harmless(self):
        _parser, events = run_parser(
            "<|message_model|><|content_text|>hi<|end_message|><|content_model_end_sampling|>"
            "<|content_model_end_sampling|>", thinking=True)
        self.assertEqual(joined(events), {"content": "hi"})

    def test_invoke_tool_text_and_tool_error_are_visible_text(self):
        # llama.cpp's parser keeps these as content (common/parsers/inkling.cpp): they are not calls
        for marker in (inkling.CONTENT_INVOKE_TOOL_TEXT, inkling.CONTENT_TOOL_ERROR):
            with self.subTest(marker=marker):
                _parser, events = run_parser(
                    f"<|message_model|>{marker}do something<|end_message|>", thinking=True, tools=TOOLS)
                self.assertEqual(joined(events), {"content": "do something"})

    def test_unused_ids_are_dropped(self):
        _parser, events = run_parser(
            "<|message_model|><|content_text|>a<|unused_200054|>b<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"content": "ab"})

    def test_another_models_tokens_stay_text(self):
        # `<|endoftext|>` and the unused ids are Inkling's own markers; `<|im_end|>` and `<|fim_prefix|>` are not
        text = "use <|im_end|> and <|fim_prefix|> there"
        _parser, events = run_parser(f"<|message_model|><|content_text|>{text}<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"content": text})

    def test_a_marker_spelled_inside_thinking_text_is_a_marker(self):
        # the model's own tokenizer can only emit these as one control token, so they always mean what they say
        _parser, events = run_parser(
            "<|message_model|><|content_thinking|>one<|end_message|>two<|end_message|>", thinking=True)
        got = joined(events)
        self.assertEqual(got.get("reasoning", "").strip(), "one")
        self.assertEqual(got.get("content"), "two")

    def test_an_end_of_text_marker_ends_the_turn(self):
        _parser, events = run_parser(
            "<|message_model|><|content_text|>hi<|endoftext|>not shown", thinking=True)
        self.assertEqual(joined(events), {"content": "hi"})

    def test_an_end_marker_inside_thinking_closes_it(self):
        # the thinking closed with no answer text: the reasoning is kept, and the turn has no answer (the run's own
        # finish() hands the thinking over as the answer when the turn produced nothing else)
        _parser, events = run_parser(
            "<|message_model|><|content_thinking|>plan<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"reasoning": "plan", "content": "plan"})

    def test_a_thinking_turn_that_never_closes_is_still_reasoning(self):
        _parser, events = run_parser("<|message_model|><|content_thinking|>cut off here", thinking=True)
        self.assertEqual(joined(events), {"reasoning": "cut off here", "content": "cut off here"})

    def test_a_bare_answer_after_the_header_is_the_answer(self):
        # the model skipped <|content_text|>: its prose starts the answer where it starts
        _parser, events = run_parser("<|message_model|>Hello there, how are you?", thinking=True)
        self.assertEqual(joined(events), {"content": "Hello there, how are you?"})

    def test_a_name_with_no_block_after_it_is_text(self):
        for text in ("<|message_model|>get_weather", "<|message_model|>get_weather<|end_message|>"):
            with self.subTest(text=text):
                _parser, events = run_parser(text, thinking=True, tools=TOOLS)
                self.assertEqual(joined(events), {"content": "get_weather"})

    def test_a_picture_marker_is_dropped_and_the_block_goes_on(self):
        _parser, events = run_parser(
            "<|message_model|><|content_text|>look<|content_image|><|unused_200054|><|end_message|>"
            "<|message_model|><|content_text|>done<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"content": "lookdone"})

    def test_a_message_user_header_ends_the_reply(self):
        # the model is writing the next user turn into its own output: none of it is this reply
        _parser, events = run_parser(
            "<|message_model|><|content_text|>hi<|end_message|>"
            "<|message_user|><|content_text|>a question<|end_message|>", thinking=True)
        self.assertEqual(joined(events), {"content": "hi"})

    def test_an_end_of_text_marker_ends_the_reply(self):
        _parser, events = run_parser(
            "<|message_model|><|content_text|>hi<|endoftext|><|message_model|><|content_text|>not shown",
            thinking=True)
        self.assertEqual(joined(events), {"content": "hi"})

    def test_a_marker_split_over_chunks_with_an_unused_id(self):
        text = ("<|message_model|><|content_text|>a<|unused_200054|>b<|end_message|>"
                "<|content_model_end_sampling|>")
        expected = {"content": "ab"}
        for chunks in every_split(text):
            with self.subTest(chunks=len(chunks)):
                self.assertEqual(joined(run_parser(text, chunks=chunks, thinking=True)[1]), expected)


class ThinkingOff(unittest.TestCase):
    """A request that asked for no thinking shows none, and never an empty answer."""

    def test_thinking_is_not_shown(self):
        _parser, events = run_parser(
            "<|message_model|><|content_thinking|>secret<|end_message|>"
            "<|message_model|><|content_text|>visible<|end_message|>", thinking=False)
        self.assertEqual(joined(events), {"content": "visible"})

    def test_a_turn_that_only_thought_hands_its_text_over_as_the_answer(self):
        # as serve/dsml.py does for DeepSeek: the client gets the words, not an empty reply
        _parser, events = run_parser(
            "<|message_model|><|content_thinking|>only this<|end_message|>", thinking=False)
        self.assertEqual(joined(events), {"content": "only this"})


class ToolCalls(unittest.TestCase):
    """`<|message_model|>NAME<|content_invoke_tool_json|>{"name": NAME, "args": {...}}<|end_message|>`."""

    CALL = ('<|message_model|>get_weather<|content_invoke_tool_json|>'
            '{"name":"get_weather","args":{"city":"Oslo","days":3}}<|end_message|>')

    def test_a_declared_call_is_a_tool_call(self):
        for chunks in ([self.CALL], list(self.CALL)):
            with self.subTest(chunks=len(chunks)):
                _parser, events = run_parser(self.CALL, chunks=chunks, thinking=True, tools=TOOLS,
                                             stream_tools=True)
                self.assertEqual(calls(events), [("get_weather", {"city": "Oslo", "days": 3})])
                self.assertNotIn("<|", joined(events).get("content", ""))

    def test_the_name_may_come_only_from_the_header(self):
        _parser, events = run_parser(
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"args":{"city":"Oslo"}}<|end_message|>',
            thinking=True, tools=TOOLS)
        self.assertEqual(calls(events), [("get_weather", {"city": "Oslo"})])

    def test_arguments_as_a_json_string_are_read(self):
        _parser, events = run_parser(
            '<|message_model|><|content_invoke_tool_json|>'
            '{"name":"get_weather","arguments":"{\\"city\\":\\"Oslo\\"}"}<|end_message|>',
            thinking=True, tools=TOOLS)
        self.assertEqual(calls(events), [("get_weather", {"city": "Oslo"})])

    def test_nested_arguments_and_a_brace_in_a_string(self):
        args = {"q": {"deep": {"list": [{"k": "v"}]}}, "s": "a}b"}
        tools = [{"name": "search", "parameters": {"type": "object", "properties": {}}}]
        _parser, events = run_parser(
            '<|message_model|>search<|content_invoke_tool_json|>' +
            json.dumps({"name": "search", "args": args}) + "<|end_message|>", thinking=True, tools=tools)
        self.assertEqual(calls(events), [("search", args)])

    def test_a_call_after_the_answer_is_a_call(self):
        _parser, events = run_parser(
            "<|message_model|><|content_text|>checking<|end_message|>" + self.CALL, thinking=True, tools=TOOLS)
        got = joined(events)
        self.assertEqual(got.get("content"), "checking")
        self.assertEqual(calls(events), [("get_weather", {"city": "Oslo", "days": 3})])

    def test_a_call_after_thinking_is_a_call(self):
        _parser, events = run_parser(
            "<|message_model|><|content_thinking|>need the weather<|end_message|>" + self.CALL,
            thinking=True, tools=TOOLS)
        self.assertEqual(joined(events).get("reasoning", "").strip(), "need the weather")
        self.assertEqual(calls(events), [("get_weather", {"city": "Oslo", "days": 3})])

    def test_an_undeclared_tool_is_text_and_counted(self):
        parser, events = run_parser(
            '<|message_model|>rm_rf<|content_invoke_tool_json|>{"name":"rm_rf","args":{"x":1}}<|end_message|>',
            thinking=True, tools=TOOLS)
        self.assertEqual(calls(events), [])
        self.assertIn('"name":"rm_rf"', joined(events).get("content", ""))
        self.assertEqual(parser.unread, 1)
        self.assertEqual(parser.unread_names, ["rm_rf"])

    def test_a_malformed_block_is_text(self):
        _parser, events = run_parser(
            "<|message_model|>get_weather<|content_invoke_tool_json|>{not json<|end_message|>",
            thinking=True, tools=TOOLS)
        self.assertEqual(calls(events), [])
        self.assertIn("{not json", joined(events).get("content", ""))

    def test_tool_block_text(self):
        name, text = tool_block_text('{"name":"f","args":{"a":1,"b":"x"}}', "")
        self.assertEqual(name, "f")
        self.assertEqual(text, "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n"
                               "<parameter=b>\nx\n</parameter>\n</function>\n</tool_call>\n")
        self.assertEqual(tool_block_text('{"args":{"a":1}}', "f")[0], "f")
        self.assertEqual(tool_block_text('{"name":"a b","args":{}}', "")[0], "a b")
        self.assertEqual(tool_block_text("[]", "")[0], None)
        self.assertEqual(tool_block_text("[]", " ")[0], None)


class ForcedCall(unittest.TestCase):
    def test_a_named_call_opens_in_inkling_spelling(self):
        # no model header: the prompt's generation prompt already ends with <|message_model|>
        self.assertEqual(to_inkling_force("<tool_call>\n<function=get_weather>\n"),
                         "get_weather<|content_invoke_tool_json|>")

    def test_any_call_opens_without_a_name(self):
        self.assertEqual(to_inkling_force("<tool_call>\n<function="), "<|content_invoke_tool_json|>")

    def test_nothing_stays_nothing(self):
        self.assertIsNone(to_inkling_force(None))


class Run(unittest.TestCase):
    """The server's own run loop and the OpenAI output for the reported turn: stop at 200006, split the blocks."""

    @classmethod
    def setUpClass(cls):
        cls.tok = inkling_tokenizer()
        cls.template = ChatTemplate(ROOT / "serve/chat_template.jinja")

    def service(self, script):
        svc = Service(InklingEngine(self.tok, script), self.tok, self.template, model_name="inkling-2-mini")
        svc.model_arch = "inkling2"
        svc.set_family("inkling2")
        self.addCleanup(serve_inkling_family, None)
        return svc

    def test_the_reply_ends_at_the_end_marker_and_not_at_the_second_turn(self):
        svc = self.service(REPORTED)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hello"}], None, {}, 4096)
        events = []
        for kind, x in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
            if kind == "event":
                events.append(x)
        got = joined(events)
        self.assertEqual(got.get("reasoning", "").strip(), THINKING)
        self.assertEqual(got.get("content"), ANSWER)
        self.assertEqual(len(events), len([e for e in events if e.kind in ("reasoning", "content")]))
        self.assertNotIn("Hi again", "".join(e.text or "" for e in events))

    def test_the_openai_response_carries_reasoning_and_content(self):
        svc = self.service(REPORTED)
        req = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 4096}
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hello"}], None, {}, 4096)
        chunks = openai_chunks(svc, req, ids, thinking, None, max_new, threading.Event())
        out = openai_collect(chunks)
        message = out["choices"][0]["message"]
        self.assertEqual(message["content"], ANSWER)
        self.assertEqual(message["reasoning_content"].strip(), THINKING)
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")

    def test_a_tool_call_reaches_the_client_as_a_call(self):
        script = ('<|message_model|><|content_thinking|>need the weather<|end_message|>'
                  '<|message_model|>get_weather<|content_invoke_tool_json|>'
                  '{"name":"get_weather","args":{"city":"Oslo"}}<|end_message|>')
        svc = self.service(script)
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "weather?"}], TOOLS, {}, 4096)
        chunks = openai_chunks(svc, {"messages": [], "max_tokens": 4096}, ids, thinking, TOOLS, max_new,
                               threading.Event())
        out = openai_collect(chunks)
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Oslo"})
        self.assertIsNone(choice["message"]["content"])

    def test_the_budget_wrap_up_uses_the_models_own_markers(self):
        from serve import server
        svc = self.service("x")
        self.assertIn(inkling.END_MESSAGE, svc.reasoning_wrap_up)
        self.assertIn(inkling.CONTENT_TEXT, svc.reasoning_close)
        self.assertNotIn("</think>", svc.reasoning_wrap_up + svc.reasoning_close)
        # the Qwen/DeepSeek text is unchanged for a service without a family
        plain = Service(MockEngine(self.tok, "x"), self.tok, self.template)
        self.assertEqual(plain.reasoning_wrap_up, server.REASONING_WRAP_UP)
        self.assertEqual(plain.reasoning_close, server.REASONING_CLOSE)

    def test_a_request_without_thinking_gets_the_answer_and_no_reasoning(self):
        svc = self.service(REPORTED)
        ids, _thinking, max_new = svc.prepare([{"role": "user", "content": "hello"}], None, {}, 4096)
        chunks = openai_chunks(svc, {"messages": [], "max_tokens": 4096}, ids, False, None, max_new,
                               threading.Event())
        message = openai_collect(chunks)["choices"][0]["message"]
        self.assertEqual(message["content"], ANSWER)
        self.assertNotIn("reasoning_content", message)

    def test_a_turn_that_only_thought_gives_the_words_as_the_answer(self):
        # DeepSeek's rescue (serve/dsml.py): never an empty reply, and the collectors do not print it twice
        svc = self.service("<|message_model|><|content_thinking|>only this<|end_message|>")
        ids, _thinking, max_new = svc.prepare([{"role": "user", "content": "hello"}], None, {}, 4096)
        chunks = openai_chunks(svc, {"messages": [], "max_tokens": 4096}, ids, True, None, max_new,
                               threading.Event())
        message = openai_collect(chunks)["choices"][0]["message"]
        self.assertEqual(message["content"], "only this")
        self.assertNotIn("reasoning_content", message)


class TwoTurns(unittest.TestCase):
    """Turn 1 and then Turn 2, the way the chat page sends them (the run-inkling.bat report).

    The first turn ends on `<|content_model_end_sampling|>`, so the server STOPs the engine after it - every reply that
    ends at its stop token does (`gen.close()`).  A STOP that arrives between two requests used to stay set in the
    engine (src/runtime/serve.cpp had no reset; the hand-written loop it replaced cleared it as "stale"), so Turn 2
    ended at its FIRST token as `finish "cancel"`.  The server read `cancel` as a client that had gone away, put the
    one token out as `finish_reason "length"`, and logged "[server] the reply reached max tokens while still thinking,
    so it has no answer".

    These tests are the server's half: both turns of the conversation must reach the engine whole and come back
    answered, with Turn 2's prompt continuing Turn 1's exactly (the prefix the engine reuses).  The engine's half -
    a STOP between requests not ending the next one - is tests/runtime/serve_two_turns_test.cpp.
    """

    TURN1 = ("<|message_model|><|content_thinking|>They greeted me.<|end_message|>"
             "<|message_model|><|content_text|>Hello! How can I help you today?<|end_message|>")
    TURN2 = ("<|message_model|><|content_thinking|>They want code.<|end_message|>"
             "<|message_model|><|content_text|>Sure - here is a small function.<|end_message|>")

    @classmethod
    def setUpClass(cls):
        cls.tok = inkling_tokenizer()
        # The pack's own template (the block format), not the Qwen one: Turn 2's continuation is the subject here, and
        # it is the template that writes the first turn back into the prompt.  The same shape as
        # Strata-data/models/inkling2-mini/tokenizer/chat_template.jinja, without its tool and effort sections.
        cls.tmp = tempfile.TemporaryDirectory()
        template = Path(cls.tmp.name) / "chat_template.jinja"
        template.write_text(
            "{%- for message in messages -%}"
            "{%- if message.role == 'assistant' -%}"
            "{{- '<|message_model|><|content_text|>' ~ message.content ~ "
            "'<|end_message|><|content_model_end_sampling|>' -}}"
            "{%- else -%}"
            "{{- '<|message_user|><|content_text|>' ~ message.content ~ '<|end_message|>' -}}"
            "{%- endif -%}"
            "{%- endfor -%}", encoding="utf-8")
        cls.template = ChatTemplate(template)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def conversation(self):
        return [{"role": "user", "content": "hello"},
                {"role": "assistant", "content": "Hello! How can I help you today?"},
                {"role": "user", "content": "Can you write code"}]

    def service(self, *scripts):
        engine = InklingEngine(self.tok, list(scripts))
        svc = Service(engine, self.tok, self.template, model_name="inkling-2-mini")
        svc.model_arch = "inkling2"
        svc.set_family("inkling2")
        self.addCleanup(serve_inkling_family, None)
        return svc, engine

    def turn(self, svc, messages, max_tokens=512):
        ids, thinking, max_new = svc.prepare(messages, None, {}, max_tokens)
        chunks = openai_chunks(svc, {"messages": messages, "max_tokens": max_tokens}, ids, thinking, None, max_new,
                               threading.Event())
        return ids, openai_collect(chunks)

    def test_the_second_turn_answers_and_is_not_cut_off(self):
        svc, _engine = self.service(self.TURN1, self.TURN2)
        _ids1, first = self.turn(svc, [{"role": "user", "content": "hello"}])
        self.assertEqual(first["choices"][0]["finish_reason"], "stop")
        self.assertEqual(first["choices"][0]["message"]["content"], "Hello! How can I help you today?")

        _ids2, second = self.turn(svc, self.conversation())
        choice = second["choices"][0]
        # the report: finish "length" with one token, and an empty answer
        self.assertEqual(choice["finish_reason"], "stop", choice)
        self.assertEqual(choice["message"]["content"], "Sure - here is a small function.")
        self.assertGreater(second["usage"]["completion_tokens"], 1)

    def test_the_second_turns_prompt_continues_the_first(self):
        # the engine reuses the prefix it holds: Turn 2's prompt must be Turn 1's prompt + the answer + Turn 2, so a
        # server that dropped or reordered the first turn would show up here
        svc, engine = self.service(self.TURN1, self.TURN2)
        ids1, _first = self.turn(svc, [{"role": "user", "content": "hello"}])
        self.assertEqual(engine.last_prompt, ids1)
        ids2, _second = self.turn(svc, self.conversation())
        self.assertGreater(len(ids2), len(ids1))
        self.assertEqual(ids2[:len(ids1)], ids1, "Turn 2 starts with Turn 1's prompt")
        # and the answer the client stored is in the text the template made of Turn 2, ended as an assistant turn
        rendered = self.template.render(self.conversation())
        self.assertIn("Hello! How can I help you today?", rendered)
        self.assertIn("<|content_model_end_sampling|>", rendered)
        self.assertIn("Can you write code", rendered)

    def test_a_stop_after_each_turn_leaves_the_next_one_whole(self):
        # three turns in a row: a server that left the previous turn's STOP latched would cut the second and third
        third = ("<|message_model|><|content_text|>Third answer.<|end_message|>")
        svc, _engine = self.service(self.TURN1, self.TURN2, third)
        messages = [{"role": "user", "content": "hello"}]
        answers = []
        for _ in range(3):
            _ids, out = self.turn(svc, messages)
            choice = out["choices"][0]
            self.assertEqual(choice["finish_reason"], "stop", choice)
            answers.append(choice["message"]["content"])
            messages = messages + [{"role": "assistant", "content": choice["message"]["content"]},
                                   {"role": "user", "content": "and again"}]
        self.assertEqual(answers, ["Hello! How can I help you today?", "Sure - here is a small function.",
                                   "Third answer."])

    def test_the_second_turn_leaks_no_marker(self):
        # the thinking is closed with the model's own markers, so the answer of Turn 2 follows the same way (a wrap-up
        # spelled with </think> would leave the block open and the answer block's text would read as thinking)
        svc, _engine = self.service(self.TURN1, self.TURN2)
        self.turn(svc, [{"role": "user", "content": "hello"}])
        _ids, out = self.turn(svc, self.conversation(), max_tokens=512)
        message = out["choices"][0]["message"]
        for marker in MARKERS:
            self.assertNotIn(marker, (message["content"] or "") + (message.get("reasoning_content") or ""))


class RealPack(unittest.TestCase):
    """The pack run-inkling.bat serves, when this machine has it (STRATA_INKLING_TOKENIZER or the sibling data folder)."""

    @classmethod
    def setUpClass(cls):
        import os
        candidates = [os.environ.get("STRATA_INKLING_TOKENIZER"),
                      ROOT.parent / "Strata-data" / "models" / "inkling2-mini" / "tokenizer",
                      ROOT.parent / "Strata-data" / "packs" / "inkling2-mini" / "tokenizer"]
        cls.pack = next((Path(c) for c in candidates if c and (Path(c) / "tokenizer.json").exists()), None)
        if cls.pack is None:
            raise unittest.SkipTest("the Inkling 2 Mini tokenizer is not on this machine")

    def test_the_real_tokenizer_names_its_end_token_and_the_markers(self):
        vocab = json.loads((self.pack / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        cfg = json.loads((self.pack / "tokenizer.json").read_text(encoding="utf-8"))
        tok = ST.Tokenizer(tokens, (self.pack / "merges.txt").read_text(encoding="utf-8").split("\n"),
                           json.loads((self.pack / "token_type.json").read_text()), cfg.get("pre") or "qwen35",
                           cfg.get("special_ids") or None)
        self.assertEqual(one_token_id(tok, inkling.CONTENT_END_SAMPLING), 200006)
        self.assertIn(200006, end_token_ids(tok))
        self.assertFalse(end_token_ids(tok) & set(tok.encode("<|im_end|>", parse_special=True)))
        svc = Service(InklingEngine(tok, "x"), tok, ChatTemplate(self.pack / "chat_template.jinja"))
        svc.set_family("inkling2")
        self.addCleanup(serve_inkling_family, None)
        self.assertIn(200006, svc.stop_ids)
        # the real reply, tokenized and decoded back, splits the same way
        parser = InklingOutputParser(thinking=True)
        events = []
        for t in tok.encode(REPORTED, parse_special=True):
            events += parser.feed(tok.decode([t]))
        events += parser.finish()
        got = joined(events)
        self.assertEqual(got.get("reasoning", "").strip(), THINKING)
        self.assertEqual(got.get("content"), ANSWER)


if __name__ == "__main__":
    unittest.main()
