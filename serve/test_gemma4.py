"""serve/test_gemma4.py - Gemma 4 chat template, thinking defaults, effort detection, literal escaping,
and tool-call parsing tests (plus regressions for Qwen4, Qwen3.8, Inkling2, and MiniCPM5).

    python -m unittest serve.test_gemma4 -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.frontend as fe  # noqa: E402
from serve.frontend import (  # noqa: E402
    GEMMA_CALL_END,
    GEMMA_CALL_START,
    GEMMA_STR_DELIM,
    GEMMA_THINK_END,
    GEMMA_THINK_OPEN,
    ChatTemplate,
    OutputParser,
    literal_tags,
    mark_think_literals,
    parse_gemma4_tool_call,
    to_gemma4_force,
    unmark_think_literals,
)
from serve.inkling import InklingOutputParser  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Faithful Gemma 4 chat_template.jinja matching the exact GGUF tokenizer.chat_template conventions:
# - enable_thinking defaults to false (injects <|turn>system\n<|think|>\n...<turn|>\n when true)
# - ignores reasoning_effort
# - non-thinking generation prompt ends with <|turn>model\n<|channel>thought\n<channel|>
# - thinking generation prompt ends with <|turn>model\n (normal turn) or <|channel>thought\n (after tool_response)
# - tools require OpenAI {"type": "function", "function": {...}} wrapper
# - tool calls use <|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>
# - tool responses use <|tool_response>response:name{value:<|"|>...<|"|>}<tool_response|>
GEMMA4_TEMPLATE = """\
{%- macro format_argument(argument, escape_keys=True) -%}
    {%- if argument is none -%}
        {{- 'null' -}}
    {%- elif argument is string -%}
        {{- '<|"|>' + argument + '<|"|>' -}}
    {%- elif argument is boolean -%}
        {{- 'true' if argument else 'false' -}}
    {%- elif argument is mapping -%}
        {{- '{' -}}
        {%- set ns = namespace(found_first=false) -%}
        {%- for key, value in argument | dictsort -%}
            {%- if ns.found_first %},{% endif -%}
            {%- set ns.found_first = true -%}
            {%- if escape_keys -%}
                {{- '<|"|>' + key + '<|"|>' -}}
            {%- else -%}
                {{- key -}}
            {%- endif -%}
            :{{- format_argument(value, escape_keys=escape_keys) -}}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif argument is sequence -%}
        {{- '[' -}}
        {%- for item in argument -%}
            {{- format_argument(item, escape_keys=escape_keys) -}}
            {%- if not loop.last %},{% endif -%}
        {%- endfor -%}
        {{- ']' -}}
    {%- else -%}
        {{- argument -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro format_function_declaration(tool_data) -%}
    declaration:{{- tool_data['function']['name'] -}}{description:<|"|>{{- tool_data['function']['description'] -}}<|"|>}
{%- endmacro -%}
{%- macro strip_thinking(text) -%}
    {%- set ns = namespace(result='') -%}
    {%- for part in text.split('<channel|>') -%}
        {%- if '<|channel>' in part -%}
            {%- set ns.result = ns.result + part.split('<|channel>')[0] -%}
        {%- else -%}
            {%- set ns.result = ns.result + part -%}
        {%- endif -%}
    {%- endfor -%}
    {{- ns.result | trim -}}
{%- endmacro -%}
{%- macro format_tool_response_block(tool_name, response) -%}
    {{- '<|tool_response>' -}}
    {{- 'response:' + tool_name + '{value:' + format_argument(response, escape_keys=False) + '}' -}}
    {{- '<tool_response|>' -}}
{%- endmacro -%}
{%- set ns = namespace(prev_message_type=None, prev_non_tool_role=None) -%}
{%- set loop_messages = messages -%}
{%- set enable_thinking = enable_thinking | default(false) -%}
{%- set preserve_thinking = preserve_thinking | default(false) -%}
{{- bos_token -}}
{%- if enable_thinking or tools or (messages and messages[0]['role'] in ['system', 'developer']) -%}
    {{- '<|turn>system\\n' -}}
    {%- if enable_thinking -%}
        {{- '<|think|>\\n' -}}
        {%- set ns.prev_message_type = 'think' -%}
    {%- endif -%}
    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
        {{- messages[0]['content'] | trim -}}
        {%- set loop_messages = messages[1:] -%}
    {%- endif -%}
    {%- if tools -%}
        {%- for tool in tools %}
            {{- '<|tool>' -}}
            {{- format_function_declaration(tool) | trim -}}
            {{- '<tool|>' -}}
        {%- endfor %}
        {%- set ns.prev_message_type = 'tool' -%}
    {%- endif -%}
    {{- '<turn|>\\n' -}}
{%- endif %}
{%- set ns_turn = namespace(last_user_idx=-1) -%}
{%- for i in range(loop_messages | length) -%}
    {%- if loop_messages[i]['role'] == 'user' -%}
        {%- set ns_turn.last_user_idx = i -%}
    {%- endif -%}
{%- endfor -%}
{%- for message in loop_messages -%}
    {%- if message['role'] != 'tool' -%}
    {%- set ns.prev_message_type = None -%}
    {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}
    {{- '<|turn>' + role + '\\n' -}}
    {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}
    {%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls')) -%}
    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- endif -%}
    {%- if message.get('tool_calls') -%}
        {%- for tool_call in message.get('tool_calls') -%}
            {%- set function = tool_call['function'] -%}
            {{- '<|tool_call>call:' + function['name'] + '{' -}}
            {%- if function['arguments'] is mapping -%}
                {%- set ns_args = namespace(found_first=false) -%}
                {%- for key, value in function['arguments'] | dictsort -%}
                    {%- if ns_args.found_first %},{% endif -%}
                    {%- set ns_args.found_first = true -%}
                    {{- key -}}:{{- format_argument(value, escape_keys=False) -}}
                {%- endfor -%}
            {%- endif -%}
            {{- '}<tool_call|>' -}}
        {%- endfor -%}
        {%- set ns.prev_message_type = 'tool_call' -%}
    {%- endif -%}
    {%- set ns_tr_out = namespace(flag=false) -%}
    {%- if message.get('tool_calls') -%}
        {%- set ns_tool_scan = namespace(stopped=false) -%}
        {%- for k in range(loop.index0 + 1, loop_messages | length) -%}
            {%- if ns_tool_scan.stopped -%}
            {%- elif loop_messages[k]['role'] != 'tool' -%}
                {%- set ns_tool_scan.stopped = true -%}
            {%- else -%}
                {%- set follow = loop_messages[k] -%}
                {%- set ns_tname = namespace(name=follow.get('name') or 'unknown') -%}
                {%- for tc in message.get('tool_calls') -%}
                    {%- if tc.get('id') is not none and tc.get('id') == follow.get('tool_call_id') -%}
                        {%- set ns_tname.name = tc['function']['name'] -%}
                    {%- endif -%}
                {%- endfor -%}
                {{- format_tool_response_block(ns_tname.name, follow.get('content')) -}}
                {%- set ns_tr_out.flag = true -%}
                {%- set ns.prev_message_type = 'tool_response' -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- set captured_content -%}
    {%- if message.get('content') is string -%}
        {%- if role == 'model' -%}
            {{- strip_thinking(message['content']) -}}
        {%- else -%}
            {{- message['content'] | trim -}}
        {%- endif -%}
    {%- endif -%}
    {%- endset -%}
    {{- captured_content -}}
    {%- set has_content = captured_content | trim | length > 0 -%}
    {%- set next_nt = namespace(found=false) -%}
    {%- for j in range(loop.index0 + 1, loop_messages | length) -%}
        {%- if loop_messages[j]['role'] != 'tool' -%}
            {%- set next_nt.found = true -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if not (ns_tr_out.flag and not has_content and not next_nt.found) -%}
        {{- '<turn|>\\n' -}}
    {%- endif -%}
    {%- set ns.prev_non_tool_role = message['role'] -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}
        {{- '<|turn>model\\n' -}}
        {%- if not enable_thinking -%}
            {{- '<|channel>thought\\n<channel|>' -}}
        {%- endif -%}
    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}
        {{- '<|channel>thought\\n' -}}
    {%- endif -%}
{%- endif -%}
"""

MINICPM5_TEMPLATE = """\
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\\n' + (m.content or '') + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
{{- '<think>\\n\\n</think>\\n\\n' -}}
{%- else -%}
{{- '<think>\\n' -}}
{%- endif -%}
{%- endif -%}
"""


def _collect(parser: OutputParser, text: str, chunk_size: int | None = None):
    """Feed text whole or in fixed chunks, return (reasoning, content, calls)."""
    evs = []
    if chunk_size is None:
        evs += parser.feed(text)
    else:
        for i in range(0, len(text), chunk_size):
            evs += parser.feed(text[i:i + chunk_size])
    evs += parser.finish()
    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
    content = "".join(e.text for e in evs if e.kind == "content")
    calls = [e.call for e in evs if e.kind == "tool_call"]
    return reasoning, content, calls


class Gemma4TemplateDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.g4_path = Path(cls._td.name) / "gemma4.jinja"
        cls.g4_path.write_text(GEMMA4_TEMPLATE, encoding="utf-8")
        cls.mc_path = Path(cls._td.name) / "minicpm5.jinja"
        cls.mc_path.write_text(MINICPM5_TEMPLATE, encoding="utf-8")
        cls.g4 = ChatTemplate(cls.g4_path)
        cls.mc = ChatTemplate(cls.mc_path)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()
        fe.use_family(None)

    def test_gemma4_template_profile_and_defaults(self):
        self.assertEqual(self.g4.thinking_style, "gemma4")
        self.assertFalse(self.g4.default_thinking)
        self.assertEqual(self.g4.tool_format, "gemma4")
        self.assertTrue(self.g4.tools_wrapped)
        self.assertEqual(self.g4.effort_profile, "gemma4")
        self.assertEqual(self.g4.default_effort, "none")
        self.assertEqual([e["value"] for e in self.g4.effort_options], ["none", "on"])
        self.assertTrue(self.g4.caps["supports_tools"])
        self.assertTrue(self.g4.caps["supports_tool_calls"])
        self.assertTrue(self.g4.caps["supports_parallel_tool_calls"])
        self.assertTrue(self.g4.caps["supports_system_role"])

    def test_gemma4_default_prompt_disables_thinking(self):
        prompt = self.g4.render([{"role": "user", "content": "hey"}])
        self.assertTrue(prompt.endswith("<|turn>model\n<|channel>thought\n<channel|>"))
        self.assertNotIn("<|think|>", prompt)

    def test_gemma4_enable_thinking_true_prompt(self):
        prompt = self.g4.render([{"role": "user", "content": "hey"}], enable_thinking=True)
        self.assertIn("<|turn>system\n<|think|>\n<turn|>\n", prompt)
        self.assertTrue(prompt.endswith("<|turn>model\n"))
        self.assertFalse(prompt.endswith("<|channel>thought\n<channel|>"))

    def test_gemma4_flat_tools_automatically_wrapped(self):
        tools = [{"name": "get_weather", "description": "Get weather",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        prompt = self.g4.render([{"role": "user", "content": "weather?"}], tools=tools)
        self.assertIn('<|tool>declaration:get_weather{description:<|"|>Get weather<|"|>}<tool|>', prompt)

    def test_minicpm5_boolean_template_defaults_thinking_on(self):
        self.assertEqual(self.mc.thinking_style, "think")
        self.assertTrue(self.mc.default_thinking)
        self.assertEqual(self.mc.effort_profile, "boolean")
        self.assertEqual(self.mc.default_effort, "on")
        self.assertEqual([e["value"] for e in self.mc.effort_options], ["none", "on"])

    def test_qwen38_and_deepseek41_profiles_unchanged(self):
        q38 = ChatTemplate(ROOT / "serve/chat_template.jinja")
        self.assertEqual(q38.thinking_style, "think")
        self.assertTrue(q38.default_thinking)
        self.assertEqual(q38.effort_profile, "qwen38")
        self.assertEqual(q38.default_effort, "high")
        self.assertEqual([e["value"] for e in q38.effort_options], ["none", "low", "medium", "high"])

        ds41 = ChatTemplate(ROOT / "serve/fixtures/deepseek41/chat_template.jinja")
        self.assertEqual(ds41.thinking_style, "think")
        self.assertTrue(ds41.default_thinking)
        self.assertEqual(ds41.effort_profile, "deepseek41")
        self.assertEqual(ds41.default_effort, "high")
        self.assertEqual([e["value"] for e in ds41.effort_options], ["none", "low", "medium", "high", "max"])


class Gemma4OutputParserTests(unittest.TestCase):
    def tearDown(self):
        fe.use_family(None)

    def test_non_thinking_reply_goes_to_content(self):
        text = "Hey there! How can I help you today?"
        for step in (None, 1, 3, 7):
            with self.subTest(step=step):
                p = OutputParser(thinking=False, think_style="gemma4")
                r, c, calls = _collect(p, text, step)
                self.assertEqual(r, "")
                self.assertEqual(c, text)
                self.assertEqual(calls, [])

    def test_thinking_normal_turn_streamed_and_whole(self):
        text = "<|channel>thought\nThe user said hey. I should greet them back.<channel|>Hey there! How can I help you today?"
        for step in (None, 1, 2, 5, 13):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, think_style="gemma4", think_prefilled=False)
                r, c, calls = _collect(p, text, step)
                self.assertEqual(r, "The user said hey. I should greet them back.")
                self.assertEqual(c, "Hey there! How can I help you today?")
                self.assertEqual(calls, [])

    def test_thinking_prefilled_post_tool_response_turn(self):
        text = "The weather API returned 22C.<channel|>It is 22C in Tokyo."
        for step in (None, 1, 3, 9):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, think_style="gemma4", think_prefilled=True)
                r, c, calls = _collect(p, text, step)
                self.assertEqual(r, "The weather API returned 22C.")
                self.assertEqual(c, "It is 22C in Tokyo.")
                self.assertEqual(calls, [])

    def test_thinking_empty_thought_and_omitted_thought(self):
        cases = [
            ("<|channel>thought\n<channel|>Answer", False),
            ("<|channel>thought<channel|>Answer", False),
            ("<channel|>Answer", False),
            ("<channel|>Answer", True),
            ("Answer with no thought channel at all.", False),
        ]
        for text, prefilled in cases:
            for step in (None, 1, 4):
                with self.subTest(text=text, prefilled=prefilled, step=step):
                    p = OutputParser(thinking=True, think_style="gemma4", think_prefilled=prefilled)
                    r, c, calls = _collect(p, text, step)
                    self.assertEqual(r, "")
                    self.assertEqual(c, "Answer" if "Answer" in text and "no thought" not in text else text)
                    self.assertEqual(calls, [])

    def test_quoted_channel_close_in_reasoning_and_closing_quote_before_close(self):
        text = '<|channel>thought\nThe marker is "<channel|>" and then I say "OK."<channel|>OK.'
        for step in (None, 1, 3):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, think_style="gemma4", think_prefilled=False)
                r, c, _ = _collect(p, text, step)
                self.assertEqual(r, 'The marker is "<channel|>" and then I say "OK."')
                self.assertEqual(c, "OK.")

    def test_gemma4_tool_call_parser_types_and_nesting(self):
        body = (
            'call:complex_tool{'
            'arr:[1,-2.5,1e3,true,false,null,<|"|>a{b}c<|"|>,{k:<|"|>v<|"|>}],'
            'flag:true,'
            'nested:{inner:{x:42,y:<|"|>line1\nline2 "quoted" <tool_call|><|"|>}},'
            'nothing:null,'
            'text:<|"|>hello, world: {not_json}<|"|>'
            '}'
        )
        call = parse_gemma4_tool_call(body)
        self.assertEqual(call.name, "complex_tool")
        self.assertEqual(call.arguments, {
            "arr": [1, -2.5, 1000.0, True, False, None, "a{b}c", {"k": "v"}],
            "flag": True,
            "nested": {"inner": {"x": 42, "y": 'line1\nline2 "quoted" <tool_call|>'}},
            "nothing": None,
            "text": "hello, world: {not_json}",
        })

    def test_gemma4_tool_calls_streamed_without_leaking_markup(self):
        tools = [
            {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
            {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
        ]
        text = (
            "<|channel>thought\nNeed Tokyo weather and write a file.<channel|>"
            '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>,days:3,metric:true}<tool_call|>'
            '<|tool_call>call:write_file{content:<|"|>def f():\n    return {"a": [1, 2]} # <tool_call|>\n<|"|>,path:<|"|>/tmp/x.py<|"|>}<tool_call|>'
        )
        for step in (None, 1, 2, 5, 11):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, tools=tools, stream_tools=True, recover=True,
                                 declared_only=True, think_style="gemma4", think_prefilled=False)
                r, c, calls = _collect(p, text, step)
                self.assertEqual(r, "Need Tokyo weather and write a file.")
                self.assertEqual(c, "")
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0].name, "get_weather")
                self.assertEqual(calls[0].arguments, {"city": "Tokyo", "days": 3, "metric": True})
                self.assertEqual(calls[1].name, "write_file")
                self.assertEqual(calls[1].arguments, {
                    "content": 'def f():\n    return {"a": [1, 2]} # <tool_call|>\n',
                    "path": "/tmp/x.py",
                })

    def test_gemma4_tool_call_empty_args_and_default_api_alias(self):
        tools = [{"name": "ping", "parameters": {"type": "object", "properties": {}}}]
        text = "<|tool_call>call:default_api:ping{}<tool_call|>"
        for step in (None, 1, 4):
            with self.subTest(step=step):
                p = OutputParser(thinking=False, tools=tools, declared_only=True, think_style="gemma4")
                r, c, calls = _collect(p, text, step)
                self.assertEqual(r, "")
                self.assertEqual(c, "")
                self.assertEqual([(tc.name, tc.arguments) for tc in calls], [("ping", {})])

    def test_gemma4_tool_call_in_code_fence_and_undeclared_stay_content(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}]
        fenced = 'Example:\n```\n<|tool_call>call:get_weather{city:<|"|>NYC<|"|>}<tool_call|>\n```\nDone.'
        p = OutputParser(thinking=False, tools=tools, declared_only=True, think_style="gemma4")
        _, c, calls = _collect(p, fenced, 1)
        self.assertEqual(c, fenced)
        self.assertEqual(calls, [])

        undeclared = '<|tool_call>call:secret_tool{x:1}<tool_call|>'
        p2 = OutputParser(thinking=False, tools=tools, declared_only=True, think_style="gemma4")
        _, c2, calls2 = _collect(p2, undeclared, 1)
        self.assertEqual(c2, undeclared)
        self.assertEqual(calls2, [])
        self.assertEqual(p2.unread, 1)
        self.assertEqual(p2.unread_names, ["secret_tool"])

    def test_gemma4_unterminated_tool_call_flushes_as_content(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}]
        cut = 'Checking now.\n<|tool_call>call:get_weather{city:<|"|>Tok'
        p = OutputParser(thinking=False, tools=tools, declared_only=True, think_style="gemma4")
        _, c, calls = _collect(p, cut, 1)
        self.assertEqual(calls, [])
        self.assertIn("Checking now.", c)
        self.assertIn('<|tool_call>call:get_weather{city:<|"|>Tok', c)

    def test_to_gemma4_force(self):
        self.assertEqual(to_gemma4_force("<tool_call>\n<function=get_weather>\n"), "<|tool_call>call:get_weather{")
        self.assertEqual(to_gemma4_force("<tool_call>\n<function="), "<|tool_call>call:")
        self.assertIsNone(to_gemma4_force(None))


class Gemma4LiteralEscapingTests(unittest.TestCase):
    def test_user_gemma4_tags_marked_and_template_tags_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            tpl_path = Path(td) / "gemma4.jinja"
            tpl_path.write_text(GEMMA4_TEMPLATE, encoding="utf-8")
            tpl = ChatTemplate(tpl_path)
            user_text = (
                "Quote these tokens: <|channel>thought <channel|> <|turn>user <turn|> "
                "<|think|> <|tool_call>call:x{}<tool_call|> <|tool_response> <tool_response|> "
                '<|tool> <tool|> <|"|>'
            )
            tags = literal_tags(["<|turn>", "<turn|>", "<|think|>"])
            msgs = [{"role": "user", "content": user_text}]
            marked, marked_tools, changed = mark_think_literals(msgs, None, tags)
            self.assertTrue(changed)
            rendered = tpl.render(marked, tools=marked_tools, enable_thinking=True)
            prompt, plain = unmark_think_literals(rendered, tags)
            # Every quoted tag inside the user message must be covered by a plain span
            quoted_substrings = [prompt[a:b] for a, b in plain]
            for expected in ("<|channel>thought", "<channel|>", "<|turn>", "<turn|>", "<|think|>",
                             "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
                             "<|tool>", "<tool|>", '<|"|>'):
                self.assertIn(expected, quoted_substrings)
            # Template's own structural tags must NOT be in plain spans
            user_start = prompt.index("Quote these tokens:")
            for a, b in plain:
                self.assertGreaterEqual(a, user_start)
                self.assertLessEqual(b, prompt.rindex("<turn|>\n<|turn>model\n"))
            # Full text restored verbatim
            self.assertIn(user_text, prompt)


class Gemma4EndToEndServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        tpl_path = Path(cls._td.name) / "gemma4.jinja"
        tpl_path.write_text(GEMMA4_TEMPLATE, encoding="utf-8")
        cls.tpl = ChatTemplate(tpl_path)
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "Hey there! How can I help you today?", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, cls.tpl, model_name="Gemma-4-26B-A4B-it")
        cls.svc.set_family("gemma4")
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls._td.cleanup()
        fe.use_family(None)

    def _set_reply(self, text: str):
        end = self.tok.encode("<|im_end|>", parse_special=True)
        self.engine.scripts = [self.tok.encode(text, parse_special=True) + end]
        self.engine.script = self.engine.scripts[0]
        self.engine.turns = 0

    def _post_json(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.engine.last_prompt = []
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode()), self.tok.decode(self.engine.last_prompt)

    def _post_sse(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.engine.last_prompt = []
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        events = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
        return events, self.tok.decode(self.engine.last_prompt)

    def test_health_exposes_boolean_gemma4_efforts(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            h = json.loads(r.read().decode())
        self.assertEqual([e["value"] for e in h["reasoning_efforts"]], ["none", "on"])
        self.assertEqual(h["default_reasoning_effort"], "none")

    def test_simple_hey_omitted_thinking_renders_as_content_not_reasoning(self):
        self._set_reply("Hey there! How can I help you today?")
        status, data, prompt = self._post_json("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hey"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(prompt.endswith("<|turn>model\n<|channel>thought\n<channel|>"))
        msg = data["choices"][0]["message"]
        self.assertEqual(msg["content"], "Hey there! How can I help you today?")
        self.assertFalse(msg.get("reasoning_content"))

        # Streaming SSE must also emit content deltas and ZERO reasoning_content deltas
        events, prompt_sse = self._post_sse("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hey"}],
            "stream": True,
        })
        self.assertTrue(prompt_sse.endswith("<|turn>model\n<|channel>thought\n<channel|>"))
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e.get("choices"))
        reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events if e.get("choices"))
        self.assertEqual(content, "Hey there! How can I help you today?")
        self.assertEqual(reasoning, "")

    def test_enable_thinking_true_via_ctk_and_effort_on_and_high(self):
        self._set_reply("<|channel>thought\nQuick greet.<channel|>Hey there!")
        for extra in (
            {"chat_template_kwargs": {"enable_thinking": True}},
            {"reasoning_effort": "on"},
            {"reasoning_effort": "high"},
            {"thinking": True},
        ):
            with self.subTest(extra=extra):
                status, data, prompt = self._post_json("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "hey"}],
                    **extra,
                })
                self.assertEqual(status, 200)
                self.assertIn("<|think|>\n", prompt)
                self.assertTrue(prompt.endswith("<|turn>model\n"))
                msg = data["choices"][0]["message"]
                self.assertEqual(msg["reasoning_content"], "Quick greet.")
                self.assertEqual(msg["content"], "Hey there!")

    def test_tool_call_and_post_tool_response_prefilled_thought(self):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }}]
        self._set_reply('<|channel>thought\nCall weather.<channel|><|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>')
        status, data, prompt = self._post_json("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "weather in Tokyo?"}],
            "tools": tools,
            "reasoning_effort": "on",
        })
        self.assertEqual(status, 200)
        self.assertIn("<|tool>declaration:get_weather", prompt)
        msg = data["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Call weather.")
        self.assertEqual(msg.get("content") or "", "")
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"city": "Tokyo"})

        # Second turn: after tool_response with enable_thinking=True, prompt ends with <|channel>thought\n
        # so the model starts directly inside thought without emitting <|channel>thought\n again.
        self._set_reply("Tool says 22C.<channel|>It is 22C in Tokyo.")
        status2, data2, prompt2 = self._post_json("/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": "weather in Tokyo?"},
                {"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]},
                {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "22C"},
            ],
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": True},
        })
        self.assertEqual(status2, 200)
        self.assertTrue(prompt2.endswith("<|channel>thought\n"))
        self.assertIn("response:get_weather{value:", prompt2)
        msg2 = data2["choices"][0]["message"]
        self.assertEqual(msg2["reasoning_content"], "Tool says 22C.")
        self.assertEqual(msg2["content"], "It is 22C in Tokyo.")

    def test_anthropic_endpoint_respects_gemma4_default_and_enabled(self):
        self._set_reply("Hello!")
        status, data, prompt = self._post_json("/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
        })
        self.assertEqual(status, 200)
        self.assertTrue(prompt.endswith("<|channel>thought\n<channel|>"))
        self.assertEqual(data["content"], [{"type": "text", "text": "Hello!"}])

        self._set_reply("<|channel>thought\nThink.<channel|>Hello!")
        status2, data2, prompt2 = self._post_json("/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "thinking": {"type": "enabled"},
        })
        self.assertEqual(status2, 200)
        self.assertIn("<|think|>\n", prompt2)
        self.assertEqual(data2["content"], [
            {"type": "thinking", "thinking": "Think.", "signature": ""},
            {"type": "text", "text": "Hello!"},
        ])

    def test_responses_endpoint_and_shared_settings_on(self):
        self._set_reply("Direct answer.")
        status, data, prompt = self._post_json("/v1/responses", {"input": "hey"})
        self.assertEqual(status, 200)
        self.assertTrue(prompt.endswith("<|channel>thought\n<channel|>"))
        texts = [c["text"] for item in data["output"] if item["type"] == "message" for c in item["content"]]
        self.assertEqual(texts, ["Direct answer."])

        self._set_reply("<|channel>thought\nStep.<channel|>Reasoned answer.")
        status2, data2, prompt2 = self._post_json("/v1/responses", {
            "input": "hey",
            "reasoning": {"effort": "on"},
        })
        self.assertEqual(status2, 200)
        self.assertIn("<|think|>\n", prompt2)
        kinds = {item["type"] for item in data2["output"]}
        self.assertIn("reasoning", kinds)
        self.assertIn("message", kinds)


class OtherModelsRegressionTests(unittest.TestCase):
    def tearDown(self):
        fe.use_family(None)

    def test_qwen_think_and_xml_tool_call_intact(self):
        tools = [{"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
        text = "Let me read it.</think>\n<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a\n</parameter>\n</function>\n</tool_call>"
        for step in (None, 1, 4):
            with self.subTest(step=step):
                p = OutputParser(thinking=True, tools=tools, family="qwen4")
                r, c, calls = _collect(p, text, step)
                self.assertEqual(r, "Let me read it.")
                self.assertEqual(c, "")
                self.assertEqual([(tc.name, tc.arguments) for tc in calls], [("read_file", {"path": "/tmp/a"})])

    def test_inkling2_parser_intact(self):
        tools = [{"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        text = (
            "<|message_model|><|content_thinking|>plan<|end_message|>"
            "<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":{\"q\":\"gemma\"}}<|end_message|>"
            "<|content_model_end_sampling|>"
        )
        p = InklingOutputParser(thinking=True, tools=tools)
        r, c, calls = _collect(p, text, 3)
        self.assertEqual(r, "plan")
        self.assertEqual(c, "")
        self.assertEqual([(tc.name, tc.arguments) for tc in calls], [("search", {"q": "gemma"})])

    def test_minicpm5_think_parser_intact(self):
        text = "step 1\nstep 2\n</think>\n\nFinal answer."
        p = OutputParser(thinking=True, think_style="think")
        r, c, calls = _collect(p, text, 2)
        self.assertEqual(r, "step 1\nstep 2\n")
        self.assertEqual(c, "Final answer.")
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
