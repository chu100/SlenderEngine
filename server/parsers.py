"""Streaming output parser, UTF-8 incremental detokenizer, and exact stop-string holdback."""
from __future__ import annotations

import codecs
import dataclasses
import json
import re
import uuid
from typing import Any, Callable, Literal


@dataclasses.dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclasses.dataclass
class ParsedEvent:
    kind: Literal["thinking", "content", "tool_call"]
    text: str = ""
    tool_call: ToolCall | None = None


class Detokenizer:
    """UTF-8 safe byte-buffered incremental detokenizer."""

    def __init__(self, token_to_bytes: Callable[[int], bytes]):
        self._to_bytes = token_to_bytes
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_id: int) -> str:
        raw = self._to_bytes(token_id)
        return self._dec.decode(raw, final=False) if raw else ""

    def finish(self) -> str:
        return self._dec.decode(b"", final=True)


class StopHoldback:
    """Exact stop-string holdback buffer that never leaks partial stop-string prefixes."""

    def __init__(self, stops: list[str] | None = None):
        self.stops = [s for s in (stops or []) if isinstance(s, str) and s]
        self._max_len = max((len(s) for s in self.stops), default=0)
        self._buf = ""

    def feed(self, delta: str) -> tuple[str, str | None]:
        if not self.stops:
            return delta, None
        self._buf += delta
        best_i, best_s = -1, None
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (best_i == -1 or idx < best_i):
                best_i, best_s = idx, s
        if best_i != -1:
            emit, self._buf = self._buf[:best_i], ""
            return emit, best_s
        hold = next((k for k in range(min(len(self._buf), self._max_len - 1), 0, -1)
                     if any(s.startswith(self._buf[-k:]) for s in self.stops)), 0)
        if not hold:
            emit, self._buf = self._buf, ""
            return emit, None
        emit, self._buf = self._buf[:-hold], self._buf[-hold:]
        return emit, None

    def flush(self) -> str:
        rem, self._buf = self._buf, ""
        return rem


def _lenient_json(text: str) -> Any:
    s = text.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[}\]])", r"\1", s))


def _coerce_param(raw: str, prop: dict[str, Any] | None) -> Any:
    val = raw[1:] if raw.startswith("\n") else raw
    val = val[:-1] if val.endswith("\n") else val
    s = val.strip()
    pt = prop.get("type") if isinstance(prop, dict) else None
    if isinstance(pt, list):
        pt = next((t for t in pt if t != "null"), None)
    if pt == "string":
        return val
    try:
        if pt == "integer":
            return int(s)
        if pt == "number":
            return float(s)
        if pt == "boolean":
            return True if s.lower() == "true" else (False if s.lower() == "false" else val)
        if pt in ("object", "array"):
            return _lenient_json(s)
        if s in ("true", "false", "null") or (len(s) >= 2 and s[0] in "{[" and s[-1] in "}]"):
            return _lenient_json(s)
        if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", s):
            return float(s) if "." in s else int(s)
    except Exception:
        pass
    return val


_FN_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)")
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>")


def parse_qwen_tool_call(body: str, schemas: dict[str, dict[str, Any]]) -> ToolCall | None:
    s = body.strip()
    m = _FN_RE.search(s)
    if m:
        name = m.group(1).strip()
        props = ((schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        args = {pm.group(1).strip(): _coerce_param(pm.group(2), props.get(pm.group(1).strip())) for pm in _PARAM_RE.finditer(m.group(2))}
        return ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=name, arguments=args)
    if s.startswith("{"):
        try:
            obj = _lenient_json(s)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                raw_a = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(raw_a, str):
                    raw_a = _lenient_json(raw_a)
                return ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=obj["name"], arguments=raw_a if isinstance(raw_a, dict) else {})
        except Exception:
            pass
    return None


class _Gemma4Args:
    """Recursive-descent parser for Gemma 4 `call:NAME{k:<|"|>v<|"|>,...}` arguments."""

    Q = '<|"|>'

    def __init__(self, text: str):
        self.s, self.n, self.i = text, len(text), 0

    def _ws(self) -> None:
        while self.i < self.n and self.s[self.i] in " \t\r\n":
            self.i += 1

    def _gstr(self) -> str:
        self.i += len(self.Q)
        end = self.s.find(self.Q, self.i)
        if end == -1:
            raise ValueError("Unterminated Gemma 4 string")
        v = self.s[self.i:end]
        self.i = end + len(self.Q)
        return v

    def _jstr(self) -> str:
        v, self.i = json.JSONDecoder().raw_decode(self.s, self.i)
        return str(v)

    def obj(self) -> dict[str, Any]:
        self._ws()
        if self.i >= self.n or self.s[self.i] != "{":
            raise ValueError("Expected '{'")
        self.i += 1
        out: dict[str, Any] = {}
        while True:
            self._ws()
            if self.i < self.n and self.s[self.i] == "}":
                self.i += 1
                return out
            if self.s.startswith(self.Q, self.i):
                key = self._gstr()
            elif self.i < self.n and self.s[self.i] == '"':
                key = self._jstr()
            else:
                st = self.i
                while self.i < self.n and self.s[self.i] not in ":,} \t\r\n":
                    self.i += 1
                key = self.s[st:self.i]
            self._ws()
            if not key or self.i >= self.n or self.s[self.i] != ":":
                raise ValueError("Expected key:value")
            self.i += 1
            out[key] = self._val()
            self._ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1
            elif self.i < self.n and self.s[self.i] == "}":
                self.i += 1
                return out
            else:
                raise ValueError("Expected ',' or '}'")

    def _val(self) -> Any:
        self._ws()
        if self.s.startswith(self.Q, self.i):
            return self._gstr()
        ch = self.s[self.i]
        if ch == '"':
            return self._jstr()
        if ch == "{":
            return self.obj()
        if ch == "[":
            self.i += 1
            arr: list[Any] = []
            while True:
                self._ws()
                if self.i < self.n and self.s[self.i] == "]":
                    self.i += 1
                    return arr
                arr.append(self._val())
                self._ws()
                if self.i < self.n and self.s[self.i] == ",":
                    self.i += 1
                elif self.i < self.n and self.s[self.i] == "]":
                    self.i += 1
                    return arr
                else:
                    raise ValueError("Expected ',' or ']'")
        st = self.i
        while self.i < self.n and self.s[self.i] not in ",}] \t\r\n":
            self.i += 1
        tok = self.s[st:self.i]
        if tok in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[tok]
        try:
            return float(tok) if ("." in tok or "e" in tok.lower()) else int(tok)
        except ValueError:
            return tok


def parse_gemma4_tool_call(body: str) -> ToolCall | None:
    s = body.strip()
    if not s.startswith("call:") or "{" not in s:
        return None
    brace = s.index("{")
    name = s[5:brace].strip()
    if not name:
        return None
    try:
        return ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=name, arguments=_Gemma4Args(s[brace:]).obj())
    except Exception:
        return None


_INK_MESSAGE_MODEL = "<|message_model|>"
_INK_MESSAGE_USER = "<|message_user|>"
_INK_MESSAGE_SYSTEM = "<|message_system|>"
_INK_MESSAGE_TOOL = "<|message_tool|>"
_INK_CONTENT_THINKING = "<|content_thinking|>"
_INK_CONTENT_TEXT = "<|content_text|>"
_INK_CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
_INK_CONTENT_TOOL_CALL = "<|content_tool_call|>"
_INK_CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
_INK_CONTENT_TOOL_ERROR = "<|content_tool_error|>"
_INK_CONTENT_XML = "<|content_xml|>"
_INK_CONTENT_IMAGE = "<|content_image|>"
_INK_END_MESSAGE = "<|end_message|>"
_INK_END_SAMPLING = "<|content_model_end_sampling|>"
_INK_END_OF_TEXT = "<|endoftext|>"
_INK_END_OF_TEXT_ALT = "<|end_of_text|>"
_INK_BEGIN_OF_TEXT = "<|begin_of_text|>"
_INK_MARKERS = frozenset({
    _INK_MESSAGE_MODEL, _INK_MESSAGE_USER, _INK_MESSAGE_SYSTEM, _INK_MESSAGE_TOOL,
    _INK_CONTENT_THINKING, _INK_CONTENT_TEXT, _INK_CONTENT_INVOKE_TOOL_JSON, _INK_CONTENT_TOOL_CALL,
    _INK_CONTENT_INVOKE_TOOL_TEXT, _INK_CONTENT_TOOL_ERROR, _INK_CONTENT_XML, _INK_CONTENT_IMAGE,
    _INK_END_MESSAGE, _INK_END_SAMPLING, _INK_END_OF_TEXT, _INK_END_OF_TEXT_ALT, _INK_BEGIN_OF_TEXT,
})
_INK_MARKER_MAX = max(len(m) for m in _INK_MARKERS)
_INK_TAG_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")
_INK_HEADER_MAX = 64
_INK_TOOL_MAX = 1 << 20


def _is_inkling_marker(tag: str) -> bool:
    return tag in _INK_MARKERS or tag.startswith("<|unused")


def _could_be_inkling_marker(text: str) -> bool:
    if len(text) > _INK_MARKER_MAX:
        return False
    if not text.startswith("<|"):
        return "<|".startswith(text)
    body = text[2:]
    if "<" in body or ">" in body:
        return False
    tail = body.rpartition("|")[2]
    if "unused".startswith(tail) or tail.startswith("unused_"):
        return True
    return any(tag.startswith(text) for tag in _INK_MARKERS)


def parse_inkling_tool_call(body: str, header_name: str, schemas: dict[str, dict[str, Any]]) -> ToolCall | None:
    s = body.strip()
    if not s:
        return None
    try:
        obj = _lenient_json(s)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        name = (obj.get("name") if isinstance(obj.get("name"), str) else "").strip() or header_name.strip()
        if name and not any(c in name for c in "<>\r\n"):
            if "args" in obj:
                raw_a = obj["args"]
            elif "arguments" in obj:
                raw_a = obj["arguments"]
            elif "parameters" in obj:
                raw_a = obj["parameters"]
            elif "name" not in obj and header_name.strip():
                raw_a = obj
            else:
                raw_a = {}
            if isinstance(raw_a, str):
                try:
                    raw_a = _lenient_json(raw_a)
                except Exception:
                    return None
            if raw_a is None:
                raw_a = {}
            if isinstance(raw_a, dict):
                return ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=name, arguments=raw_a)
    return parse_qwen_tool_call(s, schemas)


def _hold_prefix(buf: str, tags: tuple[str, ...]) -> int:
    lim = min(len(buf), max((len(t) for t in tags), default=0) - 1)
    return next((k for k in range(lim, 0, -1) if any(t.startswith(buf[-k:]) for t in tags)), 0)


class OutputParser:
    """Per-request streaming parser supporting Qwen, Gemma 4, Inkling 2, and Mistral v15 thinking + tool calls."""

    def __init__(self, *, think_style: str = "think", tool_format: str = "qwen", thinking: bool = True,
                 think_prefilled: bool = False, tools: list[dict[str, Any]] | None = None):
        self._is_inkling = think_style in ("inkling", "inkling2") or tool_format in ("inkling", "inkling2")
        g4t, g4c = think_style == "gemma4", tool_format == "gemma4"
        if think_style in ("mistral", "nemochonk", "tekken"):
            # Mistral v15 / NemoChonk wraps reasoning in the [THINK] / [/THINK] special tokens; on the wire
            # they arrive as their literal text from the Detokenizer and are stripped from the visible answer.
            # The generation prompt ends at [/INST], so the model opens [THINK] itself (think_prefilled=False).
            self.think_open, self.think_close = "[THINK]", "[/THINK]"
        else:
            self.think_open, self.think_close = ("<|channel>thought", "<channel|>") if g4t else ("<think>", "</think>")
        self.tool_open, self.tool_close = ("<|tool_call>", "<tool_call|>") if g4c else ("<tool_call>", "</tool_call>")
        self.tool_format = "inkling2" if self._is_inkling else ("gemma4" if g4c else "qwen")
        self.schemas = {t["name"]: t for t in (tools or []) if isinstance(t, dict) and t.get("name")}
        self.thinking_enabled = bool(thinking)
        self._state: Literal["thinking", "content", "tool_call"] = "thinking" if (thinking and think_prefilled) else "content"
        self._buf, self._trim_nl = "", False
        self._fence_char, self._fence_len, self._ticks, self._line = "", 0, 0, ""
        # Inkling 2 typed-block state machine: header | thinking | content | tool | after | ended
        self._ink_state: str = "thinking" if (self._is_inkling and think_prefilled) else "header"
        self._ink_header: str = ""
        self._ink_tool: str = ""
        self._ink_suppressed_think: list[str] = []
        self._ink_answered: bool = False

    def _advance_md(self, text: str) -> None:
        i, n = 0, len(text)
        while i < n:
            ch = text[i]
            if ch == "\n":
                self._line, i = "", i + 1
                continue
            if not self._line.strip() and ch in ("`", "~"):
                j = i
                while j < n and text[j] == ch:
                    j += 1
                if j - i >= 3:
                    if not self._fence_char and not self._ticks:
                        self._fence_char, self._fence_len = ch, j - i
                    elif self._fence_char == ch and j - i >= self._fence_len:
                        self._fence_char, self._fence_len = "", 0
                    self._line += text[i:j]
                    i = j
                    continue
            if not self._fence_char and ch == "`":
                j = i
                while j < n and text[j] == "`":
                    j += 1
                self._ticks = (j - i) if not self._ticks else (0 if self._ticks == j - i else self._ticks)
                self._line += text[i:j]
                i = j
                continue
            self._line += ch
            i += 1

    def _find_unquoted(self, text: str, tags: tuple[str, ...]) -> tuple[int, str | None]:
        snap = (self._fence_char, self._fence_len, self._ticks, self._line)
        pos, found = 0, (-1, None)
        while pos < len(text):
            bi, bt = -1, None
            for t in tags:
                idx = text.find(t, pos)
                if idx != -1 and (bi == -1 or idx < bi):
                    bi, bt = idx, t
            if bi == -1 or bt is None:
                break
            self._advance_md(text[pos:bi])
            if not self._fence_char and not self._ticks:
                found = (bi, bt)
                break
            self._advance_md(bt)
            pos = bi + len(bt)
        self._fence_char, self._fence_len, self._ticks, self._line = snap
        return found

    def feed(self, delta: str) -> list[ParsedEvent]:
        if not delta:
            return []
        self._buf += delta
        return self._pump_inkling(final=False) if self._is_inkling else self._pump(final=False)

    def finish(self) -> list[ParsedEvent]:
        return self._pump_inkling(final=True) if self._is_inkling else self._pump(final=True)

    def _ink_emit_text(self, text: str, events: list[ParsedEvent]) -> None:
        if not text or self._ink_state == "ended":
            return
        if self._ink_state == "tool":
            self._ink_tool += text
            if len(self._ink_tool) > _INK_TOOL_MAX:
                self._ink_answered = True
                events.append(ParsedEvent("content", self._ink_tool))
                self._ink_tool, self._ink_state = "", "content"
            return
        if self._ink_state == "thinking":
            if self.thinking_enabled:
                events.append(ParsedEvent("thinking", text))
            else:
                self._ink_suppressed_think.append(text)
            return
        if self._ink_state == "header":
            if not self._ink_header and not text.strip():
                return
            self._ink_header += text
            if len(self._ink_header) > _INK_HEADER_MAX or any(c in self._ink_header for c in "\r\n \t"):
                if self._ink_header.strip():
                    self._ink_answered = True
                events.append(ParsedEvent("content", self._ink_header))
                self._ink_header, self._ink_state = "", "content"
            return
        if self._ink_state == "after":
            if not text.strip():
                return
            self._ink_state = "content"
        if text.strip():
            self._ink_answered = True
        events.append(ParsedEvent("content", text))

    def _ink_flush_header(self, events: list[ParsedEvent]) -> None:
        hdr, self._ink_header = self._ink_header, ""
        if hdr.strip():
            self._ink_answered = True
            events.append(ParsedEvent("content", hdr))
            self._ink_state = "content"

    def _ink_flush_tool(self, events: list[ParsedEvent]) -> None:
        payload, hdr = self._ink_tool.strip(), self._ink_header
        self._ink_tool, self._ink_header = "", ""
        tc = parse_inkling_tool_call(payload, hdr, self.schemas)
        if tc is not None:
            self._ink_answered = True
            events.append(ParsedEvent("tool_call", tool_call=tc))
        elif payload:
            self._ink_answered = True
            events.append(ParsedEvent("content", payload))
        self._ink_state = "after"

    def _ink_marker(self, tag: str, events: list[ParsedEvent]) -> None:
        if self._ink_state == "ended" or tag.startswith("<|unused") or tag == _INK_BEGIN_OF_TEXT:
            return
        if tag == _INK_MESSAGE_MODEL:
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_state, self._ink_header = "header", ""
        elif tag in (_INK_MESSAGE_USER, _INK_MESSAGE_SYSTEM, _INK_MESSAGE_TOOL):
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_header = ""
            self._ink_state = "ended"
        elif tag == _INK_CONTENT_THINKING:
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_header = ""
            self._ink_state = "thinking"
        elif tag == _INK_CONTENT_TEXT:
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_header = ""
            self._ink_state = "content"
        elif tag in (_INK_CONTENT_INVOKE_TOOL_JSON, _INK_CONTENT_TOOL_CALL):
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_state, self._ink_tool = "tool", ""
        elif tag in (_INK_CONTENT_INVOKE_TOOL_TEXT, _INK_CONTENT_TOOL_ERROR, _INK_CONTENT_XML, _INK_CONTENT_IMAGE):
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_header = ""
            self._ink_state = "content"
        elif tag in (_INK_END_MESSAGE, _INK_END_SAMPLING):
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            elif self._ink_state == "header":
                self._ink_flush_header(events)
            self._ink_state = "ended" if tag == _INK_END_SAMPLING else "after"
        elif tag in (_INK_END_OF_TEXT, _INK_END_OF_TEXT_ALT):
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            self._ink_state = "ended"

    def _pump_inkling(self, *, final: bool) -> list[ParsedEvent]:
        events: list[ParsedEvent] = []
        while self._buf:
            i = self._buf.find("<")
            if i < 0:
                self._ink_emit_text(self._buf, events)
                self._buf = ""
                break
            if i > 0:
                self._ink_emit_text(self._buf[:i], events)
                self._buf = self._buf[i:]
            if self._buf.startswith("<|"):
                m = _INK_TAG_RE.match(self._buf)
                if m is not None:
                    tag = m.group(0)
                    self._buf = self._buf[m.end():]
                    if _is_inkling_marker(tag):
                        self._ink_marker(tag, events)
                    else:
                        self._ink_emit_text(tag, events)
                    continue
                if not final and _could_be_inkling_marker(self._buf):
                    break
            elif not final and "<|".startswith(self._buf):
                break
            self._ink_emit_text("<", events)
            self._buf = self._buf[1:]
        if final:
            if self._ink_state == "tool":
                self._ink_flush_tool(events)
            elif self._ink_state == "header":
                self._ink_flush_header(events)
            if not self.thinking_enabled and not self._ink_answered and self._ink_suppressed_think:
                fallback = "".join(self._ink_suppressed_think).strip()
                self._ink_suppressed_think.clear()
                if fallback:
                    self._ink_answered = True
                    events.append(ParsedEvent("content", fallback))
        return events

    def _pump(self, *, final: bool) -> list[ParsedEvent]:
        events: list[ParsedEvent] = []
        while self._buf:
            if self._trim_nl:
                self._buf = self._buf[1:] if self._buf.startswith("\n") else self._buf
                self._trim_nl = False
                if not self._buf:
                    break
            if self._state == "tool_call":
                idx = self._buf.find(self.tool_close)
                if idx != -1:
                    body, self._buf, self._state, self._trim_nl = self._buf[:idx], self._buf[idx + len(self.tool_close):], "content", True
                    tc = parse_gemma4_tool_call(body) if self.tool_format == "gemma4" else parse_qwen_tool_call(body, self.schemas)
                    if tc is not None:
                        events.append(ParsedEvent("tool_call", tool_call=tc))
                    else:
                        raw = f"{self.tool_open}{body}{self.tool_close}"
                        self._advance_md(raw)
                        events.append(ParsedEvent("content", raw))
                    continue
                if final:
                    events.append(ParsedEvent("content", f"{self.tool_open}{self._buf}"))
                    self._buf, self._state = "", "content"
                break

            if self._state == "thinking":
                watch = (self.think_close, self.tool_open) if self.thinking_enabled else (self.tool_open,)
            else:
                watch = (self.think_open, self.tool_open) if self.thinking_enabled else (self.tool_open,)
            kind: Literal["thinking", "content"] = "thinking" if self._state == "thinking" else "content"
            idx, tag = self._find_unquoted(self._buf, watch)
            if idx != -1 and tag is not None:
                if idx > 0:
                    self._advance_md(self._buf[:idx])
                    events.append(ParsedEvent(kind, self._buf[:idx]))
                self._buf = self._buf[idx + len(tag):]
                self._trim_nl = True
                if tag == self.tool_open:
                    self._state = "tool_call"
                else:
                    self._state = "content" if tag == self.think_close else "thinking"
                    self._fence_char, self._fence_len, self._ticks, self._line = "", 0, 0, ""
                continue
            hold = 0 if final else _hold_prefix(self._buf, watch)
            if len(self._buf) > hold:
                chunk = self._buf[:len(self._buf) - hold]
                self._advance_md(chunk)
                events.append(ParsedEvent(kind, chunk))
                self._buf = self._buf[len(self._buf) - hold:]
            break
        return events
