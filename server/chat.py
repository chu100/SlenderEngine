"""Immutable-per-model ChatFormatter, Jinja2 sandbox, literal tag protection, and API normalizers."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.strata_tokenizer import PromptEncoder, Tokenizer  # noqa: E402
from .presets import peek_gguf  # noqa: E402

BILLING_HEADER = "x-anthropic-billing-header:"
QWEN_IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
GEMMA4_IMG_PLACEHOLDER = "<|image|>"
_BASE_LITERAL_TAGS = (
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|image>", "<|image|>", "<image|>",
    "<|channel>thought", "<channel|>", "<|tool_call>", "<tool_call|>",
    "<|tool_response>", "<tool_response|>", "<|tool>", "<tool|>", '<|"|>',
)
_DEFAULT_QWEN_TPL = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content or '' }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
_DEFAULT_GEMMA4_TPL = (
    "<|bos|>{%- for m in messages %}<|turn>{{ 'model' if m.role == 'assistant' else m.role }}\n"
    "{{ m.content or '' }}<turn|>\n{%- endfor %}{%- if add_generation_prompt %}<|turn>model\n{% endif %}"
)
_EFFORT_CANDIDATES = ("off", "none", "minimal", "low", "medium", "high", "xhigh")
_EFFORT_ALIASES: dict[str, tuple[str, ...]] = {
    "off": ("off", "none"),
    "none": ("none", "off"),
    "disabled": ("off", "none"),
    "minimal": ("minimal", "low", "off", "none"),
    "low": ("low", "minimal", "medium"),
    "medium": ("medium", "high", "low"),
    "high": ("high", "medium", "xhigh"),
    "xhigh": ("xhigh", "high"),
    "max": ("xhigh", "high"),
}


class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """Raised when a chat template rejects a request (mapped to HTTP 400)."""


class _GenerationBlock(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def _sandbox_env() -> ImmutableSandboxedEnvironment:
    def raise_exception(msg: str):
        raise TemplateRequestError(str(msg))

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationBlock, "jinja2.ext.loopcontrols"],
    )
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def pin_billing_stamp(system: str) -> str:
    """Pin volatile Anthropic billing header tokens (`cch=`, 4th part of `cc_version=`) for KV cache stability."""
    if not system.startswith(BILLING_HEADER):
        return system
    chars = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            chars[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + 11, system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                chars[tail:end] = "f" * (end - tail)
    return "".join(chars)


def _extract_eos_and_turn(tok: Tokenizer, family: str) -> tuple[list[int], int | None]:
    eos: list[int] = []
    add = lambda tid: eos.append(tid) if isinstance(tid, int) and 0 <= tid < len(tok.tokens) and tid not in eos else None
    for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        add(tok.special_ids.get(key))
    turn_id = None
    for lit in (("<turn|>", "<end_of_turn>") if family == "gemma4" else ("<|im_end|>", "<|eot_id|>", "<turn|>")):
        tid = tok.ids.get(lit)
        if tid is not None:
            turn_id = tid if turn_id is None else turn_id
            add(tid)
    for lit in ("<|endoftext|>", "<eos>", "</s>"):
        tid = tok.ids.get(lit)
        if tid is not None and (not eos or lit in ("<|endoftext|>", "<eos>")):
            add(tid)
    return eos, turn_id


class ChatFormatter:
    """Immutable-per-model chat prompt renderer and tokenizer (zero global mutable state)."""

    def __init__(self, tokenizer: Tokenizer, *, template_source: str | None = None, arch: str = ""):
        self.tokenizer = tokenizer
        self.encoder = PromptEncoder(tokenizer)
        self.arch = (arch or "").lower()
        self.family = "gemma4" if (self.arch.startswith("gemma4") or tokenizer.model == "gemma4" or "<turn|>" in tokenizer.ids) else "qwen"
        self.template_source = template_source or (_DEFAULT_GEMMA4_TPL if self.family == "gemma4" else _DEFAULT_QWEN_TPL)
        self.template = _sandbox_env().from_string(self.template_source)
        self.think_style = "gemma4" if ("<|channel>thought" in self.template_source or self.family == "gemma4") else "think"
        self.tool_format = "gemma4" if ("<|tool_call>" in self.template_source or self.family == "gemma4") else "qwen"
        self.image_placeholder = GEMMA4_IMG_PLACEHOLDER if self.family == "gemma4" else QWEN_IMG_PLACEHOLDER
        self.eos_ids, self.turn_id = _extract_eos_and_turn(tokenizer, self.family)
        self.tools_wrapped = self._detect_tools_wrapped()
        self.reasoning_efforts, self.default_reasoning_effort, self._accepted_efforts = self._detect_reasoning_efforts()

        all_tags = sorted(list(_BASE_LITERAL_TAGS) + [c for c in getattr(tokenizer, "control_tokens", ()) if c and c not in _BASE_LITERAL_TAGS],
                          key=len, reverse=True)
        self._tag_to_mark = {tag: chr(0xF0E00 + i) for i, tag in enumerate(all_tags)}
        self._mark_to_tag = {v: k for k, v in self._tag_to_mark.items()}
        self._mark_re = re.compile("|".join(re.escape(m) for m in self._mark_to_tag)) if self._mark_to_tag else None
        self._tool_order: dict[str, int] = {}

    @classmethod
    def from_model(cls, model_path: str | Path, *, pack_dir: str | Path | None = None, arch: str = "") -> ChatFormatter:
        mpath, tok, tpl = Path(model_path), None, None
        cands = ([Path(pack_dir) / "tokenizer", Path(pack_dir)] if pack_dir else []) + [mpath.parent / "tokenizer", mpath.parent]
        for d in cands:
            if (d / "vocab.json").is_file() and (d / "token_type.json").is_file():
                tok = Tokenizer.from_dir(d)
                if (d / "chat_template.jinja").is_file():
                    tpl = (d / "chat_template.jinja").read_text(encoding="utf-8")
                break
        if tok is None:
            tok = Tokenizer.from_gguf(mpath)
        if tpl is None and mpath.is_file():
            try:
                meta = peek_gguf(mpath, include_template=True)
                tpl, arch = meta.get("chat_template"), arch or meta.get("arch") or ""
            except Exception:
                pass
        return cls(tok, template_source=tpl, arch=arch)

    def _detect_reasoning_efforts(self) -> tuple[list[str], str, set[str] | None]:
        probe = [{"role": "user", "content": "probe"}]
        accepted: list[str] = []
        outputs: set[str] = set()
        for eff in _EFFORT_CANDIDATES:
            try:
                out = self.template.render(messages=probe, reasoning_effort=eff, add_generation_prompt=True)
                accepted.append(eff)
                outputs.add(out)
            except Exception:
                continue
        if accepted and len(accepted) < len(_EFFORT_CANDIDATES):
            default = "medium" if "medium" in accepted else ("high" if "high" in accepted else accepted[-1])
            return accepted, default, set(accepted)
        return ["none", "low", "medium", "high"], "medium", None

    def _map_reasoning_effort(self, effort: str) -> str:
        low = effort.strip().lower()
        if self._accepted_efforts is None or low in self._accepted_efforts:
            return low
        for cand in _EFFORT_ALIASES.get(low, ()):
            if cand in self._accepted_efforts:
                return cand
        return effort

    def _detect_tools_wrapped(self) -> bool:
        probe = [{"role": "user", "content": "probe"}]
        flat = [{"name": "probe_tool", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        try:
            if "probe_tool" in self.template.render(messages=probe, tools=flat, add_generation_prompt=True):
                return False
        except Exception:
            pass
        try:
            return "probe_tool" in self.template.render(messages=probe, tools=[{"type": "function", "function": flat[0]}], add_generation_prompt=True)
        except Exception:
            return False

    def _stable_tools(self, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return tools
        name_of = lambda t: t.get("name") or (t.get("function") or {}).get("name") or ""
        for t in tools:
            n = name_of(t)
            if n and n not in self._tool_order:
                self._tool_order[n] = len(self._tool_order)
        return sorted(tools, key=lambda t: self._tool_order.get(name_of(t), 1 << 30))

    def _mark(self, v: Any) -> Any:
        if isinstance(v, str):
            for tag, mark in self._tag_to_mark.items():
                if tag in v:
                    v = v.replace(tag, mark)
            return v
        if isinstance(v, list):
            return [self._mark(x) for x in v]
        if isinstance(v, dict):
            return {k: self._mark(val) for k, val in v.items()}
        return v

    def _unmark(self, prompt: str) -> tuple[str, list[tuple[int, int]]]:
        if not self._mark_re or not prompt:
            return prompt, []
        out, spans, pos, olen = [], [], 0, 0
        for m in self._mark_re.finditer(prompt):
            seg = prompt[pos:m.start()]
            out.append(seg)
            olen += len(seg)
            tag = self._mark_to_tag[m.group(0)]
            out.append(tag)
            spans.append((olen, olen + len(tag)))
            olen += len(tag)
            pos = m.end()
        out.append(prompt[pos:])
        return "".join(out), spans

    def format_prompt(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
                      add_generation_prompt: bool = True, enable_thinking: bool | None = None,
                      reasoning_effort: str | None = None, store: bool = True) -> tuple[list[int], list[str], dict[str, Any]]:
        if not messages:
            raise ValueError("messages must be a non-empty list")
        images, rendered_msgs, sentinel = [], [], "\U000F0EFF"
        for m in messages:
            mc = dict(m)
            c = mc.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if isinstance(p, str):
                        parts.append(self._mark(p))
                    elif isinstance(p, dict):
                        pt = p.get("type")
                        if pt in ("text", "input_text", "output_text"):
                            parts.append(self._mark(str(p.get("text") or "")))
                        elif pt in ("image_url", "input_image", "image"):
                            src = _extract_image_src(p)
                            if src:
                                images.append(src)
                                parts.append(sentinel)
                mc["content"] = "".join(parts)
            else:
                mc["content"] = self._mark(c) if isinstance(c, str) else ""
            if mc.get("tool_calls"):
                norm_tcs = []
                for tc in mc["tool_calls"]:
                    tcc = dict(tc) if isinstance(tc, dict) else tc
                    if isinstance(tcc, dict) and isinstance(tcc.get("function"), dict):
                        fn = dict(tcc["function"])
                        if isinstance(fn.get("arguments"), str) and fn["arguments"].strip():
                            try:
                                parsed_args = json.loads(fn["arguments"])
                                if isinstance(parsed_args, dict):
                                    fn["arguments"] = parsed_args
                            except Exception:
                                pass
                        tcc["function"] = fn
                    norm_tcs.append(tcc)
                mc["tool_calls"] = self._mark(norm_tcs)
            rendered_msgs.append(mc)

        ordered = self._stable_tools(tools)
        marked_tools = self._mark(ordered) if ordered else None
        if marked_tools and self.tools_wrapped:
            marked_tools = [{"type": "function", "function": t} if "function" not in t else t for t in marked_tools]
        mapped_effort = self._map_reasoning_effort(str(reasoning_effort)) if reasoning_effort is not None else None
        if enable_thinking is not None:
            think: bool | None = bool(enable_thinking)
        elif mapped_effort is not None:
            think = mapped_effort not in ("none", "off", "disabled")
        else:
            think = None
        kw: dict[str, Any] = {}
        if think is not None:
            kw["enable_thinking"] = think
        if mapped_effort is not None:
            kw["reasoning_effort"] = mapped_effort
        try:
            prompt = self.template.render(messages=rendered_msgs, tools=marked_tools, add_generation_prompt=add_generation_prompt, **kw)
        except TemplateRequestError:
            raise
        except jinja2.exceptions.TemplateError as exc:
            raise TemplateRequestError(str(exc)) from exc

        if sentinel in prompt:
            prompt = prompt.replace(sentinel, self.image_placeholder)
        clean, plain_spans = self._unmark(prompt)
        ids = self.encoder.encode(clean, plain=plain_spans, store=store)
        if self.tokenizer.add_bos_token:
            bos = self.tokenizer.special_ids.get("tokenizer.ggml.bos_token_id")
            if isinstance(bos, int) and (not ids or ids[0] != bos):
                ids = [bos] + ids
        prefilled = clean.rstrip().endswith(("<think>", "<|channel>thought"))
        return ids, images, {
            "prompt_text": clean, "think_style": self.think_style, "tool_format": self.tool_format,
            "think_prefilled": prefilled, "thinking": True if think is None else bool(think), "tools": ordered or [],
        }


def _extract_image_src(part: dict[str, Any]) -> str | None:
    if "image_url" in part:
        iu = part["image_url"]
        return iu.get("url") if isinstance(iu, dict) else (str(iu) if iu else None)
    if "url" in part:
        return str(part["url"])
    if isinstance(part.get("source"), dict):
        s = part["source"]
        if s.get("type") == "base64" and s.get("data"):
            return f"data:{s.get('media_type') or 'image/png'};base64,{s['data']}"
        if s.get("type") == "url" and s.get("url"):
            return str(s["url"])
    return None


def _normalize_tools(raw: Any) -> list[dict[str, Any]] | None:
    if not raw:
        return None
    out = []
    for t in raw:
        if isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if fn.get("name"):
                out.append({"name": str(fn["name"]), "description": str(fn.get("description") or ""),
                            "parameters": fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}}})
    return out or None


def normalize_openai_messages(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
    raw = req.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("messages must be a non-empty list")
    msgs = []
    for m in raw:
        if not isinstance(m, dict) or not m.get("role"):
            raise ValueError("Each message must be an object with a role")
        entry = {"role": str(m["role"]), "content": m.get("content")}
        for k in ("name", "tool_call_id", "tool_calls"):
            if m.get(k):
                entry[k] = m[k]
        msgs.append(entry)
    opts: dict[str, Any] = {}
    if req.get("reasoning_effort") is not None:
        opts["reasoning_effort"] = str(req["reasoning_effort"])
    ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
    if "enable_thinking" in ctk:
        opts["enable_thinking"] = bool(ctk["enable_thinking"])
    elif "enable_thinking" in req:
        opts["enable_thinking"] = bool(req["enable_thinking"])
    return msgs, _normalize_tools(req.get("tools")), opts


def normalize_responses_input(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
    msgs = [{"role": "system", "content": str(req["instructions"])}] if req.get("instructions") else []
    inp = req.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                continue
            it = item.get("type")
            if it == "function_call":
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{
                    "id": str(item.get("call_id") or item.get("id") or ""), "type": "function",
                    "function": {"name": str(item.get("name") or ""), "arguments": str(item.get("arguments") or "{}")},
                }]})
            elif it == "function_call_output":
                msgs.append({"role": "tool", "tool_call_id": str(item.get("call_id") or ""), "content": str(item.get("output") or "")})
            else:
                msgs.append({"role": str(item.get("role") or "user"), "content": item.get("content", "")})
    else:
        raise ValueError("input must be a string or list of items")
    r = req.get("reasoning")
    opts = {"reasoning_effort": str(r["effort"])} if isinstance(r, dict) and r.get("effort") else {}
    return msgs, _normalize_tools(req.get("tools")), opts


def normalize_anthropic_messages(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    sys_raw = req.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        msgs.append({"role": "system", "content": pin_billing_stamp(sys_raw)})
    elif isinstance(sys_raw, list):
        txt = "\n".join(str(b.get("text") or "") for b in sys_raw if isinstance(b, dict) and b.get("type") == "text")
        if txt:
            msgs.append({"role": "system", "content": pin_billing_stamp(txt)})
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("messages must be a non-empty list")
    for m in raw_msgs:
        if not isinstance(m, dict) or not m.get("role"):
            raise ValueError("Each message must have a role")
        role, content = str(m["role"]), m.get("content")
        if not isinstance(content, list):
            msgs.append({"role": role, "content": content if isinstance(content, str) else ""})
            continue
        parts, tcalls, tresults = [], [], []
        for b in content:
            if not isinstance(b, dict):
                continue
            bt = b.get("type")
            if bt == "text":
                parts.append({"type": "text", "text": str(b.get("text") or "")})
            elif bt == "image":
                parts.append(b)
            elif bt == "tool_use":
                tcalls.append({"id": str(b.get("id") or ""), "type": "function",
                               "function": {"name": str(b.get("name") or ""), "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
            elif bt == "tool_result":
                rc = b.get("content", "")
                if isinstance(rc, list):
                    rc = "\n".join(str(x.get("text") or "") for x in rc if isinstance(x, dict) and x.get("type") == "text")
                tresults.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id") or ""), "content": str(rc)})
        if parts or tcalls:
            c_val = parts if len(parts) > 1 or any(p.get("type") == "image" for p in parts) else (parts[0]["text"] if parts else "")
            entry: dict[str, Any] = {"role": role, "content": c_val}
            if tcalls:
                entry["tool_calls"] = tcalls
            msgs.append(entry)
        msgs.extend(tresults)

    opts: dict[str, Any] = {}
    th = req.get("thinking")
    if isinstance(th, dict):
        if th.get("type") == "disabled":
            opts = {"enable_thinking": False, "reasoning_effort": "none"}
        elif th.get("type") in ("enabled", "adaptive"):
            opts["enable_thinking"] = True
            bud = th.get("budget_tokens")
            if isinstance(bud, (int, float)):
                opts["reasoning_effort"] = "low" if bud <= 2048 else ("medium" if bud <= 8192 else "high")
    return msgs, _normalize_tools(req.get("tools")), opts
