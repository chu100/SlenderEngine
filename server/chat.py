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

from tools.slender_tokenizer import TEKKEN_FILENAME, PromptEncoder, TekkenTokenizer, Tokenizer  # noqa: E402
from .presets import _normalize_config_arch, peek_gguf  # noqa: E402

BILLING_HEADER = "x-anthropic-billing-header:"
QWEN_IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
GEMMA4_IMG_PLACEHOLDER = "<|image|>"
_BASE_LITERAL_TAGS = (
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|image>", "<|image|>", "<image|>",
    "<|channel>thought", "<channel|>", "<|tool_call>", "<tool_call|>",
    "<|tool_response>", "<tool_response|>", "<|tool>", "<tool|>", '<|"|>',
    "<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>",
    "<|content_thinking|>", "<|content_text|>", "<|content_tool_call|>",
    "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_tool_error|>",
    "<|content_xml|>", "<|content_image|>", "<|end_message|>", "<|content_model_end_sampling|>",
)
_DEFAULT_QWEN_TPL = (
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content or '' }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
_DEFAULT_GEMMA4_TPL = (
    "<|bos|>{%- for m in messages %}<|turn>{{ 'model' if m.role == 'assistant' else m.role }}\n"
    "{{ m.content or '' }}<turn|>\n{%- endfor %}{%- if add_generation_prompt %}<|turn>model\n{% endif %}"
)
_DEFAULT_INKLING2_TPL = (
    "{%- for m in messages %}"
    "{%- if m.role == 'system' %}<|message_system|><|content_text|>{{ m.content or '' }}<|end_message|>"
    "{%- elif m.role == 'user' %}<|message_user|><|content_text|>{{ m.content or '' }}<|end_message|>"
    "{%- elif m.role == 'assistant' %}<|message_model|><|content_text|>{{ m.content or '' }}<|end_message|>"
    "{%- elif m.role == 'tool' %}<|message_tool|><|content_text|>{{ m.content or '' }}<|end_message|>"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|message_model|>{% endif %}"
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

# --- Mistral v15 / NemoChonk chat format --------------------------------------------------------------
# Verified against the NemoChonk-Nano-95B-A7B-Preview snapshot.  With a system prompt the rendered prompt is
#   <s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]{user}[/INST]
# and without one the [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] block is omitted:
#   <s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]{user}[/INST]
# `[MODEL_SETTINGS]` carries the model's own enum (tekken.json model_settings_builder: low | high | max,
# default high; there is no off switch).  Multi-turn history uses the standard Mistral layout: the header
# (system + settings) once, then `[INST]user[/INST]assistant</s>` per completed turn; the generation prompt
# ends at `[/INST]`, so the model writes `[THINK]...[/THINK]` and the answer itself.
MISTRAL_V15_EFFORTS = ("low", "high", "max")
MISTRAL_V15_DEFAULT_EFFORT = "high"
_MISTRAL_V15_EFFORT_ALIASES = {
    "minimal": "low",
    "medium": "high",
    "xhigh": "max",
    # No off switch exists; a disable request gets the lowest effort instead of silently thinking at high.
    "none": "low", "off": "low", "disabled": "low",
}


def normalize_mistral_v15_effort(reasoning_effort: str | None) -> str:
    """Map a request's effort to the Mistral v15 `reasoning_effort` enum: low | high | max (default high)."""
    if reasoning_effort is None:
        return MISTRAL_V15_DEFAULT_EFFORT
    low = str(reasoning_effort).strip().lower()
    if not low:
        return MISTRAL_V15_DEFAULT_EFFORT
    if low in MISTRAL_V15_EFFORTS:
        return low
    mapped = _MISTRAL_V15_EFFORT_ALIASES.get(low)
    if mapped is not None:
        return mapped
    raise ValueError(
        "NemoChonk/Mistral v15 reasoning_effort must be one of low|high|max "
        f"(aliases: minimal, medium, xhigh, none, off); got {reasoning_effort!r}"
    )


def _mistral_content_text(content: Any) -> str:
    """Flatten OpenAI/Anthropic-style message content to text (text parts joined; images are not rendered)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(p.get("text") or ""))
        return "".join(parts)
    return ""


def _render_mistral_v15_chat(
    messages: list[dict[str, Any]], *, reasoning_effort: str | None = None, add_generation_prompt: bool = True,
) -> tuple[str, list[tuple[int, int]]]:
    """Render Mistral v15 messages plus the `plain` spans of the message text (for literal protection).

    Returns ``(prompt, plain_spans)`` where every message content's ``(start, end)`` span is reported, so a
    tag quoted inside user/system/assistant text is encoded as ordinary text while the structural tags this
    template emits (``<s>``, ``[INST]``, ``[MODEL_SETTINGS]``, ...) are the special tokens the model expects.
    """
    if not messages:
        raise ValueError("messages must be a non-empty list")
    effort = normalize_mistral_v15_effort(reasoning_effort)
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    length = 0

    def emit(text: str) -> None:
        nonlocal length
        out.append(text)
        length += len(text)

    def emit_content(text: str) -> None:
        nonlocal length
        start = length
        emit(text)
        if text:
            spans.append((start, length))

    system_parts: list[str] = []
    turns: list[tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = _mistral_content_text(m.get("content"))
        if role == "system":
            if content:
                system_parts.append(content)
        else:
            turns.append((role, content))
    system_text = "\n\n".join(system_parts)

    emit("<s>")
    if system_text:
        emit("[SYSTEM_PROMPT]")
        emit_content(system_text)
        emit("[/SYSTEM_PROMPT]")
    emit("[MODEL_SETTINGS]")
    emit(json.dumps({"reasoning_effort": effort}, ensure_ascii=False))
    emit("[/MODEL_SETTINGS]")
    for i, (role, content) in enumerate(turns):
        last = i == len(turns) - 1
        if role == "assistant":
            emit_content(content)
            # A trailing assistant message under add_generation_prompt is an open prefix the model continues;
            # every completed assistant turn ends with </s>.
            if not (last and add_generation_prompt):
                emit("</s>")
        else:
            # user (and, for lack of a verified tool layout in this format, any other role) is a user turn.
            emit("[INST]")
            emit_content(content)
            emit("[/INST]")
    return "".join(out), spans


def render_mistral_v15_prompt(
    messages: list[dict[str, Any]], *, reasoning_effort: str | None = None, add_generation_prompt: bool = True,
) -> str:
    """Render a Mistral v15 / NemoChonk chat prompt from messages (system + user/assistant history)."""
    return _render_mistral_v15_chat(
        messages, reasoning_effort=reasoning_effort, add_generation_prompt=add_generation_prompt)[0]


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


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except Exception:
        return {}


def _tok_content(val: Any) -> str | None:
    if isinstance(val, str) and val:
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str) and val["content"]:
        return val["content"]
    return None


def _first_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, list) and val and isinstance(val[0], int) and not isinstance(val[0], bool):
        return val[0]
    return None


def _extract_hf_chat_template(tcfg: dict[str, Any]) -> str | None:
    ct = tcfg.get("chat_template")
    if isinstance(ct, str) and ct.strip():
        return ct
    if isinstance(ct, list):
        for item in ct:
            if isinstance(item, dict) and item.get("name") == "default" and isinstance(item.get("template"), str):
                return item["template"]
        for item in ct:
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                return item["template"]
    return None


def _detect_arch_from_dir(d: Path) -> str:
    cfg = _read_json_dict(d / "config.json")
    if cfg:
        a = _normalize_config_arch(cfg)
        if a:
            return a
    tcfg = _read_json_dict(d / "tokenizer_config.json")
    if tcfg:
        dec = tcfg.get("added_tokens_decoder")
        if isinstance(dec, dict):
            for entry in dec.values():
                c = _tok_content(entry)
                if c in ("<|message_model|>", "<|content_thinking|>", "<|content_model_end_sampling|>"):
                    return "inkling2"
        if _tok_content(tcfg.get("eos_token")) == "<|content_model_end_sampling|>":
            return "inkling2"
    return ""


def _build_hf_special_ids(
    token_to_id: dict[str, int],
    d: Path | None,
) -> tuple[dict[str, int], bool | None]:
    special_ids: dict[str, int] = {}
    add_bos: bool | None = None
    if d is None:
        return special_ids, add_bos
    tcfg = _read_json_dict(d / "tokenizer_config.json")
    if isinstance(tcfg.get("add_bos_token"), bool):
        add_bos = tcfg["add_bos_token"]
    for cfg_key, ggml_key in (("eos_token", "tokenizer.ggml.eos_token_id"),
                              ("eot_token", "tokenizer.ggml.eot_token_id"),
                              ("bos_token", "tokenizer.ggml.bos_token_id")):
        lit = _tok_content(tcfg.get(cfg_key))
        if lit and lit in token_to_id:
            special_ids[ggml_key] = token_to_id[lit]
    for fn in ("config.json", "generation_config.json"):
        doc = _read_json_dict(d / fn)
        tc = doc.get("text_config") if isinstance(doc.get("text_config"), dict) else {}
        for src in (doc, tc):
            for k, ggml_key in (("eos_token_id", "tokenizer.ggml.eos_token_id"),
                                ("bos_token_id", "tokenizer.ggml.bos_token_id")):
                if ggml_key not in special_ids:
                    tid = _first_int(src.get(k))
                    if tid is not None:
                        special_ids[ggml_key] = tid
    if "<|content_model_end_sampling|>" in token_to_id and "tokenizer.ggml.eot_token_id" not in special_ids:
        special_ids["tokenizer.ggml.eot_token_id"] = token_to_id["<|content_model_end_sampling|>"]
    return special_ids, add_bos


def _finalize_hf_vocab(
    vocab: dict[str, int],
    added: list[tuple[int, str, bool]],
) -> tuple[list[str], list[int], dict[str, int]]:
    max_id = -1
    for idx in vocab.values():
        if isinstance(idx, int) and idx > max_id:
            max_id = idx
    for tid, _, _ in added:
        if tid > max_id:
            max_id = tid
    if max_id < 0:
        raise ValueError("Empty vocabulary in tokenizer")
    size = max_id + 1
    tokens: list[str | None] = [None] * size
    types: list[int] = [1] * size
    for tok_str, idx in vocab.items():
        if isinstance(idx, int) and 0 <= idx < size:
            tokens[idx] = str(tok_str)
    for tid, content, is_special in added:
        if 0 <= tid < size:
            tokens[tid] = content
            types[tid] = 3 if is_special else 4
    seen: set[str] = set()
    final_tokens: list[str] = []
    for i, t in enumerate(tokens):
        if t is None or t in seen:
            cand = f"<|unused_{i}|>"
            while cand in seen:
                cand = f"<|unused_{i}_{len(seen)}|>"
            t = cand
            if types[i] == 1:
                types[i] = 3
        seen.add(t)
        final_tokens.append(t)
    token_to_id = {t: i for i, t in enumerate(final_tokens)}
    return final_tokens, types, token_to_id


def _load_hf_tokenizer_json(tj_path: Path, *, cfg_dir: Path | None = None, arch: str = "") -> Tokenizer | None:
    data = _read_json_dict(tj_path)
    model_obj = data.get("model")
    if not isinstance(model_obj, dict) or not isinstance(model_obj.get("vocab"), dict):
        return None
    added: list[tuple[int, str, bool]] = []
    for item in data.get("added_tokens") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), int) and isinstance(item.get("content"), str):
            added.append((int(item["id"]), item["content"], bool(item.get("special", True))))
    if cfg_dir is not None:
        tcfg = _read_json_dict(cfg_dir / "tokenizer_config.json")
        dec = tcfg.get("added_tokens_decoder")
        if isinstance(dec, dict):
            seen_ids = {tid for tid, _, _ in added}
            for k, entry in dec.items():
                if isinstance(k, str) and k.isdigit() and isinstance(entry, dict):
                    tid = int(k)
                    c = entry.get("content")
                    if tid not in seen_ids and isinstance(c, str):
                        added.append((tid, c, bool(entry.get("special", True))))
    tokens, types, token_to_id = _finalize_hf_vocab(model_obj["vocab"], added)
    merges: list[str] = []
    for m in model_obj.get("merges") or []:
        if isinstance(m, (list, tuple)) and len(m) == 2:
            a, b = str(m[0]), str(m[1])
            if a in token_to_id and b in token_to_id and " " not in a and " " not in b:
                merges.append(f"{a} {b}")
        elif isinstance(m, str):
            parts = m.split(" ")
            if len(parts) == 2 and parts[0] in token_to_id and parts[1] in token_to_id:
                merges.append(m)
    low_arch = (arch or "").lower()
    is_gemma4 = low_arch.startswith("gemma4") or "<turn|>" in token_to_id or bool(model_obj.get("byte_fallback"))
    if is_gemma4:
        for i, t in enumerate(tokens):
            if types[i] == 1 and len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                types[i] = 6
        model_kind, pre = "gemma4", "gemma4"
    else:
        model_kind = "gpt2"
        if low_arch.startswith("deepseek"):
            pre = "deepseek-v3"
        elif low_arch.startswith("minicpm5"):
            pre = "minicpm5"
        elif low_arch.startswith("inkling") or "<|message_model|>" in token_to_id:
            pre = "inkling2"
        else:
            pre = "qwen35"
    ignore_merges = model_obj.get("ignore_merges") if isinstance(model_obj.get("ignore_merges"), bool) else None
    special_ids, add_bos = _build_hf_special_ids(token_to_id, cfg_dir)
    return Tokenizer(
        tokens, merges, token_types=types, pre=pre, special_ids=special_ids,
        ignore_merges=ignore_merges, model=model_kind, add_bos_token=add_bos,
    )


def _load_hf_vocab_dir(d: Path, *, arch: str = "") -> Tokenizer | None:
    vocab = _read_json_dict(d / "vocab.json")
    if not vocab:
        return None
    added: list[tuple[int, str, bool]] = []
    tcfg = _read_json_dict(d / "tokenizer_config.json")
    dec = tcfg.get("added_tokens_decoder")
    if isinstance(dec, dict):
        for k, entry in dec.items():
            if isinstance(k, str) and k.isdigit() and isinstance(entry, dict) and isinstance(entry.get("content"), str):
                added.append((int(k), entry["content"], bool(entry.get("special", True))))
    tokens, types, token_to_id = _finalize_hf_vocab(vocab, added)
    merges: list[str] = []
    if (d / "merges.txt").is_file():
        for line in (d / "merges.txt").read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#version:"):
                continue
            parts = line.split(" ")
            if len(parts) == 2 and parts[0] in token_to_id and parts[1] in token_to_id:
                merges.append(line)
    low_arch = (arch or "").lower()
    is_gemma4 = low_arch.startswith("gemma4") or "<turn|>" in token_to_id
    model_kind = "gemma4" if is_gemma4 else "gpt2"
    if is_gemma4:
        pre = "gemma4"
    elif low_arch.startswith("deepseek"):
        pre = "deepseek-v3"
    elif low_arch.startswith("minicpm5"):
        pre = "minicpm5"
    elif low_arch.startswith("inkling") or "<|message_model|>" in token_to_id:
        pre = "inkling2"
    else:
        pre = "qwen35"
    special_ids, add_bos = _build_hf_special_ids(token_to_id, d)
    return Tokenizer(
        tokens, merges, token_types=types, pre=pre, special_ids=special_ids,
        model=model_kind, add_bos_token=add_bos,
    )


def _extract_eos_and_turn(tok: Tokenizer | TekkenTokenizer, family: str) -> tuple[list[int], int | None]:
    if family == "mistral":
        # Mistral v15 ends an assistant turn with </s>; [INST] opens the next user turn, so stop before it if
        # the model starts dictating one.  These are the tokens generation must not emit.
        eos: list[int] = []
        for lit in ("</s>", "[INST]"):
            tid = tok.special_to_id.get(lit)
            if isinstance(tid, int) and tid not in eos:
                eos.append(tid)
        return eos, tok.special_to_id.get("</s>")
    eos = []
    add = lambda tid: eos.append(tid) if isinstance(tid, int) and 0 <= tid < len(tok.tokens) and tid not in eos else None
    for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "eos", "eot"):
        add(tok.special_ids.get(key))
    turn_id = None
    if family == "gemma4":
        turn_lits: tuple[str, ...] = ("<turn|>", "<end_of_turn>")
    elif family == "inkling2":
        turn_lits = ("<|content_model_end_sampling|>", "<|end_of_text|>")
    else:
        turn_lits = ("<|im_end|>", "<|eot_id|>", "<turn|>")
    for lit in turn_lits:
        tid = tok.ids.get(lit)
        if tid is not None:
            turn_id = tid if turn_id is None else turn_id
            add(tid)
    if family == "gemma4":
        # After a tool call Gemma 4 opens the tool's answer itself: end its turn there without changing turn_id.
        add(tok.ids.get("<|tool_response>"))
    for lit in ("<|endoftext|>", "<|end_of_text|>", "<eos>", "</s>"):
        tid = tok.ids.get(lit)
        if tid is not None and (not eos or lit in ("<|endoftext|>", "<|end_of_text|>", "<eos>")):
            add(tid)
    return eos, turn_id


class ChatFormatter:
    """Immutable-per-model chat prompt renderer and tokenizer (zero global mutable state)."""

    def __init__(self, tokenizer: Tokenizer | TekkenTokenizer, *, template_source: str | None = None, arch: str = ""):
        self.tokenizer = tokenizer
        self.encoder = PromptEncoder(tokenizer)
        self.arch = (arch or "").lower()
        # A Tekken v15 tokenizer means a Mistral/NemoChonk checkpoint: it has a fixed chat format, not a Jinja
        # template, so it renders through `_render_mistral_v15_chat` and never goes through the sandbox.
        is_mistral = isinstance(tokenizer, TekkenTokenizer) or bool(getattr(tokenizer, "is_tekken", False))
        is_inkling = (
            not is_mistral
            and (
                self.arch.startswith("inkling")
                or "<|message_model|>" in tokenizer.ids
                or "<|content_thinking|>" in tokenizer.ids
                or (template_source is not None and ("<|message_model|>" in template_source or "<|content_thinking|>" in template_source))
            )
        )
        is_gemma4 = (
            not is_mistral
            and not is_inkling
            and (self.arch.startswith("gemma4") or tokenizer.model == "gemma4" or "<turn|>" in tokenizer.ids)
        )
        if is_mistral:
            self.family = "mistral"
            if not self.arch:
                self.arch = "nemochonk"
            self.template_source = template_source or ""
            self.template = None
            self.think_style, self.tool_format = "mistral", "mistral"
            self.image_placeholder = ""
            self.eos_ids, self.turn_id = _extract_eos_and_turn(tokenizer, self.family)
            self.tools_wrapped = False
            self.reasoning_efforts, self.default_reasoning_effort = list(MISTRAL_V15_EFFORTS), MISTRAL_V15_DEFAULT_EFFORT
            self._accepted_efforts: set[str] | None = set(MISTRAL_V15_EFFORTS)
        else:
            self.family = "inkling2" if is_inkling else ("gemma4" if is_gemma4 else "qwen")
            if is_inkling and not self.arch:
                self.arch = "inkling2"
            default_tpl = (
                _DEFAULT_INKLING2_TPL if self.family == "inkling2"
                else (_DEFAULT_GEMMA4_TPL if self.family == "gemma4" else _DEFAULT_QWEN_TPL)
            )
            self.template_source = template_source or default_tpl
            self.template = _sandbox_env().from_string(self.template_source)
            if self.family == "inkling2":
                self.think_style, self.tool_format = "inkling2", "inkling2"
            else:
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
        raw_cands: list[Path] = []
        if pack_dir:
            raw_cands.extend([Path(pack_dir) / "tokenizer", Path(pack_dir)])
        if mpath.is_dir():
            raw_cands.extend([mpath, mpath / "tokenizer", mpath.parent / "tokenizer", mpath.parent])
        else:
            raw_cands.extend([mpath.parent / "tokenizer", mpath.parent])
        cands: list[Path] = []
        seen_dirs: set[Path] = set()
        for d in raw_cands:
            if d not in seen_dirs:
                seen_dirs.add(d)
                cands.append(d)

        if not arch:
            for d in cands:
                detected = _detect_arch_from_dir(d)
                if detected:
                    arch = detected
                    break

        for d in cands:
            if not d.is_dir():
                continue
            if (d / "vocab.json").is_file() and (d / "token_type.json").is_file():
                tok = Tokenizer.from_dir(d)
            elif (d / "tokenizer.json").is_file():
                tok = _load_hf_tokenizer_json(d / "tokenizer.json", cfg_dir=d, arch=arch)
            elif (d / "vocab.json").is_file():
                tok = _load_hf_vocab_dir(d, arch=arch)
            elif (d / TEKKEN_FILENAME).is_file() and (mpath.is_dir() or mpath.suffix.lower() == ".safetensors"):
                # Native Mistral/NemoChonk snapshot: tekken.json is the whole tokenizer (no GGUF/HF vocab files).
                # A .gguf model path keeps its old behaviour (the tokenizer inside the GGUF), even if the folder
                # it happens to sit in also has a tekken.json.
                tok = TekkenTokenizer(d / TEKKEN_FILENAME)
            if tok is not None:
                if (d / "chat_template.jinja").is_file():
                    tpl = (d / "chat_template.jinja").read_text(encoding="utf-8")
                elif (d / "tokenizer_config.json").is_file():
                    tpl = _extract_hf_chat_template(_read_json_dict(d / "tokenizer_config.json"))
                break

        if tok is not None and tpl is None:
            for d in cands:
                if not d.is_dir():
                    continue
                if (d / "chat_template.jinja").is_file():
                    tpl = (d / "chat_template.jinja").read_text(encoding="utf-8")
                    break
                if (d / "tokenizer_config.json").is_file():
                    tpl = _extract_hf_chat_template(_read_json_dict(d / "tokenizer_config.json"))
                    if tpl is not None:
                        break

        if tok is None:
            if mpath.is_dir() or mpath.suffix.lower() == ".safetensors":
                searched = ", ".join(str(d) for d in cands)
                raise FileNotFoundError(
                    f"No tokenizer files (tokenizer.json, vocab.json, token_type.json, tokenizer_config.json, "
                    f"tekken.json) found for checkpoint '{mpath}'. Searched: [{searched}]. "
                    f"Pass --pack <dir> containing a tokenizer/ directory."
                )
            tok = Tokenizer.from_gguf(mpath)
        if tpl is None and mpath.is_file() and mpath.suffix.lower() != ".safetensors":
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

    def _format_mistral_prompt(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
                               add_generation_prompt: bool = True, enable_thinking: bool | None = None,
                               reasoning_effort: str | None = None, store: bool = True) -> tuple[list[int], list[str], dict[str, Any]]:
        """Mistral v15 / NemoChonk path: fixed template (`_render_mistral_v15_chat`), no Jinja sandbox.

        `reasoning_effort` defaults to ``high`` and accepts ``low``/``high``/``max`` (aliases in
        `normalize_mistral_v15_effort`).  ``enable_thinking=False`` with no explicit effort maps to ``low``:
        the format has no off switch.  The parser is always told thinking is on, because the model emits
        ``[THINK]...[/THINK]`` and that reasoning must stay out of the visible answer.  Tools are not rendered
        in this format (no verified tool layout was in scope); the meta keeps the normalized tool list shape
        for the API layers.
        """
        effort = normalize_mistral_v15_effort(reasoning_effort)
        if reasoning_effort is None and enable_thinking is False:
            effort = "low"
        prompt, plain_spans = _render_mistral_v15_chat(
            messages, reasoning_effort=effort, add_generation_prompt=add_generation_prompt)
        ids = self.encoder.encode(prompt, plain=plain_spans, store=store)
        ordered = self._stable_tools(tools)
        return ids, [], {
            "prompt_text": prompt, "think_style": self.think_style, "tool_format": self.tool_format,
            "think_prefilled": False, "thinking": True, "tools": ordered or [],
        }

    def format_prompt(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
                      add_generation_prompt: bool = True, enable_thinking: bool | None = None,
                      reasoning_effort: str | None = None, preserve_thinking: bool | None = None,
                      store: bool = True) -> tuple[list[int], list[str], dict[str, Any]]:
        if not messages:
            raise ValueError("messages must be a non-empty list")
        if self.family == "mistral":
            return self._format_mistral_prompt(
                messages, tools=tools, add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking, reasoning_effort=reasoning_effort, store=store)
        images, rendered_msgs, sentinel = [], [], "\U000F0EFF"
        props = {t.get("name"): p.get("properties") for t in tools or [] if isinstance(t, dict) and isinstance(p := t.get("parameters"), dict)}
        for m in messages:
            mc = dict(m)
            for k in ("reasoning_content", "reasoning"):
                if mc.get(k) is not None:
                    mc[k] = self._mark(mc[k])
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
                                    fn["arguments"] = _schema_order(parsed_args, props.get(fn.get("name")))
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
        if preserve_thinking is not None:
            kw["preserve_thinking"] = preserve_thinking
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
        prefilled = clean.rstrip().endswith(("<think>", "<|channel>thought", "<|content_thinking|>"))
        return ids, images, {
            "prompt_text": clean, "think_style": self.think_style, "tool_format": self.tool_format,
            "think_prefilled": prefilled, "thinking": True if think is None else bool(think), "tools": ordered or [],
        }


def _schema_order(args: dict[str, Any], props: Any) -> dict[str, Any]:
    """Undo a client's key sorting of tool-call arguments (Hermes sends them sorted): a model writes parameters in
    the order of the tool schema, and replaying them in another order stops the KV cache at that tool call."""
    if not isinstance(props, dict) or list(args) != sorted(args):
        return args
    return {**{k: args[k] for k in props if k in args}, **{k: v for k, v in args.items() if k not in props}}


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
        # Qwen3.5+/Qwen4 templates write earlier reasoning back inside <think> (preserve_thinking, on by default).
        # Without it the model loses its own plan between tool calls, and every turn is prefilled again.
        if entry["role"] == "assistant":
            for k in ("reasoning_content", "reasoning"):
                if m.get(k) is not None:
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
    if ctk.get("preserve_thinking") is not None:
        opts["preserve_thinking"] = bool(ctk["preserve_thinking"])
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
