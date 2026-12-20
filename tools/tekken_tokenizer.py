"""tools/tekken_tokenizer.py - exact Tekken v15 encode/decode for Mistral/NemoChonk checkpoints.

WHY THIS IS A SEPARATE MODULE.  SlenderEngine's GGUF families carry `tokenizer.ggml.*` metadata (byte-level /
SPM BPE, `pre` = qwen35, gemma4, ...).  Mistral's NemoChonk-Nano-95B-A7B-Preview is a native Hugging Face
checkpoint: its tokenizer is `<snapshot>/tekken.json`, a 262,144-token Tekken v15 vocabulary, and it is NOT
the same algorithm as those families.  This module implements it with the Python standard library only
(`re`, `unicodedata`, `base64`, `json`, `heapq`); `tools/slender_tokenizer.py` re-exports it and its CLI
opens it automatically for a model directory that contains `tekken.json`.

HOW v15 ACTUALLY TOKENIZES (verified against mistral-common 1.13.1 + tiktoken 0.14.0; see
`nemochonk-work/phase2b/tekken_helper_selftest.log`):

* Special tokens are IDs `0 .. num_special_tokens-1` (1000 here), looked up by their literal `token_str` in
  `special_tokens` (`rank` -> ID).  The literals the chat format and reasoning parser rely on are:
  `<unk>`=0, `<s>`=1, `</s>`=2, `[INST]`=3, `[/INST]`=4, `[SYSTEM_PROMPT]`=17, `[/SYSTEM_PROMPT]`=18,
  `[THINK]`=34, `[/THINK]`=35, `[MODEL_SETTINGS]`=36, `[/MODEL_SETTINGS]`=37.  `VERIFIED_SPECIAL_IDS`
  below records those for the snapshot the tests run against; the live mapping always comes from
  `tekken.json`.
* Regular tokens are IDs `num_special_tokens + rank`; their bytes are the base64-decoded `token_bytes` of
  the `vocab` list (index == rank, so `rank` 0..255 are the single bytes `0x00..0xff`).
* Regular text is NOT greedy longest-match.  It is tiktoken-style byte-level BPE: the text is split with
  the `config.pattern` regex, and inside each chunk the adjacent byte pair with the lowest merge rank
  (the resulting token's rank in the vocab) is merged repeatedly until no adjacent pair is a vocab token.
  The text is split around special-token literals FIRST (longest literal first, so `<SPECIAL_200>` beats
  `<SPECIAL_20>`), and the JSON between `[MODEL_SETTINGS]` and `[/MODEL_SETTINGS]` is ordinary text.
* Decoding joins the bytes of consecutive regular tokens and decodes each run as UTF-8 with
  `errors="replace"` (tiktoken's decode / mistral-common's `SpecialTokenPolicy.KEEP`): a multi-byte UTF-8
  character may be split across several tokens without corrupting the output, and special tokens are kept
  literally.  `token_bytes(id)` is the same raw-byte view for the server's incremental Detokenizer.

The regex in `tekken.json` uses `\\p{...}` Unicode properties and Rust-regex `\\s`, neither of which
Python's stdlib `re` supports directly; `_translate_pattern` builds explicit code-point ranges from
`unicodedata` and the Unicode White_Space set (not Python's `\\s`, which also includes U+001C..U+001F).

Public API::

    from tools.tekken_tokenizer import TekkenTokenizer, load_tekken_tokenizer
    tok = load_tekken_tokenizer("C:/path/to/snapshot")        # or TekkenTokenizer(path / "tekken.json")
    ids = tok.encode("<s>[INST]Hello[/INST]")                 # exact v15 ids, specials recognized
    text = tok.decode(ids)                                    # KEEP policy; decode(encode(s)) == s
    ids = tok.encode_ordinary("Hello")                        # no special-token recognition

CLI (through the repo's tokenizer entry point, `tools/slender_tokenizer.py`)::

    python tools/slender_tokenizer.py --model <snapshot_dir> --encode "<s>[INST]Hello[/INST]"
    python tools/slender_tokenizer.py --model <snapshot_dir> --decode "1,3,1234,4"
    python tools/slender_tokenizer.py --model <snapshot_dir> --encode-chat --user "What is 2 + 2?"
"""
from __future__ import annotations

import base64
import heapq
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence

TEKKEN_FILENAME = "tekken.json"

# Key special-token literals the Mistral v15 chat template and the [THINK] parser rely on, with the IDs
# verified against the NemoChonk-Nano-95B-A7B-Preview snapshot's tekken.json.  The tokenizer still reads
# the live literal -> ID mapping from the file; tests assert this table against the real snapshot.
VERIFIED_SPECIAL_IDS: dict[str, int] = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "[INST]": 3,
    "[/INST]": 4,
    "[SYSTEM_PROMPT]": 17,
    "[/SYSTEM_PROMPT]": 18,
    "[THINK]": 34,
    "[/THINK]": 35,
    "[MODEL_SETTINGS]": 36,
    "[/MODEL_SETTINGS]": 37,
}

_INF = 1 << 62

# ---------------------------------------------------------------------------
# Regex translation: tekken pattern -> stdlib `re`
# ---------------------------------------------------------------------------

# Unicode White_Space (Rust regex \s / \p{White_Space}); Python's own \s also includes U+001C..U+001F,
# which Rust does not.
_WS_CLASS_CONTENT = (
    r"\t\n\x0b\x0c\r\x20\x85\xa0"
    r"\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
)

_CATEGORY_RANGES: dict[str, list[tuple[int, int]]] | None = None
_PROP_RANGES_CACHE: dict[str, str] = {}


def _all_category_ranges() -> dict[str, list[tuple[int, int]]]:
    """Map each Unicode general category to the code-point ranges it covers."""
    global _CATEGORY_RANGES
    if _CATEGORY_RANGES is None:
        ranges: dict[str, list[tuple[int, int]]] = {}
        prev_cat = unicodedata.category(chr(0))
        start = 0
        for cp in range(1, 0x110000):
            cat = unicodedata.category(chr(cp))
            if cat != prev_cat:
                ranges.setdefault(prev_cat, []).append((start, cp - 1))
                start = cp
                prev_cat = cat
        ranges.setdefault(prev_cat, []).append((start, 0x10FFFF))
        _CATEGORY_RANGES = ranges
    return _CATEGORY_RANGES


def _escape_cp(cp: int) -> str:
    if cp <= 0xFFFF:
        return "\\u%04x" % cp
    return "\\U%08x" % cp


def _class_content_for_property(prop: str) -> str:
    """Return a regex character-class body for \\p{prop}, built from unicodedata."""
    cached = _PROP_RANGES_CACHE.get(prop)
    if cached is not None:
        return cached
    cats = _all_category_ranges()
    if len(prop) == 1:
        selected = [rs for name, rs in cats.items() if name.startswith(prop) and name != "Cn"]
    else:
        selected = [cats.get(prop, [])]
    flat = sorted(r for rs in selected for r in rs)
    merged: list[tuple[int, int]] = []
    for a, b in flat:
        if merged and a <= merged[-1][1] + 1:
            if b > merged[-1][1]:
                merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    body = "".join(
        _escape_cp(a) if a == b else _escape_cp(a) + "-" + _escape_cp(b)
        for a, b in merged
    )
    if not body:
        # A property that matches nothing must never match: use an impossible class body.
        body = r"\u0000-\u0000"
    _PROP_RANGES_CACHE[prop] = body
    return body


def _translate_pattern(pattern: str) -> str:
    """Translate the tekken/tiktoken regex to a stdlib-``re`` compatible one.

    Only the constructs used by the tekken pattern are translated: ``\\p{...}``, ``\\s`` and ``\\S``.
    Everything else is copied verbatim.
    """
    out: list[str] = []
    i = 0
    n = len(pattern)
    in_class = False
    while i < n:
        c = pattern[i]
        if c == "\\" and i + 1 < n:
            nxt = pattern[i + 1]
            if nxt == "p" and i + 2 < n and pattern[i + 2] == "{":
                close = pattern.find("}", i + 3)
                if close == -1:
                    raise ValueError(f"unterminated \\p{{...}} at offset {i}: {pattern[i:i+16]!r}")
                prop = pattern[i + 3 : close]
                content = _class_content_for_property(prop)
                out.append(content if in_class else "[" + content + "]")
                i = close + 1
                continue
            if nxt == "s":
                out.append(_WS_CLASS_CONTENT if in_class else "[" + _WS_CLASS_CONTENT + "]")
                i += 2
                continue
            if nxt == "S":
                if in_class:
                    raise ValueError("\\S inside a character class is not supported by the translator")
                out.append("[^" + _WS_CLASS_CONTENT + "]")
                i += 2
                continue
            # Preserve any other escape (and hex/unicode escapes' payload).
            length = 2
            if nxt == "x":
                length = 4
            elif nxt == "u":
                length = 6
            elif nxt == "U":
                length = 10
            out.append(pattern[i : i + length])
            i += length
            continue
        if not in_class:
            if c == "[":
                in_class = True
                out.append(c)
                i += 1
                if i < n and pattern[i] == "^":
                    out.append("^")
                    i += 1
                if i < n and pattern[i] == "]":
                    out.append("\\]")
                    i += 1
                continue
            out.append(c)
            i += 1
            continue
        if c == "]":
            in_class = False
            out.append(c)
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def translate_pattern(pattern: str) -> str:
    """Public wrapper for :func:`_translate_pattern` (useful for debugging)."""
    return _translate_pattern(pattern)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class TekkenTokenizer:
    """Tekken v15 tokenizer backed only by ``tekken.json`` and the standard library.

    The class also carries the small amount of surface the server's chat layer uses from
    :class:`tools.slender_tokenizer.Tokenizer` (``encode(..., parse_special=True)``, ``encode_marked``,
    ``token_bytes``, ``decode``, ``special_to_id``, ``max_special_len``) so a Tekken checkpoint can be
    handed to ``ChatFormatter`` and ``PromptEncoder`` without a wrapper.
    """

    #: Marks this tokenizer for the chat layer (the GGUF/SPM tokenizer has no such attribute).
    is_tekken = True

    def __init__(
        self,
        tekken_json: str | os.PathLike[str],
        *,
        num_special_tokens: int | None = None,
    ) -> None:
        self.tekken_path = Path(tekken_json)
        with open(self.tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        config = data.get("config", {})
        self.version: str = str(config.get("version", ""))
        self.pattern: str = config["pattern"]
        self.model_settings_builder: dict[str, Any] | None = data.get("model_settings_builder")
        self.image: dict[str, Any] | None = data.get("image")

        vocab = data["vocab"]
        special_tokens = data.get("special_tokens") or []

        # Number of reserved special-token IDs (1000 for v15).
        if num_special_tokens is None:
            num_special_tokens = int(config.get("default_num_special_tokens", len(special_tokens)))
        if num_special_tokens < len(special_tokens):
            raise ValueError(
                f"special_tokens has {len(special_tokens)} entries but only "
                f"{num_special_tokens} special IDs are reserved"
            )
        self.num_special_tokens = num_special_tokens

        # --- special tokens: rank -> literal string; literal string -> ID ---
        special_by_rank: dict[int, str] = {}
        for entry in special_tokens:
            rank = int(entry["rank"])
            if rank in special_by_rank:
                raise ValueError(f"duplicate special-token rank {rank}")
            special_by_rank[rank] = str(entry["token_str"])
        # mistral-common fills any missing slots with <SPECIAL_{i}>.
        for rank in range(num_special_tokens):
            special_by_rank.setdefault(rank, f"<SPECIAL_{rank}>")
        self.special_by_id: dict[int, str] = special_by_rank
        self.special_to_id: dict[str, int] = {}
        for rank in range(num_special_tokens):
            literal = special_by_rank[rank]
            if literal in self.special_to_id:
                raise ValueError(f"duplicate special-token literal {literal!r}")
            self.special_to_id[literal] = rank
        # The chat layer tests membership of special literals in `.ids`, as it does for the GGUF tokenizer.
        # For Tekken only the special literals are literal-matched; regular tokens are byte strings below.
        self.ids = self.special_to_id
        self.control_tokens: tuple[str, ...] = ()
        self.model = "tekken"
        self.add_bos_token = False
        # GGUF-style eos/bos/eot keys for callers that read them; the chat layer's Mistral path uses
        # special_to_id directly, but keeping these makes the object readable by generic code too.
        self.special_ids: dict[str, int] = {}
        for key, literal in (
            ("tokenizer.ggml.eos_token_id", "</s>"),
            ("tokenizer.ggml.eot_token_id", "</s>"),
            ("tokenizer.ggml.bos_token_id", "<s>"),
        ):
            tid = self.special_to_id.get(literal)
            if tid is not None:
                self.special_ids[key] = tid

        # Longest literal first so e.g. <SPECIAL_200> wins over <SPECIAL_20>.
        ordered_literals = sorted(self.special_to_id, key=lambda s: (-len(s), s))
        self._special_re = re.compile(
            "|".join(re.escape(s) for s in ordered_literals)
        )
        self.max_special_len = max((len(s) for s in self.special_to_id), default=1)

        # --- regular vocabulary: rank == index; bytes -> token ID ----------
        self.vocab_bytes: list[bytes] = []
        merge_ranks: dict[bytes, int] = {}
        for i, entry in enumerate(vocab):
            if int(entry["rank"]) != i:
                raise ValueError(f"vocab rank mismatch at index {i}: {entry['rank']}")
            raw = base64.b64decode(entry["token_bytes"])
            if i < 256 and raw != bytes([i]):
                raise ValueError(f"vocab[{i}] is not the single byte {i}")
            self.vocab_bytes.append(raw)
            merge_ranks[raw] = num_special_tokens + i
        self.merge_ranks: dict[bytes, int] = merge_ranks
        self.num_regular_tokens = len(self.vocab_bytes)
        self.vocab_size = num_special_tokens + self.num_regular_tokens
        self._max_token_len = max((len(b) for b in self.vocab_bytes), default=1)

        # --- regex used for pretokenization ---------------------------------
        self._pattern_re = re.compile(_translate_pattern(self.pattern))

    # -- constructors -------------------------------------------------------

    @classmethod
    def from_dir(cls, model_dir: str | os.PathLike[str]) -> "TekkenTokenizer":
        """Open ``<model_dir>/tekken.json``."""
        return cls(Path(model_dir) / TEKKEN_FILENAME)

    def special_id(self, literal: str) -> int:
        """ID of a special-token literal (raises KeyError if this vocabulary has no such literal)."""
        return self.special_to_id[literal]

    # -- encoding ----------------------------------------------------------

    @staticmethod
    def _sanitize_surrogates(text: str) -> str:
        """Make a Python str UTF-8 encodable the same way tiktoken does.

        Lone surrogates cannot be encoded as UTF-8 (and cannot round-trip via UTF-8); tiktoken replaces
        them with U+FFFD.  Valid text is untouched.
        """
        try:
            text.encode("utf-8")
            return text
        except UnicodeEncodeError:
            return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")

    def _encode_piece(self, piece: bytes) -> list[int]:
        """Encode one regex chunk (or gap) with tiktoken-style BPE."""
        if not piece:
            return []
        token = self.merge_ranks.get(piece)
        if token is not None:
            return [token]
        if len(piece) == 1:
            raise ValueError(f"single byte {piece!r} is not in the vocabulary")
        return self._bpe(piece)

    def _bpe(self, piece: bytes) -> list[int]:
        """tiktoken ``byte_pair_encode``: lowest-rank adjacent-pair merges."""
        if len(piece) >= 100:
            return self._bpe_heap(piece)
        return self._bpe_naive(piece)

    def _bpe_naive(self, piece: bytes) -> list[int]:
        """Direct port of tiktoken's ``_byte_pair_merge`` (leftmost tie-break)."""
        ranks = self.merge_ranks
        n = len(piece)
        # parts[k] = [start_offset, rank_of_pair_starting_at_part_k]
        parts: list[list[int]] = []
        min_rank = _INF
        min_idx = -1
        for i in range(n - 1):
            r = ranks.get(piece[i : i + 2], _INF)
            if r < min_rank:
                min_rank = r
                min_idx = i
            parts.append([i, r])
        parts.append([n - 1, _INF])
        parts.append([n, _INF])

        while min_rank != _INF:
            i = min_idx
            # The merged pair starts at parts[i][0]; it is followed by
            # parts[i+2] before deletion (parts[i+3] starts the next pair).
            if i > 0:
                j = i - 1
                if j + 3 < len(parts):
                    parts[j][1] = ranks.get(piece[parts[j][0] : parts[j + 3][0]], _INF)
                else:
                    parts[j][1] = _INF
            if i + 3 < len(parts):
                parts[i][1] = ranks.get(piece[parts[i][0] : parts[i + 3][0]], _INF)
            else:
                parts[i][1] = _INF
            del parts[i + 1]
            min_rank = _INF
            min_idx = -1
            for k in range(len(parts) - 1):
                r = parts[k][1]
                if r < min_rank:
                    min_rank = r
                    min_idx = k

        return [
            ranks[piece[parts[k][0] : parts[k + 1][0]]]
            for k in range(len(parts) - 1)
        ]

    def _bpe_heap(self, piece: bytes) -> list[int]:
        """Heap-based equivalent for long chunks (same merge order as naive)."""
        ranks = self.merge_ranks
        n = len(piece)
        starts = list(range(n))
        ends = [i + 1 for i in range(n)]
        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        nxt[n - 1] = -1
        alive = [True] * n
        formed = [_INF] * n
        pair_rank = [_INF] * n
        heap: list[tuple[int, int]] = []

        def pair(i: int, j: int) -> int:
            return ranks.get(piece[starts[i] : ends[j]], _INF)

        for i in range(n - 1):
            r = pair(i, i + 1)
            pair_rank[i] = r
            if r != _INF:
                heapq.heappush(heap, (r, i))

        while heap:
            r, i = heapq.heappop(heap)
            if not alive[i] or pair_rank[i] != r:
                continue
            j = nxt[i]
            if j == -1:
                continue
            # Merge i and j into i.
            ends[i] = ends[j]
            formed[i] = r
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] != -1:
                prev[nxt[j]] = i
            p = prev[i]
            if p != -1:
                rr = pair(p, i)
                pair_rank[p] = rr
                if rr != _INF:
                    heapq.heappush(heap, (rr, p))
            if nxt[i] != -1:
                rr = pair(i, nxt[i])
                pair_rank[i] = rr
                if rr != _INF:
                    heapq.heappush(heap, (rr, i))
            else:
                pair_rank[i] = _INF

        ids: list[int] = []
        i = 0
        while i != -1:
            if formed[i] != _INF:
                ids.append(formed[i])
            else:
                ids.append(ranks[piece[starts[i] : ends[i]]])
            i = nxt[i]
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        """Encode text with no special-token recognition (text is already surrogate-sanitized)."""
        ids: list[int] = []
        pos = 0
        for m in self._pattern_re.finditer(text):
            a, b = m.span()
            if a > pos:
                # The pattern covers everything in practice; encode any gap as raw BPE rather than
                # silently dropping text.
                ids.extend(self._encode_piece(text[pos:a].encode("utf-8")))
            ids.extend(self._encode_piece(m.group(0).encode("utf-8")))
            pos = b
        if pos < len(text):
            ids.extend(self._encode_piece(text[pos:].encode("utf-8")))
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text with no special-token recognition (regular tokens only)."""
        return self._encode_ordinary(self._sanitize_surrogates(text))

    def _encode_matching(
        self,
        text: str,
        plain: Iterable[tuple[int, int]] = (),
        marks: list[tuple[int, int]] | None = None,
    ) -> list[int]:
        """Split around special-token literals (longest first), BPE the text between them.

        A match whose start lies inside one of the ``plain`` spans is left to the text around it, so a
        literal tag quoted inside a chat message stays ordinary text.  When ``marks`` is given it receives
        ``(end offset in text, ids so far)`` after every special match (the resume points PromptEncoder
        reuses).
        """
        spans = tuple(plain) if plain else ()
        out: list[int] = []
        pos = 0
        for m in self._special_re.finditer(text):
            start = m.start()
            if spans and any(a <= start < b for a, b in spans):
                continue
            if start > pos:
                out.extend(self._encode_ordinary(text[pos:start]))
            out.append(self.special_to_id[m.group(0)])
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            out.extend(self._encode_ordinary(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = True, plain: Iterable[tuple[int, int]] = ()) -> list[int]:
        """Encode ``text`` to exact v15 token IDs.

        Special-token literals map to their exact IDs, longest literal first.  ``parse_special`` exists for
        API compatibility with :class:`tools.slender_tokenizer.Tokenizer`: ``True`` (the default, and the
        helper's behaviour) recognizes special literals; ``False`` encodes the whole string as ordinary text,
        the same as :meth:`encode_ordinary`.
        """
        text = self._sanitize_surrogates(text)
        if not parse_special:
            return self._encode_ordinary(text)
        return self._encode_matching(text, plain)

    def encode_marked(
        self, text: str, parse_special: bool = True, plain: Iterable[tuple[int, int]] = ()
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Like :meth:`encode`, plus ``(end offset in text, ids so far)`` after every special match."""
        text = self._sanitize_surrogates(text)
        marks: list[tuple[int, int]] = []
        if not parse_special:
            return self._encode_ordinary(text), marks
        return self._encode_matching(text, plain, marks), marks

    # -- decoding ----------------------------------------------------------

    def decode(self, ids: Iterable[int], *, errors: str = "replace") -> str:
        """Decode token IDs back to text (special tokens are kept literally, KEEP policy).

        Consecutive regular tokens are concatenated as bytes and decoded once per run, so UTF-8 characters
        split across tokens decode correctly.
        """
        out: list[str] = []
        buf = bytearray()
        for raw in ids:
            if isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
                token = int(raw)
            elif isinstance(raw, bool) or not isinstance(raw, int):
                try:
                    token = int(raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"token ID must be an integer, got {raw!r}") from exc
            else:
                token = raw
            if 0 <= token < self.num_special_tokens:
                if buf:
                    out.append(bytes(buf).decode("utf-8", errors=errors))
                    buf.clear()
                out.append(self.special_by_id[token])
            elif self.num_special_tokens <= token < self.vocab_size:
                buf += self.vocab_bytes[token - self.num_special_tokens]
            else:
                raise ValueError(f"token ID {token} out of range [0, {self.vocab_size})")
        if buf:
            out.append(bytes(buf).decode("utf-8", errors=errors))
        return "".join(out)

    # -- introspection -----------------------------------------------------

    def token_bytes(self, token_id: int) -> bytes:
        """Raw bytes for a regular token; the literal's UTF-8 bytes for a special token."""
        if 0 <= token_id < self.num_special_tokens:
            return self.special_by_id[token_id].encode("utf-8")
        if self.num_special_tokens <= token_id < self.vocab_size:
            return self.vocab_bytes[token_id - self.num_special_tokens]
        raise ValueError(f"token ID {token_id} out of range [0, {self.vocab_size})")

    def describe(self) -> dict[str, Any]:
        return {
            "tekken_json": str(self.tekken_path),
            "version": self.version,
            "pattern": self.pattern,
            "num_special_tokens": self.num_special_tokens,
            "num_regular_tokens": self.num_regular_tokens,
            "vocab_size": self.vocab_size,
            "max_token_bytes": self._max_token_len,
        }


# ---------------------------------------------------------------------------
# Loading and small text helpers
# ---------------------------------------------------------------------------


def resolve_tekken_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve a ``tekken.json`` path from a model directory/file, ``TEKKEN_JSON``, or ``TEKKEN_SNAPSHOT``.

    No machine-specific default is baked in: a model directory or snapshot path must be passed (or named by
    the environment) so the repository carries no private filesystem paths.
    """
    if path is not None:
        p = Path(path)
        return p if p.is_file() else p / TEKKEN_FILENAME
    env_json = os.environ.get("TEKKEN_JSON")
    if env_json:
        p = Path(env_json)
        return p if p.is_file() else p / TEKKEN_FILENAME
    env_snapshot = os.environ.get("TEKKEN_SNAPSHOT") or os.environ.get("NEMOCHONK_SNAPSHOT")
    if env_snapshot:
        p = Path(env_snapshot)
        return p if p.is_file() else p / TEKKEN_FILENAME
    raise FileNotFoundError(
        "no tekken.json given: pass a model/snapshot directory (or tekken.json path), or set "
        "TEKKEN_JSON / TEKKEN_SNAPSHOT"
    )


def load_tekken_tokenizer(path: str | os.PathLike[str] | None = None) -> TekkenTokenizer:
    """Load a :class:`TekkenTokenizer` from a snapshot/model directory, a ``tekken.json``, or the env."""
    resolved = resolve_tekken_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"tekken.json not found at {resolved}; pass the model/snapshot directory, or set "
            f"TEKKEN_JSON / TEKKEN_SNAPSHOT"
        )
    return TekkenTokenizer(resolved)


def parse_token_ids(text: str) -> list[int]:
    """Parse comma/space/semicolon/newline separated token IDs."""
    cleaned = text.replace(",", " ").replace(";", " ").replace("\n", " ").replace("\r", " ")
    if cleaned.lstrip().startswith("gen:"):
        cleaned = cleaned.lstrip()[4:]
    ids: list[int] = []
    for part in cleaned.split():
        try:
            ids.append(int(part))
        except ValueError as exc:
            raise ValueError(f"not an integer token ID: {part!r}") from exc
    return ids


def format_token_ids(ids: Sequence[int]) -> str:
    """Format token IDs as a comma-separated line (the form the server/engine `--tokens` flags take)."""
    return ",".join(str(int(i)) for i in ids)


def read_token_ids_file(path: str | os.PathLike[str]) -> list[int]:
    """Read token IDs from a file for the `--decode-file` CLI.

    Accepts a plain comma/space-separated list (a `gen: ...` log line works), a JSON list of ints, or a
    metrics JSON object carrying `gen_ids` / `token_ids` / `ids` (the run scripts' metrics files use
    `gen_ids`).
    """
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] in "[{":
        doc = json.loads(text)
        if isinstance(doc, dict):
            for key in ("gen_ids", "token_ids", "ids"):
                if isinstance(doc.get(key), list):
                    return [int(x) for x in doc[key]]
            raise ValueError(f"{path}: JSON object has no gen_ids/token_ids/ids list")
        if isinstance(doc, list):
            return [int(x) for x in doc]
    return parse_token_ids(text)
