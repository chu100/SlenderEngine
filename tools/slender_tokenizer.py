"""tools/slender_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations

import bisect
import json
import pathlib
import sys
import threading

import regex

if __package__:
    from .tekken_tokenizer import (  # noqa: F401  (re-exported: tools.slender_tokenizer.TekkenTokenizer)
        TEKKEN_FILENAME,
        TekkenTokenizer,
        format_token_ids,
        load_tekken_tokenizer,
        parse_token_ids,
        read_token_ids_file,
    )
else:
    from tekken_tokenizer import (  # noqa: F401
        TEKKEN_FILENAME,
        TekkenTokenizer,
        format_token_ids,
        load_tekken_tokenizer,
        parse_token_ids,
        read_token_ids_file,
    )

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# The `deepseek-v3` pre-tokenizer (DeepSeek-V3 / V4.1; llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, the same regex list as
# JoyAI and Hunyuan-dense).  UNLIKE the single-pattern families it is a SEQUENCE: each pattern splits the pieces the
# one before it left (a span a pattern does not match stays a piece of its own), so digits (runs of 1..3) and CJK
# runs are cut out before the general word / punctuation / whitespace pattern sees the rest.
DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# MiniCPM5: the two Split regexes of the model's own tokenizer.json, applied in order like DeepSeek's: digits are cut into
# runs of 1..3 first.  (Read with the QWEN35 pattern every digit stood alone, and "17" reached the model as "1", "7".)
MINICPM5_PATTERNS = (
    r"\p{N}{1,3}",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# Gemma 4 (llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4): SPM-style BPE on raw UTF-8 with space -> U+2581 ('▁')
# and <0xXX> byte fallback; only splits on newline runs so BPE merges run across whole lines.
GEMMA4_PATTERN = r"[^\n]+|[\n]+"


# Inkling 2 (tiktoken-style): the Split regex of the model's own tokenizer.json, with ignore_merges set there too.
INKLING2_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _sequence_findall(patterns, text: str) -> list[str]:
    """llama.cpp's unicode_regex_split: the pieces of `text` after each pattern in turn splits every piece into its
    matches and the unmatched spans between them."""
    pieces = [text]
    for pat in patterns:
        nxt = []
        for piece in pieces:
            pos = 0
            for m in pat.finditer(piece):
                if m.start() > pos:
                    nxt.append(piece[pos:m.start()])
                nxt.append(m.group())
                pos = m.end()
            if pos < len(piece):
                nxt.append(piece[pos:])
        pieces = nxt
    return pieces


class Tokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None,
                 ignore_merges: bool | None = None, model: str | None = None,
                 add_bos_token: bool | None = None):
        self.tokens = tokens
        self.pre = pre
        self.model = ("gemma4" if str(pre) == "gemma4" else "gpt2") if model is None else str(model)
        self.byte_encode = (self.model != "gemma4")
        self.escape_whitespaces = (self.model == "gemma4")
        self.add_bos_token = (self.model == "gemma4") if add_bos_token is None else bool(add_bos_token)
        # Qwen4 (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 + ignore_merges=true): tiktoken-style whole-piece vocab lookup
        # before BPE merges. Explicit `ignore_merges` overrides; default activates automatically for pre == "qwen4".
        self.ignore_merges = (str(pre) == "qwen4") if ignore_merges is None else bool(ignore_merges)
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        if self.model == "gemma4" or str(pre) == "gemma4":
            self._re = regex.compile(GEMMA4_PATTERN)
            self._split = self._re.findall
        elif str(pre).startswith(("deepseek", "minicpm5")):
            seq = [regex.compile(x) for x in (MINICPM5_PATTERNS if str(pre).startswith("minicpm5") else DEEPSEEK3_PATTERNS)]
            self._split = lambda text: _sequence_findall(seq, text)
        else:
            self._re = regex.compile(INKLING2_PATTERN if str(pre).startswith("inkling") else QWEN35_PATTERN)
            self._split = self._re.findall

        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        self._special_id_set: set[int] = set(self.special_tokens.values())
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        self.control_tokens = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 3]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self._special_re = self._alt(list(self.special_tokens))
        # Initialize once, rather than allocating a default dict and looking it up
        # through __dict__.setdefault on each encoded segment or decoded token.
        self._piece_ids: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}
        # How far a special-token match can look ahead of where it starts (PromptEncoder's margin).
        self.max_special_len = max((len(t) for t in self.special_tokens), default=1)

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model not in ("gpt2", "gemma4"):
            raise ValueError("expected a byte-level or SPM-BPE tokenizer (model 'gpt2' or 'gemma4'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        if model == "gemma4":
            pre = md.get("tokenizer.ggml.pre") or "gemma4"
            add_bos = bool(md.get("tokenizer.ggml.add_bos_token", True))
            ignore_merges = bool(md.get("tokenizer.ggml.ignore_merges", False))
        else:
            pre = md.get("tokenizer.ggml.pre", "qwen35")
            add_bos = bool(md.get("tokenizer.ggml.add_bos_token", False))
            ignore_merges = bool(md.get("tokenizer.ggml.ignore_merges", False)) or (str(pre) == "qwen4")
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]),
                   list(md.get("tokenizer.ggml.token_type") or []) or None,
                   pre, special, ignore_merges=ignore_merges, model=model, add_bos_token=add_bos)

    @classmethod
    def from_dir(cls, path) -> "Tokenizer":
        t = pathlib.Path(path)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        if (t / "merges.json").exists():
            merges = json.loads((t / "merges.json").read_text(encoding="utf-8"))
        else:
            raw = (t / "merges.txt").read_text(encoding="utf-8")
            merges = [m for m in raw.split("\n") if m]
        types = json.loads((t / "token_type.json").read_text(encoding="utf-8"))
        tcfg = {}
        if (t / "tokenizer.json").exists():
            tcfg = json.loads((t / "tokenizer.json").read_text(encoding="utf-8"))
        return cls(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None,
                   ignore_merges=tcfg.get("ignore_merges"), model=tcfg.get("model"),
                   add_bos_token=tcfg.get("add_bos_token"))

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.

        A word longer than HEAP_MIN symbols (a long CJK run, a minified blob: one pre-token piece of thousands of
        bytes) goes to _bpe_heap, which applies the same merges in the same order without rescanning every pair
        after each merge (#268: that rescan is O(n^2) and took seconds on an 8K-character CJK run).
        """
        if len(word) > self.HEAP_MIN:
            return self._bpe_heap(word)
        # `self` is read ONCE, here.  #1385: an interpreter (CPython 3.14.4) was seen handing this frame an int
        # for `self` partway through the scan (`'int' object has no attribute 'ranks'`).  Nothing in this class
        # can do that (no cache, decorator, slots or callback; a thread hammering test cannot make it happen),
        # so the scan below works on a local and no longer re-reads `self` once per symbol pair.
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    HEAP_MIN = 64       # words up to this many symbols keep the scan above, unchanged

    def _bpe_heap(self, word: str) -> list[str]:
        """_bpe's result in O(n log n): the symbols as a linked list, every adjacent pair with a rank in a heap
        keyed (rank, position).  Popping the lowest rank and then the lowest position is exactly the order the
        scan picks (its strict `<` keeps the leftmost of equal ranks), and a symbol's position is where it starts
        in the word, which only its left neighbour's merge can change - so a popped pair whose two symbols are
        no longer the ones it was pushed with is stale and skipped."""
        import heapq
        parts = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue                                # stale: one of its symbols has merged since
            parts[i] = left + right
            parts[j] = None                             # j is gone: i takes its place in the list
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))
        return [s for s in parts if s is not None]

    PIECE_CACHE_MAX = 200_000    # pre-tokenizer pieces remembered (an agent resends its whole history every turn)

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        # A piece's ids depend on the piece alone, so repeated pieces (most of a resent conversation) are looked up
        # instead of merged again.  The ids are the ones _bpe gives: this only skips the work.
        cache = self._piece_ids
        ignore_merges = self.ignore_merges
        ids = self.ids
        special_id_set = self._special_id_set
        if not self.byte_encode:
            # Gemma 4 SPM-style BPE: spaces -> U+2581 ('▁'), BPE over raw UTF-8 symbols, <0xXX> byte fallback.
            if self.escape_whitespaces:
                text = text.replace(" ", "\u2581")
            for piece in self._split(text):
                got = cache.get(piece)
                if got is None:
                    # llama.cpp llama-vocab.cpp:743: pure-newline runs match a whole vocab token when present.
                    if piece and piece[0] == "\n" and piece == "\n" * len(piece):
                        whole = ids.get(piece)
                        if whole is not None and whole not in special_id_set:
                            got = [whole]
                    if got is None and ignore_merges:
                        whole = ids.get(piece)
                        if whole is not None and whole not in special_id_set:
                            got = [whole]
                    if got is None:
                        got = []
                        for tok in self._bpe(piece):
                            i = ids.get(tok)
                            if i is not None:
                                got.append(i)
                            else:
                                for b in tok.encode("utf-8"):
                                    bi = ids.get("<0x%02X>" % b)
                                    if bi is None:
                                        raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                                    got.append(bi)
                    if len(cache) < self.PIECE_CACHE_MAX:
                        cache[piece] = got
                out.extend(got)
            return out
        for piece in self._split(text):
            got = cache.get(piece)
            if got is None:
                mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                # Qwen4 / tiktoken-style ignore_merges: emit whole pre-token piece directly if present in vocab
                # before falling back to BPE merges (matches llama.cpp llama-vocab.cpp:740). Never match a
                # control/user-defined special token inside plain text.
                if ignore_merges:
                    whole = ids.get(mapped)
                    if whole is not None and whole not in special_id_set:
                        got = [whole]
                if got is None:
                    got = []
                    for tok in self._bpe(mapped):
                        i = ids.get(tok)
                        if i is None:
                            raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                        got.append(i)
                if len(cache) < self.PIECE_CACHE_MAX:
                    cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(self, text: str, pat, plain=(), marks: list | None = None) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.  A match that starts
        inside one of the `plain` (start, end) spans is left to the text around it (#537).

        `marks`, when given, receives (end of the match in `text`, ids so far) for every match: the points where
        the encoding of a longer text with the same beginning can resume (PromptEncoder).
        """
        if pat is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        # Matches arrive in text order. For reusable span sequences, consume each
        # span once instead of scanning the entire list for every literal match.
        # Sorting a copy handles unsorted/overlapping input without mutating it.
        # Other iterables keep the original consumption semantics below.
        span_sequence = isinstance(plain, (list, tuple)) and bool(plain)
        if span_sequence:
            spans = iter(sorted(plain))
            upcoming = next(spans, None)
            plain_end = 0
        for m in pat.finditer(text):
            start = m.start()
            if span_sequence:
                while upcoming is not None and upcoming[0] <= start:
                    plain_end = max(plain_end, upcoming[1])
                    upcoming = next(spans, None)
                if start < plain_end:
                    continue
            elif plain and any(a <= start < b for a, b in plain):
                continue
            if start > pos:
                out.extend(self._encode_plain(text[pos:start]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        `plain`: (start, end) spans of `text` that are ordinary text even where they spell a literal - a
        `</think>` quoted in a message (#537) - and are tokenized with the text around them.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        """encode() and its resume points: (end offset in `text`, ids so far) after every special-token match."""
        marks: list[tuple[int, int]] = []
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, marks), marks

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self._bytes_cache
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            if self.token_types and i < len(self.token_types) and self.token_types[i] in (3, 4):
                # a special token's string is the literal text (DeepSeek's `<｜User｜>`, `｜DSML｜` hold characters outside
                # the byte alphabet); for Qwen's ASCII specials it is the same bytes the alphabet would give
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            if not self.byte_encode:
                tok = self.tokens[i]
                is_byte = ((self.token_types and i < len(self.token_types) and self.token_types[i] == 6) or
                           (len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">")))
                if is_byte:
                    b = cache[i] = bytes([int(tok[3:5], 16)])
                    return b
                text = tok.replace("\u2581", " ") if self.escape_whitespaces else tok
                b = cache[i] = text.encode("utf-8")
                return b
            raw = bytearray()
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        """Decode token ids by direct raw-byte concatenation without inserting spaces around special tokens
        (so Qwen4 / ignore_merges outputs like `</think>391` decode cleanly without a spurious leading space)."""
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# ------------------------------------------------------------------ incremental prompts (#567)
def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, by slices (C speed) rather than a loop over characters."""
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:                                       # whole chunks first, doubling
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:                                  # the first difference is in [lo, hi): bisect it
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def plain_agree_until(a, b, limit: int) -> int:
    """The first position below `limit` where the `plain` spans (#537) of two texts differ - a position inside a
    span in one and not in the other - or `limit`.  Spans are (start, end), sorted and disjoint."""
    def clip(spans):
        return [(x, min(y, limit)) for x, y in spans if x < limit and y > x]
    ca, cb = clip(a), clip(b)
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        return (ca if len(ca) > len(cb) else cb)[min(len(ca), len(cb))][0]
    return limit


class PromptEncoder:
    """`tok.encode(text, parse_special=True, plain=...)` for chat prompts, reusing the ids of an earlier prompt.

    A chat client sends the whole conversation every turn, and the rendered prompt of turn n+1 starts with most of
    turn n's.  Running BPE over all of it again costs hundreds of milliseconds at 100K tokens, even when the engine
    reuses the whole prefix.  So the ids up to a SPECIAL-TOKEN BOUNDARY both prompts share are taken as they were,
    and only the rest is encoded.

    WHY THAT IS EXACT.  Encoding splits the text at special-token matches and BPE-encodes each stretch between two
    matches on its own (`_encode_matching`): nothing crosses a match.  Whether a match is taken at position q
    depends only on text[q : q + max_special_len] and on whether q lies inside a `plain` span (#537: a </think>
    quoted in a message is text).  So if the two texts agree up to L and their plain spans agree below L, every
    decision the scan makes at a position before c = the end of some match, with c + max_special_len - 1 <= L, is
    the same for both - the same matches, the same stretches, the same ids up to c - and from c the scan starts
    afresh, exactly as it does on text[c:] with the spans shifted by c.  Hence encode(new) == ids_old[:ids at c] +
    encode(new[c:]).  The margin matters only for a vocabulary where a literal overlaps another's end; it costs
    re-encoding one short stretch.

    A few recent prompts are kept (one per conversation: a prompt replaces the one it continues, that is, one whose
    text it reuses for more than half; a prompt that shares only the template's head with every entry is a new
    entry), so a second client does not evict the first.  `encode(..., store=False)` reads the kept prompts without
    writing one (a token count is not a conversation's turn).  The tokenizer needs `encode_marked` and
    `max_special_len`.
    """

    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, keep
        # (text, plain spans, ids, mark ends, mark counts)
        self.entries: list[tuple[str, tuple, list[int], list[int], list[int]]] = []
        self.lock = threading.Lock()
        self.last_reused = 0                            # characters taken from an earlier prompt (for tests)

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries                      # replaced, never changed in place
        margin = self.tok.max_special_len - 1
        src, cut_k = None, -1
        for e in entries:
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1   # the last boundary c with c <= same - margin
            if k >= 0 and (src is None or e[3][k] > src[3][cut_k]):
                src, cut_k = e, k
        if src is None:
            ids, marks = self.tok.encode_marked(text, parse_special=True, plain=plain)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            ids = src[2][:n] + tail
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids
        # every rendered prompt starts with the template's header, so sharing a special boundary does not make two
        # prompts one conversation: only the entry whose text is mostly reused is replaced
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            self.entries = [(text, plain, ids, ends, counts)] + [e for e in self.entries if e is not old][:self.keep - 1]
        return list(ids)

    def forget(self, ids: list[int]) -> None:
        """The prompt with these ids was refused: it is not kept."""
        with self.lock:
            self.entries = [e for e in self.entries if e[2] != ids]


# ------------------------------------------------------------------ opening a model's tokenizer
def open_tokenizer(model_path, *, pack_dir=None):
    """Open the tokenizer for a model directory or file, auto-detecting the family.

    * ``<dir>/tekken.json`` (a native Mistral/NemoChonk snapshot; nothing else in the directory needs to
      exist) -> :class:`~tools.tekken_tokenizer.TekkenTokenizer`, exact Tekken v15 encode/decode.
    * a pack's ``tokenizer/`` directory (``vocab.json`` + ``token_type.json``) -> :meth:`Tokenizer.from_dir`.
    * a ``.gguf`` file -> :meth:`Tokenizer.from_gguf`.

    Existing GGUF/Inkling-2/HF model paths keep their old behaviour; only a directory carrying
    ``tekken.json`` takes the Tekken path.
    """
    p = pathlib.Path(model_path)
    if p.is_dir() or p.suffix.lower() == ".safetensors":
        base = p if p.is_dir() else p.parent
        dirs = [base, base / "tokenizer"]
        if pack_dir:
            dirs = [pathlib.Path(pack_dir) / "tokenizer", pathlib.Path(pack_dir)] + dirs
        for d in dirs:
            if (d / TEKKEN_FILENAME).is_file():
                return TekkenTokenizer(d / TEKKEN_FILENAME)
        for d in dirs:
            if (d / "vocab.json").is_file() and (d / "token_type.json").is_file():
                return Tokenizer.from_dir(d)
        raise FileNotFoundError(
            "no tokenizer in %s: expected tekken.json (Tekken v15) or a pack tokenizer/ directory "
            "(vocab.json + token_type.json)" % base
        )
    if p.name == TEKKEN_FILENAME:
        return TekkenTokenizer(p)
    return Tokenizer.from_gguf(p)


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_gguf(gguf_path)
    ordered_merges = ["%s %s" % k for k, _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])]
    if tk.model == "gemma4":
        cfg = {
            "model": "gemma4",
            "pre": tk.pre,
            "ignore_merges": tk.ignore_merges,
            "vocab_size": len(tk.tokens),
            "n_merges": len(tk.ranks),
            "special_ids": tk.special_ids,
            "add_bos_token": tk.add_bos_token,
            "escape_whitespaces": tk.escape_whitespaces,
            "byte_encode": tk.byte_encode,
            "merges_format": "json",
            "pre_pattern": GEMMA4_PATTERN,
            "pre_pattern_source": "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GEMMA4)",
        }
    else:
        cfg = {
            "model": "gpt2",
            "pre": tk.pre,
            "ignore_merges": tk.ignore_merges,
            "vocab_size": len(tk.tokens),
            "n_merges": len(tk.ranks),
            "special_ids": tk.special_ids,
            "add_bos_token": False,
            # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
            # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
            "pre_pattern": QWEN35_PATTERN,
            "pre_pattern_source": ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)",
        }
        if str(tk.pre).startswith("inkling"):
            cfg.update(pre_pattern=INKLING2_PATTERN, pre_pattern_source="Inkling 2's tokenizer.json (pre_tokenizer Split)")
        if str(tk.pre).startswith("minicpm5"):
            cfg.update(pre_pattern=list(MINICPM5_PATTERNS),
                       pre_pattern_source="MiniCPM5's tokenizer.json (pre_tokenizer Sequence of two Splits)")
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    if tk.model == "gemma4":
        # Gemma 4 merges contain literal newlines (e.g. '\n\n \n'): store losslessly in merges.json, and keep
        # single-line merges in merges.txt so line-oriented readers never encounter malformed entries.
        (out / "merges.json").write_text(json.dumps(ordered_merges, ensure_ascii=False), encoding="utf-8")
        (out / "merges.txt").write_text(
            "\n".join(m for m in ordered_merges if "\n" not in m and "\r" not in m), encoding="utf-8")
    else:
        (out / "merges.txt").write_text("\n".join(ordered_merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    # the model's own chat template: fine-tunes change it (Swift 1.5 differs from Qwen3.8-Flash-Next's)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    tpl = GGUFFile(pathlib.Path(gguf_path)).metadata.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def extract_hf(model_dir, out_dir) -> dict:
    """tokenizer/ from a Hugging Face model folder, for Inkling 2's native safetensors checkpoint (no GGUF)."""
    src = pathlib.Path(model_dir)
    hf = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    model = hf.get("model") or {}
    pre = hf.get("pre_tokenizer") or {}
    split = [((p.get("pattern") or {}).get("Regex")) for p in pre.get("pretokenizers", []) if p.get("type") == "Split"]
    # Only a tokenizer whose splitting rule is the one transcribed above: any other would encode silently differently.
    if model.get("type") != "BPE" or split != [INKLING2_PATTERN]:
        raise ValueError("--hf takes Inkling 2's tokenizer.json only (BPE with its Split pattern)")
    vocab = dict(model["vocab"])
    types = {i: 1 for i in vocab.values()}                     # GGUF token types: 1 normal, 3 control, 4 user-defined
    for a in hf.get("added_tokens", []):
        vocab[a["content"]] = a["id"]
        types[a["id"]] = 3 if a.get("special") else 4
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("token ids are not 0..%d without gaps" % (len(vocab) - 1))
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    gen = src / "generation_config.json"
    eos = json.loads(gen.read_text(encoding="utf-8")).get("eos_token_id") if gen.exists() else None
    cfg = {
        "model": "gpt2",
        "pre": "inkling2",
        "ignore_merges": bool(model.get("ignore_merges")),
        "vocab_size": len(vocab),
        "n_merges": len(merges),
        "special_ids": {"eos": eos} if isinstance(eos, int) else {},
        "add_bos_token": False,
        "pre_pattern": INKLING2_PATTERN,
        "pre_pattern_source": "the model's tokenizer.json (pre_tokenizer Split)",
    }
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps([types[i] for i in range(len(vocab))]), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tpl = src / "chat_template.jinja"
    if tpl.exists():
        (out / "chat_template.jinja").write_bytes(tpl.read_bytes())
    return cfg


def _decode_ids_arg(value: str) -> list[int]:
    return parse_token_ids(value)


def _encode_then_print(tk, text: str) -> int:
    print(format_token_ids(tk.encode(text)))
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description=(
            "SlenderEngine tokenizer tool.  Extract a GGUF/HF tokenizer/ directory, or encode/decode with a "
            "model's tokenizer (--model auto-detects a Mistral/NemoChonk snapshot's tekken.json)."
        )
    )
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--gguf", help="GGUF pack whose tokenizer/ directory is extracted (with --out)")
    src.add_argument("--hf", help="a Hugging Face model folder (Inkling 2's tokenizer.json; with --out)")
    src.add_argument(
        "--model", metavar="DIR",
        help="model/snapshot directory or tekken.json: encode/decode with its tokenizer "
             "(a directory containing tekken.json takes the exact Tekken v15 path)",
    )
    ap.add_argument("--out", help="where to write tokenizer/ (required with --gguf / --hf)")
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report (with --gguf / --hf)")
    ops = ap.add_mutually_exclusive_group()
    ops.add_argument("--encode", metavar="TEXT", help="encode TEXT, print comma-separated token IDs")
    ops.add_argument("--encode-file", metavar="PATH", help="encode the UTF-8 text in PATH, print comma-separated IDs")
    ops.add_argument("--decode", metavar="IDS", help="decode comma/space-separated token IDs, print text")
    ops.add_argument(
        "--decode-file", metavar="PATH",
        help="decode IDs read from PATH: a text list, the engine's `gen: ...` line, a JSON list, or a "
             "metrics JSON object with gen_ids/token_ids/ids",
    )
    ops.add_argument(
        "--encode-chat", action="store_true",
        help="render a Mistral v15 chat prompt from --user (and optional --system) and print its token IDs",
    )
    ap.add_argument("--user", default=None, help="user message for --encode-chat")
    ap.add_argument("--system", default=None, help="optional system prompt for --encode-chat")
    ap.add_argument("--reasoning-effort", default=None, help="low|high|max for --encode-chat (default: high)")
    ap.add_argument("--show-prompt", action="store_true", help="with --encode-chat, print the rendered prompt to stderr")
    args = ap.parse_args()

    if args.model is not None:
        if not any((args.encode is not None, args.encode_file is not None, args.decode is not None,
                    args.decode_file is not None, args.encode_chat)):
            ap.error("--model needs one of --encode/--encode-file/--decode/--decode-file/--encode-chat")
        tk = open_tokenizer(args.model)
        if args.encode is not None:
            return _encode_then_print(tk, args.encode)
        if args.encode_file is not None:
            return _encode_then_print(tk, pathlib.Path(args.encode_file).read_text(encoding="utf-8"))
        if args.decode is not None:
            print(tk.decode(_decode_ids_arg(args.decode)))
            return 0
        if args.decode_file is not None:
            print(tk.decode(read_token_ids_file(args.decode_file)))
            return 0
        if args.encode_chat:
            root = str(pathlib.Path(__file__).resolve().parents[1])
            if root not in sys.path:
                sys.path.insert(0, root)
            from server.chat import render_mistral_v15_prompt
            if args.user is None:
                ap.error("--encode-chat needs --user")
            msgs = ([{"role": "system", "content": args.system}] if args.system else []) + [
                {"role": "user", "content": args.user}]
            prompt = render_mistral_v15_prompt(msgs, reasoning_effort=args.reasoning_effort or "high")
            if args.show_prompt:
                print(prompt, file=sys.stderr)
            print(format_token_ids(tk.encode(prompt)))
            return 0

    if args.gguf is None and args.hf is None:
        ap.error("pass --model <dir> for encode/decode, or --gguf/--hf with --out to extract tokenizer/")
    if args.out is None:
        ap.error("--out is required with --gguf / --hf")
    if any((args.encode is not None, args.encode_file is not None, args.decode is not None,
            args.decode_file is not None, args.encode_chat)):
        ap.error("--encode/--decode/--encode-chat need --model <dir>")
    cfg = extract_hf(args.hf, args.out) if args.hf else extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_dir(pathlib.Path(args.out) / "tokenizer") if args.hf else Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
