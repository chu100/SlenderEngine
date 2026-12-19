// include/slender/spec/suffix_drafter.hpp - suffix-lookup drafter (no weights, no GPU, 0-ULP greedy-exact).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index (v2 / v3):
//   - 3-gram + 6-gram open-addressing hash tables (WAYS=8 each) with progressive table growth and dirty-slot O(used)
//     reset() so 262K-context sessions never memset 96 MiB per request.
//   - V3 forward-cursor proximity re-lock [cursor, cursor+512] so multi-hunk code edits re-lock onto the next
//     unchanged hunk immediately even when common trigrams are evicted or duplicated later in the file, with
//     rejection-safe cursor rollback in observe().
//   - V3 raw prose SilenceTracker yield: suppresses short accidental matches (<8 tokens) after repeated 0-accept
//     proposals on fresh prose while waking immediately on any >=8-token real copy match.
//
// Two opt-in extensions (off unless asked for):
//   set_consensus(N)  structured output: with two or more earlier occurrences of the suffix only the continuation they
//                     AGREE on is proposed; a single occurrence is taken only when its context match is N+ tokens.
//   set_numeric(d0)   a numeric progression drafter over digit tokens d0 .. d0+9.
//
// Lazy reverse-chunked ShadowSam proposers (JSON-escaped, unified-diff, line-number-stripped, and <think> shadows):
//   When a ShadowCodec is attached and set_prompt_len() marks the prompt boundary, reply/prompt tokens are scanned
//   lazily via zero-alloc piece() cues. On cue, a reverse-chunked linear-time Suffix Automaton is built over the
//   transformed slice so BPE boundary shifts in tool calls, diffs, numbered file reads, and post-</think> outputs
//   recover full multi-token copies with zero overhead on plain prose and 100% token-exactness.
//
// Environment: SLENDER_SUFFIX_V3 / SLENDER_SUFFIX_V3 (default 1), SLENDER_SUFFIX_V2 / SLENDER_SUFFIX_V2 (default 1),
//              SLENDER_SUFFIX_CONS / SLENDER_SUFFIX_CONS, SLENDER_SUFFIX_DIGIT0 / SLENDER_SUFFIX_DIGIT0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace slender::spec {

/// Numeric progression drafter on a token history (digit0 .. digit0 + 9 are the digit tokens).
int numeric_progression_draft(const std::vector<int32_t>& hist, int digit0, int max_k, int32_t* out);

/// Tokenizer-agnostic callback interface for lazy shadow suffix automata.
struct ShadowCodec {
    void* ctx = nullptr;
    /// Zero-alloc fast-path token piece lookup (UTF-8 or GPT-2 byte-level piece). Returns false if OOB/special.
    bool (*piece)(void* ctx, int32_t id, const char** data, size_t* len) = nullptr;
    /// Decode token IDs -> raw UTF-8 bytes (called lazily at most once per shadow on cue).
    bool (*decode)(void* ctx, const int32_t* ids, size_t n, std::string& out) = nullptr;
    /// Encode raw UTF-8 bytes -> token IDs (called lazily at most once per shadow on cue).
    bool (*encode)(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) = nullptr;
};

/// Escape raw UTF-8 text as a JSON string body (without enclosing quotes): ", \, \n, \r, \t, and C0 < 0x20.
std::string shadow_json_escape(const std::string& raw);

/// Strip monotonic line-number prefixes (e.g. "123: code", "123| code", "123\tcode", "123→code") from
/// contiguous runs of >= 3 strictly increasing numbered lines while preserving code indentation.
/// Sets *stripped_any = true iff at least one monotonic numbered block was stripped.
std::string shadow_strip_line_numbers(const std::string& raw, bool* stripped_any = nullptr);

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    /// Index v2 default (8 ways, 6-gram table, cursor hint). SLENDER_SUFFIX_V2 / SLENDER_SUFFIX_V2 wins over it.
    static void set_v2_default(bool on);
    static bool v2_default();

    /// Index v3 default (forward-cursor [cursor,+512] proximity re-lock, reverse-chunked ShadowSam,
    /// monotonic line-number stripping, <think> shadow indexing, raw prose SilenceTracker yield).
    /// SLENDER_SUFFIX_V3 / SLENDER_SUFFIX_V3 wins over it. Default: true.
    static void set_v3_default(bool on);
    static bool v3_default();

    ~SuffixDrafter();
    SuffixDrafter(SuffixDrafter&&) noexcept;
    SuffixDrafter& operator=(SuffixDrafter&&) noexcept;
    SuffixDrafter(const SuffixDrafter&) = delete;
    SuffixDrafter& operator=(const SuffixDrafter&) = delete;

    void reset();
    /// Synchronize history to tokens[0..n): extends incrementally if current history is a prefix, else resets.
    void sync(const int32_t* tokens, size_t n);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Opt-in extensions; 0 / -1 = off.
    void set_consensus(int single_min) { cons_single_ = single_min; }
    void set_numeric(int digit0) { digit0_ = digit0; }
    /// Configure consensus/numeric from SLENDER_SUFFIX_CONS/DIGIT0 (or SLENDER_SUFFIX_CONS/DIGIT0).
    void configure_from_env();

    /// Bind tokenizer callbacks for lazy shadow suffix automata (kept across reset()).
    void set_shadow_codec(ShadowCodec codec);
    /// Optional explicit <think> / </think> token IDs (kept across reset(); also auto-detected via piece()).
    void set_think_tokens(int32_t open_id, int32_t close_id);
    /// Mark where the prompt ends and the reply begins (cue scanning inspects only indices >= prompt_len).
    void set_prompt_len(size_t prompt_len);
    /// Feed verification outcome for the last proposal into cursor protection and silence trackers.
    void observe(int proposed, int accepted);

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// Non-mutating lookahead proposal (does NOT tick SilenceTrackers or mutate cursor hints; for DFlash2 defer checks).
    int propose_peek(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (uncommitted drafts), leaving history,
    /// cursor hints, cue scanners, and silence trackers unchanged.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Length of the match behind the last proposal (0 if none); a numeric proposal reports max_match.
    int last_match() const { return last_match_; }
    /// 0 = none, 1 = raw suffix lookup, 2 = numeric progression, 3 = json_shadow,
    /// 4 = diff_shadow, 5 = linenum_shadow, 6 = think_shadow
    int last_source() const { return last_source_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // n-gram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    struct ShadowState;

    static constexpr uint32_t kTable6Bit = 1u << 31;
    static constexpr size_t kFirstCap = 1u << 13;

    Slot* find_slot(std::vector<Slot>& tab, uint64_t key, bool insert);
    void grow();
    uint64_t key3_at(size_t end) const;
    uint64_t key6_at(size_t end) const;
    int propose_plain(int max_k, int32_t* out, bool speculative);
    int propose_consensus(int max_k, int32_t* out);
    int propose_impl(size_t committed_len, int max_k, int32_t* out, bool speculative);

    int min_match_, max_match_;
    bool v2_ = true;
    bool v3_ = true;
    int ways_ = WAYS;
    int cons_single_ = 0;
    int digit0_ = -1;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;         // 3-gram index
    std::vector<Slot> table6_;        // 6-gram index (unique matches in long code files)
    std::vector<uint32_t> dirty_;     // filled slots (kTable6Bit flags table6_), for O(used) reset()
    size_t mask_ = 0;
    size_t max_cap_ = 1;
    size_t used_[2] = {0, 0};
    int last_match_ = 0;
    int last_source_ = 0;
    size_t last_hit_end_ = 0;
    size_t last_hit_cur_ = 0;
    bool has_cursor_ = false;
    size_t prev_hit_end_ = 0;
    size_t prev_hit_cur_ = 0;
    bool prev_has_cursor_ = false;
    bool cursor_tentative_ = false;
    std::unique_ptr<ShadowState> shadow_;
};

}  // namespace slender::spec
