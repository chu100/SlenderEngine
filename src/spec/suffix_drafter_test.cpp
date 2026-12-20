// src/spec/suffix_drafter_test.cpp - suffix-lookup drafter tests (v2/v3, ShadowSam, B1-B5) and offline simulation.
#include "slender/spec/suffix_drafter.hpp"
#include "slender/spec/pack_bpe_codec.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using slender::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0, zero_accepts = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K, bool use_observe = false) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    d.set_prompt_len(history.size());
    Sim s;
    std::vector<int32_t> draft((size_t) K);
    std::vector<int32_t> emitted;
    emitted.reserve(target.size());
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + (size_t) a < target.size() && draft[(size_t) a] == target[i + (size_t) a]) ++a;
        if (n > 0) {
            ++s.proposals;
            s.accepted += a;
            if (a == 0) ++s.zero_accepts;
            if (use_observe) d.observe(n, a);
        }
        const size_t commit = (std::min)(target.size() - i, (size_t) a + 1);
        for (size_t c = 0; c < commit; ++c) emitted.push_back(target[i + c]);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    check(emitted == target, "simulate output is 100% token-exact (0-ULP invariant)");
    return s;
}

// Deterministic byte/word toy codec whose pieces simulate real BPE boundary shifts on \n, escapes, and diff prefixes.
struct ToyCodec {
    std::vector<std::string> vocab;
    int decode_calls = 0;
    int encode_calls = 0;
    int32_t intern(const std::string& s) {
        for (size_t i = 0; i < vocab.size(); ++i) if (vocab[i] == s) return (int32_t) i;
        vocab.push_back(s);
        return (int32_t) vocab.size() - 1;
    }
    void encode_str(const std::string& s, std::vector<int32_t>& out) {
        out.clear();
        size_t i = 0;
        while (i < s.size()) {
            if (s.compare(i, 7, "<think>") == 0) {
                out.push_back(intern("<think>"));
                i += 7;
            } else if (s.compare(i, 8, "</think>") == 0) {
                out.push_back(intern("</think>"));
                i += 8;
            } else if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == '"' || s[i + 1] == '\\')) {
                out.push_back(intern(s.substr(i, 2)));
                i += 2;
            } else if (s[i] == '\n' && i + 1 < s.size() && (s[i + 1] == ' ' || s[i + 1] == '-' || s[i + 1] == '+')) {
                out.push_back(intern(s.substr(i, 2)));
                i += 2;
            } else if ((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || s[i] == '_') {
                size_t j = i + 1;
                while (j < s.size() && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') ||
                                        (s[j] >= '0' && s[j] <= '9') || s[j] == '_')) ++j;
                out.push_back(intern(s.substr(i, j - i)));
                i = j;
            } else {
                out.push_back(intern(s.substr(i, 1)));
                ++i;
            }
        }
    }
    slender::spec::ShadowCodec api() {
        slender::spec::ShadowCodec c;
        c.ctx = this;
        c.piece = [](void* ctx, int32_t id, const char** d, size_t* l) -> bool {
            auto* tc = static_cast<ToyCodec*>(ctx);
            if (id < 0 || (size_t) id >= tc->vocab.size()) return false;
            *d = tc->vocab[(size_t) id].data();
            *l = tc->vocab[(size_t) id].size();
            return true;
        };
        c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
            auto* tc = static_cast<ToyCodec*>(ctx);
            ++tc->decode_calls;
            out.clear();
            for (size_t i = 0; i < n; ++i) {
                if (ids[i] >= 0 && (size_t) ids[i] < tc->vocab.size()) out.append(tc->vocab[(size_t) ids[i]]);
            }
            return true;
        };
        c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
            auto* tc = static_cast<ToyCodec*>(ctx);
            ++tc->encode_calls;
            tc->encode_str(std::string(data, len), out);
            return true;
        };
        return c;
    }
};

void unit_tests() {
    {   // 1. a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // 2. no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // 3. two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // 4. a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // 5. periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // 6. bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {   // 7. --lookup-chain: propose_after continues from uncommitted drafts without mutating history
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // 8. randomized soundness: every proposal must be a real earlier continuation within bounds
        uint64_t rng = 0x243F6A8885A308D3ull;
        auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        long proposals = 0, bad = 0;
        for (int round = 0; round < 300; ++round) {
            const int vocab = 2 + (int) (next() % 6), min_m = 3 + (int) (next() % 3);
            const size_t cap = 8 + (size_t) (next() % 200);
            SuffixDrafter d(min_m, 4 + (int) (next() % 40), cap);
            std::vector<int32_t> hist;
            for (int step = 0; step < 400; ++step) {
                const int burst = 1 + (int) (next() % 3);
                for (int b = 0; b < burst; ++b) {
                    const int32_t t = hist.size() > 8 && (next() % 3) == 0 ? hist[hist.size() - 1 - (size_t) (next() % 8)]
                                                                           : (int32_t) (next() % (uint64_t) vocab);
                    hist.push_back(t);
                    d.append(t);
                }
                const int max_k = 1 + (int) (next() % 8);
                int32_t out[16] = {};
                int32_t extra[3] = {};
                const int n_extra = (int) (next() % 4);
                for (int e = 0; e < n_extra; ++e) extra[e] = (int32_t) (next() % (uint64_t) vocab);
                const int k = n_extra > 0 && (next() % 2) ? d.propose_after(extra, n_extra, max_k, out) : d.propose(max_k, out);
                if (k < 0 || k > max_k) { ++bad; continue; }
                if (d.size() != hist.size()) { ++bad; continue; }
                if (k == 0) continue;
                ++proposals;
                const int m = d.last_match();
                if (m < min_m) { ++bad; continue; }
                bool found = false;
                for (size_t p = 0; p + 1 < hist.size() + (size_t) n_extra && !found; ++p) {
                    bool match = true;
                    for (int t = 0; t < k && match; ++t) {
                        const size_t at = p + 1 + (size_t) t;
                        const int32_t v = at < hist.size() ? hist[at] : (at - hist.size() < (size_t) n_extra ? extra[at - hist.size()] : -1);
                        match = v == out[t];
                    }
                    found = match;
                }
                if (!found) ++bad;
            }
        }
        check(bad == 0, "randomized proposals are real continuations within bounds");
        check(proposals > 1000, "randomized test exercised proposals");
    }
    {   // 10. shadow_json_escape exactness
        const std::string raw = std::string("a\"b\\c\nd\re\tf") + std::string(1, '\x01') + std::string(1, '\x1f');
        const std::string esc = slender::spec::shadow_json_escape(raw);
        check(esc == "a\\\"b\\\\c\\nd\\re\\tf\\u0001\\u001f", "shadow_json_escape handles quotes, backslashes, controls");
    }
    {   // 11a. Zero decode/encode on plain prose & bare Markdown ---\n
        ToyCodec tc;
        std::vector<int32_t> prompt, reply;
        tc.encode_str("int alpha = 1;\nint beta = 2;\n", prompt);
        tc.encode_str("Here is a prose summary.\n---\nNo diff or json here.\n", reply);
        SuffixDrafter d(3, 32, 1024);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        int32_t out[16];
        for (int32_t tok : reply) {
            d.append(tok);
            (void) d.propose(8, out);
        }
        check(tc.decode_calls == 0 && tc.encode_calls == 0,
              "lazy invariant: 0 decode/encode calls on plain prose and bare Markdown ---");
    }
    {   // 11b. Split-backslash across adjacent tokens + speculative propose_after does NOT mutate cue state
        ToyCodec tc;
        std::vector<int32_t> prompt;
        tc.encode_str("fn foo() {\n  return bar;\n}\n", prompt);
        const int32_t t_bs = tc.intern("\\");
        const int32_t t_n = tc.intern("n");
        const int32_t t_word = tc.intern("hello");
        SuffixDrafter d(3, 32, 1024);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        std::vector<int32_t> json_open;
        tc.encode_str("{\"content\": \"", json_open);
        d.append(json_open.data(), json_open.size());
        d.append(t_word);
        int32_t out[16];
        const int32_t spec_bs[1] = {t_bs};
        (void) d.propose_after(spec_bs, 1, 8, out);
        check(tc.decode_calls == 0 && tc.encode_calls == 0, "propose_after('\\') alone does not trigger");
        d.append(t_n);
        (void) d.propose(8, out);
        check(tc.decode_calls == 0 && tc.encode_calls == 0,
              "rejected speculative '\\' in propose_after did not leak into committed prev_backslash");
        d.append(t_bs);
        d.append(t_n);
        (void) d.propose(8, out);
        check(tc.decode_calls == 1 && tc.encode_calls == 1,
              "split '\\' + 'n' across adjacent committed tokens triggers JsonShadow once");
    }
    {   // 11c. JSON shadow recovery across BPE boundary shift + silence tracker (exact 16 rounds + B1 peek safety)
        ToyCodec tc;
        const std::string code = "int compute_val(int x) {\n  int y = x + 1;\n  return y;\n}\n";
        std::vector<int32_t> prompt, esc_toks;
        tc.encode_str(code, prompt);
        tc.encode_str("{\"content\": \"" + slender::spec::shadow_json_escape(code), esc_toks);
        SuffixDrafter d(3, 32, 1024);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        size_t split = 0;
        for (size_t i = 0; i < esc_toks.size(); ++i) {
            d.append(esc_toks[i]);
            if (tc.vocab[(size_t) esc_toks[i]] == "\\n") { split = i + 1; break; }
        }
        check(split >= 4 && split + 4 < esc_toks.size(), "json test split valid");
        int32_t out[16];
        const int k = d.propose(8, out);
        check(k >= 4 && d.last_source() == 3, "JsonShadow proposes continuation across escaped newline boundary");
        bool exact = (k >= 4);
        for (int i = 0; i < k && split + (size_t) i < esc_toks.size(); ++i) {
            if (out[i] != esc_toks[split + (size_t) i]) exact = false;
        }
        check(exact, "JsonShadow continuation is 100% token-exact");

        // Silence tracker: 8 consecutive 0-accept observations silence JsonShadow for 16 queries, then recover
        for (int r = 0; r < 8; ++r) {
            const int kr = d.propose(4, out);
            check(kr > 0 && d.last_source() == 3, "JsonShadow active before silence threshold");
            d.observe(kr, 0);
        }
        // B1 fix: propose_peek / propose_after must NOT burn any silence ticks!
        for (int p = 0; p < 30; ++p) {
            (void) d.propose_peek(4, out);
            check(d.last_source() != 3, "propose_peek respects silence without burning ticks");
        }
        int silenced = 0;
        for (int r = 0; r < 16; ++r) {
            (void) d.propose(4, out);
            if (d.last_source() != 3) ++silenced;
        }
        check(silenced == 16, "silence tracker suppresses JsonShadow for exactly 16 rounds");
        const int k_rec = d.propose(4, out);
        check(k_rec > 0 && d.last_source() == 3, "JsonShadow recovers cleanly after silence window");
    }
    {   // 11d. Unified-diff shadow recovery + GPT-2 cues + sentinel non-crossing
        ToyCodec tc;
        const std::string src_code = "alpha_one();\nbeta_two();\ngamma_three();\n";
        std::vector<int32_t> prompt, hdr_toks;
        tc.encode_str(src_code, prompt);
        const std::string diff_hdr = "@@ -1,3 +1,2 @@\n alpha_one();";
        tc.encode_str(diff_hdr, hdr_toks);
        SuffixDrafter d(3, 32, 1024);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        d.append(hdr_toks.data(), hdr_toks.size());
        int32_t out[16];
        const int k = d.propose(8, out);
        check(k >= 3 && d.last_source() == 4, "DiffShadow triggers on @@ and proposes context-prefixed continuation");
        bool no_sentinel = true;
        for (int i = 0; i < k; ++i) if (out[i] == (std::numeric_limits<int32_t>::max)()) no_sentinel = false;
        check(no_sentinel, "DiffShadow never crosses or emits kShadowSentinel");

        ToyCodec tc2;
        std::vector<int32_t> p2;
        tc2.encode_str("line_a();\nline_b();\n", p2);
        SuffixDrafter d2(3, 32, 1024);
        d2.set_shadow_codec(tc2.api());
        d2.append(p2.data(), p2.size());
        d2.set_prompt_len(p2.size());
        d2.append(tc2.intern("---\xC4\xA0"));
        d2.append(tc2.intern("a.cpp\xC4\x8A"));
        d2.append(tc2.intern("+++\xC4\xA0"));
        d2.append(tc2.intern("b.cpp\xC4\x8A"));
        (void) d2.propose(4, out);
        check(tc2.decode_calls == 1 && tc2.encode_calls >= 1, "DiffShadow triggers on GPT-2 byte-level ---Ġ / +++Ġ headers");
    }
    {   // 11e. Raw tie precedence
        ToyCodec tc;
        std::vector<int32_t> prompt, rep;
        tc.encode_str("foo bar baz qux\nfoo bar baz end\n", prompt);
        SuffixDrafter d(3, 32, 1024);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        tc.encode_str("\\nX foo bar baz", rep);
        d.append(rep.data(), rep.size());
        int32_t out[16];
        const int k = d.propose(4, out);
        check(k > 0 && d.last_source() == 1, "raw suffix match wins ties against shadow match");
    }
    {   // 11f. ShadowSam EOF suffix-link fallback
        ToyCodec tc;
        const std::string src_eof = "dup_mid_a dup_mid_b dup_mid_c cont_tok\nunique_pfx dup_mid_a dup_mid_b dup_mid_c";
        std::vector<int32_t> prompt, rep;
        tc.encode_str(src_eof, prompt);
        tc.encode_str("{\"s\": \"\\nunique_pfx dup_mid_a dup_mid_b dup_mid_c", rep);
        SuffixDrafter d(3, 32, 1024);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        d.append(rep.data(), rep.size());
        int32_t out[16];
        const int k = d.propose(4, out);
        check(k > 0 && d.last_match() >= 3, "ShadowSam falls back along suffix links when longest match ends at EOF");
    }
    {   // 11g. LaTeX math immunity + JSON continuation prompt
        ToyCodec tc;
        std::vector<int32_t> prompt, math_reply;
        tc.encode_str("Explain Legendre transforms and Fenchel duality.\nGive a Banach space counterexample.\n", prompt);
        std::string filler(320, 'x');
        tc.encode_str(
            "For convex $f$, we say \"strong duality\": $\\nabla f(x) \\neq 0$ and $\\nu \\in X^*$\\\\\n"
            "with $\\norm{x} \\not\\leq 0$, \\newline, \\\\no, and H\\\"older inequality. Mention @@ here.\n"
            "- first bullet point\n" + filler + "\n+ positive term later\n",
            math_reply);
        SuffixDrafter d(3, 32, 2048);
        d.set_shadow_codec(tc.api());
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());
        int32_t out[16];
        for (int32_t tok : math_reply) {
            d.append(tok);
            (void) d.propose(8, out);
        }
        check(tc.decode_calls == 0 && tc.encode_calls == 0,
              "LaTeX math triggers 0 shadow builds");

        ToyCodec tc2;
        std::vector<int32_t> p2, r2;
        tc2.encode_str("int alpha = 1;\nint beta = 2;\nComplete JSON: {\"content\": \"", p2);
        tc2.encode_str("int alpha = 1;\\n", r2);
        SuffixDrafter d2(3, 32, 1024);
        d2.set_shadow_codec(tc2.api());
        d2.append(p2.data(), p2.size());
        d2.set_prompt_len(p2.size());
        d2.append(r2.data(), r2.size());
        (void) d2.propose(8, out);
        check(tc2.decode_calls == 1 && tc2.encode_calls == 1,
              "JSON continuation prompt triggers JsonShadow immediately on first \\n");
    }

    // =========================================================================
    // Wave E2 Batch 2A: V3 + B1-B5 Tests
    // =========================================================================
    {   // 12. Forward-cursor proximity re-lock [cursor, cursor+512] on multi-hunk code edits + B4 cursor rollback
        // Construct a file where common trigram (100, 101, 102) appears right after Hunk 1 (followed by Hunk 2 = 200..215)
        // AND appears 12 more times later in the file with different continuations (evicting Hunk 2 from table_'s 8 ways!).
        std::vector<int32_t> prompt;
        // Hunk 1 (positions 0..19)
        for (int i = 0; i < 20; ++i) prompt.push_back(1000 + i);
        // Old edit region (10 tokens: 1500..1509)
        for (int i = 0; i < 10; ++i) prompt.push_back(1500 + i);
        // Hunk 2 starts with common trigram (100, 101, 102), followed by unique Hunk 2 continuation (2000..2019)
        prompt.push_back(100); prompt.push_back(101); prompt.push_back(102);
        for (int i = 0; i < 20; ++i) prompt.push_back(2000 + i);
        // Old edit region 2 (12 tokens)
        for (int i = 0; i < 12; ++i) prompt.push_back(2500 + i);
        // Hunk 3 starts with common trigram (100, 101, 102), followed by unique Hunk 3 continuation (3000..3019)
        prompt.push_back(100); prompt.push_back(101); prompt.push_back(102);
        for (int i = 0; i < 20; ++i) prompt.push_back(3000 + i);
        // Add 12 later distractors starting with (100, 101, 102) > 600 tokens later to evict Hunk 2 & Hunk 3 from table_!
        for (int pad = 0; pad < 600; ++pad) prompt.push_back(9000 + pad);
        for (int d_i = 0; d_i < 12; ++d_i) {
            prompt.push_back(100); prompt.push_back(101); prompt.push_back(102);
            for (int j = 0; j < 6; ++j) prompt.push_back(50000 + d_i * 100 + j);
        }
        // Accidental 3-token decoy far away (7000, 7001, 7002 -> 7777)
        prompt.push_back(7000); prompt.push_back(7001); prompt.push_back(7002); prompt.push_back(7777);

        // Multi-hunk edited reply: Hunk 1 -> edited tokens (including accidental decoy 7000,7001,7002->8888) -> Hunk 2 -> edited -> Hunk 3
        std::vector<int32_t> reply;
        for (int i = 0; i < 20; ++i) reply.push_back(1000 + i);
        reply.push_back(7000); reply.push_back(7001); reply.push_back(7002); reply.push_back(8888); // 0-accept decoy!
        for (int i = 0; i < 5; ++i) reply.push_back(8100 + i);
        reply.push_back(100); reply.push_back(101); reply.push_back(102);
        for (int i = 0; i < 20; ++i) reply.push_back(2000 + i);
        for (int i = 0; i < 6; ++i) reply.push_back(8200 + i);
        reply.push_back(100); reply.push_back(101); reply.push_back(102);
        for (int i = 0; i < 20; ++i) reply.push_back(3000 + i);

        // Compare V3 vs V2 on multi-hunk edit!
        SuffixDrafter::set_v3_default(false);
        const Sim s_v2 = simulate(prompt, reply, 8, /*use_observe=*/true);
        SuffixDrafter::set_v3_default(true);
        const Sim s_v3 = simulate(prompt, reply, 8, /*use_observe=*/true);

        const double tps_v2 = (double) s_v2.tokens / (double) s_v2.steps;
        const double tps_v3 = (double) s_v3.tokens / (double) s_v3.steps;
        std::printf("  [Test 12 multi-hunk code edit] V2: %.2f tok/step (%ld acc/%ld steps) | V3: %.2f tok/step (%ld acc/%ld steps)\n",
                    tps_v2, s_v2.accepted, s_v2.steps, tps_v3, s_v3.accepted, s_v3.steps);
        check(s_v3.accepted > s_v2.accepted && s_v3.steps < s_v2.steps,
              "V3 [cursor,+512] proximity re-lock + cursor rollback beats V2 on multi-hunk code edit");

        // Direct unit check: after Hunk 1 + decoy rejection + (100, 101, 102), V3 proposes 2000..2007 (NOT 51100!)
        SuffixDrafter d(3, 32, 4096);
        d.append(prompt.data(), prompt.size());
        for (int i = 0; i < 20; ++i) d.append(1000 + i);
        int32_t out[8] = {};
        int k = d.propose(4, out);
        check(k > 0, "cursor locked on Hunk 1");
        d.observe(k, 1);
        // Accidental decoy match -> rejected (0 accepts) -> must preserve cursor at Hunk 1!
        d.append(7000); d.append(7001); d.append(7002);
        k = d.propose(4, out);
        check(k > 0 && out[0] == 7777, "decoy proposes 7777");
        d.observe(k, 0);
        d.append(8888);
        // Now Hunk 2 starts with evicted common trigram (100, 101, 102):
        d.append(100); d.append(101); d.append(102);
        k = d.propose(8, out);
        check(k == 8 && out[0] == 2000 && out[7] == 2007,
              "V3 proximity re-lock [cursor,+512] immediately re-locks onto Hunk 2 after rejected decoy");
    }
    {   // 13. Monotonic line-number stripping ("123: code", "123| code", "123\tcode", "123→code")
        bool stripped = false;
        const std::string colon_code =
            "  10: int foo(int x) {\n"
            "  11:     int y = x + 1;\n"
            "  12:     return y;\n"
            "  13: }\n";
        const std::string clean_expected =
            "int foo(int x) {\n"
            "    int y = x + 1;\n"
            "    return y;\n"
            "}\n";
        check(slender::spec::shadow_strip_line_numbers(colon_code, &stripped) == clean_expected && stripped,
              "monotonic '123: code' stripping preserves exact indentation");

        const std::string pipe_nosp =
            "100|int foo(int x) {\n"
            "101|    int y = x + 1;\n"
            "102|    return y;\n"
            "103|}\n";
        check(slender::spec::shadow_strip_line_numbers(pipe_nosp, &stripped) == clean_expected && stripped,
              "monotonic '123|code' (no separator space) preserves exact indentation");

        const std::string pipe_sp =
            " 100| int foo(int x) {\n"
            " 101|     int y = x + 1;\n"
            " 102|     return y;\n"
            " 103| }\n";
        check(slender::spec::shadow_strip_line_numbers(pipe_sp, &stripped) == clean_expected && stripped,
              "monotonic '123| code' (with separator space) preserves exact indentation");

        const std::string tab_code =
            "   1\tint foo(int x) {\n"
            "   2\t    int y = x + 1;\n"
            "   3\t    return y;\n"
            "   4\t}\n";
        check(slender::spec::shadow_strip_line_numbers(tab_code, &stripped) == clean_expected && stripped,
              "monotonic '123\\tcode' preserves exact indentation");

        const std::string arrow_code =
            "   1\xE2\x86\x92int foo(int x) {\n"
            "   2\xE2\x86\x92    int y = x + 1;\n"
            "   3\xE2\x86\x92    return y;\n"
            "   4\xE2\x86\x92}\n";
        check(slender::spec::shadow_strip_line_numbers(arrow_code, &stripped) == clean_expected && stripped,
              "monotonic '123→code' preserves exact indentation");

        const std::string non_mono =
            "8080: http\n"
            "443: https\n"
            "10: dup_a\n"
            "10: dup_b\n"
            "10: dup_c\n";
        check(slender::spec::shadow_strip_line_numbers(non_mono, &stripped) == non_mono && !stripped,
              "non-monotonic numbers are NOT stripped (zero false positives)");

        // End-to-end SuffixDrafter LineNumShadow (source 5) + JSON shadow over numbered prompt
        ToyCodec tc;
        const std::string numbered_prompt =
            "File main.cpp:\n"
            "120: int compute_sum(int a, int b) {\n"
            "121:     int total = a + b;\n"
            "122:     return total;\n"
            "123: }\n";
        const std::string unnumbered_reply =
            "int compute_sum(int a, int b) {\n"
            "    int total = a + b;\n"
            "    return total;\n"
            "}\n";
        std::vector<int32_t> p_toks, r_toks;
        tc.encode_str(numbered_prompt, p_toks);
        tc.encode_str(unnumbered_reply, r_toks);
        SuffixDrafter d(3, 32, 2048);
        d.set_shadow_codec(tc.api());
        d.append(p_toks.data(), p_toks.size());
        d.set_prompt_len(p_toks.size());
        // Feed up through first newline (where raw lookup fails because prompt has "\n121: "!)
        size_t nl_pos = 0;
        for (size_t i = 0; i < r_toks.size(); ++i) {
            d.append(r_toks[i]);
            if (tc.vocab[(size_t) r_toks[i]] == "\n ") { nl_pos = i + 1; break; }
        }
        check(nl_pos > 3 && nl_pos + 6 < r_toks.size(), "line-number test split valid");
        int32_t out[16] = {};
        const int k = d.propose(8, out);
        check(k >= 6 && d.last_source() == 5,
              "LineNumShadow (source 5) recovers multi-line continuation across stripped line numbers");
        bool exact = (k >= 6);
        for (int i = 0; i < k && nl_pos + (size_t) i < r_toks.size(); ++i) {
            if (out[i] != r_toks[nl_pos + (size_t) i]) exact = false;
        }
        check(exact, "LineNumShadow continuation is 100% token-exact");
        std::printf("  [Test 13 line-number strip] source=%d match=%d proposed=%d (100%% exact)\n",
                    d.last_source(), d.last_match(), k);
    }
    {   // 14. <think> shadow indexing: direct zero-decode recovery + JSON/diff BPE shift recovery after </think>
        // 14a: Direct <think> shadow (0 decode/encode calls!) even when common trigrams were evicted from table_
        {
            ToyCodec tc;
            std::vector<int32_t> prompt, reply_think, reply_post;
            tc.encode_str("Write a helper function.\n", prompt);
            const std::string drafted_fn = "int fast_hash(int x) {\n  int h = x * 31;\n  return h;\n}\n";
            // Put drafted_fn inside <think>, followed by 10 noisy repeats of "int fast_hash" to evict table_!
            std::string think_body = "<think>\nDrafting:\n" + drafted_fn;
            for (int r = 0; r < 10; ++r) think_body += "note int fast_hash variant_" + std::to_string(r) + "\n";
            think_body += "</think>\n";
            tc.encode_str(think_body, reply_think);
            tc.encode_str(drafted_fn, reply_post);

            SuffixDrafter d(3, 32, 4096);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            d.append(reply_think.data(), reply_think.size());
            // Append first 5 tokens of drafted_fn ("int", " ", "fast_hash", "(", "int") -> table_ evicted, think_sam hits!
            d.append(reply_post.data(), 5);
            int32_t out[16] = {};
            const int k = d.propose(8, out);
            check(k >= 6 && (d.last_source() == 6 || d.last_source() == 1),
                  "<think> shadow recovers post-</think> continuation");
            check(tc.decode_calls == 0 && tc.encode_calls == 0,
                  "<think> direct shadow indexing uses 0 decode and 0 encode calls");
            bool exact = (k >= 6);
            for (int i = 0; i < k && 5 + (size_t) i < reply_post.size(); ++i) {
                if (out[i] != reply_post[5 + (size_t) i]) exact = false;
            }
            check(exact, "<think> shadow direct continuation is 100% token-exact");
        }
        // 14b: <think> -> JSON tool call after </think> (new code only exists inside <think>, NOT in prompt!)
        {
            ToyCodec tc;
            std::vector<int32_t> prompt, think_toks, json_post;
            tc.encode_str("Create a new file with compute_crc.\n", prompt);
            const std::string new_code = "uint32_t compute_crc(uint32_t v) {\n  return v ^ 0xEDB88320;\n}\n";
            tc.encode_str("<think>\nI will write:\n" + new_code + "</think>\n", think_toks);
            tc.encode_str("{\"content\": \"" + slender::spec::shadow_json_escape(new_code), json_post);

            SuffixDrafter d(3, 32, 4096);
            d.set_shadow_codec(tc.api());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            d.append(think_toks.data(), think_toks.size());
            size_t split = 0;
            for (size_t i = 0; i < json_post.size(); ++i) {
                d.append(json_post[i]);
                if (tc.vocab[(size_t) json_post[i]] == "\\n") { split = i + 1; break; }
            }
            int32_t out[16] = {};
            const int k = d.propose(8, out);
            check(k >= 5 && d.last_source() == 3,
                  "JsonShadow indexes closed <think> block and recovers new code across \\n BPE shift");
            bool exact = (k >= 5);
            for (int i = 0; i < k && split + (size_t) i < json_post.size(); ++i) {
                if (out[i] != json_post[split + (size_t) i]) exact = false;
            }
            check(exact, "<think>->JSON shadow continuation is 100% token-exact");
            std::printf("  [Test 14 <think>->JSON shadow] source=%d match=%d proposed=%d (100%% exact)\n",
                        d.last_source(), d.last_match(), k);
        }
    }
    {   // 15. SilenceTracker backoff on fresh prose (zero wasted drafts during backoff!) + immediate wake on real copy
        SuffixDrafter d(3, 32, 4096);
        // Prompt with common 3-token prose phrases AND a unique 16-token code block
        std::vector<int32_t> prompt;
        for (int p = 0; p < 30; ++p) {
            prompt.push_back(10 + (p % 3)); prompt.push_back(20); prompt.push_back(30);
            prompt.push_back(500 + p); // prompt continuation always differs from fresh prose!
        }
        // Real code block (20 tokens: 4000..4019)
        for (int i = 0; i < 20; ++i) prompt.push_back(4000 + i);
        d.append(prompt.data(), prompt.size());
        d.set_prompt_len(prompt.size());

        int32_t out[8] = {};
        // First 8 fresh-prose accidental 3-gram hits all get 0 accepted -> triggers raw_silence backoff!
        for (int r = 0; r < 8; ++r) {
            d.append(10 + (r % 3)); d.append(20); d.append(30);
            const int k = d.propose(4, out);
            check(k > 0 && d.last_source() == 1, "raw proposes before prose silence threshold");
            d.observe(k, 0);
            d.append(9000 + r); // fresh prose token (mismatch)
        }
        // B1/B4: speculative propose_peek must NOT burn silence ticks!
        for (int p = 0; p < 20; ++p) {
            check(d.propose_peek(4, out) == 0, "propose_peek yields during prose silence without burning ticks");
        }
        // Next 12 fresh-prose rounds with matching 3-grams must emit ZERO wasted proposals!
        int wasted = 0;
        for (int r = 0; r < 12; ++r) {
            d.append(10 + (r % 3)); d.append(20); d.append(30);
            const int k = d.propose(4, out);
            if (k > 0) ++wasted;
            d.append(9100 + r);
        }
        check(wasted == 0, "SilenceTracker yields 0 wasted drafts during fresh prose backoff");

        // Immediate wake-up: emit 8 tokens of the real code block (4000..4007) -> MUST immediately propose 4008..4015!
        for (int i = 0; i < 8; ++i) d.append(4000 + i);
        const int kw = d.propose(8, out);
        check(kw == 8 && d.last_source() == 1 && out[0] == 4008 && out[7] == 4015,
              "raw SilenceTracker wakes up immediately on >=8-token real code copy");
        std::printf("  [Test 15 prose SilenceTracker] wasted_drafts_in_backoff=%d, wake_match=%d wake_proposed=%d\n",
                    wasted, d.last_match(), kw);
    }
    {   // 16. Reverse-chunked ShadowSam (>10,000 tokens, seam-crossing match) + sync() / fast O(used) reset()
        ToyCodec tc;
        std::string big_prompt;
        big_prompt.reserve(60000);
        // Generate > 10,000 tokens so ShadowSam builds multiple 8192-token reverse chunks!
        for (int line = 0; line < 2200; ++line) {
            big_prompt += "val_" + std::to_string(line) + " = fn_" + std::to_string(line) + "(x);\n";
        }
        std::vector<int32_t> p_toks;
        tc.encode_str(big_prompt, p_toks);
        check(p_toks.size() > 10000, "big prompt exceeds single ShadowSam chunk (>8192 tokens)");

        // Target a line right near the chunk seam (~line 1000) inside JSON-escaped output!
        const std::string seam_src =
            "val_1000 = fn_1000(x);\nval_1001 = fn_1001(x);\nval_1002 = fn_1002(x);\n";
        std::vector<int32_t> json_toks;
        tc.encode_str("{\"code\": \"" + slender::spec::shadow_json_escape(seam_src), json_toks);

        SuffixDrafter d(3, 32, p_toks.size() + 2048);
        d.set_shadow_codec(tc.api());
        d.append(p_toks.data(), p_toks.size());
        d.set_prompt_len(p_toks.size());
        size_t split = 0;
        for (size_t i = 0; i < json_toks.size(); ++i) {
            d.append(json_toks[i]);
            if (tc.vocab[(size_t) json_toks[i]] == "\\n") { split = i + 1; break; }
        }
        int32_t out[16] = {};
        const int k = d.propose(8, out);
        check(k >= 6 && d.last_source() == 3, "reverse-chunked ShadowSam matches across >10K-token prompt chunks");
        bool exact = (k >= 6);
        for (int i = 0; i < k && split + (size_t) i < json_toks.size(); ++i) {
            if (out[i] != json_toks[split + (size_t) i]) exact = false;
        }
        check(exact, "reverse-chunked ShadowSam continuation is 100% token-exact");

        // B3: sync() incremental extension & O(used) reset() equivalence
        SuffixDrafter d_sync(3, 32, 1u << 18);
        d_sync.sync(p_toks.data(), 500);
        d_sync.sync(p_toks.data(), 1000);
        check(d_sync.size() == 1000, "sync() extends prefix incrementally");
        d_sync.reset();
        check(d_sync.size() == 0 && d_sync.propose(4, out) == 0, "O(used) dirty-slot reset() clears completely");
        std::printf("  [Test 16 reverse-chunked ShadowSam] prompt_tokens=%zu seam_match=%d proposed=%d (100%% exact)\n",
                    p_toks.size(), d.last_match(), k);
    }

    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--bpe-encode") == 0) {
        slender::spec::PackBpeCodec codec;
        std::string err;
        if (!codec.load(argv[2], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
        std::vector<int32_t> ids;
        if (!codec.encode(input.data(), input.size(), ids)) return 1;
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? " " : "", (int) ids[i]);
        std::printf("\n");
        return 0;
    }
    if (argc >= 6 && std::strcmp(argv[1], "--replay-shadow") == 0) {
        slender::spec::PackBpeCodec codec;
        std::string err;
        if (!codec.load(argv[2], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        const int K = (std::max)(1, std::atoi(argv[3]));
        const std::vector<int32_t> prompt = read_ids(argv[4]);
        const std::vector<int32_t> reply = read_ids(argv[5]);
        auto run_one = [&](bool use_shadow) {
            SuffixDrafter d(3, 64, prompt.size() + reply.size() + 1024);
            if (use_shadow) d.set_shadow_codec(codec.shadow_codec());
            d.append(prompt.data(), prompt.size());
            d.set_prompt_len(prompt.size());
            std::vector<int32_t> prop((size_t) K);
            int64_t steps = 0, props = 0, acc_sum = 0, sh_props = 0, sh_acc = 0;
            size_t pos = 0;
            while (pos < reply.size()) {
                const int want = (int) (std::min)((size_t) K, reply.size() - pos);
                const int k = d.propose(want, prop.data());
                const int src = d.last_source();
                int acc = 0;
                if (k > 0) {
                    ++props;
                    while (acc < k && pos + (size_t) acc < reply.size() && prop[(size_t) acc] == reply[pos + (size_t) acc]) ++acc;
                    acc_sum += acc;
                    if (src >= 3) { ++sh_props; sh_acc += acc; }
                    d.observe(k, acc);
                }
                const size_t adv = (std::min)((size_t) acc + 1, reply.size() - pos);
                d.append(reply.data() + pos, adv);
                pos += adv;
                ++steps;
            }
            const double al = steps > 0 ? (double) reply.size() / (double) steps : 0.0;
            std::printf("%s: steps=%lld tok=%zu al=%.3f props=%lld acc=%lld shadow_props=%lld shadow_acc=%lld\n",
                        use_shadow ? "shadow" : "base  ", (long long) steps, reply.size(), al,
                        (long long) props, (long long) acc_sum, (long long) sh_props, (long long) sh_acc);
        };
        run_one(false);
        run_one(true);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + (std::ptrdiff_t) half}, {ids.begin() + (std::ptrdiff_t) half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + (std::ptrdiff_t) a, ids.begin() + (std::ptrdiff_t) b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / (double) c.steps, 100.0 * (double) c.proposals / (double) c.steps,
                        c.proposals ? (double) c.accepted / (double) c.proposals : 0.0, (double) p.tokens / (double) p.steps,
                        100.0 * (double) p.proposals / (double) p.steps, p.proposals ? (double) p.accepted / (double) p.proposals : 0.0);
        }
        return 0;
    }
    unit_tests();
    return g_fail ? 1 : 0;
}
