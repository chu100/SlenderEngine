// tests/runtime/echo_backend_test.cpp - MR-8: a third model family registered and driven through the contract.
//
// This backend is deliberately NOT a transformer: 8 token ids, logits computed from the last token, no weights, no
// GPU.  It exists to prove the contract is not shaped around Qwen or Inkling - a new family implements
// ModelBackend/Session and adds one line to src/models/backends.cpp, and nothing in another backend changes.
//
// It also drives the shared plain modes (runtime::run_plain) with a fake command line, so the driver's mode
// detection and its prefill/pick/step/logits use are exercised without a model file.
#include "slender/runtime/backend.hpp"
#include "slender/runtime/driver.hpp"
#include "slender/runtime/gguf_eos.hpp"
#include "slender/runtime/registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

constexpr int kVocab = 8;

/// The "model": the token after t is (t + 1) mod 8, so the argmax rule is checkable by hand.
class EchoSession final : public slender::runtime::Session {
public:
    int slot() const override { return 0; }
    int64_t position() const override { return (int64_t) ids_.size(); }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        for (int64_t i = 0; i < n; ++i) ids_.push_back(ids[i]);
        return sink.on_chunk(n);
    }
    bool step(const slender::runtime::Row* rows, int n_rows) override {
        if (n_rows != 1) return false;
        for (int k = 0; k < rows[0].n; ++k) ids_.push_back(rows[0].tok[k]);
        return true;
    }
    int32_t pick(int) const override { return ids_.empty() ? 0 : (ids_.back() + 1) % kVocab; }
    bool logits(int, float* dst, int64_t n) const override {
        for (int64_t i = 0; i < n; ++i) dst[i] = -1.0f;
        if (n > 0) dst[pick(0)] = 2.0f;
        return true;
    }
    void reset() override { ids_.clear(); }

private:
    std::vector<int32_t> ids_;
};

class EchoBackend final : public slender::runtime::ModelBackend {
public:
    const slender::runtime::BackendInfo& info() const override {
        static const slender::runtime::BackendInfo i{"echo-test", "Echo (test backend)"};
        return i;
    }
    slender::runtime::BackendCaps caps() const override {
        slender::runtime::BackendCaps c;
        c.max_slots = 1;
        return c;
    }
    int64_t vocab() const override { return kVocab; }
    int slots() const override { return 1; }
    slender::runtime::Session* session(int slot) override {
        if (slot != 0) return nullptr;
        if (!s_) s_ = std::make_unique<EchoSession>();
        return s_.get();
    }
    void reset_all() override {
        if (s_) s_->reset();
    }
    std::vector<int32_t> default_eos_ids() const override { return default_eos_; }
    void set_default_eos(std::vector<int32_t> ids) { default_eos_ = std::move(ids); }

private:
    std::unique_ptr<EchoSession> s_;
    std::vector<int32_t> default_eos_;
};

std::unique_ptr<slender::runtime::ModelBackend> echo_open(const slender::runtime::OpenRequest&, std::string&) {
    return std::make_unique<EchoBackend>();
}

}  // namespace

int main() {
    using namespace slender::runtime;   // NOLINT(google-build-using-namespace) - a test of these names

    // A third family: one registration, then the runtime finds it exactly like the two real ones.
    clear_backends();
    register_backend({{"echo-test", "Echo (test backend)"}, &echo_open});
    const BackendEntry* e = find_backend("echo-test");
    check(e != nullptr, "a new family is found by its architecture after one registration line");
    check(find_backend("qwen35moe") == nullptr, "registering one family does not invent another");

    std::string err;
    std::unique_ptr<ModelBackend> be = e->open(OpenRequest{0, nullptr}, err);
    check(be != nullptr, "the factory opens without a model file");
    check(be->vocab() == kVocab && be->slots() == 1, "the backend reports its own geometry");

    Session* s = be->session(0);
    check(s != nullptr && be->session(1) == nullptr, "only the slots the backend has");

    struct Sink final : ChunkSink {
        int chunks = 0;
        bool on_chunk(int64_t) override { ++chunks; return true; }
    } sink;
    const int32_t prompt[3] = {1, 2, 3};
    check(s->prefill(prompt, 3, sink) && sink.chunks == 1, "prefill reads the prompt and reports its chunk");
    check(s->position() == 3, "the session's position follows the prompt");
    check(s->pick(0) == 4, "the pick is the architecture's own rule (3 + 1)");

    const Row r{0, {7, 0}, 1};
    check(s->step(&r, 1) && s->position() == 4, "a step advances the session");
    check(s->pick(0) == 0, "the rule wraps (7 + 1 -> 0)");

    float row[kVocab];
    check(s->logits(0, row, kVocab) && row[0] == 2.0f, "logits copy the row, the pick's entry the maximum");

    s->reset();
    check(s->position() == 0 && s->pick(0) == 0, "reset clears the session");

    // The shared plain modes, over this backend, with a command line the driver parses itself.
    char a0[] = "echo-test";
    char a1[] = "--tokens";
    char a2[] = "1,2,3";
    char a3[] = "--n";
    char a4[] = "3";
    char* argv[] = {a0, a1, a2, a3, a4};
    be->reset_all();
    check(run_plain(*be, 5, argv) == 0, "runtime::run_plain runs --tokens over a non-transformer backend");
    // prompt(3) + 2 steps (3 generated tokens: 4, 5, 6) -> position 5
    check(s->position() == 5, "--n 3 generates 3 tokens (2 decode steps after prefill)");

    // BUG 3: --max-new is honored and takes precedence over --n
    {
        char m0[] = "echo-test", m1[] = "--tokens", m2[] = "1,2,3", m3[] = "--max-new", m4[] = "5";
        char* m_argv[] = {m0, m1, m2, m3, m4};
        be->reset_all();
        check(run_plain(*be, 5, m_argv) == 0, "--max-new runs cleanly");
        check(s->position() == 7, "--max-new 5 generates 5 tokens (4 decode steps after 3-token prefill)");
    }
    {
        char m0[] = "echo-test", m1[] = "--tokens", m2[] = "1,2,3", m3[] = "--n", m4[] = "2",
             m5[] = "--max-new", m6[] = "6";
        char* m_argv[] = {m0, m1, m2, m3, m4, m5, m6};
        be->reset_all();
        check(run_plain(*be, 7, m_argv) == 0, "--max-new with --n runs cleanly");
        check(s->position() == 8, "--max-new takes precedence over --n");
    }

    // BUG 1: --eos-ids stops early at the emitted EOS token
    {
        // Prompt 1,2,3 -> picks 4 (step), picks 5 (EOS -> stops after 1 step, position 4)
        char e0[] = "echo-test", e1[] = "--tokens", e2[] = "1,2,3", e3[] = "--max-new", e4[] = "10",
             e5[] = "--eos-ids", e6[] = "5";
        char* e_argv[] = {e0, e1, e2, e3, e4, e5, e6};
        be->reset_all();
        check(run_plain(*be, 7, e_argv) == 0, "--eos-ids runs cleanly");
        check(s->position() == 4, "--eos-ids 5 stops immediately when token 5 is emitted");
    }

    // BUG 1: model-aware default_eos_ids() stops automatically, --ignore-eos disables it, --force disables it
    {
        auto* echo = static_cast<EchoBackend*>(be.get());
        echo->set_default_eos({6});
        // Prompt 1,2,3 -> picks 4 (step), 5 (step), 6 (EOS -> stops at position 5)
        char d0[] = "echo-test", d1[] = "--tokens", d2[] = "1,2,3", d3[] = "--max-new", d4[] = "10";
        char* d_argv[] = {d0, d1, d2, d3, d4};
        be->reset_all();
        check(run_plain(*be, 5, d_argv) == 0, "default_eos_ids stops cleanly");
        check(s->position() == 5, "default_eos_ids {6} stops when token 6 is emitted");

        // --ignore-eos runs full max-new (10 tokens -> 9 steps -> position 12)
        char ig[] = "--ignore-eos";
        char* ig_argv[] = {d0, d1, d2, d3, d4, ig};
        be->reset_all();
        check(run_plain(*be, 6, ig_argv) == 0, "--ignore-eos runs cleanly");
        check(s->position() == 12, "--ignore-eos bypasses default_eos_ids and runs full --max-new");

        // --force runs all forced tokens + 1 even when default_eos_ids would match
        char f0[] = "--force", f1[] = "5,6,7,0";
        char* f_argv[] = {d0, d1, d2, f0, f1};
        be->reset_all();
        check(run_plain(*be, 5, f_argv) == 0, "--force runs cleanly");
        check(s->position() == 7, "--force ignores EOS and feeds all 4 forced tokens");

        echo->set_default_eos({});
    }

    char b0[] = "echo-test";
    char* bench_argv[] = {b0};
    be->reset_all();
    check(run_plain(*be, 1, bench_argv) == kNoPlainMode, "no mode -> kNoPlainMode, so the caller can serve");

    std::printf("runtime echo backend: %d checks passed\n", checks);
    return 0;
}
