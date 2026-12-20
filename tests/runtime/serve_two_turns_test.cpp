// tests/runtime/serve_two_turns_test.cpp - a STOP sent for one request must not end the next one.
//
// The serve loop's interface is the process's stdin and stdout, so this drives it as one: two real requests on a pipe,
// against a counting backend with no weights and no card.
//
// The report it pins (run-inkling.bat, Inkling 2 Mini, MR-7b): Turn 1 ("hello") answered, and the server STOPs the
// engine whenever a consumer stops early - a reply that ends at its stop token is such a consumer, so every ordinary
// turn sends one.  That STOP arrived between two requests, the reader thread stored it, nothing cleared it, and Turn 2
// ("Can you write code") ended at its FIRST token as finish "cancel".  The server reads "cancel" as a client that went
// away, reported the reply as "length" with one token, and printed "the reply reached max tokens while still thinking,
// so it has no answer".
//
// src/program/generate.cpp (the hand-written loop this one replaced) clears the flag before each request, with the
// comment "a STOP that arrived between requests is stale".  This test is that line, kept.
//
// The backend's pick() walks a fixed script (never an end token), so a reply's own length is the assertion: a stale
// STOP ends it at 1.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "slender/runtime/backend.hpp"
#include "slender/runtime/serve.hpp"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define close _close
#define dup _dup
#define dup2 _dup2
#define fileno _fileno
#else
#include <unistd.h>
#endif

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

constexpr int kVocab = 32;

/// A session over a fixed token script: step() takes the next id, pick() returns the one after it.  No weights, no GPU.
/// A step also costs `delay_us`, so a request that is STOPped mid-answer has room to be stopped whatever the machine's
/// scheduling (the case is about the live signal, not about a race the test could lose).
class ScriptSession final : public slender::runtime::Session {
public:
    ScriptSession(const std::vector<int32_t>* script, int delay_us) : script_(script), delay_us_(delay_us) {}

    int slot() const override { return 0; }
    int64_t position() const override { return (int64_t) ids_.size(); }
    int64_t capacity() const override { return 1 << 20; }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        for (int64_t i = 0; i < n; ++i) ids_.push_back(ids[i]);
        at_ = 0;
        return sink.on_chunk(n);
    }
    bool step(const slender::runtime::Row* rows, int n_rows) override {
        if (n_rows != 1) return false;
        if (delay_us_ > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay_us_));
        for (int k = 0; k < rows[0].n; ++k) ids_.push_back(rows[0].tok[k]);
        ++at_;
        return true;
    }
    /// the next token of the script (the id the run writes), wrapped: the model never writes an end token itself
    int32_t pick(int) const override { return (*script_)[(size_t) (at_ % (int64_t) script_->size())]; }
    bool logits(int, float* dst, int64_t n) const override {
        for (int64_t i = 0; i < n; ++i) dst[i] = 0.0f;
        return true;
    }
    void reset() override {
        ids_.clear();
        at_ = 0;
    }

private:
    const std::vector<int32_t>* script_;
    int delay_us_ = 0;
    std::vector<int32_t> ids_;
    int64_t at_ = 0;
};

class ScriptBackend final : public slender::runtime::ModelBackend {
public:
    explicit ScriptBackend(int delay_us, std::vector<int32_t> default_eos = {})
        : script_{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, delay_us_(delay_us),
          default_eos_(std::move(default_eos)) {}

    const slender::runtime::BackendInfo& info() const override {
        static const slender::runtime::BackendInfo i{"serve-two-turns-test", "Two turns (test backend)"};
        return i;
    }
    slender::runtime::BackendCaps caps() const override { return slender::runtime::BackendCaps{}; }
    int64_t vocab() const override { return kVocab; }
    int slots() const override { return 1; }
    std::vector<int32_t> default_eos_ids() const override { return default_eos_; }
    slender::runtime::Session* session(int slot) override {
        if (slot != 0) return nullptr;
        if (!s_) s_ = std::make_unique<ScriptSession>(&script_, delay_us_);
        return s_.get();
    }
    void reset_all() override {
        if (s_) s_->reset();
    }

private:
    std::vector<int32_t> script_;
    int delay_us_ = 0;
    std::vector<int32_t> default_eos_;
    std::unique_ptr<ScriptSession> s_;
};

/// stdin <-> a pipe the test writes, stdout -> a pipe the test reads: the protocol as the server speaks it.  The
/// engine's lines are pumped on a thread of their own, so a read can time out (a hang is a failure, not a wait).
struct Protocol {
    int saved_in = -1, saved_out = -1;
    FILE* to_engine = nullptr;
    std::thread pump;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;

    Protocol() {
        int in_pipe[2], out_pipe[2];
#ifdef _WIN32
        check(_pipe(in_pipe, 4096, _O_TEXT) == 0 && _pipe(out_pipe, 4096, _O_TEXT) == 0, "the pipes are made");
#else
        check(::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0, "the pipes are made");
#endif
        saved_in = dup(fileno(stdin));
        saved_out = dup(fileno(stdout));
        check(dup2(in_pipe[0], fileno(stdin)) >= 0 && dup2(out_pipe[1], fileno(stdout)) >= 0,
              "stdin and stdout are the pipes");
        std::clearerr(stdin);
        std::cin.clear();
        // the descriptor table holds the pipes now: the originals would keep the write end open and turn EOF into a wait
        if (in_pipe[0] >= 0) close(in_pipe[0]);
        if (out_pipe[1] >= 0) close(out_pipe[1]);
#ifdef _WIN32
        to_engine = _fdopen(in_pipe[1], "w");
        FILE* from_engine = _fdopen(out_pipe[0], "r");
#else
        to_engine = fdopen(in_pipe[1], "w");
        FILE* from_engine = fdopen(out_pipe[0], "r");
#endif
        check(to_engine != nullptr && from_engine != nullptr, "the pipes have streams");
        pump = std::thread([this, from_engine] {
            char buf[4096];
            while (std::fgets(buf, (int) sizeof buf, from_engine) != nullptr) {
                std::string line(buf);
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    lines.push_back(line);
                }
                cv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                eof = true;
            }
            cv.notify_one();
            std::fclose(from_engine);
        });
    }

    ~Protocol() {
        std::fflush(stdout);
        if (to_engine) std::fclose(to_engine);
        to_engine = nullptr;
        if (saved_in >= 0) { dup2(saved_in, fileno(stdin)); close(saved_in); saved_in = -1; }
        if (saved_out >= 0) { dup2(saved_out, fileno(stdout)); close(saved_out); saved_out = -1; }
        if (pump.joinable()) pump.join();
    }

    void send(const std::string& line) {
        std::fprintf(to_engine, "%s\n", line.c_str());
        std::fflush(to_engine);
    }

    /// the next line the engine wrote; "*" when it says nothing for a while, "<eof>" when its output ended
    std::string read(int timeout_ms = 8000) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !lines.empty() || eof; }))
            return "*";
        if (lines.empty()) return "<eof>";
        const std::string line = lines.front();
        lines.pop_front();
        return line;
    }
};

struct Reply {
    std::vector<int> tokens;
    std::string done;
};

/// DONE's fields: produced, prompt tokens, prompt ms, decode ms, finish, accepted, offered, reused, then the rest.
std::vector<std::string> fields_of(const std::string& line) {
    std::istringstream in(line);
    std::string word;
    std::vector<std::string> f;
    while (in >> word) f.push_back(word);
    return f;
}

Reply read_reply(Protocol& p) {
    Reply r;
    for (int guard = 0; guard < 100000; ++guard) {
        const std::string line = p.read();
        if (line == "*") { std::fprintf(stderr, "the engine said nothing (the reply never ended)\n"); std::exit(1); }
        if (line == "<eof>") { std::fprintf(stderr, "the engine ended before DONE\n"); std::exit(1); }
        if (line.rfind("PP ", 0) == 0 || line.rfind("INFO", 0) == 0) continue;
        if (line.rfind("T ", 0) == 0) { r.tokens.push_back(std::atoi(line.c_str() + 2)); continue; }
        if (line.rfind("DONE", 0) == 0) { r.done = line; return r; }
        if (line.rfind("ERR", 0) == 0) {
            std::fprintf(stderr, "the engine refused the request: %s\n", line.c_str());
            std::exit(1);
        }
    }
    std::fprintf(stderr, "no DONE for the request\n");
    std::exit(1);
}

std::string finish_of(const std::string& done) {
    const std::vector<std::string> f = fields_of(done);
    return f.size() > 5 ? f[5] : "";
}

int produced_of(const std::string& done) {
    const std::vector<std::string> f = fields_of(done);
    return f.size() > 1 ? std::atoi(f[1].c_str()) : -1;
}

}  // namespace

int main() {
    using namespace slender::runtime;   // NOLINT(google-build-using-namespace) - a test of these names

    // 200 us a step: a 5,000-token cap a live STOP can reach, and no measurable cost on the short turns.
    {
    ScriptBackend backend(200);
    Protocol p;
    // The loop's stdin reader is a detached thread blocked in std::getline, so Serve::run() runs to EOF on its own
    // thread and main waits for it (the pipe is closed at the end).
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    int rc = -1;
    std::thread([&] {
        rc = run_serve(backend, ServeOpts{});
        std::lock_guard<std::mutex> lk(mu);
        done = true;
        cv.notify_one();
    }).detach();

    // The INFO line now comes before READY for every backend (the server reads it for the slot count); this
    // ScriptBackend has one slot and no vision, so the first line is exactly the single-slot INFO.
    std::string ready = p.read();
    check(ready == "INFO batch_slots=1", "the engine reports its single slot first");
    while (ready.rfind("INFO", 0) == 0) ready = p.read();
    check(ready.rfind("READY ", 0) == 0, "the engine reports READY after the INFO line");
    check(ready.find(" stop") != std::string::npos, "and says it honours STOP");

    // ---- Turn 1: a reply that ends at its own cap (the server then STOPs the engine, as it does for every turn that
    // ends at a stop token or a stop string)
    p.send("GEN 4 1,2,3");
    const Reply turn1 = read_reply(p);
    check(turn1.tokens.size() == 4, "the first turn writes the 4 tokens it was allowed");
    check(finish_of(turn1.done) == "length" && produced_of(turn1.done) == 4, "and ends as \"length\" at max_new");
    p.send("STOP");

    // ---- Turn 2: the next request.  A STOP between requests is stale (generate.cpp): it must not end this reply.
    std::this_thread::sleep_for(std::chrono::milliseconds(150));   // (the reader thread stores the STOP meanwhile)
    p.send("GEN 6 1,2,3");
    const Reply turn2 = read_reply(p);
    check(turn2.tokens.size() == 6,
          "the STOP sent between the two requests did not end the second one at its first token");
    check(finish_of(turn2.done) == "length" && produced_of(turn2.done) == 6,
          "the second turn ran its own max_new and ended as \"length\", not \"cancel\"");

    // ---- and a STOP during a request still cancels it (the flag is a live signal, not a dead one)
    p.send("GEN 5000 1,2,3");
    Reply cancelled;
    bool stop_sent = false;
    for (int guard = 0; guard < 100000; ++guard) {
        const std::string line = p.read();
        if (line == "*" || line == "<eof>") break;
        if (line.rfind("T ", 0) == 0) {
            cancelled.tokens.push_back(std::atoi(line.c_str() + 2));
            if (!stop_sent) { p.send("STOP"); stop_sent = true; }
            continue;
        }
        if (line.rfind("DONE", 0) == 0) { cancelled.done = line; break; }
    }
    check(stop_sent && !cancelled.done.empty(), "the cancelled request still reports DONE");
    check(finish_of(cancelled.done) == "cancel", "a STOP during a request ends that request as \"cancel\"");
    check((int) cancelled.tokens.size() < 5000, "and it stopped before max_new");

    // ---- the same turn again: the cancel it just sent must not leak into this one either
    p.send("GEN 5 1,2,3");
    const Reply after = read_reply(p);
    check(after.tokens.size() == 5, "the STOP of the cancelled request is stale too: the next reply is whole");
    check(finish_of(after.done) == "length", "and ends as \"length\" at its own max_new");

    std::fclose(p.to_engine);
    p.to_engine = nullptr;                     // EOF: Serve::run() returns after its last window
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::seconds(20), [&] { return done; });
    }
    check(done && rc == 0, "the loop ends cleanly at EOF");
    }

    // ---- BUG 1: model-aware default_eos_ids() and --eos-ids in run_serve
    {
        // parse_serve_opts reads --eos-ids and --ignore-eos
        char s0[] = "slenderengine", s1[] = "--eos-ids", s2[] = "1,106";
        char* s_argv[] = {s0, s1, s2};
        const ServeOpts parsed = parse_serve_opts(3, s_argv);
        check(parsed.eos_ids.size() == 2 && parsed.eos_ids[0] == 1 && parsed.eos_ids[1] == 106 && !parsed.ignore_eos,
              "parse_serve_opts reads --eos-ids");
    }
    {
        // Script emits 3, 4, 5, 6, ...; default_eos_ids {6} stops on token 6 with finish "stop"
        ScriptBackend eos_backend(0, {6});
        Protocol p2;
        std::mutex mu2;
        std::condition_variable cv2;
        bool done2 = false;
        int rc2 = -1;
        std::thread([&] {
            rc2 = run_serve(eos_backend, ServeOpts{});
            std::lock_guard<std::mutex> lk(mu2);
            done2 = true;
            cv2.notify_one();
        }).detach();
        std::string ready2 = p2.read();
        while (ready2.rfind("INFO", 0) == 0) ready2 = p2.read();
        check(ready2.rfind("READY ", 0) == 0, "eos serve reports READY");
        p2.send("GEN 10 1,2");
        const Reply r = read_reply(p2);
        check(r.tokens.size() == 4 && r.tokens.back() == 6,
              "serve stops at backend default_eos_ids token 6 (3,4,5,6)");
        check(finish_of(r.done) == "stop" && produced_of(r.done) == 4,
              "serve reports finish \"stop\" on model-aware EOS");
        std::fclose(p2.to_engine);
        p2.to_engine = nullptr;
        std::unique_lock<std::mutex> lk(mu2);
        cv2.wait_for(lk, std::chrono::seconds(10), [&] { return done2; });
        check(done2 && rc2 == 0, "eos serve ends cleanly at EOF");
    }
    {
        // Explicit ServeOpts::eos_ids overrides backend default_eos_ids
        ScriptBackend eos_backend(0, {9});
        ServeOpts opts;
        opts.eos_ids = {5};
        Protocol p3;
        std::mutex mu3;
        std::condition_variable cv3;
        bool done3 = false;
        int rc3 = -1;
        std::thread([&] {
            rc3 = run_serve(eos_backend, opts);
            std::lock_guard<std::mutex> lk(mu3);
            done3 = true;
            cv3.notify_one();
        }).detach();
        std::string ready3 = p3.read();
        while (ready3.rfind("INFO", 0) == 0) ready3 = p3.read();
        check(ready3.rfind("READY ", 0) == 0, "explicit eos serve reports READY");
        p3.send("GEN 10 1,2");
        const Reply r = read_reply(p3);
        check(r.tokens.size() == 3 && r.tokens.back() == 5,
              "explicit --eos-ids 5 overrides default_eos_ids and stops at 5 (3,4,5)");
        check(finish_of(r.done) == "stop", "explicit --eos-ids reports finish \"stop\"");
        std::fclose(p3.to_engine);
        p3.to_engine = nullptr;
        std::unique_lock<std::mutex> lk(mu3);
        cv3.wait_for(lk, std::chrono::seconds(10), [&] { return done3; });
        check(done3 && rc3 == 0, "explicit eos serve ends cleanly at EOF");
    }

    std::fprintf(stderr, "runtime serve two turns: %d checks passed\n", checks);
    return 0;
}
