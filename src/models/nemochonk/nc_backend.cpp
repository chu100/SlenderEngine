// src/models/nemochonk/nc_backend.cpp - ModelBackend/Session adapter over the NemoChonk Day-0 CUDA engine.
#include "slender/models/nemochonk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "nc_forward.hpp"

namespace slender::nemochonk {
namespace {

// Long flags accept both "--flag value" and "--flag=value"; short aliases only the space form.  Returns true when
// `arg` is `name` or `name=...`, with `inline_value` pointing at the text after '=' (nullptr for the space form).
bool split_flag(const char* arg, const char* name, const char*& inline_value) {
    const size_t n = std::strlen(name);
    if (std::strncmp(arg, name, n) != 0) return false;
    if (arg[n] == '\0') {
        inline_value = nullptr;
        return true;
    }
    if (arg[n] == '=') {
        inline_value = arg + n + 1;
        return true;
    }
    return false;
}

bool parse_context(const char* flag, const char* value, int& out, std::string& err) {
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || end == nullptr || *end != '\0' || parsed < 1 || parsed > 2147483647LL) {
        err = std::string("nemochonk: invalid ") + flag + " value '" + value + "' (expected a positive integer)";
        return false;
    }
    out = (int) parsed;
    return true;
}

bool parse_ram_gib(const char* flag, const char* value, double& out, std::string& err) {
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    // Reject non-numeric ("abc", "8GiB"), negative, NaN/Inf and overflow; 0 is valid and means pure SSD streaming.
    if (end == value || end == nullptr || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) {
        err = std::string("nemochonk: invalid ") + flag + " value '" + value +
              "' (expected a non-negative number of GiB; 0 = pure SSD streaming)";
        return false;
    }
    out = parsed;
    return true;
}

bool parse_vram_slots(const char* flag, const char* value, int& out, std::string& err) {
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (end == value || end == nullptr || *end != '\0' || parsed < 1 || parsed > 14336) {
        err = std::string("nemochonk: invalid ") + flag + " value '" + value + "' (expected an integer in 1..14336)";
        return false;
    }
    out = (int) parsed;
    return true;
}

}  // namespace

bool nc_parse_args(int argc, char** argv, NcOpenOptions& opts, std::string& err) {
    if (argv == nullptr || argc <= 1) return true;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (a == nullptr) continue;
        const char* inline_value = nullptr;
        // True when `a` is `name` or `name=...`; sets `inline_value` for the inline form.
        auto match = [&](const char* name) -> const char* {
            return split_flag(a, name, inline_value) ? name : nullptr;
        };
        // Consumes the value of the value-taking flag `name`: the inline text after '=', else the next argv token.
        // A missing, empty or "--flag"-shaped value is an error naming the flag that was used.
        auto take_value = [&](const char* name, const char* what, const char*& out) -> bool {
            if (inline_value != nullptr) {
                if (inline_value[0] == '\0') {
                    err = std::string("nemochonk: ") + name + " requires " + what;
                    return false;
                }
                out = inline_value;
                return true;
            }
            if (i + 1 >= argc || argv[i + 1] == nullptr || argv[i + 1][0] == '\0' ||
                (argv[i + 1][0] == '-' && argv[i + 1][1] == '-')) {
                err = std::string("nemochonk: ") + name + " requires " + what;
                return false;
            }
            out = argv[++i];
            return true;
        };

        // Boolean switches (no value).  "--host-embed=1" is rejected rather than silently ignored.
        if (match("--host-embed") != nullptr) {
            if (inline_value != nullptr) {
                err = "nemochonk: --host-embed does not take a value (use --host-embed or --no-host-embed)";
                return false;
            }
            opts.host_embed = 1;
            continue;
        }
        if (match("--no-host-embed") != nullptr) {
            if (inline_value != nullptr) {
                err = "nemochonk: --no-host-embed does not take a value (use --host-embed or --no-host-embed)";
                return false;
            }
            opts.host_embed = 0;
            continue;
        }

        const char* flag = nullptr;
        const char* value = nullptr;
        if ((flag = match("--model")) != nullptr || (flag = match("--native")) != nullptr ||
            (flag = match("-m")) != nullptr) {
            if (!take_value(flag, "a checkpoint directory", value)) return false;
            opts.model_dir = value;
        } else if ((flag = match("--ctx")) != nullptr || (flag = match("--max-context")) != nullptr ||
                   (flag = match("-c")) != nullptr) {
            if (!take_value(flag, "a positive integer", value)) return false;
            if (!parse_context(flag, value, opts.max_context, err)) return false;
        } else if ((flag = match("--bank")) != nullptr || (flag = match("--ssd")) != nullptr) {
            if (!take_value(flag, "a bank path", value)) return false;
            opts.bank_path = value;
        } else if ((flag = match("--bank2")) != nullptr || (flag = match("--ssd2")) != nullptr) {
            if (!take_value(flag, "a bank path", value)) return false;
            opts.bank_path2 = value;
        } else if ((flag = match("--ram-cache-gib")) != nullptr || (flag = match("--ram")) != nullptr) {
            if (!take_value(flag, "a non-negative number of GiB", value)) return false;
            if (!parse_ram_gib(flag, value, opts.ram_cache_gib, err)) return false;
        } else if ((flag = match("--vram-slots")) != nullptr) {
            if (!take_value(flag, "a positive integer", value)) return false;
            if (!parse_vram_slots(flag, value, opts.vram_slots, err)) return false;
        } else if ((flag = match("--vram-cache-gib")) != nullptr) {
            if (!take_value(flag, "a non-negative number of GiB", value)) return false;
            if (!parse_ram_gib(flag, value, opts.vram_cache_gib, err)) return false;
        } else if ((flag = match("--bank-layout")) != nullptr) {
            if (!take_value(flag, "raw or col4", value)) return false;
            if (std::strcmp(value, "raw") == 0) {
                opts.bank_layout = 0;
            } else if (std::strcmp(value, "col4") == 0) {
                opts.bank_layout = 1;
            } else {
                err = std::string("nemochonk: invalid --bank-layout value '") + value + "' (expected raw or col4)";
                return false;
            }
        }
        // Any other flag is ignored on purpose: the serve loop forwards many flags that are not NemoChonk options.
    }
    return true;
}

}  // namespace slender::nemochonk

namespace slender::models {
namespace {

using slender::nemochonk::NcEngine;
using slender::nemochonk::NcOpenOptions;

class NcSession final : public slender::runtime::Session {
public:
    explicit NcSession(NcEngine* engine) : engine_(engine) {}

    int slot() const override { return 0; }
    int64_t position() const override { return engine_ ? engine_->position() : 0; }
    int64_t capacity() const override { return engine_ ? engine_->capacity() : 0; }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        if (engine_ == nullptr) return false;
        std::string err;
        int64_t chunk_size = 32768;
        if (const char* cs_env = std::getenv("SLENDER_NC_PREFILL_CHUNK")) {
            const long v = std::strtol(cs_env, nullptr, 10);
            if (v >= 1 && v <= 32768) chunk_size = (int64_t) v;
        }
        for (int64_t off = 0; off < n; off += chunk_size) {
            const int take = (int) std::min<int64_t>(chunk_size, n - off);
            if (!engine_->forward_chunk(ids + off, take, err)) {
                std::fprintf(stderr, "nemochonk: prefill failed: %s\n", err.c_str());
                return false;
            }
            picks_.assign(1, engine_->last_argmax());
            if (!sink.on_chunk(engine_->position())) break;
        }
        return true;
    }

    bool step(const slender::runtime::Row* rows, int n_rows) override {
        if (engine_ == nullptr || rows == nullptr || n_rows <= 0) return false;
        std::string err;
        picks_.assign((size_t) n_rows, 0);
        for (int r = 0; r < n_rows; ++r) {
            if (rows[r].session != 0) {
                std::fprintf(stderr, "nemochonk: step row has an unknown session\n");
                return false;
            }
            const int nt = rows[r].n >= 1 ? std::min(rows[r].n, 2) : 1;
            for (int t = 0; t < nt; ++t) {
                if (!engine_->forward_token(rows[r].tok[t], err)) {
                    std::fprintf(stderr, "nemochonk: decode step failed: %s\n", err.c_str());
                    return false;
                }
            }
            picks_[(size_t) r] = engine_->last_argmax();
        }
        return true;
    }

    int32_t pick(int row) const override {
        if (row < 0 || (size_t) row >= picks_.size()) return 0;
        return picks_[(size_t) row];
    }

    bool logits(int row, float* dst, int64_t n) const override {
        if (engine_ == nullptr || dst == nullptr || row != 0) return false;
        const int vocab = engine_->vocab();
        const int64_t count = std::min<int64_t>(n, (int64_t) vocab);
        if (count <= 0) return false;
        const float* src = engine_->last_logits();
        if (src == nullptr) return false;
        std::memcpy(dst, src, (size_t) count * sizeof(float));
        return true;
    }

    void reset() override {
        if (engine_ != nullptr) {
            std::string err;
            if (!engine_->reset(err))
                std::fprintf(stderr, "nemochonk: reset failed: %s\n", err.c_str());
        }
        picks_.clear();
    }

private:
    NcEngine* engine_ = nullptr;
    std::vector<int32_t> picks_;
};

class NcBackend final : public slender::runtime::ModelBackend {
public:
    explicit NcBackend(std::unique_ptr<NcEngine> engine)
        : engine_(std::move(engine)), session_(engine_.get()) {}

    const slender::runtime::BackendInfo& info() const override {
        static const slender::runtime::BackendInfo kInfo{"nemochonk", "NemoChonk-Nano-95B-A7B-Preview"};
        return kInfo;
    }
    slender::runtime::BackendCaps caps() const override {
        slender::runtime::BackendCaps caps;
        caps.max_slots = 1;
        caps.batching = false;
        caps.speculative = false;
        caps.vision = false;
        caps.checkpoints = false;
        return caps;
    }
    int64_t vocab() const override { return engine_ ? engine_->vocab() : 0; }
    int slots() const override { return 1; }
    slender::runtime::Session* session(int slot) override { return slot == 0 ? &session_ : nullptr; }
    void reset_all() override { session_.reset(); }
    void sync() override {}
    std::vector<int32_t> default_eos_ids() const override { return {engine_ ? engine_->eos_id() : 2}; }
    void report(std::FILE* f) override {
        if (engine_ == nullptr || f == nullptr) return;
        std::fprintf(f,
                     "nemochonk: experts fetched %llu (vram hits %llu, ram hits %llu, nvme reads %llu), "
                     "ram slots %zu, vram slots %d, bf16_trunk=%d\n",
                     (unsigned long long) engine_->records_fetched(), (unsigned long long) engine_->vram_hits(),
                     (unsigned long long) engine_->ram_hits(), (unsigned long long) engine_->nvme_reads(),
                     engine_->ram_slots(), engine_->vram_slots(), engine_->bf16_trunk() ? 1 : 0);
    }
    void print_profile() override { report(stderr); }

private:
    std::unique_ptr<NcEngine> engine_;
    NcSession session_;
};

}  // namespace

std::unique_ptr<slender::runtime::ModelBackend> nemochonk_open(const slender::runtime::OpenRequest& req,
                                                             std::string& err) {
    // All CLI parsing (--model/--native/-m, --ctx/--max-context/-c, --ssd/--bank, --ssd2/--bank2,
    // --ram-cache-gib/--ram, --host-embed/--no-host-embed, --vram-slots) lives in nc_parse_args, which is CPU-only
    // and unit-tested directly.  Environment variables and OOM-safe auto defaults are resolved in NcEngine::open:
    // an explicit flag always wins over the matching SLENDER_NC_* variable, which always wins over the auto rule.
    NcOpenOptions opts;
    if (!slender::nemochonk::nc_parse_args(req.argc, req.argv, opts, err)) return nullptr;
    if (opts.model_dir.empty()) {
        err = "nemochonk: --model <checkpoint directory> is required";
        return nullptr;
    }
    std::unique_ptr<NcEngine> engine = NcEngine::open(opts, err);
    if (!engine) return nullptr;
    std::fprintf(stderr,
                 "nemochonk: opened %s (vocab %d, capacity %lld, bf16_trunk=%d, ram cache slots %zu, vram slots %d)\n",
                 opts.model_dir.c_str(), engine->vocab(), (long long) engine->capacity(),
                 engine->bf16_trunk() ? 1 : 0, engine->ram_slots(), engine->vram_slots());
    return std::make_unique<NcBackend>(std::move(engine));
}

}  // namespace slender::models
