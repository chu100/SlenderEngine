// src/models/nemochonk/nc_backend.cpp - ModelBackend/Session adapter over the NemoChonk Day-0 CUDA engine.
#include "strata/models/nemochonk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "nc_forward.hpp"

namespace strata::models {
namespace {

using strata::nemochonk::NcEngine;
using strata::nemochonk::NcOpenOptions;

class NcSession final : public strata::runtime::Session {
public:
    explicit NcSession(NcEngine* engine) : engine_(engine) {}

    int slot() const override { return 0; }
    int64_t position() const override { return engine_ ? engine_->position() : 0; }
    int64_t capacity() const override { return engine_ ? engine_->capacity() : 0; }

    bool prefill(const int32_t* ids, int64_t n, strata::runtime::ChunkSink& sink) override {
        if (engine_ == nullptr) return false;
        std::string err;
        for (int64_t i = 0; i < n; ++i) {
            if (!engine_->forward_token(ids[i], err)) {
                std::fprintf(stderr, "nemochonk: prefill failed: %s\n", err.c_str());
                return false;
            }
            picks_.assign(1, engine_->last_argmax());
            if (!sink.on_chunk(engine_->position())) break;
        }
        return true;
    }

    bool step(const strata::runtime::Row* rows, int n_rows) override {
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

class NcBackend final : public strata::runtime::ModelBackend {
public:
    explicit NcBackend(std::unique_ptr<NcEngine> engine)
        : engine_(std::move(engine)), session_(engine_.get()) {}

    const strata::runtime::BackendInfo& info() const override {
        static const strata::runtime::BackendInfo kInfo{"nemochonk", "NemoChonk-Nano-95B-A7B-Preview"};
        return kInfo;
    }
    strata::runtime::BackendCaps caps() const override {
        strata::runtime::BackendCaps caps;
        caps.max_slots = 1;
        caps.batching = false;
        caps.speculative = false;
        caps.vision = false;
        caps.checkpoints = false;
        return caps;
    }
    int64_t vocab() const override { return engine_ ? engine_->vocab() : 0; }
    int slots() const override { return 1; }
    strata::runtime::Session* session(int slot) override { return slot == 0 ? &session_ : nullptr; }
    void reset_all() override { session_.reset(); }
    void sync() override {}
    std::vector<int32_t> default_eos_ids() const override { return {engine_ ? engine_->eos_id() : 2}; }
    void report(std::FILE* f) override {
        if (engine_ == nullptr || f == nullptr) return;
        std::fprintf(f,
                     "nemochonk: experts fetched %llu (nvme reads %llu, ram hits %llu), ram slots %zu, vram slots %d, "
                     "bf16_trunk=%d\n",
                     (unsigned long long) engine_->records_fetched(), (unsigned long long) engine_->nvme_reads(),
                     (unsigned long long) engine_->ram_hits(), engine_->ram_slots(), engine_->vram_slots(),
                     engine_->bf16_trunk() ? 1 : 0);
    }
    void print_profile() override { report(stderr); }

private:
    std::unique_ptr<NcEngine> engine_;
    NcSession session_;
};

std::string find_model_arg(int argc, char** argv) {
    std::string model;
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) continue;
        if ((std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "--native") == 0 ||
             std::strcmp(argv[i], "-m") == 0) &&
            i + 1 < argc && argv[i + 1] != nullptr) {
            model = argv[i + 1];
            ++i;
        }
    }
    return model;
}

int find_ctx_arg(int argc, char** argv) {
    int ctx = 0;
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) continue;
        if ((std::strcmp(argv[i], "--ctx") == 0 || std::strcmp(argv[i], "--max-context") == 0 ||
             std::strcmp(argv[i], "-c") == 0) &&
            i + 1 < argc && argv[i + 1] != nullptr) {
            const char* v = argv[i + 1];
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            if (end != v && parsed > 0) ctx = (int) parsed;
            ++i;
        }
    }
    return ctx;
}

}  // namespace

std::unique_ptr<strata::runtime::ModelBackend> nemochonk_open(const strata::runtime::OpenRequest& req,
                                                             std::string& err) {
    NcOpenOptions opts;
    opts.model_dir = find_model_arg(req.argc, req.argv);
    opts.max_context = find_ctx_arg(req.argc, req.argv);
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

}  // namespace strata::models
