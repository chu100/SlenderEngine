// src/models/nemochonk/nc_backend.cpp - Phase 1 ModelBackend/Session stub for NemoChonk.
#include "strata/models/nemochonk.hpp"

#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

#include "nc_config.hpp"

namespace strata::models {
namespace {

using strata::nemochonk::NemochonkConfig;

constexpr const char* kForwardNotImplemented = "nemochonk Phase 2 forward not yet implemented";

class NcSession final : public strata::runtime::Session {
public:
    int slot() const override { return 0; }
    int64_t position() const override { return 0; }
    bool prefill(const int32_t*, int64_t, strata::runtime::ChunkSink&) override {
        std::fprintf(stderr, "%s\n", kForwardNotImplemented);
        return false;
    }
    bool step(const strata::runtime::Row*, int) override {
        std::fprintf(stderr, "%s\n", kForwardNotImplemented);
        return false;
    }
    int32_t pick(int) const override { return 0; }
    bool logits(int, float*, int64_t) const override { return false; }
    void reset() override {}
};

class NcBackend final : public strata::runtime::ModelBackend {
public:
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
        return caps;
    }
    int64_t vocab() const override { return NemochonkConfig{}.vocab_size; }
    int slots() const override { return 1; }
    strata::runtime::Session* session(int slot) override { return slot == 0 ? &session_ : nullptr; }
    void reset_all() override { session_.reset(); }
    void sync() override {}
    std::vector<int32_t> default_eos_ids() const override { return {NemochonkConfig{}.eos_id}; }

private:
    NcSession session_;
};

}  // namespace

std::unique_ptr<strata::runtime::ModelBackend> nemochonk_open(const strata::runtime::OpenRequest&, std::string&) {
    return std::make_unique<NcBackend>();
}

}  // namespace strata::models
