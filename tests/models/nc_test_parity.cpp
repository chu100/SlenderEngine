// tests/models/nc_test_parity.cpp - standalone NemoChonk Phase 2a parity driver.
//
// Opens a native NemoChonk checkpoint directory through the same `nemochonk_open` factory the engine uses, runs a
// token-by-token prefill followed by greedy decode (one token per Session::step), and optionally writes the FP32
// logits rows plus summary.txt for the PyTorch oracle comparison.  It links only slender_nemochonk + slender_runtime.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "slender/models/nemochonk.hpp"

namespace {

struct Sink final : slender::runtime::ChunkSink {
    bool on_chunk(int64_t) override { return true; }
};

bool parse_id_list(const std::string& text, std::vector<int32_t>& out) {
    out.clear();
    std::string cur;
    auto flush = [&]() -> bool {
        if (cur.empty()) return true;
        char* end = nullptr;
        const long v = std::strtol(cur.c_str(), &end, 10);
        if (end == cur.c_str() || *end != '\0' || v < 0 || v > 2147483647L) return false;
        out.push_back((int32_t) v);
        cur.clear();
        return true;
    };
    for (char c : text) {
        if (c == ',' || c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!flush()) return false;
        } else {
            cur.push_back(c);
        }
    }
    return flush() && !out.empty();
}

bool write_logits(const std::string& path, const float* data, size_t count) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const size_t wrote = std::fwrite(data, sizeof(float), count, f);
    std::fclose(f);
    return wrote == count;
}

// Flags that take a following value; used only to tell "missing value" apart from a genuinely unknown argument.
bool is_value_flag(const char* a) {
    static const char* const kFlags[] = {"--model", "--native", "-m",   "--tokens", "--decode", "--out",
                                         "--max-context", "--ctx", "--ssd", "--bank", "--ssd2", "--bank2",
                                         "--ram-cache-gib", "--ram", "--vram-slots"};
    for (const char* f : kFlags) {
        if (std::strcmp(a, f) == 0) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    std::string tokens_text;
    std::string out_dir;
    // NemoChonk backend options accepted here and forwarded verbatim to nemochonk_open (the engine validates the
    // values and applies the flag-over-env-over-auto precedence).  Values are kept as strings so an invalid --ram or
    // --vram-slots reaches the backend's own parser and error message instead of being re-parsed here.
    std::string bank_path;
    std::string bank2_path;
    std::string ram_cache_gib;
    std::string vram_slots;
    int host_embed = -1;   // -1: not given; 0: --no-host-embed; 1: --host-embed
    bool have_bank = false;
    bool have_bank2 = false;
    bool have_ram = false;
    bool have_vram_slots = false;
    int decode = 4;
    int max_context = 0;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&](const char* flag) -> const char* {
            if (std::strcmp(a, flag) == 0 && i + 1 < argc) return argv[++i];
            return nullptr;
        };
        if (const char* v = next("--model")) {
            model = v;
        } else if (const char* v = next("--native")) {
            model = v;
        } else if (const char* v = next("-m")) {
            model = v;
        } else if (const char* v = next("--tokens")) {
            tokens_text = v;
        } else if (const char* v = next("--decode")) {
            decode = std::atoi(v);
        } else if (const char* v = next("--out")) {
            out_dir = v;
        } else if (const char* v = next("--max-context")) {
            max_context = std::atoi(v);
        } else if (const char* v = next("--ctx")) {
            max_context = std::atoi(v);
        } else if (const char* v = next("--ssd")) {
            bank_path = v;
            have_bank = true;
        } else if (const char* v = next("--bank")) {
            bank_path = v;
            have_bank = true;
        } else if (const char* v = next("--ssd2")) {
            bank2_path = v;
            have_bank2 = true;
        } else if (const char* v = next("--bank2")) {
            bank2_path = v;
            have_bank2 = true;
        } else if (const char* v = next("--ram-cache-gib")) {
            ram_cache_gib = v;
            have_ram = true;
        } else if (const char* v = next("--ram")) {
            ram_cache_gib = v;
            have_ram = true;
        } else if (const char* v = next("--vram-slots")) {
            vram_slots = v;
            have_vram_slots = true;
        } else if (std::strcmp(a, "--host-embed") == 0) {
            host_embed = 1;
        } else if (std::strcmp(a, "--no-host-embed") == 0) {
            host_embed = 0;
        } else if (is_value_flag(a)) {
            std::fprintf(stderr, "nc_test_parity: %s requires a value\n", a);
            return 2;
        } else {
            std::fprintf(stderr, "nc_test_parity: unknown argument %s\n", a);
            return 2;
        }
    }
    if (model.empty() || tokens_text.empty()) {
        std::fprintf(stderr,
                     "usage: nc_test_parity --model <dir> --tokens a,b,c,d [--decode N] [--out <dir>] [--max-context N]\n"
                     "                      [--ssd <bank>] [--ssd2 <bank2>] [--ram-cache-gib <GiB>]\n"
                     "                      [--host-embed|--no-host-embed] [--vram-slots <N>]\n"
                     "  --ssd/--bank            first expert bank (overrides SLENDER_NC_BANK; default <model_dir>/nc_experts.bank)\n"
                     "  --ssd2/--bank2          second drive, a full copy of the bank; odd expert ids read from it\n"
                     "                          (overrides SLENDER_NC_BANK2; default: single drive)\n"
                     "  --ram-cache-gib/--ram   pinned RAM cache budget in GiB; 0 = pure SSD streaming\n"
                     "                          (overrides SLENDER_NC_RAM_CACHE_GIB; default: auto from available host RAM)\n"
                     "  --host-embed/--no-host-embed  force the BF16 embedding into host RAM / VRAM (overrides\n"
                     "                          SLENDER_NC_HOST_EMBED and the free-VRAM auto rule)\n"
                     "  --vram-slots <N>        VRAM expert staging slots, 1..1024 (overrides SLENDER_NC_VRAM_SLOTS)\n");
        return 2;
    }
    std::vector<int32_t> prompt;
    if (!parse_id_list(tokens_text, prompt)) {
        std::fprintf(stderr, "nc_test_parity: bad --tokens list\n");
        return 2;
    }
    if (decode < 0) decode = 0;

    // Build the argv the backend factory reads.  The new NemoChonk flags are appended verbatim so the engine's
    // nc_parse_args performs all validation (missing path, negative/non-numeric RAM, bad vram slots) and applies the
    // CLI-over-env precedence.
    std::vector<std::string> args;
    args.emplace_back("nc_test_parity");
    args.emplace_back("--model");
    args.emplace_back(model);
    if (max_context > 0) {
        args.emplace_back("--ctx");
        args.emplace_back(std::to_string(max_context));
    }
    if (have_bank) {
        args.emplace_back("--ssd");
        args.emplace_back(bank_path);
    }
    if (have_bank2) {
        args.emplace_back("--ssd2");
        args.emplace_back(bank2_path);
    }
    if (have_ram) {
        args.emplace_back("--ram-cache-gib");
        args.emplace_back(ram_cache_gib);
    }
    if (host_embed >= 0) args.emplace_back(host_embed != 0 ? "--host-embed" : "--no-host-embed");
    if (have_vram_slots) {
        args.emplace_back("--vram-slots");
        args.emplace_back(vram_slots);
    }
    std::vector<char*> argv_ptrs;
    for (auto& s : args) argv_ptrs.push_back(s.data());
    slender::runtime::OpenRequest req{(int) argv_ptrs.size(), argv_ptrs.data()};
    std::string err;
    std::unique_ptr<slender::runtime::ModelBackend> backend = slender::models::nemochonk_open(req, err);
    if (!backend) {
        std::fprintf(stderr, "nc_test_parity: open failed: %s\n", err.c_str());
        return 1;
    }
    slender::runtime::Session* session = backend->session(0);
    if (session == nullptr) {
        std::fprintf(stderr, "nc_test_parity: backend has no session\n");
        return 1;
    }
    const int64_t vocab = backend->vocab();
    std::vector<float> logits((size_t) vocab);
    std::vector<int32_t> picks;
    std::ofstream summary;
    bool have_summary = false;
    if (!out_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            std::fprintf(stderr, "nc_test_parity: cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str());
            return 1;
        }
        summary.open(out_dir + "/summary.txt", std::ios::binary | std::ios::trunc);
        have_summary = (bool) summary;
        if (!have_summary) {
            std::fprintf(stderr, "nc_test_parity: cannot write %s/summary.txt\n", out_dir.c_str());
            return 1;
        }
    }
    Sink sink;
    int pos = 0;
    bool ok = true;
    const auto t_prefill0 = std::chrono::steady_clock::now();
    int32_t last_pick = 0;
    for (int32_t tok : prompt) {
        if (!session->prefill(&tok, 1, sink)) {
            std::fprintf(stderr, "nc_test_parity: prefill failed\n");
            ok = false;
            break;
        }
        if (!session->logits(0, logits.data(), vocab)) {
            std::fprintf(stderr, "nc_test_parity: logits read failed\n");
            ok = false;
            break;
        }
        last_pick = session->pick(0);
        picks.push_back(last_pick);
        if (have_summary) {
            summary << "pos " << pos << " input " << tok << " pick " << last_pick << "\n";
            char path[64];
            std::snprintf(path, sizeof(path), "/logits_%04d.f32", pos);
            if (!write_logits(out_dir + path, logits.data(), logits.size())) {
                std::fprintf(stderr, "nc_test_parity: logits file write failed\n");
                ok = false;
                break;
            }
        }
        ++pos;
    }
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill0).count();
    const auto t_decode0 = std::chrono::steady_clock::now();
    if (ok) {
        for (int step = 0; step < decode; ++step) {
            const slender::runtime::Row row{0, {last_pick, 0}, 1};
            if (!session->step(&row, 1)) {
                std::fprintf(stderr, "nc_test_parity: decode step failed\n");
                ok = false;
                break;
            }
            if (!session->logits(0, logits.data(), vocab)) {
                std::fprintf(stderr, "nc_test_parity: logits read failed\n");
                ok = false;
                break;
            }
            last_pick = session->pick(0);
            picks.push_back(last_pick);
            if (have_summary) {
                summary << "pos " << pos << " input " << row.tok[0] << " pick " << last_pick << "\n";
                char path[64];
                std::snprintf(path, sizeof(path), "/logits_%04d.f32", pos);
                if (!write_logits(out_dir + path, logits.data(), logits.size())) {
                    std::fprintf(stderr, "nc_test_parity: logits file write failed\n");
                    ok = false;
                    break;
                }
            }
            ++pos;
        }
    }
    const double decode_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
    if (have_summary) summary.close();
    if (!ok) return 1;

    std::printf("argmax:");
    for (int32_t p : picks) std::printf(" %d", p);
    std::printf("\n");
    std::printf("timing: prefill %zu tokens %.3f ms (%.3f ms/tok); decode %d steps %.3f ms (%.3f ms/step)\n",
                prompt.size(), prefill_ms, prompt.empty() ? 0.0 : prefill_ms / (double) prompt.size(), decode,
                decode_ms, decode > 0 ? decode_ms / (double) decode : 0.0);
    backend->report(stderr);
    return 0;
}
