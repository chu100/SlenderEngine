// tests/core/expert_layout_test.cpp - native_experts.txt (v2/v3/v4) and the expert arena filled from GGUF shards,
// without a model or a GPU.
//
//   1. Copies of the real packs' native_experts.txt (tests/data/native_experts: Q2_0, IQ2_XS, IQ3_XXS, IQ3_S,
//      Coder IQ1_M, Swift IQ2_XS; v2 and v3 headers) parse to the layout the pre-v4 reader produced: the test
//      parses each line again with that reader's rules (one shard name for all three roles) and compares every
//      field, and the totals with the header's.
//   2. The v4 shard column `gate,up,down` (an empty field = the --native shard); v5, four names, two names and a
//      trailing column are refused.
//   3. check_experts_gguf + load_experts_gguf on a synthetic arena at the real dimensions 2560/640 with Unsloth's
//      format pairs (Q4_K/Q5_1, Q5_K/Q8_0): layer 1's gate/up in another file than its down.  Every byte of the
//      arena is compared with the source tensors.  Then the refusals: an offset that is not the tensor's, a
//      truncated file, a role named in the wrong file, a type or a shape the pack does not say, a missing file.
#include "gguf_fixture.hpp"

#include "slender/core/expert_source.hpp"
#include "slender/core/pinned.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "slender/platform/test_temp.hpp"

namespace fs = std::filesystem;
using slender::kernels::cpu::ExpertLayout;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = slender::test_util::unique_temp_path("slender-expert-layout-test");
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void write_text(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }

bool load(const fs::path& dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    err.clear();
    return slender::kernels::cpu::expert_layout_load(dir.string(), n_layers, n_expert, err);
}

// ---- 1. the real packs' files
void real_packs(const fs::path& data) {
    for (const char* pack : {"q2_0", "iq2_xs", "iq3_xxs", "iq3_s", "coder-iq1_m", "swift-iq2_xs"}) {
        TempDir d;
        fs::copy_file(data / (std::string(pack) + ".txt"), d.path / "native_experts.txt");
        std::string err;
        const bool ok = load(d.path, 48, 512, err);
        check(ok, std::string(pack) + ": loads" + (ok ? "" : ": " + err));
        if (!ok) continue;
        const ExpertLayout& L = slender::kernels::cpu::expert_layout();
        // the pre-v4 reader's rules, applied to the same text
        std::ifstream in(d.path / "native_experts.txt");
        std::string line;
        long long hdr_n = -1, hdr_total = -1;
        bool same = L.native && L.n_layers == 48 && L.gguf_off.size() == 3 * 48;
        uint64_t max_blob = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                if (line.find("(n_expert ") == std::string::npos) continue;
                std::istringstream h(line.substr(line.find("(n_expert ") + 10));
                char comma = 0;
                std::string word;
                h >> hdr_n >> comma >> word >> hdr_total;   // "(n_expert N, total T; ..."
                continue;
            }
            std::istringstream ss(line);
            long long l = 0, gt = 0, dt = 0;
            unsigned long long off = 0, blob = 0, o[3] = {0, 0, 0};
            std::string file;
            ss >> l >> gt >> dt >> off >> blob >> o[0] >> o[1] >> o[2];
            ss >> file;
            same = same && L.fmt[(size_t) l].gu_type == gt && L.fmt[(size_t) l].d_type == dt &&
                   L.offset[(size_t) l] == off && L.bytes[(size_t) l] == blob;
            for (int r = 0; r < 3; ++r) {
                same = same && L.gguf_off[(size_t) (3 * l + r)] == o[r];
                const std::string got = L.gguf_file.empty() ? std::string() : L.gguf_file[(size_t) (3 * l + r)];
                same = same && got == file;
            }
            if (blob > max_blob) max_blob = blob;
        }
        same = same && L.n_expert == hdr_n && (long long) L.total == hdr_total && L.max_blob == max_blob;
        check(same, std::string(pack) + ": every field as the pre-v4 reader, totals as the header (v" +
                        std::to_string(L.version) + ", n_expert " + std::to_string(L.n_expert) + ")");
    }
}

// ---- 2. the v4 column and the refusals
std::string manifest(int version, const std::string& col1, int64_t blob, int n_expert = 2) {
    std::string s = "# slender native experts v" + std::to_string(version) +
                    ": layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard | gate,up,down] "
                    "(n_expert " + std::to_string(n_expert) + ", total " + std::to_string(2 * blob * n_expert) + ")\n";
    s += "0 12 7 0 " + std::to_string(blob) + " 100 200 300\n";
    s += "1 12 7 " + std::to_string(blob * n_expert) + " " + std::to_string(blob) + " 400 500 600" +
         (col1.empty() ? "" : " " + col1) + "\n";
    return s;
}

void columns() {
    slender::kernels::cpu::NativeFmt f;
    std::string err;
    if (!slender::kernels::cpu::native_fmt(12, 7, 2560, 640, f, err)) {
        check(false, "Q4_K/Q5_1 native format: " + err);
        return;
    }
    const int64_t blob = (int64_t) f.bytes;
    TempDir d;
    write_text(d.path / "native_experts.txt", manifest(4, "B.gguf,B.gguf,", blob));
    bool ok = load(d.path, 2, 512, err);
    const ExpertLayout& L = slender::kernels::cpu::expert_layout();
    check(ok && L.version == 4 && L.gguf_file.size() == 6 && L.gguf_file[0].empty() && L.gguf_file[2].empty() &&
              L.gguf_file[3] == "B.gguf" && L.gguf_file[4] == "B.gguf" && L.gguf_file[5].empty() &&
              L.gguf_off[5] == 600,
          "v4: `B.gguf,B.gguf,` = gate and up in B.gguf, down in the --native shard" + (ok ? "" : ": " + err));
    write_text(d.path / "native_experts.txt", manifest(3, "A.gguf", blob));
    ok = load(d.path, 2, 512, err);
    check(ok && L.gguf_file[3] == "A.gguf" && L.gguf_file[4] == "A.gguf" && L.gguf_file[5] == "A.gguf",
          "v3: one name covers the three roles");
    write_text(d.path / "native_experts.txt", manifest(5, "", blob));
    ok = load(d.path, 2, 512, err);
    check(!ok && err.find("v5") != std::string::npos, "v5 is refused (\"" + err.substr(0, 40) + "...\")");
    write_text(d.path / "native_experts.txt", manifest(4, "a,b,c,d", blob));
    check(!load(d.path, 2, 512, err) && err.find("gate,up,down") != std::string::npos, "four names are refused");
    write_text(d.path / "native_experts.txt", manifest(4, "a,b", blob));
    check(!load(d.path, 2, 512, err), "two names are refused");
    write_text(d.path / "native_experts.txt", manifest(4, "a extra", blob));
    check(!load(d.path, 2, 512, err), "a column after the shard column is refused");
}

// ---- 3. the arena from synthetic shards
void arena() {
    using fixture::Tensor;
    constexpr int64_t H = 2560, FF = 640, NE = 2;
    const uint32_t Q4_K = 12, Q5_1 = 7, Q5_K = 13, Q8_0 = 8, Q3_K = 11, IQ3_S = 21;
    slender::kernels::cpu::NativeFmt f0, f1;
    std::string err;
    if (!slender::kernels::cpu::native_fmt(Q4_K, Q5_1, H, FF, f0, err) ||
        !slender::kernels::cpu::native_fmt(Q5_K, Q8_0, H, FF, f1, err)) {
        check(false, "Q4_K/Q5_1 and Q5_K/Q8_0 native formats: " + err);
        return;
    }
    TempDir d;
    const fs::path A = d.path / "M-00002-of-00003.gguf", B = d.path / "M-00003-of-00003.gguf";
    // A: layer 0 (all roles) and layer 1's down; B: layer 1's gate and up
    const std::vector<Tensor> ta = {{"blk.0.ffn_gate_exps.weight", {H, FF, NE}, Q4_K, 11},
                                    {"blk.0.ffn_up_exps.weight", {H, FF, NE}, Q4_K, 12},
                                    {"blk.0.ffn_down_exps.weight", {FF, H, NE}, Q5_1, 13},
                                    {"blk.1.ffn_down_exps.weight", {FF, H, NE}, Q8_0, 23}};
    const std::vector<Tensor> tb = {{"blk.1.ffn_gate_exps.weight", {H, FF, NE}, Q5_K, 21},
                                    {"blk.1.ffn_up_exps.weight", {H, FF, NE}, Q5_K, 22}};
    const auto wa = fixture::write(A, {}, ta);
    const auto wb = fixture::write(B, {}, tb);
    auto at = [](const fixture::Written& w, size_t i) { return std::to_string(w.data_start + w.offsets[i]); };
    const uint64_t total = (f0.bytes + f1.bytes) * NE;
    auto text = [&](const std::string& down1, const std::string& col1) {
        return "# slender native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
               "[shard | gate,up,down] (n_expert 2, total " + std::to_string(total) + ")\n" +
               "0 12 7 0 " + std::to_string(f0.bytes) + " " + at(wa, 0) + " " + at(wa, 1) + " " + at(wa, 2) + "\n" +
               "1 13 8 " + std::to_string(f0.bytes * NE) + " " + std::to_string(f1.bytes) + " " + at(wb, 0) + " " +
               at(wb, 1) + " " + down1 + " " + col1 + "\n";
    };
    const fs::path pack = d.path / "pack";
    fs::create_directories(pack);
    write_text(pack / "native_experts.txt", text(at(wa, 3), B.filename().string() + "," + B.filename().string() + ","));
    bool ok = load(pack, 2, 512, err);
    check(ok, "the v4 manifest of the split layer loads" + (ok ? "" : ": " + err));
    if (!ok) return;
    const ExpertLayout& L = slender::kernels::cpu::expert_layout();
    ok = slender::core::check_experts_gguf(A.string(), L, err);
    check(ok, "check_experts_gguf: every span is its tensor" + (ok ? "" : ": " + err));
    std::vector<uint8_t> dst((size_t) L.total, 0xEE);
    const slender::core::LoadStats st = slender::core::load_experts_gguf(A.string(), dst.data(), L, 3);
    check(st.ok && st.bytes == L.total && L.total == total, "load_experts_gguf reads the whole arena (" +
                                                                 std::to_string(L.total) + " B)");
    // every byte: expert e's slice of role r comes from byte e * per[r] of that role's tensor
    bool exact = true;
    for (int64_t l = 0; l < 2 && exact; ++l) {
        const auto& fm = L.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.up_off, fm.bytes - fm.down_off};
        const uint64_t off[3] = {0, fm.up_off, fm.down_off};
        const uint8_t seed[2][3] = {{11, 12, 13}, {21, 22, 23}};
        for (int64_t e = 0; e < NE && exact; ++e)
            for (int r = 0; r < 3 && exact; ++r) {
                const uint8_t* got = dst.data() + L.blob_offset(l, e) + off[r];
                for (uint64_t j = 0; j < per[r]; ++j)
                    if (got[j] != fixture::pattern(seed[l][r], (uint64_t) e * per[r] + j)) { exact = false; break; }
            }
    }
    check(exact, "every blob is [gate | up | down] of its expert, layer 1 from both files");

    {   // CS-T: the same blobs from FileExpertSource reading the shards in place (no experts.bin in the pack)
        slender::core::FileExpertSource fs;
        fs.set_gguf(A.string());
        std::string e1;
        const bool opened = fs.open(pack.string(), 2, NE, e1);
        check(opened && fs.gguf_mode(), "FileExpertSource opens the GGUF in place" + (opened ? "" : ": " + e1));
        if (opened) {
            bool same = true, copies = true, transient = true;
            std::vector<uint8_t> buf((size_t) std::max(f0.bytes, f1.bytes));
            for (int64_t l = 0; l < 2; ++l)
                for (int64_t e = 0; e < NE; ++e) {
                    fs.begin_layer(l, nullptr, 0);
                    const uint8_t* b = fs.blob(l, e);
                    const size_t n = (size_t) L.blob_bytes(l);
                    same = same && b != nullptr && std::memcmp(b, dst.data() + L.blob_offset(l, e), n) == 0;
                    copies = copies && fs.copy_blob(l, e, buf.data()) &&
                             std::memcmp(buf.data(), dst.data() + L.blob_offset(l, e), n) == 0;
                    const uint64_t released = fs.release(l, e);
#if defined(_WIN32)
                    const char* setting = std::getenv("SLENDER_FILE_RELEASE");
                    const bool enabled = setting != nullptr && std::strcmp(setting, "1") == 0;
                    check(enabled ? released > 0 : released == 0, "GGUF mapped release honors its opt-in switch");
#else
                    check(released == 0, "GGUF mapped release remains unchanged outside Windows");
#endif
                    copies = copies && fs.copy_blob(l, e, buf.data()) &&
                             std::memcmp(buf.data(), dst.data() + L.blob_offset(l, e), n) == 0;
                    transient = transient && fs.transient(l, e);
                }
            check(same && copies && transient, "blob() and copy_blob() equal the loaded arena byte for byte (transient)");
            // a blob asked again in the same layer is the same buffer; its bytes hold through two more layers
            fs.begin_layer(0, nullptr, 0);
            const uint8_t* p = fs.blob(0, 1);
            const uint8_t* q = fs.blob(0, 1);
            fs.begin_layer(1, nullptr, 0);
            (void) fs.blob(1, 0);
            (void) fs.blob(1, 1);
            fs.begin_layer(0, nullptr, 0);
            (void) fs.blob(0, 0);
            check(p == q && std::memcmp(p, dst.data() + L.blob_offset(0, 1), (size_t) L.blob_bytes(0)) == 0,
                  "an assembled blob stays put while it is in use");
            check(fs.file_read_bytes() > 0, "the file tier counts its bytes (" + std::to_string(fs.file_read_bytes()) + ")");
            // prefetch: a layer's experts fetched together on several threads, then the same bytes from blob()
            bool pre = true;
            for (int round = 0; round < 3; ++round)
                for (int64_t l = 0; l < 2; ++l) {
                    fs.begin_layer(l, nullptr, 0);
                    fs.begin_layer(l == 0 ? 1 : 0, nullptr, 0);   // age the buffers so the prefetch refills them
                    fs.begin_layer(l, nullptr, 0);
                    const int64_t both[2] = {1, 0};
                    fs.set_fetch_threads(2);
                    fs.prefetch(l, both, 2);
                    for (int64_t e = 0; e < NE; ++e) {
                        const uint8_t* b = fs.blob(l, e);
                        pre = pre && b != nullptr &&
                              std::memcmp(b, dst.data() + L.blob_offset(l, e), (size_t) L.blob_bytes(l)) == 0;
                    }
                }
            check(pre && fs.file_blob_bytes() > 0 && fs.file_ms() >= 0.0,
                  "prefetch on 2 threads, then blob(): the same bytes");
        }
        fs.close();
        // with experts.bin present, the pack's file is mapped as before, whatever set_gguf says
        {
            std::ofstream eb(pack / "experts.bin", std::ios::binary);
            eb.write((const char*) dst.data(), (std::streamsize) dst.size());
        }
        slender::core::FileExpertSource fb;
        fb.set_gguf(A.string());
        std::string e2;
        const bool ob = fb.open(pack.string(), 2, NE, e2);
        const uint8_t* b11 = ob ? fb.blob(1, 1) : nullptr;
        check(ob && !fb.gguf_mode() && !fb.transient(1, 1) && b11 != nullptr &&
                  std::memcmp(b11, dst.data() + L.blob_offset(1, 1), (size_t) L.blob_bytes(1)) == 0,
              "with experts.bin the mapped file is used (unchanged behaviour)");
        fb.close();
        fs::remove(pack / "experts.bin");
    }

    auto refused = [&](const std::string& what, const std::string& needle) {
        std::string e2;
        const bool bad = load(pack, 2, 512, e2) && !slender::core::check_experts_gguf(A.string(),
                                                                                    slender::kernels::cpu::expert_layout(), e2);
        check(bad && e2.find(needle) != std::string::npos, what + " (\"..." + needle + "...\")");
    };
    const std::string both = B.filename().string() + "," + B.filename().string() + ",";
    write_text(pack / "native_experts.txt", text(std::to_string(std::stoull(at(wa, 3)) + 32), both));
    refused("an offset that is not the tensor's is refused", "starts at byte");
    write_text(pack / "native_experts.txt", text(at(wa, 3), ""));
    refused("layer 1's gate named in the file that does not hold it is refused", "is not in it");
    write_text(pack / "native_experts.txt", text(at(wa, 3), both + ",x"));
    std::string e3;
    check(!load(pack, 2, 512, e3), "a malformed column is refused at load");
    write_text(pack / "native_experts.txt", text(at(wa, 3), "missing.gguf,missing.gguf,"));
    refused("a shard that is not there is refused", "cannot open");
    fixture::write(B, {}, tb, /*cut=*/100);
    write_text(pack / "native_experts.txt", text(at(wa, 3), both));
    refused("a truncated shard is refused before anything is read", "past the end");

    // a type and a shape the pack does not say: Q3_K and IQ3_S are both 110 B per 256, so only the type differs
    TempDir d2;
    const fs::path C = d2.path / "C.gguf";
    const auto wc = fixture::write(C, {}, {{"blk.0.ffn_gate_exps.weight", {H, FF, NE}, IQ3_S, 31},
                                           {"blk.0.ffn_up_exps.weight", {H, FF, NE}, Q3_K, 32},
                                           {"blk.0.ffn_down_exps.weight", {FF, H, NE + 1}, Q5_1, 33}});
    slender::kernels::cpu::NativeFmt f2;
    if (!slender::kernels::cpu::native_fmt(Q3_K, Q5_1, H, FF, f2, err)) {
        check(false, "Q3_K/Q5_1 native format: " + err);
        return;
    }
    fs::create_directories(d2.path / "pack");
    write_text(d2.path / "pack" / "native_experts.txt",
               "# slender native experts v3: (n_expert 2, total " + std::to_string(f2.bytes * NE) + ")\n0 11 7 0 " +
                   std::to_string(f2.bytes) + " " + std::to_string(wc.data_start + wc.offsets[0]) + " " +
                   std::to_string(wc.data_start + wc.offsets[1]) + " " + std::to_string(wc.data_start + wc.offsets[2]) + "\n");
    ok = load(d2.path / "pack", 1, 512, err) && !slender::core::check_experts_gguf(C.string(),
                                                                                  slender::kernels::cpu::expert_layout(), err);
    check(ok && err.find("is IQ3_S") != std::string::npos, "a gate of another type than the pack's is refused");
    // the same bytes with the pack's types, but a down tensor of three experts where the pack says two
    fixture::write(C, {}, {{"blk.0.ffn_gate_exps.weight", {H, FF, NE}, Q3_K, 31},
                           {"blk.0.ffn_up_exps.weight", {H, FF, NE}, Q3_K, 32},
                           {"blk.0.ffn_down_exps.weight", {FF, H, NE + 1}, Q5_1, 33}});
    ok = load(d2.path / "pack", 1, 512, err) && !slender::core::check_experts_gguf(C.string(),
                                                                                  slender::kernels::cpu::expert_layout(), err);
    check(ok && err.find("is not [640, 2560, 2]") != std::string::npos, "a down tensor of another shape is refused");
}

// ---- 4. mixed gate_type != up_type layers (llama.cpp Q4_K_M / Q5_K_M / Q6_K / IQ3_M)
void mixed_gate_up() {
    using fixture::Tensor;
    constexpr int64_t H = 2048, FF = 512, NE = 2;
    const uint32_t Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ3_S = 21;
    slender::kernels::cpu::NativeFmt f0, f1, f2, f3;
    std::string err;
    if (!slender::kernels::cpu::native_fmt(Q4_K, Q6_K, Q4_K, H, FF, f0, err) ||
        !slender::kernels::cpu::native_fmt(Q5_K, Q8_0, Q5_K, H, FF, f1, err) ||
        !slender::kernels::cpu::native_fmt(Q6_K, Q8_0, Q8_0, H, FF, f2, err) ||
        !slender::kernels::cpu::native_fmt(IQ3_S, Q5_K, Q4_K, H, FF, f3, err)) {
        check(false, "mixed gate/up native_fmt failed: " + err);
        return;
    }
    check(f0.mixed_gu() && f0.up_act_off == 0 && f0.down_off == f0.up_off + f0.up_row * (size_t) FF,
          "mixed Q4_K/Q6_K: shares Q8_K activation buffer and exact down_off");
    check(f1.mixed_gu() && f1.up_act_off > 0 && f1.up_act_off + f1.up_act_bytes <= slender::kernels::cpu::kNativeActBytes,
          "mixed Q5_K/Q8_0: dual activation buffer (Q8_K + Q8_0) fits in kNativeActBytes");
    check(f2.mixed_gu() && f2.up_act_off > 0 && f3.mixed_gu() && f3.up_act_off == 0,
          "mixed Q6_K/Q8_0 (dual act) and IQ3_S/Q5_K (shared Q8_K act) geometry");

    TempDir d;
    const fs::path G = d.path / "mixed.gguf";
    const std::vector<Tensor> ts = {
        {"blk.0.ffn_gate_exps.weight", {H, FF, NE}, Q4_K, 41},
        {"blk.0.ffn_up_exps.weight",   {H, FF, NE}, Q6_K, 42},
        {"blk.0.ffn_down_exps.weight", {FF, H, NE}, Q4_K, 43},
        {"blk.1.ffn_gate_exps.weight", {H, FF, NE}, Q5_K, 51},
        {"blk.1.ffn_up_exps.weight",   {H, FF, NE}, Q8_0, 52},
        {"blk.1.ffn_down_exps.weight", {FF, H, NE}, Q5_K, 53},
        {"blk.2.ffn_gate_exps.weight", {H, FF, NE}, Q6_K, 61},
        {"blk.2.ffn_up_exps.weight",   {H, FF, NE}, Q8_0, 62},
        {"blk.2.ffn_down_exps.weight", {FF, H, NE}, Q8_0, 63},
        {"blk.3.ffn_gate_exps.weight", {H, FF, NE}, IQ3_S, 71},
        {"blk.3.ffn_up_exps.weight",   {H, FF, NE}, Q5_K, 72},
        {"blk.3.ffn_down_exps.weight", {FF, H, NE}, Q4_K, 73},
    };
    const auto wg = fixture::write(G, {}, ts);
    auto at = [&](size_t i) { return std::to_string(wg.data_start + wg.offsets[i]); };
    const uint64_t o0 = 0;
    const uint64_t o1 = o0 + f0.bytes * NE;
    const uint64_t o2 = o1 + f1.bytes * NE;
    const uint64_t o3 = o2 + f2.bytes * NE;
    const uint64_t total = o3 + f3.bytes * NE;
    const std::string manifest_text =
        "# slender native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
        "(n_expert 2, total " + std::to_string(total) + ")\n"
        "0 12,14 12 " + std::to_string(o0) + " " + std::to_string(f0.bytes) + " " + at(0) + " " + at(1) + " " + at(2) + "\n"
        "1 13,8 13 "  + std::to_string(o1) + " " + std::to_string(f1.bytes) + " " + at(3) + " " + at(4) + " " + at(5) + "\n"
        "2 14,8 8 "   + std::to_string(o2) + " " + std::to_string(f2.bytes) + " " + at(6) + " " + at(7) + " " + at(8) + "\n"
        "3 21,13 12 " + std::to_string(o3) + " " + std::to_string(f3.bytes) + " " + at(9) + " " + at(10) + " " + at(11) + "\n";
    const fs::path pack = d.path / "pack";
    fs::create_directories(pack);
    write_text(pack / "native_experts.txt", manifest_text);

    bool ok = slender::kernels::cpu::expert_layout_load(pack.string(), 4, 512, err, H, FF);
    check(ok, "mixed gate,up native_experts.txt loads" + (ok ? "" : ": " + err));
    if (!ok) return;
    const ExpertLayout& L = slender::kernels::cpu::expert_layout();
    check(L.fmt[0].gu_type == 12 && L.fmt[0].up_type == 14 && L.fmt[1].gu_type == 13 && L.fmt[1].up_type == 8 &&
              L.fmt[2].gu_type == 14 && L.fmt[2].up_type == 8 && L.fmt[3].gu_type == 21 && L.fmt[3].up_type == 13,
          "parsed mixed gate/up types match manifest");
    ok = slender::core::check_experts_gguf(G.string(), L, err);
    check(ok, "check_experts_gguf accepts mixed gate/up GGUF" + (ok ? "" : ": " + err));

    std::vector<uint8_t> dst((size_t) L.total, 0xCC);
    const slender::core::LoadStats st = slender::core::load_experts_gguf(G.string(), dst.data(), L, 2);
    check(st.ok && st.bytes == L.total && L.total == total, "load_experts_gguf reads mixed gate/up arena");

    bool exact = true;
    const uint8_t seeds[4][3] = {{41, 42, 43}, {51, 52, 53}, {61, 62, 63}, {71, 72, 73}};
    for (int64_t l = 0; l < 4 && exact; ++l) {
        const auto& fm = L.fmt[(size_t) l];
        const uint64_t per[3] = {fm.up_off, fm.down_off - fm.up_off, fm.bytes - fm.down_off};
        const uint64_t off[3] = {0, fm.up_off, fm.down_off};
        for (int64_t e = 0; e < NE && exact; ++e)
            for (int r = 0; r < 3 && exact; ++r) {
                const uint8_t* got = dst.data() + L.blob_offset(l, e) + off[r];
                for (uint64_t j = 0; j < per[r]; ++j)
                    if (got[j] != fixture::pattern(seeds[l][r], (uint64_t) e * per[r] + j)) { exact = false; break; }
            }
    }
    check(exact, "every mixed blob byte is [gate | up | down] verbatim from GGUF");

    slender::core::FileExpertSource fsrc;
    fsrc.set_gguf(G.string());
    std::string ferr;
    const bool opened = fsrc.open(pack.string(), 4, NE, ferr);
    check(opened && fsrc.gguf_mode(), "FileExpertSource opens mixed gate/up GGUF in place" + (opened ? "" : ": " + ferr));
    if (opened) {
        bool same = true;
        std::vector<uint8_t> cbuf((size_t) L.max_blob);
        for (int64_t l = 0; l < 4; ++l) {
            fsrc.begin_layer(l, nullptr, 0);
            for (int64_t e = 0; e < NE; ++e) {
                const uint8_t* b = fsrc.blob(l, e);
                const size_t nb = (size_t) L.blob_bytes(l);
                same = same && b != nullptr && std::memcmp(b, dst.data() + L.blob_offset(l, e), nb) == 0 &&
                       fsrc.copy_blob(l, e, cbuf.data()) &&
                       std::memcmp(cbuf.data(), dst.data() + L.blob_offset(l, e), nb) == 0;
            }
        }
        check(same, "FileExpertSource blob() and copy_blob() match mixed gate/up arena byte-for-byte");
    }

    // Malformed gate,up tokens must be refused.
    for (const char* bad_tok : {"12,14,8", "12,", ",14", "12,abc"}) {
        TempDir dbad;
        write_text(dbad.path / "native_experts.txt",
                   "# slender native experts v3: (n_expert 2, total " + std::to_string(f0.bytes * NE) + ")\n0 " +
                   std::string(bad_tok) + " 12 0 " + std::to_string(f0.bytes) + " 0 0 0\n");
        std::string berr;
        check(!slender::kernels::cpu::expert_layout_load(dbad.path.string(), 1, 512, berr, H, FF),
              std::string("malformed gu_type token '") + bad_tok + "' is refused");
    }
}

void mixed_per_expert_v6_v7() {
    using slender::kernels::cpu::NativeFmt;
    using slender::kernels::cpu::native_fmt;
    constexpr int64_t N_E = 2048, N_FF = 512, NL = 2, NE_T = 6;
    std::string err;
    NativeFmt f_hot, f_warm, f_cold;
    check(native_fmt(13, 13, 13, N_E, N_FF, f_hot, err), "native_fmt Q5_K/Q5_K: " + err);
    check(native_fmt(23, 23, 23, N_E, N_FF, f_warm, err), "native_fmt IQ4_XS/IQ4_XS: " + err);
    check(native_fmt(21, 21, 21, N_E, N_FF, f_cold, err), "native_fmt IQ3_S/IQ3_S: " + err);

    // ---- v6 (2-tier: Q5_K hot + IQ3_S cold) ----
    {
        TempDir d6;
        // Layer 0: [0, 1, 0, 1, 0, 1], Layer 1: [1, 1, 0, 0, 1, 0]
        const std::vector<uint8_t> cls6 = {0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0};
        const uint64_t l0_bytes = 3 * f_hot.bytes + 3 * f_cold.bytes;
        const uint64_t l1_bytes = 3 * f_hot.bytes + 3 * f_cold.bytes;
        std::ostringstream txt;
        txt << "# slender native experts v6: layer gu_type d_type offset blob_bytes cold_gu_type cold_d_type cold_blob_bytes "
            << "(n_expert " << NE_T << ", total " << (l0_bytes + l1_bytes) << ")\n";
        txt << "0 13 13 0 " << f_hot.bytes << " 21 21 " << f_cold.bytes << "\n";
        txt << "1 13 13 " << l0_bytes << " " << f_hot.bytes << " 21 21 " << f_cold.bytes << "\n";
        write_text(d6.path / "native_experts.txt", txt.str());
        {
            std::ofstream qf(d6.path / "expert_quants.bin", std::ios::binary);
            qf.write(reinterpret_cast<const char*>(cls6.data()), (std::streamsize) cls6.size());
        }
        check(slender::kernels::cpu::expert_layout_load(d6.path.string(), NL, NE_T, err, N_E, N_FF),
              "v6 2-tier manifest loads: " + err);
        const ExpertLayout& L = slender::kernels::cpu::expert_layout();
        check(L.version == 6 && L.mixed_experts && L.has_cold(0) && L.num_tiers(0) == 2 && L.num_tiers(1) == 2,
              "v6 layout reports mixed_experts=true, num_tiers=2");
        check(L.blob_bytes(0) == f_hot.bytes && L.max_blob == f_hot.bytes,
              "v6 per-layer slot size is max(hot, cold)");
        check(L.blob_bytes(0, 0) == f_hot.bytes && L.blob_bytes(0, 1) == f_cold.bytes,
              "v6 exact per-expert blob_bytes(l, e)");
        check(L.blob_offset(0, 2) == f_hot.bytes + f_cold.bytes &&
              L.blob_offset(1, 0) == l0_bytes && L.total == l0_bytes + l1_bytes,
              "v6 exact per-expert offsets and total");
    }

    // ---- v7 (3-tier: Q5_K hot + IQ4_XS warm + IQ3_S cold) ----
    {
        TempDir d7;
        const std::vector<uint8_t> cls7 = {0, 1, 2, 0, 1, 2, 2, 1, 0, 2, 1, 0};
        const uint64_t l0_bytes = 2 * f_hot.bytes + 2 * f_warm.bytes + 2 * f_cold.bytes;
        const uint64_t l1_bytes = 2 * f_hot.bytes + 2 * f_warm.bytes + 2 * f_cold.bytes;
        std::ostringstream txt;
        txt << "# slender native experts v7: layer gu_type d_type offset blob_bytes "
            << "warm_gu_type warm_d_type warm_blob_bytes cold_gu_type cold_d_type cold_blob_bytes "
            << "(n_expert " << NE_T << ", total " << (l0_bytes + l1_bytes) << ")\n";
        txt << "0 13 13 0 " << f_hot.bytes << " 23 23 " << f_warm.bytes << " 21 21 " << f_cold.bytes << "\n";
        txt << "1 13 13 " << l0_bytes << " " << f_hot.bytes << " 23 23 " << f_warm.bytes << " 21 21 " << f_cold.bytes << "\n";
        write_text(d7.path / "native_experts.txt", txt.str());
        {
            std::ofstream qf(d7.path / "expert_quants.bin", std::ios::binary);
            qf.write(reinterpret_cast<const char*>(cls7.data()), (std::streamsize) cls7.size());
        }
        check(slender::kernels::cpu::expert_layout_load(d7.path.string(), NL, NE_T, err, N_E, N_FF),
              "v7 3-tier manifest loads: " + err);
        const ExpertLayout& L = slender::kernels::cpu::expert_layout();
        check(L.version == 7 && L.mixed_experts && L.has_cold(0) && L.num_tiers(0) == 3 && L.num_tiers(1) == 3,
              "v7 layout reports mixed_experts=true, num_tiers=3");
        check(L.blob_bytes(0) == f_hot.bytes && L.max_blob == f_hot.bytes,
              "v7 per-layer slot size is max(hot, warm, cold)");
        check(L.expert_tier(0, 0) == 0 && L.expert_tier(0, 1) == 1 && L.expert_tier(0, 2) == 2 &&
              L.blob_bytes(0, 0) == f_hot.bytes && L.blob_bytes(0, 1) == f_warm.bytes && L.blob_bytes(0, 2) == f_cold.bytes,
              "v7 exact per-expert tier IDs and blob_bytes(l, e)");
        check(L.tier_format(0, 0).gu_type == 13 && L.tier_format(0, 1).gu_type == 23 && L.tier_format(0, 2).gu_type == 21,
              "v7 tier_format returns Q5_K / IQ4_XS / IQ3_S");
        check(L.blob_offset(0, 1) == f_hot.bytes &&
              L.blob_offset(0, 2) == f_hot.bytes + f_warm.bytes &&
              L.blob_offset(1, 0) == l0_bytes && L.total == l0_bytes + l1_bytes,
              "v7 exact per-expert offsets and total");

        // Invalid class 3 must be refused
        std::vector<uint8_t> bad_cls = cls7;
        bad_cls[3] = 3;
        {
            std::ofstream qf(d7.path / "expert_quants.bin", std::ios::binary | std::ios::trunc);
            qf.write(reinterpret_cast<const char*>(bad_cls.data()), (std::streamsize) bad_cls.size());
        }
        std::string berr;
        check(!slender::kernels::cpu::expert_layout_load(d7.path.string(), NL, NE_T, berr, N_E, N_FF),
              "v7 invalid class 3 is refused");
    }

    // v8 EXL3 manifest loads cleanly
    {
        TempDir d8;
        const size_t exl3_4_blob = slender::kernels::exl3_expert_blob_bytes(N_E, N_FF, 8, 8, 8);
        write_text(d8.path / "native_experts.txt",
                   "# slender native experts v8: EXL3 4.0 bpw\n0 244 244 0 " + std::to_string(exl3_4_blob) + "\n");
        std::string err8;
        check(slender::kernels::cpu::expert_layout_load(d8.path.string(), 1, NE_T, err8, N_E, N_FF),
              "v8 EXL3 manifest loads cleanly");
        check(slender::kernels::cpu::expert_layout().is_exl3_layer(0),
              "v8 EXL3 layer 0 is flagged as EXL3");
    }

    // Newer version (v9) must be refused cleanly
    {
        TempDir d9;
        write_text(d9.path / "native_experts.txt",
                   "# slender native experts v9: future format\n0 13 13 0 " + std::to_string(f_hot.bytes) + "\n");
        std::string berr;
        check(!slender::kernels::cpu::expert_layout_load(d9.path.string(), 1, NE_T, berr, N_E, N_FF),
              "future manifest v9 is refused");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
    // `expert_layout_test --real PACK_DIR NATIVE_SHARD`: a real pack's native_experts.txt against its model's files
    // (headers only - check_experts_gguf reads no expert byte)
    if (argc == 4 && std::string(argv[1]) == "--real") {
        std::string err;
        if (!load(argv[2], 48, 512, err)) { std::printf("layout refused: %s\n", err.c_str()); return 1; }
        const ExpertLayout& L = slender::kernels::cpu::expert_layout();
        const bool ok = slender::core::check_experts_gguf(argv[3], L, err);
        size_t split = 0;
        for (int64_t l = 0; l < L.n_layers && !L.gguf_file.empty(); ++l)
            split += L.gguf_file[(size_t) (3 * l)] != L.gguf_file[(size_t) (3 * l + 2)];
        std::printf("%s: v%d, %lld layers x %lld experts, %.2f GiB, %zu layer(s) split per role: %s%s\n", argv[2],
                    L.version, (long long) L.n_layers, (long long) L.n_expert, (double) L.total / (1u << 30), split,
                    ok ? "every span is its tensor" : "REFUSED: ", ok ? "" : err.c_str());
        return ok ? 0 : 1;
    }
    std::printf("expert_layout_test\n");
    if (argc < 2) {
        std::printf("usage: expert_layout_test <tests/data/native_experts>\n");
        return 2;
    }
    real_packs(argv[1]);
    columns();
    arena();
    mixed_gate_up();
    mixed_per_expert_v6_v7();
    std::printf(g_fail ? "expert_layout_test: %d FAILED\n" : "expert_layout_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert_layout_test: unhandled exception: %s\n", e.what());
        return 1;
    }
}
