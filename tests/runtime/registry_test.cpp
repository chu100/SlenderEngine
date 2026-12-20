// tests/runtime/registry_test.cpp - MR-3, Track U U1: the architecture -> backend table, CPU only, no model, no GPU.
//
// The runtime finds a model family by its GGUF architecture.  These checks pin the table's contract: registration is
// idempotent and first-wins, an unknown or empty architecture never matches, an incomplete entry is rejected, and a
// factory that cannot open reports it through `err` rather than throwing.
//
// U1 adds the second half: the manifest names the four families this build links (inkling2, minicpm5_moe, gemma4,
// nemochonk), each with its own title, and all four register as distinct architectures - so `slender --model <file>`
// reaches every one of them through the same lookup and no family is reachable only by a branch of its own.  The list
// is read from kFamilyManifest rather than from register_backends() because that function lives in slender_backends,
// which pulls in every GPU library; this test is CPU-only and links src/runtime/registry.cpp alone.  The two are kept
// in step by hand (src/models/backends.cpp's comment names this list).  The legacy `qwen4exp` path stays in `slender`
// itself and is not a registry family.
#include "slender/models/backends.hpp"
#include "slender/runtime/registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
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

std::unique_ptr<slender::runtime::ModelBackend> not_openable(const slender::runtime::OpenRequest&, std::string& err) {
    err = "test factory: not openable";
    return nullptr;
}

}  // namespace

int main() {
    using namespace slender::runtime;   // NOLINT(google-build-using-namespace) - a test of these names

    clear_backends();
    check(find_backend("inkling2") == nullptr, "an empty table finds nothing");
    check(find_backend("") == nullptr, "an empty architecture never matches");

    register_backend({{"inkling2", "Inkling 2 Mini"}, &not_openable});
    register_backend({{"inkling2", "the second registration is ignored"}, &not_openable});
    register_backend({{"minicpm5_moe", "MiniCPM5-15B-A2.5B"}, &not_openable});
    check(backends().size() == 2, "one entry per architecture");

    const BackendEntry* q = find_backend("inkling2");
    check(q != nullptr && std::strcmp(q->info.title, "Inkling 2 Mini") == 0, "the first registration wins");
    check(find_backend("gemma4") == nullptr, "an unregistered architecture finds nothing");

    std::string err;
    check(q != nullptr && q->open(OpenRequest{0, nullptr}, err) == nullptr, "a factory that cannot open returns nullptr");
    check(!err.empty(), "and says why");

    register_backend({{nullptr, "no arch"}, &not_openable});
    register_backend({{"no-factory", "no factory"}, nullptr});
    check(backends().size() == 2, "incomplete entries are rejected");

    clear_backends();
    check(backends().empty(), "clear empties the table");

    // ---- U1: the manifest names every family this build links, once each, with a title and a factory slot
    {
        std::vector<std::pair<std::string, std::string>> manifest;
        for (const char* p = slender::models::kFamilyManifest; *p;) {
            const std::string arch(p);
            p += arch.size() + 1;
            const std::string title(p);
            p += title.size() + 1;
            manifest.emplace_back(arch, title);
        }
        check(manifest.size() == 5, "the manifest names exactly the five registry families");
        const char* want[] = {"inkling2", "minicpm5_moe", "gemma4", "nemochonk", "muse_glimmer"};
        for (size_t i = 0; i < manifest.size(); ++i) {
            check(manifest[i].first == want[i], "the manifest's architectures, in order");
            check(!manifest[i].second.empty(), "the family has a display name");
        }
        check(manifest[0].second == "Inkling 2 Mini", "inkling2 is Inkling 2 Mini");
        check(manifest[1].second == "MiniCPM5-15B-A2.5B", "minicpm5_moe keeps its title");
        check(manifest[2].second == "Gemma 4 26B-A4B", "gemma4 is Gemma 4 26B-A4B");
        check(manifest[3].second == "NemoChonk-Nano-95B-A7B-Preview", "nemochonk is the MistralLarge5 preview");
        check(manifest[4].second == "Muse Glimmer 1.5 30B", "muse_glimmer is Muse Glimmer 1.5 30B");
        // the same pairs through the table: what register_backends() would add is what the manifest says
        clear_backends();
        for (const auto& kv : manifest) register_backend({{kv.first.c_str(), kv.second.c_str()}, &not_openable});
        check(backends().size() == 5, "the manifest's pairs register as five distinct architectures");
        for (const char* f : want) check(find_backend(f) != nullptr, "every family in the manifest is findable");
        check(find_backend("qwen4exp") == nullptr, "the legacy Qwen4 path is not a registry family");
        clear_backends();
    }
    check(find_backend("q4_k_m") == nullptr, "a quantisation name is not an architecture");

    std::printf("runtime registry: %d checks passed\n", checks);
    return 0;
}
