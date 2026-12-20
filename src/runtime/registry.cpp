// src/runtime/registry.cpp - the architecture -> backend table.  See the header for why registration is a call.
#include "slender/runtime/registry.hpp"

#include <algorithm>
#include <cstring>

namespace slender::runtime {
namespace {

std::vector<BackendEntry>& table() {
    static std::vector<BackendEntry> t;
    return t;
}

bool same_arch(const char* a, const char* b) {
    return a && b && std::strcmp(a, b) == 0;
}

}  // namespace

void register_backend(const BackendEntry& e) {
    if (!e.info.arch || !e.open) return;
    for (const BackendEntry& have : table())
        if (same_arch(have.info.arch, e.info.arch)) return;   // idempotent: the first registration wins
    table().push_back(e);
}

const BackendEntry* find_backend(const std::string& arch) {
    if (arch.empty()) return nullptr;
    for (const BackendEntry& e : table())
        if (arch == e.info.arch) return &e;
    return nullptr;
}

std::vector<BackendEntry> backends() { return table(); }

void clear_backends() { table().clear(); }

}  // namespace slender::runtime
