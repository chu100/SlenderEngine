// include/slender/runtime/registry.hpp - the architecture -> backend table (MR-3).
//
// Registration is a call, not a static initializer: the engine is statically linked, and a static initializer in a
// model library can be dead-stripped when nothing references it.  The entry points call
// slender::models::register_backends() (include/slender/models/backends.hpp) once, before run(); the table is a
// function-local static, so the order is explicit and a test can register its own entries.
//
// Adding a model family: implement ModelBackend/Session (B), add its factory, and add one line to
// src/models/backends.cpp.  No other backend and no runtime file changes - the MR-8 test proves it.
#pragma once

#include <string>
#include <vector>

#include "slender/runtime/backend.hpp"

namespace slender::runtime {

struct BackendEntry {
    BackendInfo info;
    BackendFactory open;
};

/// Adds `e` unless an entry with the same arch is registered already (idempotent: every entry point may call it).
void register_backend(const BackendEntry& e);

/// The entry for `arch`, or nullptr.  An empty `arch` never matches.
const BackendEntry* find_backend(const std::string& arch);

/// Every registered entry, in registration order.
std::vector<BackendEntry> backends();

/// Removes every entry (tests only).
void clear_backends();

}  // namespace slender::runtime
