// src/artifact/native_probe.cpp - the native checkpoint directory probe declared in native_probe.hpp.
#include "slender/artifact/native_probe.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "slender/artifact/json.hpp"

namespace slender::artifact {

bool is_directory_path(const std::string& path) {
    std::error_code ec;
    return std::filesystem::is_directory(path, ec);
}

std::string probe_native_arch(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path dir(path);
    if (!std::filesystem::is_directory(dir, ec)) return {};
    const std::filesystem::path params = dir / "params.json";
    if (std::filesystem::exists(params, ec)) {
        std::ifstream file(params, std::ios::binary);
        if (file) {
            const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            try {
                const slender::json::Value root = slender::json::parse(text.data(), text.size(), "params.json");
                if (root.get("hybrid_layer_pattern") != nullptr && root.get("gdp") != nullptr) return "nemochonk";
            } catch (const std::exception&) {
                // a malformed params.json is not a native family this probe knows
            }
        }
    }
    const std::filesystem::path cfg = dir / "config.json";
    if (std::filesystem::exists(cfg, ec)) {
        std::ifstream file(cfg, std::ios::binary);
        if (file) {
            const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            try {
                const slender::json::Value root = slender::json::parse(text.data(), text.size(), "config.json");
                const slender::json::Value* mt = root.get("model_type");
                if (mt != nullptr && mt->is_str() && mt->string == "muse_glimmer") return "muse_glimmer";
            } catch (const std::exception&) {
                // ignore malformed config.json
            }
        }
    }
    return {};
}

}  // namespace slender::artifact
