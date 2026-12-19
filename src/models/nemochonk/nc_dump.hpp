// src/models/nemochonk/nc_dump.hpp - debug tensor dump harness (SLENDER_NC_DUMP_TENSORS=<dir>), off by default.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace slender::nemochonk {

/// Writes raw little-endian FP32 tensors named `t<pos>_...` plus `index.txt` (`name count` per line).  Every hook is a
/// no-op when the environment variable is unset, so the normal forward does no copy and no file work.
class NcTensorDump {
public:
    ~NcTensorDump() { finish(); }

    void open_from_env() {
        if (index_ != nullptr) return;
        const char* dir = std::getenv("SLENDER_NC_DUMP_TENSORS");
        if (dir == nullptr || dir[0] == '\0') return;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            error_ = std::string("NEMOCHONK dump: cannot create ") + dir + ": " + ec.message();
            return;
        }
        dir_ = dir;
        const std::string path = dir_ + "/index.txt";
        index_ = std::fopen(path.c_str(), "wb");
        if (index_ == nullptr) error_ = "NEMOCHONK dump: cannot open " + path;
    }

    bool enabled() const { return index_ != nullptr; }

    void add_device(const std::string& name, const float* device, size_t count) {
        if (index_ == nullptr) return;
        if (count > 0) {
            host_.resize(count);
            const cudaError_t e = cudaMemcpy(host_.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) {
                error_ = std::string("NEMOCHONK dump: cudaMemcpy failed: ") + cudaGetErrorString(e);
                index_ = nullptr;
                return;
            }
            write(name, host_.data(), count);
        } else {
            write(name, nullptr, 0);
        }
    }

    void add_host(const std::string& name, const float* host, size_t count) {
        if (index_ == nullptr) return;
        write(name, host, count);
    }

    bool fail_if(std::string& err) const {
        if (error_.empty()) return false;
        err = error_;
        return true;
    }

    void finish() {
        if (index_ != nullptr) {
            std::fclose(index_);
            index_ = nullptr;
        }
    }

private:
    void write(const std::string& name, const float* data, size_t count) {
        const std::string path = dir_ + "/" + name + ".f32";
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) {
            error_ = "NEMOCHONK dump: cannot open " + path;
            index_ = nullptr;
            return;
        }
        if (count > 0) {
            const size_t wrote = std::fwrite(data, sizeof(float), count, f);
            if (wrote != count) {
                std::fclose(f);
                error_ = "NEMOCHONK dump: short write to " + path;
                index_ = nullptr;
                return;
            }
        }
        std::fclose(f);
        std::fprintf(index_, "%s %zu\n", name.c_str(), count);
        std::fflush(index_);
    }

    std::string dir_;
    std::string error_;
    std::FILE* index_ = nullptr;
    std::vector<float> host_;
};

}  // namespace slender::nemochonk
