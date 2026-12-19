// src/artifact/safetensors_reader.cpp - the safetensors reader declared in safetensors_reader.hpp.
//
// One pass over the header: a JSON object of tensor name -> {dtype, shape, data_offsets}, optionally preceded by
// `__metadata__` (a flat object of strings).  The file's first 8 bytes are the header's little-endian length N; the
// header is N bytes; the payloads start at 8 + N.  Every range is checked against the file size at open, so a later
// read cannot leave the mapping.
//
// Deliberate limits, stated so they are not surprises: the header object is iterated in file order (a checkpoint's
// tensors are packed in that order, which is what makes a sequential load a sequential read); duplicate names are
// refused; a dtype outside StDtype is refused by name at open.
#include "slender/artifact/safetensors_reader.hpp"

#include <cstring>
#include <stdexcept>

#include "slender/artifact/json.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace slender {
namespace {

/// safetensors' dtype names, exactly as a checkpoint writes them (torch's `str(dtype).split('.')[-1]`, with the
/// float8 pair spelled the safetensors way: `F8_E4M3` / `F8_E5M2`).
StDtype dtype_of(const std::string& s) {
    if (s == "F32") return StDtype::F32;
    if (s == "F16") return StDtype::F16;
    if (s == "BF16") return StDtype::BF16;
    if (s == "F8_E4M3" || s == "FLOAT8_E4M3" || s == "FLOAT8_E4M3FN") return StDtype::F8_E4M3;
    if (s == "F8_E5M2" || s == "FLOAT8_E5M2") return StDtype::F8_E5M2;
    if (s == "I8") return StDtype::I8;
    if (s == "U8") return StDtype::U8;
    if (s == "I16") return StDtype::I16;
    if (s == "U16") return StDtype::U16;
    if (s == "I32") return StDtype::I32;
    if (s == "U32") return StDtype::U32;
    if (s == "I64") return StDtype::I64;
    if (s == "U64") return StDtype::U64;
    return StDtype::Unknown;
}

}  // namespace

const char* st_dtype_name(StDtype d) {
    switch (d) {
    case StDtype::F32: return "F32";
    case StDtype::F16: return "F16";
    case StDtype::BF16: return "BF16";
    case StDtype::F8_E4M3: return "F8_E4M3";
    case StDtype::F8_E5M2: return "F8_E5M2";
    case StDtype::I8: return "I8";
    case StDtype::U8: return "U8";
    case StDtype::I16: return "I16";
    case StDtype::U16: return "U16";
    case StDtype::I32: return "I32";
    case StDtype::U32: return "U32";
    case StDtype::I64: return "I64";
    case StDtype::U64: return "U64";
    default: return "?";
    }
}

int64_t StTensor::itemsize() const {
    switch (dtype) {
    case StDtype::F32:
    case StDtype::I32:
    case StDtype::U32:
        return 4;
    case StDtype::F16:
    case StDtype::BF16:
    case StDtype::I16:
    case StDtype::U16:
        return 2;
    case StDtype::F8_E4M3:
    case StDtype::F8_E5M2:
    case StDtype::I8:
    case StDtype::U8:
        return 1;
    case StDtype::I64:
    case StDtype::U64:
        return 8;
    default:
        return 0;
    }
}

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
    try {
        open();
    } catch (...) {
        // the base_ pointer and OS handles must not leak if a half-open file throws during header parse
#ifdef _WIN32
        if (base_) {
            UnmapViewOfFile(base_);
            base_ = nullptr;
        }
        if (map_) {
            CloseHandle((HANDLE) map_);
            map_ = nullptr;
        }
        if (file_) {
            CloseHandle((HANDLE) file_);
            file_ = nullptr;
        }
#else
        if (base_) {
            munmap((void*) base_, size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        throw;
    }
}

SafetensorsFile::~SafetensorsFile() {
#ifdef _WIN32
    if (base_) UnmapViewOfFile(base_);
    if (map_) CloseHandle((HANDLE) map_);
    if (file_) CloseHandle((HANDLE) file_);
#else
    if (base_) munmap((void*) base_, size_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

void SafetensorsFile::open() {
#ifdef _WIN32
    HANDLE h = CreateFileA(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("safetensors: cannot open " + path_);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li)) {
        CloseHandle(h);
        throw std::runtime_error("safetensors: cannot size " + path_);
    }
    size_ = (uint64_t) li.QuadPart;
    if (size_ < 9) {
        CloseHandle(h);
        throw std::runtime_error("safetensors: " + path_ + " is too short to be a checkpoint");
    }
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        CloseHandle(h);
        throw std::runtime_error("safetensors: CreateFileMapping failed for " + path_);
    }
    base_ = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!base_) {
        CloseHandle(m);
        CloseHandle(h);
        throw std::runtime_error("safetensors: MapViewOfFile failed for " + path_);
    }
    map_ = m;
    file_ = h;
#else
    const int fd = ::open(path_.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("safetensors: cannot open " + path_);
    fd_ = fd;
    struct stat st{};
    if (fstat(fd, &st) != 0) throw std::runtime_error("safetensors: fstat failed for " + path_);
    size_ = (uint64_t) st.st_size;
    if (size_ < 9) throw std::runtime_error("safetensors: " + path_ + " is too short to be a checkpoint");
    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) throw std::runtime_error("safetensors: mmap failed for " + path_);
    base_ = (const uint8_t*) p;
#endif
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | (uint64_t) base_[i];   // the little-endian header length
    if (n == 0 || n > size_ - 8) throw std::runtime_error("safetensors: " + path_ + ": a header length of " +
                                                          std::to_string(n) + " bytes in a " + std::to_string(size_) +
                                                          " byte file");
    data_start_ = 8 + n;
    try {
        parse(base_ + 8, (size_t) n);
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(std::string("safetensors: ") + path_ + ": " + e.what());
    }
}

void SafetensorsFile::parse(const uint8_t* header, size_t n) {
    const slender::json::Value root = slender::json::parse((const char*) header, n);
    if (root.kind != slender::json::Kind::Object) throw std::runtime_error("the header is not a JSON object");
    for (const auto& [key, val] : root.object) {
        if (key == "__metadata__") {
            if (val.kind != slender::json::Kind::Object) throw std::runtime_error("__metadata__ is not an object");
            for (const auto& [mk, mv] : val.object)
                if (mv.kind == slender::json::Kind::String) meta_[mk] = mv.string;
            continue;
        }
        if (val.kind != slender::json::Kind::Object)
            throw std::runtime_error("tensor " + key + " is not an object");
        StTensor t;
        t.name = key;
        const slender::json::Value* dt = val.get("dtype");
        const slender::json::Value* sh = val.get("shape");
        const slender::json::Value* off = val.get("data_offsets");
        if (!dt || dt->kind != slender::json::Kind::String) throw std::runtime_error(key + ": no dtype");
        if (!sh || sh->kind != slender::json::Kind::Array) throw std::runtime_error(key + ": no shape");
        if (!off || off->kind != slender::json::Kind::Array || off->array.size() != 2)
            throw std::runtime_error(key + ": no data_offsets");
        t.dtype = dtype_of(dt->string);
        if (t.dtype == StDtype::Unknown)
            throw std::runtime_error(key + ": dtype " + dt->string + " (this reader has no value type for it)");
        for (const auto& d : sh->array) {
            if (d.kind != slender::json::Kind::Number || d.number < 0 || d.number != (double) (int64_t) d.number)
                throw std::runtime_error(key + ": a shape entry that is not a whole count");
            t.shape.push_back((int64_t) d.number);
        }
        // 0-D scalar tensors (empty shape, e.g. EXL3 `*.mul1` / `*.mcg` I32 markers) have elements() == 1 and nbytes() == itemsize().
        const double b = off->array[0].number, e = off->array[1].number;
        if (b < 0 || e < b) throw std::runtime_error(key + ": data_offsets [" + std::to_string(b) + ", " +
                                                     std::to_string(e) + "]");
        t.begin = data_start_ + (uint64_t) b;
        t.bytes = (uint64_t) (e - b);
        const int64_t need = t.elements() * t.itemsize();
        if ((int64_t) t.bytes != need)
            throw std::runtime_error(key + ": " + std::to_string(t.bytes) + " bytes of " + st_dtype_name(t.dtype) +
                                     " for " + std::to_string(t.elements()) + " values");
        if (t.begin > size_ || t.bytes > size_ - t.begin)
            throw std::runtime_error(key + ": its bytes leave the file (" + std::to_string(t.begin) + " + " +
                                     std::to_string(t.bytes) + " > " + std::to_string(size_) + ")");
        const auto ins = tensors_.emplace(key, std::move(t));
        if (!ins.second) throw std::runtime_error("tensor " + key + " is listed twice");
    }
    if (tensors_.empty()) throw std::runtime_error("the checkpoint holds no tensors");
}

}  // namespace slender
