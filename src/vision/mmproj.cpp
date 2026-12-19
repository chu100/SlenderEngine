// src/vision/mmproj.cpp - see include/slender/vision/mmproj.hpp.
#include "slender/vision/mmproj.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace slender::vision {

namespace {

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;

    template <class T>
    T get() {
        T v{};
        if ((size_t) (end - p) < sizeof(T)) {
            ok = false;
            return v;
        }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || (uint64_t) (end - p) < n) {
            ok = false;
            return {};
        }
        std::string s((const char*) p, (size_t) n);
        p += (size_t) n;
        return s;
    }
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0:
        case 1:
        case 7:
            return 1;
        case 2:
        case 3:
            return 2;
        case 4:
        case 5:
        case 6:
            return 4;
        case 10:
        case 11:
        case 12:
            return 8;
        default:
            return 0;
    }
}

struct Value {
    bool num = false;
    double d = 0.0;
    std::vector<double> arr;
};

Value read_value(Cursor& c, uint32_t t, int depth = 0) {
    Value v;
    if (depth >= 8) {
        c.ok = false;
        return v;
    }
    if (t == 8) {
        (void) c.str();
        return v;
    }
    if (t == 9) {
        const uint32_t et = c.get<uint32_t>();
        const uint64_t n = c.get<uint64_t>();
        if (!c.ok) return v;
        const uint64_t rem = (uint64_t) (c.end - c.p);
        if (et == 8) {
            if (n > rem / 8) {
                c.ok = false;
                return v;
            }
        } else if (et == 9) {
            if (n > rem / 12) {
                c.ok = false;
                return v;
            }
        } else {
            const size_t esz = scalar_size(et);
            if (esz == 0 || n > rem / esz) {
                c.ok = false;
                return v;
            }
            if (n > 4096) {
                c.p += (size_t) (n * esz);
                return v;
            }
        }
        if (et != 8 && et != 9) v.arr.reserve((size_t) n);
        for (uint64_t i = 0; c.ok && i < n; ++i) {
            const Value e = read_value(c, et, depth + 1);
            if (e.num && n <= 4096) v.arr.push_back(e.d);
        }
        return v;
    }
    v.num = true;
    switch (t) {
        case 0: v.d = (double) c.get<uint8_t>(); break;
        case 1: v.d = (double) c.get<int8_t>(); break;
        case 2: v.d = (double) c.get<uint16_t>(); break;
        case 3: v.d = (double) c.get<int16_t>(); break;
        case 4: v.d = (double) c.get<uint32_t>(); break;
        case 5: v.d = (double) c.get<int32_t>(); break;
        case 6: v.d = (double) c.get<float>(); break;
        case 7: v.d = (double) c.get<uint8_t>(); break;
        case 10: v.d = (double) c.get<uint64_t>(); break;
        case 11: v.d = (double) c.get<int64_t>(); break;
        case 12: v.d = c.get<double>(); break;
        default: c.ok = false;
    }
    return v;
}

ProjectorKind classify_projector(const std::string& proj) {
    if (proj == "qwen3vl_merger") return ProjectorKind::Qwen3VL;
    if (proj == "gemma4v") return ProjectorKind::Gemma4V;
    return ProjectorKind::Unknown;
}

}  // namespace

void Mmproj::release() {
#if defined(_WIN32)
    if (mapped_) {
        if (map_base_) UnmapViewOfFile(map_base_);
        if (win_mapping_) CloseHandle((HANDLE) win_mapping_);
        if (win_file_) CloseHandle((HANDLE) win_file_);
        win_mapping_ = nullptr;
        win_file_ = nullptr;
    } else if (map_base_) {
        std::free(map_base_);
    }
#else
    if (mapped_) {
        if (map_base_ && map_len_ > 0) munmap(map_base_, map_len_);
    } else if (map_base_) {
        std::free(map_base_);
    }
#endif
    map_base_ = nullptr;
    map_len_ = 0;
    view_ = nullptr;
    mapped_ = false;
    tensors_.clear();
}

Mmproj::~Mmproj() { release(); }

bool Mmproj::open(const std::string& path, std::string& err, const char* expected_projector, uint64_t offset,
                  uint64_t byte_len) {
    release();
    hp_ = {};
    projector_.clear();
    kind_ = ProjectorKind::Unknown;
    size_ = 0;
    err.clear();

    auto fail = [&](const std::string& msg) {
        release();
        err = msg;
        return false;
    };

    uint64_t whole = 0;
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return fail("cannot open " + path);
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(fh);
        return fail("cannot stat " + path);
    }
    whole = (uint64_t) fsz.QuadPart;
    const uint64_t file_bytes = byte_len > 0 ? byte_len : (offset <= whole ? whole - offset : 0);
    if (file_bytes < 32 || offset > whole || file_bytes > whole - offset ||
        (uint64_t) (size_t) file_bytes != file_bytes) {
        CloseHandle(fh);
        return fail("invalid mmproj byte range for " + path);
    }
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uint64_t gran = (uint64_t) (si.dwAllocationGranularity > 0 ? si.dwAllocationGranularity : 65536);
    const uint64_t map_off = (offset / gran) * gran;
    const uint64_t delta = offset - map_off;
    const uint64_t mlen = delta + file_bytes;
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        return fail("cannot create file mapping for " + path);
    }
    void* ptr = MapViewOfFile(mh, FILE_MAP_READ, (DWORD) (map_off >> 32), (DWORD) (map_off & 0xffffffffull),
                              (SIZE_T) mlen);
    if (!ptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        return fail("cannot map view of " + path);
    }
    win_file_ = (void*) fh;
    win_mapping_ = (void*) mh;
    map_base_ = ptr;
    map_len_ = (size_t) mlen;
    view_ = (const uint8_t*) ptr + (size_t) delta;
    size_ = (size_t) file_bytes;
    mapped_ = true;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail("cannot open " + path);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return fail("cannot stat " + path);
    }
    whole = (uint64_t) st.st_size;
    const uint64_t file_bytes = byte_len > 0 ? byte_len : (offset <= whole ? whole - offset : 0);
    if (file_bytes < 32 || offset > whole || file_bytes > whole - offset ||
        (uint64_t) (size_t) file_bytes != file_bytes) {
        ::close(fd);
        return fail("invalid mmproj byte range for " + path);
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uint64_t page = (uint64_t) (ps > 0 ? ps : 4096);
    const uint64_t map_off = (offset / page) * page;
    const uint64_t delta = offset - map_off;
    const uint64_t mlen = delta + file_bytes;
    void* ptr = ::mmap(nullptr, (size_t) mlen, PROT_READ, MAP_PRIVATE, fd, (off_t) map_off);
    ::close(fd);
    if (ptr == MAP_FAILED) return fail("cannot mmap " + path);
    (void) ::madvise(ptr, (size_t) mlen, MADV_SEQUENTIAL);
    map_base_ = ptr;
    map_len_ = (size_t) mlen;
    view_ = (const uint8_t*) ptr + (size_t) delta;
    size_ = (size_t) file_bytes;
    mapped_ = true;
#endif

    const uint8_t* base = view_;
    Cursor c{base, base + size_};
    if (c.get<uint32_t>() != 0x46554747u) return fail(path + " is not a GGUF file");
    if (c.get<uint32_t>() != 3) return fail("unsupported GGUF version");
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();
    if (!c.ok || n_kv > (uint64_t) (c.end - c.p) / 12) return fail("truncated GGUF metadata");

    std::map<std::string, Value> kv;
    std::string arch;
    std::string proj_type;
    uint32_t align = 32;
    for (uint64_t i = 0; c.ok && i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t t = c.get<uint32_t>();
        if (t == 8) {
            const std::string s = c.str();
            if (key == "general.architecture") arch = s;
            else if (key == "clip.projector_type" || key == "clip.vision.projector_type") proj_type = s;
            continue;
        }
        kv[key] = read_value(c, t);
    }
    if (!c.ok) return fail("truncated GGUF metadata");
    if (arch != "clip") return fail("not a clip mmproj file (architecture '" + arch + "')");

    if (expected_projector && expected_projector[0] != '\0') {
        if (proj_type != expected_projector) {
            return fail(std::string("not a ") + expected_projector + " projector (got '" + proj_type + "')");
        }
    }
    kind_ = classify_projector(proj_type);
    if (kind_ == ProjectorKind::Unknown) {
        return fail("unsupported vision projector_type '" + proj_type + "' (supported: qwen3vl_merger, gemma4v)");
    }
    projector_ = proj_type;

    auto num = [&](const char* k, double def, bool must = true) {
        auto it = kv.find(k);
        if (it == kv.end() || !it->second.num || !std::isfinite(it->second.d)) {
            if (must && err.empty()) err = std::string("missing or invalid metadata ") + k;
            return def;
        }
        return it->second.d;
    };
    auto int_param = [&](const char* k, int def, bool must = true) {
        const double d = num(k, (double) def, must);
        if (!std::isfinite(d) || d < (double) INT_MIN || d > (double) INT_MAX) {
            if (err.empty()) err = std::string("out-of-range metadata ") + k;
            return def;
        }
        return (int) d;
    };

    hp_.image_size = int_param("clip.vision.image_size", 0, false);
    hp_.patch = int_param("clip.vision.patch_size", 0);
    hp_.embd = int_param("clip.vision.embedding_length", 0);
    hp_.ffn = int_param("clip.vision.feed_forward_length", 0);
    hp_.layers = int_param("clip.vision.block_count", 0);
    hp_.heads = int_param("clip.vision.attention.head_count", 0);

    // Spatial merge / pooling kernel size: gemma4v defaults to 3 when omitted (e.g. llama.cpp / Unsloth mmproj GGUF).
    const int default_merge = (kind_ == ProjectorKind::Gemma4V) ? 3 : 2;
    if (kv.count("clip.vision.spatial_merge_size")) {
        hp_.merge = int_param("clip.vision.spatial_merge_size", default_merge, false);
    } else if (kv.count("clip.vision.projector.scale_factor")) {
        hp_.merge = int_param("clip.vision.projector.scale_factor", default_merge, false);
    } else {
        hp_.merge = default_merge;
    }

    hp_.min_pixels = int_param("clip.vision.image_min_pixels", 0, false);
    hp_.proj = int_param("clip.vision.projection_dim", 0);
    hp_.eps = (float) num("clip.vision.attention.layer_norm_epsilon", 1e-6, false);

    const double default_theta = (kind_ == ProjectorKind::Gemma4V) ? 100.0 : 0.0;
    hp_.rope_theta = (float) num("clip.vision.rope.freq_base", default_theta, false);

    if (!err.empty()) return fail(err);
    if (hp_.patch <= 0 || hp_.embd <= 0 || hp_.ffn <= 0 || hp_.layers <= 0 || hp_.heads <= 0 || hp_.merge <= 0 ||
        hp_.proj <= 0 || hp_.embd % hp_.heads != 0 || hp_.image_size < 0 || hp_.min_pixels < 0 ||
        !std::isfinite(hp_.eps) || hp_.eps < 0.f || !std::isfinite(hp_.rope_theta) || hp_.rope_theta < 0.f) {
        return fail("invalid projector hyper-parameters");
    }

    for (const char* k : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        auto it = kv.find(k);
        if (it == kv.end() || it->second.arr.size() != 3) return fail(std::string("missing metadata ") + k);
        const bool is_std = k[18] != 'm';
        for (int i = 0; i < 3; ++i) {
            const float val = (float) it->second.arr[i];
            if (!std::isfinite(val) || (is_std && !(val > 0.f))) return fail(std::string("invalid metadata ") + k);
            (is_std ? hp_.std : hp_.mean)[i] = val;
        }
    }

    if (auto it = kv.find("general.alignment"); it != kv.end()) {
        const double a = it->second.d;
        if (!it->second.num || !std::isfinite(a) || a < 1.0 || a > (double) (1u << 24) || std::floor(a) != a) {
            return fail("invalid general.alignment");
        }
        align = (uint32_t) a;
        if ((align & (align - 1u)) != 0) return fail("general.alignment must be a power of two");
    }

    if (n_tensors > (uint64_t) (c.end - c.p) / 24) return fail("truncated GGUF tensor directory");
    struct Info {
        std::string name;
        uint32_t type = 0;
        std::vector<int64_t> ne;
        uint64_t off = 0;
    };
    std::vector<Info> infos;
    infos.reserve((size_t) n_tensors);
    for (uint64_t i = 0; c.ok && i < n_tensors; ++i) {
        Info t;
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        if (nd > 4) return fail("bad tensor rank");
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t dim = c.get<uint64_t>();
            if (dim == 0 || dim > (uint64_t) INT64_MAX) return fail("bad tensor dimension");
            t.ne.push_back((int64_t) dim);
        }
        t.type = c.get<uint32_t>();
        t.off = c.get<uint64_t>();
        infos.push_back(std::move(t));
    }
    if (!c.ok) return fail("truncated GGUF tensor directory");

    const size_t hdr = (size_t) (c.p - base);
    if (hdr > size_ || (size_t) (align - 1) > SIZE_MAX - hdr) return fail("GGUF header exceeds file size");
    const size_t data0 = (hdr + align - 1) / align * align;
    if (data0 > size_) return fail("GGUF tensor data starts past the end of the file");
    const uint64_t avail = (uint64_t) (size_ - data0);

    for (auto& t : infos) {
        TensorRef r;
        r.name = t.name;
        r.type = t.type;
        r.ne = t.ne;
        const size_t esz = (t.type == 0) ? 4 : ((t.type == 1 || t.type == 30) ? 2 : 0);
        if (esz == 0) return fail("tensor " + t.name + " has an unsupported type " + std::to_string(t.type));
        uint64_t elems = 1;
        for (int64_t d : r.ne) {
            if (d <= 0 || (uint64_t) d > UINT64_MAX / elems) {
                return fail("tensor " + t.name + " has invalid dimensions");
            }
            elems *= (uint64_t) d;
        }
        if (elems > avail / esz) return fail("tensor " + t.name + " runs past the end of the file");
        r.bytes = (size_t) (elems * esz);
        if (t.off > avail || (uint64_t) r.bytes > avail - t.off) {
            return fail("tensor " + t.name + " runs past the end of the file");
        }
        r.data = base + data0 + (size_t) t.off;
        tensors_[t.name] = std::move(r);
    }
    return true;
}

const TensorRef* Mmproj::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorRef* Mmproj::need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const {
    const TensorRef* t = find(name);
    if (!t) {
        err = "the projector has no tensor " + name;
        return nullptr;
    }
    if (t->type != type || t->elems() != elems) {
        err = "tensor " + name + " has an unexpected type or size";
        return nullptr;
    }
    return t;
}

const TensorRef* Mmproj::need_float(const std::string& name, int64_t elems, std::string& err) const {
    const TensorRef* t = find(name);
    if (!t) {
        err = "the projector has no tensor " + name;
        return nullptr;
    }
    if ((t->type != 0 && t->type != 1 && t->type != 30) || t->elems() != elems) {
        err = "tensor " + name + " has an unexpected type (" + std::to_string(t->type) + ") or size";
        return nullptr;
    }
    return t;
}

namespace {

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = (char) std::tolower((unsigned char) ch);
    return out;
}

int rank_mmproj_filename(const std::string& low) {
    if (low == "mmproj-f16.gguf") return 0;
    if (low == "mmproj-bf16.gguf") return 1;
    if (low == "mmproj-model-f16.gguf") return 2;
    if (low == "mmproj.gguf") return 3;
    const bool has_bf16 = low.find("bf16") != std::string::npos;
    const bool has_f16 = low.find("f16") != std::string::npos;
    if (has_f16 && !has_bf16) return 4;
    if (has_bf16) return 5;
    if (low.find("q8_0") != std::string::npos) return 6;
    return 7;
}

const char* projector_kind_name(ProjectorKind kind) {
    switch (kind) {
        case ProjectorKind::Qwen3VL: return "qwen3vl_merger";
        case ProjectorKind::Gemma4V: return "gemma4v";
        default: return nullptr;
    }
}

}  // namespace

std::string resolve_mmproj_path(const std::string& explicit_path, const std::vector<std::string>& search_dirs,
                                ProjectorKind expected_projector, int expected_n_embd, std::string* diag_err) {
    if (diag_err) diag_err->clear();

    std::error_code ec;
    std::vector<std::string> dirs_to_scan;
    if (!explicit_path.empty() && explicit_path != "auto") {
        const std::filesystem::path ep(explicit_path);
        if (std::filesystem::is_regular_file(ep, ec)) {
            return ep.string();
        }
        ec.clear();
        if (std::filesystem::is_directory(ep, ec)) {
            dirs_to_scan.push_back(ep.string());
        } else {
            if (diag_err) *diag_err = "mmproj path does not exist: " + explicit_path;
            return {};
        }
    } else {
        dirs_to_scan = search_dirs;
    }

    struct Cand {
        int rank = 7;
        size_t dir_idx = 0;
        std::string low_name;
        std::string path;
    };
    std::vector<Cand> cands;
    std::set<std::string> seen_dirs;
    std::set<std::string> seen_files;

    for (size_t di = 0; di < dirs_to_scan.size(); ++di) {
        if (dirs_to_scan[di].empty()) continue;
        ec.clear();
        const std::filesystem::path dir(dirs_to_scan[di]);
        if (!std::filesystem::is_directory(dir, ec)) continue;
        ec.clear();
        const std::filesystem::path norm_dir = std::filesystem::weakly_canonical(dir, ec);
        const std::string dir_key = ec ? dir.lexically_normal().string() : norm_dir.string();
        if (!seen_dirs.insert(dir_key).second) continue;

        ec.clear();
        std::filesystem::directory_iterator it(dir, std::filesystem::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const std::filesystem::directory_iterator end; it != end; it.increment(ec)) {
            if (ec) {
                ec.clear();
                continue;
            }
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const std::filesystem::path p = it->path();
            const std::string low = to_lower_ascii(p.filename().string());
            if (low.size() < 11 || low.find("mmproj") == std::string::npos ||
                low.compare(low.size() - 5, 5, ".gguf") != 0) {
                continue;
            }
            const std::string full = p.string();
            if (!seen_files.insert(full).second) continue;
            cands.push_back({rank_mmproj_filename(low), di, low, full});
        }
    }

    if (cands.empty()) return {};

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.rank != b.rank) return a.rank < b.rank;
        if (a.dir_idx != b.dir_idx) return a.dir_idx < b.dir_idx;
        if (a.low_name != b.low_name) return a.low_name < b.low_name;
        return a.path < b.path;
    });

    const char* expected_proj_str = projector_kind_name(expected_projector);
    std::string last_reason;
    for (const Cand& c : cands) {
        Mmproj mp;
        std::string open_err;
        if (!mp.open(c.path, open_err, expected_proj_str)) {
            last_reason = c.path + ": " + open_err;
            continue;
        }
        if (expected_projector != ProjectorKind::Unknown && mp.kind() != expected_projector) {
            last_reason = c.path + ": projector mismatch (got '" + mp.projector() + "')";
            mp.release();
            continue;
        }
        if (expected_n_embd > 0 && mp.hp().proj != expected_n_embd) {
            last_reason = c.path + ": projection_dim " + std::to_string(mp.hp().proj) + " != expected " +
                          std::to_string(expected_n_embd);
            mp.release();
            continue;
        }
        mp.release();
        return c.path;
    }

    if (diag_err && !last_reason.empty()) *diag_err = last_reason;
    return {};
}

}  // namespace slender::vision
