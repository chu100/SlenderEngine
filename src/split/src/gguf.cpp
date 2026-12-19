#include "gguf.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <regex>
#include <stdexcept>
#include <thread>

#include "env.hpp"
#include "tensor_convert.hpp"

#include "fnx_ns.hpp"
namespace FNX_NS {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4};
        case T_F16: return {1, 2};
        case T_BF16: return {1, 2};
        case T_Q4_0: return {32, 18};
        case T_Q4_1: return {32, 20};
        case T_Q5_0: return {32, 22};
        case T_Q5_1: return {32, 24};
        case T_Q8_0: return {32, 34};
        case T_Q8_1: return {32, 36};
        case T_Q2_K: return {256, 84};
        case T_Q3_K: return {256, 110};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ4_NL: return {32, 18};
        case T_IQ3_XXS: return {256, 98};
        case T_IQ3_S: return {256, 110};
        case T_IQ2_S: return {256, 82};
        case T_IQ4_XS: return {256, 136};
        case T_Q2_0: return {64, 18};
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

namespace {
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T> T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*) p, n);
        p += n;
        return s;
    }
};

int scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return -1;
}

int64_t read_int(Cur& c, uint32_t t) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>();
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
    }
    throw std::runtime_error("gguf: not an integer type");
}
}  // namespace

Gguf::Gguf(const std::string& first, OpenMode mode) {
    std::smatch m;
    static const std::regex split(R"((.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
    if (mode != OpenMode::SingleFile && std::regex_match(first, m, split)) {
        const int n = std::stoi(m[4]);
        for (int i = 1; i <= n; ++i) {
            char num[8];
            std::snprintf(num, sizeof num, "%05d", i);
            const std::string p = m[1].str() + num + m[3].str() + m[4].str() + m[5].str();
            if (mode == OpenMode::AllowMissingPle && i == n && n >= 2 && !fnx_file_readable(p.c_str())) {
                std::fprintf(stderr,
                             "slenderengine: GGUF split %s not found; assuming it only holds "
                             "per_layer_token_embd.weight (supplied via --ple-gguf)\n",
                             p.c_str());
                continue;
            }
            load_shard(p, i == 1);
        }
    } else {
        load_shard(first, true);
    }
    convert_small_tensors();
}

// A file with routed experts in the IQ types or Slender's 2-bit type (the ISTA IQ3_S set) also keeps its dense matrices, routers,
// embeddings and projections in K-quants, IQ4_XS and BF16, which the engine does not read. Those are dequantized and written
// again as Q8_0 (F32 for the small ones), once, here; the routed experts are left as they are. A file without such experts
// (UD-Q4_K_XL, Q8_0) is not touched at all: the check below is the only difference for it.
void Gguf::convert_small_tensors() {
    bool mixed = false;
    bool has_q6k_exps = false;
    for (const auto& kv : tensors_) {
        mixed |= kv.second.type == T_IQ2_S || kv.second.type == T_IQ3_XXS || kv.second.type == T_IQ3_S ||
                 (kv.second.type == T_Q2_0 && kv.second.name != "per_layer_token_embd.weight");
        has_q6k_exps |= (kv.second.type == T_Q6_K && kv.second.name.find("_exps.weight") != std::string::npos &&
                         kv.second.name.find("shexp") == std::string::npos);
    }
    iq_experts_ = mixed;
#if !(defined(FNX_QWEN4) && FNX_QWEN4)
    if (!mixed && !has_q6k_exps) return;
#endif
    struct ConvTask {
        Tensor* t = nullptr;
        uint32_t target = 0;
        bool repack_q2 = false;
        size_t out_idx = 0;
        size_t src_row_bytes = 0;
        size_t dst_row_bytes = 0;
        int64_t nrows = 0;
        int64_t row_elems = 0;
        bool chunked = false;
    };
    std::vector<ConvTask> tasks;
    int q6k_exps = 0;
    for (auto& kv : tensors_) {
        Tensor& t = kv.second;
        if (t.type == T_Q2_0 && t.name != "per_layer_token_embd.weight") {
            ConvTask tk;
            tk.t = &t;
            tk.target = T_Q4_0;
            tk.repack_q2 = true;
            tk.out_idx = owned_.size();
            owned_.emplace_back();
            tasks.push_back(tk);
            continue;
        }
        if (t.type == T_Q6_K && t.name.find("_exps.weight") != std::string::npos && t.name.find("shexp") == std::string::npos) {
            ConvTask tk;
            tk.t = &t;
            tk.target = T_Q8_0;
            tk.out_idx = owned_.size();
            owned_.emplace_back();
            tasks.push_back(tk);
            ++q6k_exps;
            continue;
        }
#if !(defined(FNX_QWEN4) && FNX_QWEN4)
        if (!mixed) continue;
#endif
        const uint32_t want = conv::wanted_type(t.name);
        if (want == 0xFFFFFFFFu || want == t.type) continue;
        ConvTask tk;
        tk.t = &t;
        tk.target = want;
        tk.out_idx = owned_.size();
        owned_.emplace_back();
        tasks.push_back(tk);
    }
    if (tasks.empty()) return;

    const auto t0 = std::chrono::steady_clock::now();

    // Split large tensors by rows into ~2M-element chunks so all 16 threads saturate even a single
    // large matrix (e.g. output.weight or Q6_K routed experts) with bounded per-thread float scratch.
    struct ChunkJob {
        size_t task_idx = 0;
        int64_t r0 = -1;
        int64_t r1 = -1;
    };
    std::vector<ChunkJob> jobs;
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        ConvTask& tk = tasks[ti];
        Tensor& t = *tk.t;
        if (tk.repack_q2) {
            jobs.push_back(ChunkJob{ti, -1, -1});
            continue;
        }
        const TypeInfo from = type_info(t.type);
        size_t total_el = 1;
        for (int d = 0; d < 4; ++d) total_el *= (size_t) t.ne[d];
        if (total_el % (size_t) from.block != 0)
            throw std::runtime_error(t.name + ": not a whole number of blocks");
        if (tk.target == T_Q8_0 && t.ne[0] % 32 != 0)
            throw std::runtime_error(t.name + ": rows are not a whole number of Q8_0 blocks");
        if (t.ne[0] % from.block == 0 && (tk.target == T_Q8_0 || tk.target == T_F32)) {
            tk.chunked = true;
            tk.row_elems = t.ne[0];
            tk.nrows = t.nrows();
            tk.src_row_bytes = t.row_bytes();
            tk.dst_row_bytes = (tk.target == T_F32) ? ((size_t) t.ne[0] * 4u) : ((size_t) (t.ne[0] / 32) * 34u);
            owned_[tk.out_idx].resize((size_t) tk.nrows * tk.dst_row_bytes);
            const int64_t rows_per_chunk = (std::max)(int64_t{1}, (int64_t) (2u << 20) / tk.row_elems);
            for (int64_t r = 0; r < tk.nrows; r += rows_per_chunk) {
                jobs.push_back(ChunkJob{ti, r, (std::min)(tk.nrows, r + rows_per_chunk)});
            }
        } else {
            jobs.push_back(ChunkJob{ti, -1, -1});
        }
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t n_threads = (std::min)(size_t{16}, (std::min)(jobs.size(), (std::max)(size_t{1}, (size_t) hw)));
    std::atomic<size_t> next_job{0};
    std::vector<std::exception_ptr> errs(n_threads);
    auto worker = [&](size_t tid) {
        std::vector<float> scratch;
        try {
            for (size_t ji; (ji = next_job.fetch_add(1, std::memory_order_relaxed)) < jobs.size();) {
                const ChunkJob& j = jobs[ji];
                ConvTask& tk = tasks[j.task_idx];
                std::vector<uint8_t>& out = owned_[tk.out_idx];
                if (tk.repack_q2) {
                    conv::repack_q2_0_to_q4_0(*tk.t, out);
                } else if (!tk.chunked) {
                    conv::convert(*tk.t, tk.target, out);
                } else {
                    const size_t nr = (size_t) (j.r1 - j.r0);
                    const size_t n_el = nr * (size_t) tk.row_elems;
                    if (scratch.size() < n_el) scratch.resize(n_el);
                    const uint8_t* src = tk.t->data + (size_t) j.r0 * tk.src_row_bytes;
                    uint8_t* dst = out.data() + (size_t) j.r0 * tk.dst_row_bytes;
                    conv::dequantize(tk.t->type, src, n_el, scratch.data());
                    if (tk.target == T_F32) {
                        std::memcpy(dst, scratch.data(), n_el * 4u);
                    } else {
                        conv::quantize_q8_0(scratch.data(), n_el, dst);
                    }
                }
            }
        } catch (...) {
            errs[tid] = std::current_exception();
            next_job.store(jobs.size(), std::memory_order_relaxed);
        }
    };

    if (n_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(n_threads);
        for (size_t tid = 0; tid < n_threads; ++tid) th.emplace_back(worker, tid);
        for (auto& t : th) t.join();
    }
    for (const auto& ep : errs)
        if (ep) std::rethrow_exception(ep);

    for (ConvTask& tk : tasks) {
        if (tk.chunked) {
            Tensor& t = *tk.t;
            std::vector<uint8_t>& out = owned_[tk.out_idx];
            t.type = tk.target;
            t.data = out.data();
            t.nbytes = out.size();
            t.shard = -1;
            t.offset = 0;
        }
    }
    converted_ += (int) tasks.size();
    const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (converted_ > 0)
        std::fprintf(stderr, "gguf: %d tensors converted to Q8_0/F32 in %.2f s (%zu threads, %d Q6_K routed expert tensors -> Q8_0)\n",
                     converted_, dt_s, n_threads, q6k_exps);
}

Gguf::~Gguf() = default;

void Gguf::load_shard(const std::string& path, bool meta) {
    FnxMmap mp;
    std::string merr;
    if (!mp.open(path, merr, true)) throw std::runtime_error("gguf: " + merr);
    maps_.push_back(std::move(mp));
    const FnxMmap& cur_map = maps_.back();
    Cur c{(const uint8_t*) cur_map.data, (const uint8_t*) cur_map.data + cur_map.size};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);
    c.get<uint32_t>();
    const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        if (meta) keys_.insert(key);
        const uint32_t vt = c.get<uint32_t>();
        if (vt == 8) {
            std::string v = c.str();
            if (meta) strs_[key] = std::move(v);
        } else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            if (et == 8) {
#if FNX_27B   // the tokenizer's tokens: the 27B finds its image-pad token there (Flash-Next's GGUF names it)
                if (meta && key == "tokenizer.ggml.tokens") {
                    std::vector<std::string> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = c.str();
                    str_arrays_[key] = std::move(v);
                } else
#endif
                for (uint64_t k = 0; k < n; ++k) c.str();
            } else {
                const int sz = scalar_size(et);
                if (sz < 0) throw std::runtime_error("gguf: nested array in " + key);
                if (meta && et != 6 && et != 12) {
                    std::vector<int64_t> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = read_int(c, et);
                    int_arrays_[key] = std::move(v);
                } else {
                    c.p += n * (uint64_t) sz;
                }
            }
        } else if (vt == 6) {
            const float v = c.get<float>();
            if (meta) floats_[key] = v;
        } else if (vt == 12) {
            const double v = c.get<double>();
            if (meta) floats_[key] = v;
        } else {
            const int64_t v = read_int(c, vt);
            if (meta) ints_[key] = v;
            if (key == "general.alignment") {
                if (v < 1) throw std::runtime_error("gguf: general.alignment " + std::to_string(v) + " in " + path);
                align = (uint64_t) v;
            }
        }
    }
    std::vector<Tensor> ts;
    std::vector<uint64_t> offs;
    for (uint64_t i = 0; i < n_t; ++i) {
        Tensor t;
        t.name = c.str();
        const uint32_t n_dims = c.get<uint32_t>();
        if (n_dims < 1 || n_dims > 4)
            throw std::runtime_error("gguf: tensor " + t.name + " has " + std::to_string(n_dims) + " dimensions in " +
                                     path + " (1 to 4 allowed)");
        t.n_dims = (int) n_dims;
        for (int d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = c.get<uint64_t>();
            if (ne < 1 || ne > (uint64_t) INT64_MAX)
                throw std::runtime_error("gguf: tensor " + t.name + " has size " + std::to_string(ne) +
                                         " in dimension " + std::to_string(d) + " in " + path);
            t.ne[d] = (int64_t) ne;
        }
        t.type = c.get<uint32_t>();
        offs.push_back(c.get<uint64_t>());
        ts.push_back(t);
    }
    const uint64_t data0 = ((uint64_t) (c.p - (const uint8_t*) cur_map.data) + align - 1) / align * align;
    for (size_t i = 0; i < ts.size(); ++i) {
        Tensor& t = ts[i];
        const TypeInfo ti = type_info(t.type);
        // element count, byte count and end offset in checked arithmetic: a wrapped product would pass the end check
        uint64_t n_el = 1, nbytes = 0, end = 0;
        for (int d = 0; d < 4; ++d)
            if (fnx_mul_overflow_u64(n_el, (uint64_t) t.ne[d], &n_el))
                throw std::runtime_error("gguf: tensor " + t.name + "'s element count overflows in " + path);
        if (fnx_mul_overflow_u64(n_el / ti.block, (uint64_t) ti.bytes, &nbytes) ||
            fnx_add_overflow_u64(data0, offs[i], &end) || fnx_add_overflow_u64(end, nbytes, &end) ||
            end > cur_map.size)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of " + path);
        t.nbytes = (size_t) nbytes;
        t.data = (const uint8_t*) cur_map.data + data0 + offs[i];
        t.shard = (int) maps_.size() - 1;
        t.offset = data0 + offs[i];
        tensors_[t.name] = t;
    }
}

const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    if (const Tensor* p = find(name)) return *p;
    throw std::runtime_error("gguf: no tensor " + name);
}
bool Gguf::has(const std::string& key) const { return ints_.count(key) || floats_.count(key) || int_arrays_.count(key); }
int64_t Gguf::i(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf: no integer key " + key);
    return it->second;
}
double Gguf::f(const std::string& key) const {
    auto it = floats_.find(key);
    if (it == floats_.end()) throw std::runtime_error("gguf: no float key " + key);
    return it->second;
}
const std::string& Gguf::s(const std::string& key) const {
    auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf: no string key " + key);
    return it->second;
}
#if FNX_27B
const std::vector<std::string>& Gguf::tokens() const {
    auto it = str_arrays_.find("tokenizer.ggml.tokens");
    if (it == str_arrays_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second;
}
#endif

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    auto it = int_arrays_.find(key);
    if (it == int_arrays_.end()) throw std::runtime_error("gguf: no integer array " + key);
    return it->second;
}

// ---------------------------------------------------------------- Stager
namespace {
constexpr uint64_t PAGE = 4096;
constexpr uint64_t PIECE = 16ull << 20;   // 4 threads x 16 MiB: 3.4 GB/s from the NVMe; more of either did not read faster
constexpr int READERS = 4;
constexpr uint64_t MERGE_GAP = 1ull << 20;   // tensors closer than this in a file are read as one range
}  // namespace

Stager::Stager(const Gguf& g, std::vector<Group> groups, int consumers, int ahead) : g_(g), consumers_(consumers), ahead_(ahead) {
    if (consumers < 1 || ahead < 1) throw std::runtime_error("stager: needs a consumer and a group ahead");
#if !defined(_WIN32)
    bool no_direct = false;
    for (int s = 0; s < g.shards(); ++s) {
        const int pf = ::open(g.shard_path(s).c_str(), O_RDONLY);
        if (pf < 0) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        plain_fd_.push_back(pf);
        // a file system without O_DIRECT (tmpfs) is read through the page cache: the same bytes, only slower
        const int df = ::open(g.shard_path(s).c_str(), O_RDONLY | O_DIRECT);
        if (df < 0 && errno != EINVAL) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        no_direct |= df < 0;
        direct_fd_.push_back(df);
    }
    if (no_direct) std::fprintf(stderr, "gguf: the model's file system refuses O_DIRECT: read through the page cache\n");
#endif
    groups_.resize(groups.size());
    for (size_t i = 0; i < groups.size(); ++i) {
        G& gr = groups_[i];
        gr.spec = std::move(groups[i]);
        gr.left = consumers;
        std::vector<const Tensor*> ts;
        for (const std::string& n : gr.spec.names) {
            const Tensor& t = g.t(n);
            if (t.shard < 0) {
                if (!t.data) throw std::runtime_error("stager: " + n + " is not in a file");
                gr.t[n] = t;   // converted at load: nothing to read
                gr.fixed.insert(n);
                continue;
            }
            ts.push_back(&t);
        }
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset; });
        for (const Tensor* t : ts) {
            const uint64_t a = t->offset / PAGE * PAGE, e = (t->offset + t->nbytes + PAGE - 1) / PAGE * PAGE;
            Span* last = gr.spans.empty() ? nullptr : &gr.spans.back();
            if (last && last->shard == t->shard && a <= last->off + last->len + MERGE_GAP) {
                last->len = std::max(last->len, e - last->off);
            } else {
                if (last) gr.bytes += last->len;
                gr.spans.push_back(Span{t->shard, a, e - a, 0});
                gr.spans.back().at = gr.bytes;
            }
        }
        if (!gr.spans.empty()) gr.bytes += gr.spans.back().len;
        // each tensor's copy, its data an offset into the buffer until the buffer is there (read_group)
        for (const Tensor* t : ts) {
            const Span* sp = nullptr;
            for (const Span& s : gr.spans)
                if (s.shard == t->shard && t->offset >= s.off && t->offset + t->nbytes <= s.off + s.len) sp = &s;
            if (!sp) throw std::runtime_error("stager: " + t->name + " fell outside its group's ranges");
            Tensor c = *t;
            c.data = (const uint8_t*) (uintptr_t) (sp->at + (t->offset - sp->off));
            gr.t[t->name] = c;
        }
        buf_bytes_ = std::max(buf_bytes_, gr.bytes);
    }
#if !defined(_WIN32)
    // Smart page-cache read policy (SLENDER_READ_CACHED / FNX_READ_CACHED: auto | 1 | 0):
    // When sufficient RAM is available, read through plain_fd_ so Linux populates & serves
    // subsequent loads from the page cache at ~15-30 GB/s instead of repeated O_DIRECT disk reads.
    {
        size_t staged_bytes = 0, model_bytes = 0;
        for (const G& gr : groups_) staged_bytes += gr.bytes;
        for (int s = 0; s < g.shards(); ++s) model_bytes += g.shard_size(s);
        const char* rc_env = env_raw("FNX_READ_CACHED");
        bool read_cached = false;
        const int64_t avail_ram = fnx_avail_ram_bytes();
        if (rc_env && (std::strcmp(rc_env, "0") == 0 || std::strcmp(rc_env, "off") == 0 || std::strcmp(rc_env, "false") == 0)) {
            read_cached = false;
        } else if (rc_env && (std::strcmp(rc_env, "1") == 0 || std::strcmp(rc_env, "on") == 0 || std::strcmp(rc_env, "true") == 0)) {
            read_cached = true;
        } else {
            // auto: enable page-cache reading when available RAM comfortably fits the file(s).
            // For all-VRAM Qwen4 (no host expert copies), 1.15x staged + 2 GiB headroom suffices;
            // otherwise require >= 2.2x model_bytes so page cache + host expert copies never thrash.
            const bool full_fit = (avail_ram > 0 && (double) avail_ram >= 2.2 * (double) model_bytes);
#if defined(FNX_QWEN4) && FNX_QWEN4
            const char* ram_s = env_raw("FNX_EXPERT_RAM_GIB");
            const bool no_host_experts = (ram_s == nullptr || std::strcmp(ram_s, "off") == 0);
            const bool all_vram_fit = no_host_experts && avail_ram > 0 &&
                                      (double) avail_ram >= 1.15 * (double) staged_bytes + (double) (2ull << 30);
            read_cached = full_fit || all_vram_fit;
#else
            read_cached = full_fit;
#endif
        }
        if (read_cached) {
            for (G& gr : groups_) gr.spec.cached = true;
            for (int pf : plain_fd_) ::posix_fadvise(pf, 0, 0, POSIX_FADV_SEQUENTIAL);
            std::fprintf(stderr,
                         "gguf: smart page-cache read ON (avail %.1f GiB, staged %.1f GiB, model %.1f GiB; set SLENDER_READ_CACHED=0 for O_DIRECT)\n",
                         avail_ram > 0 ? (double) avail_ram / (double) (1ull << 30) : -1.0,
                         (double) staged_bytes / (double) (1ull << 30),
                         (double) model_bytes / (double) (1ull << 30));
        }
    }
#endif
    reader_ = std::thread([this] { run(); });
}

Stager::~Stager() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = "stager: closed";
    }
    cv_.notify_all();
    reader_.join();
    for (G& gr : groups_) fnx_aligned_free(gr.buf);
    for (uint8_t* b : free_) fnx_aligned_free(b);
#if !defined(_WIN32)
    for (int fd : plain_fd_) ::close(fd);
    for (int fd : direct_fd_)
        if (fd >= 0) ::close(fd);
#endif
}

void Stager::run() {
    for (G& gr : groups_) {
        uint8_t* buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return held_ < ahead_ || !error_.empty(); });
            if (!error_.empty()) return;
            ++held_;
            if (!free_.empty()) buf = free_.back(), free_.pop_back();
        }
        try {
            if (!buf) {
                void* p = fnx_aligned_alloc((size_t) PAGE, (size_t) (std::max)(buf_bytes_, (size_t) PAGE));
                if (!p)
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
                buf = (uint8_t*) p;
            }
            gr.buf = buf;
            read_group(gr);
        } catch (const std::exception& e) {
            abort(e.what());
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gr.ready = true;
        }
        cv_.notify_all();
    }
}

// the group's ranges in PIECE-sized pieces, READERS threads taking the next piece: one wholly in the page cache read
// through it (no disk), any other past it, so a cold model does not also fill the page cache (the loader keeps its
// own copies; Q8_0's file and copies together do not fit in RAM)
void Stager::read_group(G& gr) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Piece { const Span* s; uint64_t k; };
    std::vector<Piece> pieces;
    for (const Span& s : gr.spans)
        for (uint64_t k = 0; k < s.len; k += PIECE) pieces.push_back(Piece{&s, k});
    std::atomic<size_t> next{0};
    const int n_readers = gr.spec.cached ? (std::min)(8, (int) (std::max)(size_t{1}, pieces.size())) : READERS;
    std::vector<std::string> errs((size_t) n_readers);
    std::vector<std::thread> th;
    for (int r = 0; r < n_readers; ++r)
        th.emplace_back([&, r] {
#if !defined(_WIN32)
            std::vector<unsigned char> inc(PIECE / PAGE);
#endif
            try {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Span& s = *pieces[i].s;
                    const uint64_t fo = s.off + pieces[i].k, n = (std::min)(PIECE, s.len - pieces[i].k);
                    const uint64_t file = g_.shard_size(s.shard), valid = (std::min)(n, file - fo);   // the span's last page may pass the end
                    uint8_t* dst = gr.buf + s.at + pieces[i].k;
#if defined(_WIN32)
                    std::memcpy(dst, g_.shard_base(s.shard) + fo, (size_t) valid);
                    cache_bytes_ += valid;
#else
                    if (mincore((void*) (g_.shard_base(s.shard) + fo), valid, inc.data()) != 0)
                        throw std::runtime_error(std::string("stager: mincore: ") + std::strerror(errno));
                    bool in_core = true;
                    for (uint64_t p = 0; p < (valid + PAGE - 1) / PAGE; ++p) in_core &= (inc[p] & 1);
                    if (in_core) {
                        // Already resident in Linux page cache: zero-syscall direct memcpy at full DDR bandwidth.
                        std::memcpy(dst, g_.shard_base(s.shard) + fo, (size_t) valid);
                        cache_bytes_ += valid;
                        continue;
                    }
                    const bool use_plain = gr.spec.cached || direct_fd_[(size_t) s.shard] < 0;
                    const int fd = use_plain ? plain_fd_[(size_t) s.shard] : direct_fd_[(size_t) s.shard];
                    const uint64_t want = use_plain ? valid : n;
                    uint64_t got = 0;
                    while (got < valid) {
                        // O_DIRECT reads whole pages: the last piece of a file asks past its end and gets what is there
                        const ssize_t k = ::pread(fd, dst + got, (size_t) (want - got), (off_t) (fo + got));
                        if (k < 0 && errno == EINTR) continue;
                        if (k <= 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(fo + got) + ": " +
                                                     (k < 0 ? std::strerror(errno) : "end of file"));
                        got += (uint64_t) k;
                    }
                    disk_bytes_ += valid;
#endif
                }
            } catch (const std::exception& e) {
                errs[(size_t) r] = e.what();
                next = pieces.size();
            }
        });
    for (auto& t : th) t.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    for (auto& [name, t] : gr.t)
        if (!gr.fixed.count(name)) t.data = gr.buf + (uintptr_t) t.data;
    read_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const Tensor& Stager::t(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    const auto it = gr.t.find(name);
    if (it == gr.t.end()) throw std::runtime_error("stager: " + name + " is not in group " + std::to_string(group));
    return it->second;
}

const Tensor* Stager::find(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    const auto it = gr.t.find(name);
    return it == gr.t.end() ? nullptr : &it->second;
}

void Stager::done(int group) {
    G& gr = groups_.at((size_t) group);
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
        if (!error_.empty()) return;   // ending anyway: the buffers are freed by the destructor
        if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " given back twice");
        if (--gr.left) return;
        free_.push_back(gr.buf);
        gr.buf = nullptr;
        --held_;
    }
    cv_.notify_all();
}

void Stager::abort(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why;
    }
    cv_.notify_all();
}

}  // namespace fnx
