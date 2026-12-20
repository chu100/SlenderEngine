// src/models/nemochonk/nc_expert_bank.cpp - aligned routed-expert bank reader and packer.
#include "nc_expert_bank.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "slender/kernels/code_strips.hpp"

namespace slender::nemochonk {

uint64_t expert_record_offset(int moe_block_ordinal, int expert) {
    if (moe_block_ordinal < 0 || moe_block_ordinal >= kNumMoEBlocks)
        throw std::out_of_range("expert bank: MoE block ordinal out of range");
    if (expert < 0 || expert >= kExpertsPerBlock) throw std::out_of_range("expert bank: expert index out of range");
    return ((uint64_t) moe_block_ordinal * (uint64_t) kExpertsPerBlock + (uint64_t) expert) * kExpertRecordBytes;
}

bool validate_expert_bank_size(uint64_t bytes, int num_moe_blocks, std::string& err) {
    if (num_moe_blocks < 0 || num_moe_blocks > kNumMoEBlocks) {
        err = "expert bank: MoE block count out of range";
        return false;
    }
    const uint64_t expected = (uint64_t) num_moe_blocks * kMoEBlockBytes;
    if (bytes != expected) {
        err = "expert bank: expected " + std::to_string(expected) + " bytes for " + std::to_string(num_moe_blocks) +
              " MoE blocks, got " + std::to_string(bytes);
        return false;
    }
    return true;
}

bool ExpertBank::open(const std::string& path, int num_moe_blocks, std::string& err) {
    if (num_moe_blocks < 0 || num_moe_blocks > kNumMoEBlocks) {
        err = "expert bank: MoE block count out of range";
        return false;
    }
    return open_records(path, (uint64_t) num_moe_blocks * (uint64_t) kExpertsPerBlock, err);
}

bool ExpertBank::open_records(const std::string& path, uint64_t expected_records, std::string& err) {
    close();
    std::string open_err;
    if (!file_.open(path, open_err)) {
        err = "expert bank: " + open_err;
        return false;
    }
    const uint64_t expected_bytes = expected_records * kExpertRecordBytes;
    const uint64_t actual = file_.size();
    if (actual != expected_bytes) {
        err = "expert bank: expected " + std::to_string(expected_bytes) + " bytes for " +
              std::to_string(expected_records) + " records, got " + std::to_string(actual);
        file_.close();
        return false;
    }
    size_ = actual;
    records_ = expected_records;
    open_ = true;
    return true;
}

void ExpertBank::close() {
    if (open_) file_.close();
    open_ = false;
    size_ = 0;
    records_ = 0;
}

bool ExpertBank::read_at(uint64_t offset, uint64_t length, uint8_t* dst, std::string& err) {
    if (!open_) {
        err = "expert bank: not open";
        return false;
    }
    if (dst == nullptr) {
        err = "expert bank: null destination";
        return false;
    }
    if (offset % slender::platform::DirectFile::alignment() != 0 || length % slender::platform::DirectFile::alignment() != 0 ||
        (reinterpret_cast<uintptr_t>(dst) % slender::platform::DirectFile::alignment()) != 0) {
        err = "expert bank: offset, length and destination must be 4K-aligned";
        return false;
    }
    if (length > std::numeric_limits<uint32_t>::max()) {
        err = "expert bank: read is too large for DirectFile";
        return false;
    }
    if (offset > size_ || length > size_ - offset) {
        err = "expert bank: read is past the end of the bank";
        return false;
    }
    if (!file_.submit(offset, dst, (uint32_t) length, 0, err)) return false;
    slender::platform::Completion completion;
    while (true) {
        const int got = file_.wait(&completion, 1, -1);
        if (got > 0) break;
        if (got < 0) {
            err = "expert bank: DirectFile wait failed";
            return false;
        }
    }
    if (!completion.ok || completion.bytes != (uint32_t) length) {
        err = "expert bank: short or failed DirectFile read";
        return false;
    }
    return true;
}

bool ExpertBank::read_record(uint64_t record, uint8_t* dst, std::string& err) {
    if (!open_ || record >= records_) {
        err = "expert bank: record index out of range";
        return false;
    }
    return read_at(record * kExpertRecordBytes, kExpertRecordBytes, dst, err);
}

bool read_expert_from_safetensors(const NemochonkCheckpoint& checkpoint, const NemochonkConfig& cfg,
                                  int moe_block_ordinal, int expert, uint8_t* dst, uint64_t dst_bytes,
                                  std::string& err) {
    if (dst == nullptr) {
        err = "expert thin-pack: null destination buffer";
        return false;
    }
    if (expert < 0 || expert >= cfg.num_experts) {
        err = "expert thin-pack: expert index out of range";
        return false;
    }
    if (cfg.expert_hidden_dim <= 0 || cfg.expert_latent_dim <= 0 ||
        (cfg.expert_hidden_dim % 32) != 0 || (cfg.expert_latent_dim % 32) != 0) {
        err = "expert thin-pack: invalid expert dimensions in config";
        return false;
    }
    const uint64_t w1_codes = (uint64_t) cfg.expert_hidden_dim * (uint64_t) cfg.expert_latent_dim / 2;
    const uint64_t w1_scales = (uint64_t) cfg.expert_hidden_dim * (uint64_t) (cfg.expert_latent_dim / 32);
    const uint64_t w2_codes = (uint64_t) cfg.expert_latent_dim * (uint64_t) cfg.expert_hidden_dim / 2;
    const uint64_t w2_scales = (uint64_t) cfg.expert_latent_dim * (uint64_t) (cfg.expert_hidden_dim / 32);
    const uint64_t total = w1_codes + w1_scales + w2_codes + w2_scales;
    if (dst_bytes < total) {
        err = "expert thin-pack: destination buffer too small (need " + std::to_string(total) + " bytes, got " +
              std::to_string(dst_bytes) + ")";
        return false;
    }
    int mixer_sublayer = -1;
    int ordinal = -1;
    for (const BlockDesc& block : cfg.blocks) {
        if (!block.is_moe()) continue;
        ++ordinal;
        if (ordinal == moe_block_ordinal) {
            mixer_sublayer = block.mixer_sublayer;
            break;
        }
    }
    if (mixer_sublayer < 0) {
        err = "expert thin-pack: MoE block ordinal out of range";
        return false;
    }
    struct Part {
        const char* suffix;
        uint64_t bytes;
    };
    const Part parts[] = {
        {"w1.weight", w1_codes},
        {"w1.weight_scale", w1_scales},
        {"w2.weight", w2_codes},
        {"w2.weight_scale", w2_scales},
    };
    const std::string base = "layers." + std::to_string(mixer_sublayer) + ".experts." + std::to_string(expert) + ".";
    uint64_t offset = 0;
    for (const Part& part : parts) {
        const std::string name = base + part.suffix;
        const StTensor* tensor = nullptr;
        const uint8_t* data = checkpoint.tensor_bytes(name, &tensor, err);
        if (data == nullptr) return false;
        if (tensor->dtype != StDtype::U8 || tensor->bytes != part.bytes) {
            err = "expert thin-pack: unexpected dtype/shape for " + name;
            return false;
        }
        std::memcpy(dst + offset, data, (size_t) part.bytes);
        offset += part.bytes;
    }
    return true;
}

bool write_expert_bank_meta(const std::string& bank_path, ExpertBankLayout layout, int num_moe_blocks,
                            int experts_per_block, std::string& err) {
    const std::string meta_path = bank_path + ".meta";
    std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "expert bank meta: cannot create " + meta_path;
        return false;
    }
    const char* layout_str = (layout == ExpertBankLayout::Col4) ? "col4" : "raw";
    out << "{\n"
        << "  \"format\": \"nc_expert_bank\",\n"
        << "  \"version\": 1,\n"
        << "  \"layout\": \"" << layout_str << "\",\n"
        << "  \"record_bytes\": " << kExpertRecordBytes << ",\n"
        << "  \"blocks\": " << num_moe_blocks << ",\n"
        << "  \"experts_per_block\": " << experts_per_block << "\n"
        << "}\n";
    out.close();
    if (!out) {
        err = "expert bank meta: failed to close " + meta_path;
        return false;
    }
    return true;
}

bool read_expert_bank_meta_layout(const std::string& bank_path, ExpertBankLayout& out_layout) {
    out_layout = ExpertBankLayout::Raw;
    const std::string meta_path = bank_path + ".meta";
    std::ifstream in(meta_path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const size_t pos = text.find("\"layout\"");
    if (pos == std::string::npos) return false;
    const size_t colon = text.find(':', pos);
    if (colon == std::string::npos) return false;
    const size_t q1 = text.find('"', colon + 1);
    if (q1 == std::string::npos) return false;
    const size_t q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    const std::string val = text.substr(q1 + 1, q2 - q1 - 1);
    if (val == "col4") {
        out_layout = ExpertBankLayout::Col4;
        return true;
    }
    if (val == "raw") {
        out_layout = ExpertBankLayout::Raw;
        return true;
    }
    return false;
}

bool pack_expert_bank(const NemochonkCheckpoint& checkpoint, const NemochonkConfig& cfg, const std::string& out_path,
                      int first_moe_block, int moe_block_count, ExpertBankLayout layout, std::string& err,
                      const std::function<void(int, int)>& on_block) {
    if (first_moe_block < 0 || moe_block_count < 0 || first_moe_block + moe_block_count > kNumMoEBlocks) {
        err = "expert bank packer: block range out of range";
        return false;
    }
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "expert bank packer: cannot create " + out_path;
        return false;
    }
    struct Part {
        const char* suffix;
        uint64_t bytes;
    };
    static const Part kParts[] = {
        {"w1.weight", kExpertW1CodesBytes},
        {"w1.weight_scale", kExpertW1ScalesBytes},
        {"w2.weight", kExpertW2CodesBytes},
        {"w2.weight_scale", kExpertW2ScalesBytes},
    };
    std::vector<uint8_t> cs_w1_buf;
    std::vector<uint8_t> cs_w2_buf;
    int ordinal = -1;
    for (const BlockDesc& block : cfg.blocks) {
        if (!block.is_moe()) continue;
        ++ordinal;
        if (ordinal < first_moe_block || ordinal >= first_moe_block + moe_block_count) continue;
        const std::string prefix = "layers." + std::to_string(block.mixer_sublayer) + ".experts.";
        for (int expert = 0; expert < kExpertsPerBlock; ++expert) {
            const std::string base = prefix + std::to_string(expert) + ".";
            if (layout == ExpertBankLayout::Raw) {
                for (const Part& part : kParts) {
                    const std::string name = base + part.suffix;
                    const StTensor* tensor = nullptr;
                    const uint8_t* data = checkpoint.tensor_bytes(name, &tensor, err);
                    if (data == nullptr) return false;
                    if (tensor->dtype != StDtype::U8 || tensor->bytes != part.bytes) {
                        err = "expert bank packer: unexpected dtype/shape for " + name;
                        return false;
                    }
                    out.write(reinterpret_cast<const char*>(data), (std::streamsize) part.bytes);
                    if (!out) {
                        err = "expert bank packer: write failed for " + name;
                        return false;
                    }
                }
            } else {
                const uint8_t* ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                for (int p = 0; p < 4; ++p) {
                    const std::string name = base + kParts[p].suffix;
                    const StTensor* tensor = nullptr;
                    const uint8_t* data = checkpoint.tensor_bytes(name, &tensor, err);
                    if (data == nullptr) return false;
                    if (tensor->dtype != StDtype::U8 || tensor->bytes != kParts[p].bytes) {
                        err = "expert bank packer: unexpected dtype/shape for " + name;
                        return false;
                    }
                    ptrs[p] = data;
                }
                slender::kernels::IntGroups d1, d2;
                slender::kernels::StripLayout l1, l2;
                if (!slender::kernels::cs_from_mxfp4(ptrs[0], ptrs[1], 4096, 768,
                                                     slender::kernels::CodeOrder::Col4Interleaved, d1, l1, cs_w1_buf,
                                                     err)) {
                    return false;
                }
                if (!slender::kernels::cs_from_mxfp4(ptrs[2], ptrs[3], 768, 4096,
                                                     slender::kernels::CodeOrder::Col4Interleaved, d2, l2, cs_w2_buf,
                                                     err)) {
                    return false;
                }
                const uint64_t expected_w1 = kExpertW1CodesBytes + kExpertW1ScalesBytes;
                const uint64_t expected_w2 = kExpertW2CodesBytes + kExpertW2ScalesBytes;
                if (cs_w1_buf.size() != expected_w1 || cs_w2_buf.size() != expected_w2) {
                    err = "expert bank packer: Col4Interleaved record size mismatch";
                    return false;
                }
                out.write(reinterpret_cast<const char*>(cs_w1_buf.data()), (std::streamsize) cs_w1_buf.size());
                out.write(reinterpret_cast<const char*>(cs_w2_buf.data()), (std::streamsize) cs_w2_buf.size());
                if (!out) {
                    err = "expert bank packer: write failed for col4 expert " + std::to_string(expert);
                    return false;
                }
            }
        }
        if (on_block) on_block(ordinal, ordinal - first_moe_block + 1);
    }
    out.close();
    if (!out) {
        err = "expert bank packer: failed to close " + out_path;
        return false;
    }
    return true;
}

bool pack_expert_bank(const NemochonkCheckpoint& checkpoint, const NemochonkConfig& cfg, const std::string& out_path,
                      int first_moe_block, int moe_block_count, std::string& err,
                      const std::function<void(int, int)>& on_block) {
    return pack_expert_bank(checkpoint, cfg, out_path, first_moe_block, moe_block_count, ExpertBankLayout::Raw, err,
                            on_block);
}

bool pack_expert_bank(const std::string& checkpoint_dir, const std::string& out_path, std::string& err) {
    NemochonkConfig cfg;
    if (!load_nemochonk_params((std::filesystem::path(checkpoint_dir) / "params.json").string(), cfg, err))
        return false;
    NemochonkCheckpoint checkpoint;
    if (!checkpoint.open_dir(checkpoint_dir, err)) return false;
    return pack_expert_bank(checkpoint, cfg, out_path, 0, kNumMoEBlocks, err);
}

}  // namespace slender::nemochonk
