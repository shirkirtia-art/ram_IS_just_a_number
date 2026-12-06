#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "shared_basis_1t.cuh"

namespace vramx {

constexpr uint32_t VRAMX_CKPT_MAGIC = 0x56583154u; // "VX1T"
constexpr uint32_t VRAMX_CKPT_VERSION = 2u;        // v3.2: 512x512 SharedBasisMacroSlab format

// 64-byte aligned binary header for .vramx1t macro-tile transformer checkpoints
struct alignas(16) VramxCkptHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t num_basis;
    uint32_t max_seq_len;
    float rms_norm_eps;
    float rope_theta;
    uint32_t num_attn_slabs_per_layer;
    uint32_t num_ffn_slabs_per_expert;
    uint32_t total_slabs;
};

static_assert(sizeof(VramxCkptHeader) == 64, "VramxCkptHeader must be 64 bytes");

struct VramxCkptData {
    VramxCkptHeader hdr{};
    // Global 512-bit binary basis dictionaries ([num_basis * 8] uint64_t words each)
    std::vector<uint64_t> basis_u;
    std::vector<uint64_t> basis_v;
    std::vector<int8_t> embed_q8;
    std::vector<uint16_t> embed_scale;
    std::vector<int8_t> lm_head_q8;
    std::vector<uint16_t> lm_head_scale;
    std::vector<uint16_t> attn_norm;
    std::vector<uint16_t> ffn_norm;
    std::vector<uint16_t> final_norm;
    std::vector<uint16_t> router_w;
    std::vector<SharedBasisMacroSlab> slabs;

    uint32_t row_tiles() const { return hdr.hidden_dim / VRAMX_SB512_DIM; }
    uint32_t ffn_tiles() const { return hdr.ffn_dim / VRAMX_SB512_DIM; }
    uint32_t slabs_per_layer() const {
        return hdr.num_attn_slabs_per_layer + hdr.num_experts * hdr.num_ffn_slabs_per_expert;
    }

    // Offset within `slabs` for Attention projection proj_idx in {0=Q, 1=K, 2=V, 3=O}
    uint32_t attn_slab_offset(uint32_t layer, uint32_t proj_idx) const {
        uint32_t rt = row_tiles();
        return layer * slabs_per_layer() + proj_idx * (rt * rt);
    }

    // Offset within `slabs` for Expert FFN projection proj_idx in {0=Gate, 1=Up, 2=Down}
    uint32_t expert_slab_offset(uint32_t layer, uint32_t expert, uint32_t proj_idx) const {
        uint32_t rt = row_tiles();
        uint32_t ft = ffn_tiles();
        uint32_t per_proj = ft * rt;
        return layer * slabs_per_layer() + hdr.num_attn_slabs_per_layer +
               expert * hdr.num_ffn_slabs_per_expert + proj_idx * per_proj;
    }
};

namespace detail {

inline size_t pad16_bytes(size_t n) {
    return (16u - (n & 15u)) & 15u;
}

inline bool write_padded(std::ofstream& ofs, const void* ptr, size_t bytes) {
    if (bytes > 0u) {
        ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
    }
    static const uint8_t kZero[16] = {0};
    size_t pad = pad16_bytes(bytes);
    if (pad > 0u) {
        ofs.write(reinterpret_cast<const char*>(kZero), static_cast<std::streamsize>(pad));
    }
    return ofs.good();
}

inline bool read_padded(std::ifstream& ifs, void* ptr, size_t bytes) {
    if (bytes > 0u) {
        ifs.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(bytes));
    }
    size_t pad = pad16_bytes(bytes);
    if (pad > 0u) {
        ifs.seekg(static_cast<std::streamoff>(pad), std::ios::cur);
    }
    return ifs.good();
}

} // namespace detail

inline bool validate_ckpt_header(const VramxCkptHeader& h) {
    if (h.magic != VRAMX_CKPT_MAGIC || h.version != VRAMX_CKPT_VERSION) return false;
    if (h.vocab_size == 0u || h.hidden_dim == 0u || (h.hidden_dim % VRAMX_SB512_DIM) != 0u) return false;
    if (h.ffn_dim == 0u || (h.ffn_dim % VRAMX_SB512_DIM) != 0u) return false;
    if (h.num_layers == 0u || h.num_heads == 0u || (h.hidden_dim % h.num_heads) != 0u) return false;
    uint32_t head_dim = h.hidden_dim / h.num_heads;
    if ((head_dim & 1u) != 0u || head_dim > 256u) return false;
    if (h.num_experts == 0u || h.top_k == 0u || h.top_k > h.num_experts) return false;
    if (h.num_basis == 0u || h.max_seq_len == 0u) return false;
    uint32_t rt = h.hidden_dim / VRAMX_SB512_DIM;
    uint32_t ft = h.ffn_dim / VRAMX_SB512_DIM;
    uint32_t expected_attn = 4u * rt * rt;
    uint32_t expected_ffn = 3u * ft * rt;
    uint32_t expected_total = h.num_layers * (expected_attn + h.num_experts * expected_ffn);
    if (h.num_attn_slabs_per_layer != expected_attn) return false;
    if (h.num_ffn_slabs_per_expert != expected_ffn) return false;
    if (h.total_slabs != expected_total) return false;
    return true;
}

inline bool save_vramx_ckpt(const std::string& path, const VramxCkptData& ckpt) {
    if (!validate_ckpt_header(ckpt.hdr)) return false;
    const VramxCkptHeader& h = ckpt.hdr;
    const size_t dict_words = static_cast<size_t>(h.num_basis) * VRAMX_SB512_BASIS_WORDS;
    if (ckpt.basis_u.size() != dict_words || ckpt.basis_v.size() != dict_words) return false;
    if (ckpt.embed_q8.size() != static_cast<size_t>(h.vocab_size) * h.hidden_dim) return false;
    if (ckpt.embed_scale.size() != h.vocab_size) return false;
    if (ckpt.lm_head_q8.size() != static_cast<size_t>(h.vocab_size) * h.hidden_dim) return false;
    if (ckpt.lm_head_scale.size() != h.vocab_size) return false;
    if (ckpt.attn_norm.size() != static_cast<size_t>(h.num_layers) * h.hidden_dim) return false;
    if (ckpt.ffn_norm.size() != static_cast<size_t>(h.num_layers) * h.hidden_dim) return false;
    if (ckpt.final_norm.size() != h.hidden_dim) return false;
    if (ckpt.router_w.size() != static_cast<size_t>(h.num_layers) * h.num_experts * h.hidden_dim) return false;
    if (ckpt.slabs.size() != h.total_slabs) return false;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;

    if (!detail::write_padded(ofs, &h, sizeof(h))) return false;
    if (!detail::write_padded(ofs, ckpt.basis_u.data(), ckpt.basis_u.size() * sizeof(uint64_t))) return false;
    if (!detail::write_padded(ofs, ckpt.basis_v.data(), ckpt.basis_v.size() * sizeof(uint64_t))) return false;
    if (!detail::write_padded(ofs, ckpt.embed_q8.data(), ckpt.embed_q8.size() * sizeof(int8_t))) return false;
    if (!detail::write_padded(ofs, ckpt.embed_scale.data(), ckpt.embed_scale.size() * sizeof(uint16_t))) return false;
    if (!detail::write_padded(ofs, ckpt.lm_head_q8.data(), ckpt.lm_head_q8.size() * sizeof(int8_t))) return false;
    if (!detail::write_padded(ofs, ckpt.lm_head_scale.data(), ckpt.lm_head_scale.size() * sizeof(uint16_t))) return false;
    if (!detail::write_padded(ofs, ckpt.attn_norm.data(), ckpt.attn_norm.size() * sizeof(uint16_t))) return false;
    if (!detail::write_padded(ofs, ckpt.ffn_norm.data(), ckpt.ffn_norm.size() * sizeof(uint16_t))) return false;
    if (!detail::write_padded(ofs, ckpt.final_norm.data(), ckpt.final_norm.size() * sizeof(uint16_t))) return false;
    if (!detail::write_padded(ofs, ckpt.router_w.data(), ckpt.router_w.size() * sizeof(uint16_t))) return false;
    if (!detail::write_padded(ofs, ckpt.slabs.data(), ckpt.slabs.size() * sizeof(SharedBasisMacroSlab))) return false;
    return ofs.good();
}

inline bool load_vramx_ckpt(const std::string& path, VramxCkptData& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    VramxCkptHeader h{};
    if (!detail::read_padded(ifs, &h, sizeof(h))) return false;
    if (!validate_ckpt_header(h)) return false;

    const size_t dict_words = static_cast<size_t>(h.num_basis) * VRAMX_SB512_BASIS_WORDS;
    out.hdr = h;
    out.basis_u.resize(dict_words);
    out.basis_v.resize(dict_words);
    out.embed_q8.resize(static_cast<size_t>(h.vocab_size) * h.hidden_dim);
    out.embed_scale.resize(h.vocab_size);
    out.lm_head_q8.resize(static_cast<size_t>(h.vocab_size) * h.hidden_dim);
    out.lm_head_scale.resize(h.vocab_size);
    out.attn_norm.resize(static_cast<size_t>(h.num_layers) * h.hidden_dim);
    out.ffn_norm.resize(static_cast<size_t>(h.num_layers) * h.hidden_dim);
    out.final_norm.resize(h.hidden_dim);
    out.router_w.resize(static_cast<size_t>(h.num_layers) * h.num_experts * h.hidden_dim);
    out.slabs.resize(h.total_slabs);

    if (!detail::read_padded(ifs, out.basis_u.data(), out.basis_u.size() * sizeof(uint64_t))) return false;
    if (!detail::read_padded(ifs, out.basis_v.data(), out.basis_v.size() * sizeof(uint64_t))) return false;
    if (!detail::read_padded(ifs, out.embed_q8.data(), out.embed_q8.size() * sizeof(int8_t))) return false;
    if (!detail::read_padded(ifs, out.embed_scale.data(), out.embed_scale.size() * sizeof(uint16_t))) return false;
    if (!detail::read_padded(ifs, out.lm_head_q8.data(), out.lm_head_q8.size() * sizeof(int8_t))) return false;
    if (!detail::read_padded(ifs, out.lm_head_scale.data(), out.lm_head_scale.size() * sizeof(uint16_t))) return false;
    if (!detail::read_padded(ifs, out.attn_norm.data(), out.attn_norm.size() * sizeof(uint16_t))) return false;
    if (!detail::read_padded(ifs, out.ffn_norm.data(), out.ffn_norm.size() * sizeof(uint16_t))) return false;
    if (!detail::read_padded(ifs, out.final_norm.data(), out.final_norm.size() * sizeof(uint16_t))) return false;
    if (!detail::read_padded(ifs, out.router_w.data(), out.router_w.size() * sizeof(uint16_t))) return false;
    if (!detail::read_padded(ifs, out.slabs.data(), out.slabs.size() * sizeof(SharedBasisMacroSlab))) return false;
    return true;
}

} // namespace vramx
