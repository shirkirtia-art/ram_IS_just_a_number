#pragma once

#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

namespace vramx {

constexpr uint32_t VRAMX_BDI_MAGIC = 0x56u; // 'V'
constexpr uint32_t VRAMX_PAGE_WORDS = VRAMX_PAGE_BYTES / sizeof(uint32_t); // 1,024 words
constexpr uint32_t VRAMX_BDI_CHUNKS = 32u;  // 32 chunks x 32 words (128 B/chunk)
constexpr uint32_t VRAMX_BDI_HEADER_WORDS = 4u; // 16-byte page header
constexpr uint32_t VRAMX_BDI_FALLBACK_BURSTS = 96u; // Hard cap: >96 bursts (3,072 B / 768 words) -> RAW_4KB
constexpr uint32_t VRAMX_BDI_FALLBACK_WORDS = (VRAMX_BDI_FALLBACK_BURSTS * VRAMX_BURST_BYTES) / 4u; // 768
constexpr uint32_t kMinBdiGainBursts = 91u;         // Adaptive gain gate: <= 91 bursts (2,912 B -> >=1.40x)
constexpr uint32_t kMinBdiGainWords = (kMinBdiGainBursts * VRAMX_BURST_BYTES) / 4u; // 728 words
constexpr uint32_t kWarpSampleMaxBits = 20u;        // Sample range >20 bits/elem cannot reach >=1.40x gain

// Spec 1: Order-preserving 32-bit element domain transforms
enum BdiDomain : uint32_t {
    BDI_UNSIGNED_U32 = 0u, // Unsigned integers / monotonic indices
    BDI_SIGNED_I32   = 1u, // Two's-complement int32_t (handles zero crossings)
    BDI_FLOAT_F32    = 2u  // IEEE-754 float32 (handles negative/positive & +-0.0f)
};

VRAMX_HD uint32_t bdi_forward_transform(uint32_t raw_u32, BdiDomain domain) {
    if (domain == BDI_SIGNED_I32) {
        return raw_u32 ^ 0x80000000u;
    }
    if (domain == BDI_FLOAT_F32) {
        return (raw_u32 & 0x80000000u) ? ~raw_u32 : (raw_u32 ^ 0x80000000u);
    }
    return raw_u32;
}

VRAMX_HD uint32_t bdi_inverse_transform(uint32_t u, BdiDomain domain) {
    if (domain == BDI_SIGNED_I32) {
        return u ^ 0x80000000u;
    }
    if (domain == BDI_FLOAT_F32) {
        return (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    }
    return u;
}

// 3-bit bw_code (0..6) <-> snapped bit-width {0, 1, 2, 4, 8, 16, 32}
VRAMX_HD uint32_t bw_from_code(uint32_t bw_code) {
    return (bw_code == 0u) ? 0u : (1u << (bw_code - 1u));
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

VRAMX_D uint32_t warp_min_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = min(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

VRAMX_D uint32_t warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

VRAMX_D uint32_t warp_or_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v |= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Inclusive warp prefix sum across 32 lanes
VRAMX_D uint32_t warp_inclusive_scan_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, offset);
        if ((threadIdx.x & 31u) >= static_cast<uint32_t>(offset)) {
            v += up;
        }
    }
    return v;
}

VRAMX_D uint32_t compute_snapped_bw_code(uint32_t max_udelta) {
    if (max_udelta == 0u) return 0u;
    uint32_t raw_bits = 32u - static_cast<uint32_t>(__clz(static_cast<int>(max_udelta)));
    if (raw_bits <= 1u)  return 1u; // bw = 1
    if (raw_bits <= 2u)  return 2u; // bw = 2
    if (raw_bits <= 4u)  return 3u; // bw = 4
    if (raw_bits <= 8u)  return 4u; // bw = 8
    if (raw_bits <= 16u) return 5u; // bw = 16
    return 6u;                      // bw = 32
}

// Pack 32 x 3-bit bw_codes (one per lane) into hdr[1..3] (96 bits total)
VRAMX_D void pack_bw_table_96b(uint32_t my_bw_code, uint32_t& hdr1, uint32_t& hdr2, uint32_t& hdr3) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t bit_pos = lane * 3u;
    uint32_t w_idx = bit_pos >> 5;
    uint32_t b_off = bit_pos & 31u;
    uint32_t code = my_bw_code & 0x7u;

    uint32_t part1 = (w_idx == 0u) ? (code << b_off) : 0u;
    uint32_t part2 = (w_idx == 1u) ? (code << b_off) :
                     ((w_idx == 0u && b_off > 29u) ? (code >> (32u - b_off)) : 0u);
    uint32_t part3 = (w_idx == 2u) ? (code << b_off) :
                     ((w_idx == 1u && b_off > 29u) ? (code >> (32u - b_off)) : 0u);

    hdr1 = warp_or_u32(part1);
    hdr2 = warp_or_u32(part2);
    hdr3 = warp_or_u32(part3);
}

// Unpack lane's 3-bit bw_code from hdr[1..3]
VRAMX_D uint32_t unpack_bw_code_96b(uint32_t hdr1, uint32_t hdr2, uint32_t hdr3) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t bit_pos = lane * 3u;
    uint32_t w_idx = bit_pos >> 5;
    uint32_t b_off = bit_pos & 31u;

    uint32_t lo = (w_idx == 0u) ? hdr1 : ((w_idx == 1u) ? hdr2 : hdr3);
    uint32_t hi = (w_idx == 0u) ? hdr2 : hdr3;
    uint32_t code = lo >> b_off;
    if (b_off > 29u) {
        code |= (hi << (32u - b_off));
    }
    return code & 0x7u;
}

// Coalesced copy of 4,096 bytes using uint4 (128-bit) warp stores when 16-byte aligned,
// falling back to coalesced 32-bit loads/stores otherwise.
VRAMX_D void warp_copy_4kb_u4(uint8_t* dst_4kb, const uint8_t* src_4kb) {
    uint32_t lane = threadIdx.x & 31u;
    if (((reinterpret_cast<uint64_t>(dst_4kb) | reinterpret_cast<uint64_t>(src_4kb)) & 15ull) == 0ull) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_4kb);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_4kb);
        // 4,096 B / 16 B = 256 uint4s = 8 iterations x 32 lanes
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            dst4[i * 32u + lane] = src4[i * 32u + lane];
        }
        return;
    }
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_4kb);
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src_4kb);
    #pragma unroll 4
    for (uint32_t c = 0u; c < VRAMX_BDI_CHUNKS; ++c) {
        dst32[c * 32u + lane] = src32[c * 32u + lane];
    }
}

// Cooperatively zero a 4 KB Shared Memory scratch page across 32 warp lanes
VRAMX_D void warp_zero_4kb_smem(uint32_t* smem_4kb) {
    uint32_t lane = threadIdx.x & 31u;
    uint4* dst4 = reinterpret_cast<uint4*>(smem_4kb);
    uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        dst4[i * 32u + lane] = zero4;
    }
    __syncwarp(0xFFFFFFFFu);
}

// Encode one 128-byte chunk (32 words) into `dst_chunk` (`1 + bw` uint32_t words).
// Every word written is strictly 32-bit aligned with zero unaligned funnel shifts.
VRAMX_D void bdi_encode_chunk_warp(
        uint32_t* dst_chunk,
        const uint32_t* src_chunk_32w,
        BdiDomain domain,
        uint32_t base_u,
        uint32_t bw_code) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t u = bdi_forward_transform(src_chunk_32w[lane], domain);
    uint32_t udelta = u - base_u;

    if (bw_code == 0u) {
        if (lane == 0u) dst_chunk[0] = base_u;
        return;
    }

    if (bw_code <= 3u) {
        // bw in {1, 2, 4}: bit-plane packing via __ballot_sync
        uint32_t bw = 1u << (bw_code - 1u);
        uint32_t my_plane = 0u;
        for (uint32_t bit = 0u; bit < bw; ++bit) {
            uint32_t plane = __ballot_sync(0xFFFFFFFFu, (udelta >> bit) & 1u);
            if (lane == bit + 1u) my_plane = plane;
        }
        uint32_t out_word = (lane == 0u) ? base_u : my_plane;
        if (lane <= bw) {
            dst_chunk[lane] = out_word;
        }
        return;
    }

    if (bw_code == 4u) {
        // bw == 8: lanes 0..7 pack 4 bytes per uint32_t via __shfl_sync
        uint32_t grp = (lane & 7u) * 4u;
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, udelta, static_cast<int>(grp + 0u));
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, udelta, static_cast<int>(grp + 1u));
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, udelta, static_cast<int>(grp + 2u));
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, udelta, static_cast<int>(grp + 3u));
        uint32_t packed = (b0 & 0xFFu) |
                          ((b1 & 0xFFu) << 8) |
                          ((b2 & 0xFFu) << 16) |
                          ((b3 & 0xFFu) << 24);
        if (lane == 0u) dst_chunk[0] = base_u;
        if (lane < 8u) dst_chunk[1u + lane] = packed;
        return;
    }

    if (bw_code == 5u) {
        // bw == 16: lanes 0..15 pack 2 halfwords per uint32_t via __shfl_sync
        uint32_t grp = (lane & 15u) * 2u;
        uint32_t h0 = __shfl_sync(0xFFFFFFFFu, udelta, static_cast<int>(grp + 0u));
        uint32_t h1 = __shfl_sync(0xFFFFFFFFu, udelta, static_cast<int>(grp + 1u));
        uint32_t packed = (h0 & 0xFFFFu) | ((h1 & 0xFFFFu) << 16);
        if (lane == 0u) dst_chunk[0] = base_u;
        if (lane < 16u) dst_chunk[1u + lane] = packed;
        return;
    }

    // bw == 32: all 32 lanes write udelta directly
    if (lane == 0u) dst_chunk[0] = base_u;
    dst_chunk[1u + lane] = udelta;
}

// Decode one 128-byte chunk (`1 + bw` uint32_t words) into 32 words at `dst_chunk_32w`.
template <BdiDomain Domain>
VRAMX_D void bdi_decode_chunk_warp_typed(
        uint32_t* dst_chunk_32w,
        const uint32_t* src_chunk,
        uint32_t bw_code) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t base_u = 0u;
    uint32_t udelta = 0u;

    if (bw_code == 0u) {
        if (lane == 0u) base_u = src_chunk[0];
        base_u = __shfl_sync(0xFFFFFFFFu, base_u, 0);
        dst_chunk_32w[lane] = bdi_inverse_transform(base_u, Domain);
        return;
    }

    if (bw_code <= 3u) {
        uint32_t bw = 1u << (bw_code - 1u);
        uint32_t loaded = (lane <= bw) ? src_chunk[lane] : 0u;
        base_u = __shfl_sync(0xFFFFFFFFu, loaded, 0);
        for (uint32_t bit = 0u; bit < bw; ++bit) {
            uint32_t plane = __shfl_sync(0xFFFFFFFFu, loaded, static_cast<int>(bit + 1u));
            udelta |= ((plane >> lane) & 1u) << bit;
        }
        dst_chunk_32w[lane] = bdi_inverse_transform(base_u + udelta, Domain);
        return;
    }

    if (bw_code == 4u) {
        uint32_t loaded = (lane <= 8u) ? src_chunk[lane] : 0u;
        base_u = __shfl_sync(0xFFFFFFFFu, loaded, 0);
        uint32_t word = __shfl_sync(0xFFFFFFFFu, loaded, static_cast<int>(1u + (lane >> 2)));
        udelta = (word >> ((lane & 3u) * 8u)) & 0xFFu;
        dst_chunk_32w[lane] = bdi_inverse_transform(base_u + udelta, Domain);
        return;
    }

    if (bw_code == 5u) {
        uint32_t loaded = (lane <= 16u) ? src_chunk[lane] : 0u;
        base_u = __shfl_sync(0xFFFFFFFFu, loaded, 0);
        uint32_t word = __shfl_sync(0xFFFFFFFFu, loaded, static_cast<int>(1u + (lane >> 1)));
        udelta = (word >> ((lane & 1u) * 16u)) & 0xFFFFu;
        dst_chunk_32w[lane] = bdi_inverse_transform(base_u + udelta, Domain);
        return;
    }

    // bw == 32
    if (lane == 0u) base_u = src_chunk[0];
    base_u = __shfl_sync(0xFFFFFFFFu, base_u, 0);
    udelta = src_chunk[1u + lane];
    dst_chunk_32w[lane] = bdi_inverse_transform(base_u + udelta, Domain);
}

VRAMX_D void bdi_decode_chunk_warp(
        uint32_t* dst_chunk_32w,
        const uint32_t* src_chunk,
        BdiDomain domain,
        uint32_t bw_code) {
    if (domain == BDI_SIGNED_I32) {
        bdi_decode_chunk_warp_typed<BDI_SIGNED_I32>(dst_chunk_32w, src_chunk, bw_code);
    } else if (domain == BDI_FLOAT_F32) {
        bdi_decode_chunk_warp_typed<BDI_FLOAT_F32>(dst_chunk_32w, src_chunk, bw_code);
    } else {
        bdi_decode_chunk_warp_typed<BDI_UNSIGNED_U32>(dst_chunk_32w, src_chunk, bw_code);
    }
}

// Shared CODEC_RAW_4KB allocator & writer for hint bypass, entropy early-abort, and gain gate.
VRAMX_D VramxPTE bdi_emit_raw_4kb(
        Zone2SlabAllocator& alloc,
        const uint32_t* src_page_4kb,
        bool is_dirty,
        uint32_t epoch,
        bool* alloc_failed) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slab_idx = 0u;
    if (lane == 0u) {
        slab_idx = alloc.alloc_slab(VRAMX_MAX_PAGE_BURSTS);
    }
    slab_idx = __shfl_sync(0xFFFFFFFFu, slab_idx, 0);
    if (slab_idx == VRAMX_ALLOC_FAIL) {
        if (alloc_failed != nullptr) *alloc_failed = true;
        return VramxPTE::make_zero_elided(epoch);
    }
    uint8_t* dst = alloc.zone2_base + (static_cast<uint64_t>(slab_idx) << VRAMX_BURST_SHIFT);
    warp_copy_4kb_u4(dst, reinterpret_cast<const uint8_t*>(src_page_4kb));
    __syncwarp(0xFFFFFFFFu);
    if (alloc_failed != nullptr) *alloc_failed = false;
    return VramxPTE::make_vram_compressed(
        slab_idx, VRAMX_MAX_PAGE_BURSTS, CODEC_RAW_4KB, is_dirty, epoch);
}

// 32-word warp-sampled entropy pre-check before the full 1,024-word scan:
// Samples src_page_4kb[lane * 32], preserves domain order, and runs 5-step warp min/max.
// Returns true if sample range > 20 bits/element (cannot achieve >=1.40x gain).
VRAMX_D bool bdi_warp_sample_should_bypass(
        const uint32_t* src_page_4kb,
        BdiDomain domain) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t samp_raw = src_page_4kb[lane * 32u];
    uint32_t samp_u = bdi_forward_transform(samp_raw, domain);
    uint32_t min_s = warp_min_u32(samp_u);
    uint32_t max_s = warp_max_u32(samp_u);
    uint32_t range = max_s - min_s;
    uint32_t bits = (range == 0u) ? 0u : (32u - static_cast<uint32_t>(__clz(static_cast<int>(range))));
    return bits > kWarpSampleMaxBits;
}

// Analyze 32 chunks (128 B each), detect all-zero pages, and compute compressed word count.
VRAMX_D void bdi_analyze_page(
        const uint32_t* src_page_4kb,
        BdiDomain domain,
        uint32_t& my_chunk_base_u,
        uint32_t& my_chunk_bw_code,
        uint32_t& my_chunk_words,
        uint32_t& prefix_words,
        uint32_t& total_words,
        uint32_t& any_nonzero) {
    uint32_t lane = threadIdx.x & 31u;
    my_chunk_base_u = 0u;
    my_chunk_bw_code = 0u;
    any_nonzero = 0u;

    #pragma unroll 4
    for (uint32_t c = 0u; c < VRAMX_BDI_CHUNKS; ++c) {
        uint32_t raw_w = src_page_4kb[c * 32u + lane];
        any_nonzero |= __any_sync(0xFFFFFFFFu, raw_w != 0u) ? 1u : 0u;

        uint32_t u = bdi_forward_transform(raw_w, domain);
        uint32_t min_u = warp_min_u32(u);
        uint32_t udelta = u - min_u;
        uint32_t max_d = warp_max_u32(udelta);
        uint32_t bw_c = compute_snapped_bw_code(max_d);

        if (lane == c) {
            my_chunk_base_u = min_u;
            my_chunk_bw_code = bw_c;
        }
    }

    my_chunk_words = 1u + bw_from_code(my_chunk_bw_code);
    prefix_words = warp_inclusive_scan_u32(my_chunk_words);
    uint32_t total_payload_words = __shfl_sync(0xFFFFFFFFu, prefix_words, 31);
    total_words = VRAMX_BDI_HEADER_WORDS + total_payload_words;
}

// Compress a 4 KB page (`src_page_4kb`, must be 16-byte aligned SMEM or global buffer),
// applying UNCOMPRESSED hint bypass, 32-word warp sample entropy pre-check, and the
// 91-burst (>=1.40x) gain gate while preserving RES_ZERO_ELIDED for all-zero pages.
// Must be called uniformly by all 32 lanes of a warp (`__activemask() == 0xFFFFFFFFu`).
VRAMX_D VramxPTE compress_page_and_alloc(
        Zone2SlabAllocator& alloc,
        const uint32_t* src_page_4kb,
        BdiDomain domain,
        bool is_dirty = false,
        uint32_t epoch = 0u,
        bool* alloc_failed = nullptr,
        CompressionHint hint = CompressionHint::AUTO) {
    uint32_t lane = threadIdx.x & 31u;

    if (hint == CompressionHint::UNCOMPRESSED) {
        return bdi_emit_raw_4kb(alloc, src_page_4kb, is_dirty, epoch, alloc_failed);
    }

    if (hint == CompressionHint::AUTO && bdi_warp_sample_should_bypass(src_page_4kb, domain)) {
        return bdi_emit_raw_4kb(alloc, src_page_4kb, is_dirty, epoch, alloc_failed);
    }

    uint32_t my_chunk_base_u = 0u;
    uint32_t my_chunk_bw_code = 0u;
    uint32_t my_chunk_words = 0u;
    uint32_t prefix_words = 0u;
    uint32_t total_words = 0u;
    uint32_t any_nonzero = 0u;
    bdi_analyze_page(
        src_page_4kb, domain,
        my_chunk_base_u, my_chunk_bw_code, my_chunk_words,
        prefix_words, total_words, any_nonzero);

    // Zero-page elision: 0 bytes allocated in Zone 2
    if (any_nonzero == 0u) {
        if (alloc_failed != nullptr) *alloc_failed = false;
        return VramxPTE::make_zero_elided(epoch);
    }

    uint32_t compressed_bytes = total_words * 4u;
    uint32_t raw_bursts = (compressed_bytes + (VRAMX_BURST_BYTES - 1u)) >> VRAMX_BURST_SHIFT;
    if (raw_bursts == 0u) raw_bursts = 1u;

    uint32_t max_bursts = (hint == CompressionHint::FORCE_COMPRESSED)
        ? VRAMX_BDI_FALLBACK_BURSTS : kMinBdiGainBursts;
    if (raw_bursts > max_bursts) {
        return bdi_emit_raw_4kb(alloc, src_page_4kb, is_dirty, epoch, alloc_failed);
    }

    uint32_t slab_idx = 0u;
    if (lane == 0u) {
        slab_idx = alloc.alloc_slab(raw_bursts);
    }
    slab_idx = __shfl_sync(0xFFFFFFFFu, slab_idx, 0);
    if (slab_idx == VRAMX_ALLOC_FAIL) {
        if (alloc_failed != nullptr) *alloc_failed = true;
        return VramxPTE::make_zero_elided(epoch);
    }

    uint32_t* dst_words = reinterpret_cast<uint32_t*>(
        alloc.zone2_base + (static_cast<uint64_t>(slab_idx) << VRAMX_BURST_SHIFT));

    // Write 16-byte page header:
    // hdr[0]: [7:0] magic (0x56) | [15:8] BdiDomain | [31:16] total_compressed_words
    // hdr[1..3]: 96-bit bit-width table (32 chunks x 3 bits)
    uint32_t hdr0 = (VRAMX_BDI_MAGIC & 0xFFu) |
                    ((static_cast<uint32_t>(domain) & 0xFFu) << 8) |
                    ((total_words & 0xFFFFu) << 16);
    uint32_t hdr1 = 0u, hdr2 = 0u, hdr3 = 0u;
    pack_bw_table_96b(my_chunk_bw_code, hdr1, hdr2, hdr3);
    if (lane == 0u) {
        *reinterpret_cast<uint4*>(dst_words) = make_uint4(hdr0, hdr1, hdr2, hdr3);
    }

    // Pass 2: Pack and emit all 32 chunks back-to-back starting at word offset 4
    uint32_t my_chunk_offset = VRAMX_BDI_HEADER_WORDS + (prefix_words - my_chunk_words);
    for (uint32_t c = 0u; c < VRAMX_BDI_CHUNKS; ++c) {
        uint32_t c_base_u = __shfl_sync(0xFFFFFFFFu, my_chunk_base_u, static_cast<int>(c));
        uint32_t c_bw_code = __shfl_sync(0xFFFFFFFFu, my_chunk_bw_code, static_cast<int>(c));
        uint32_t c_off = __shfl_sync(0xFFFFFFFFu, my_chunk_offset, static_cast<int>(c));
        bdi_encode_chunk_warp(
            dst_words + c_off,
            src_page_4kb + c * 32u,
            domain,
            c_base_u,
            c_bw_code);
    }
    __syncwarp(0xFFFFFFFFu);

    if (alloc_failed != nullptr) *alloc_failed = false;
    return VramxPTE::make_vram_compressed(
        slab_idx, raw_bursts, CODEC_BDI_PACKED, is_dirty, epoch);
}

template <BdiDomain Domain>
VRAMX_D void decompress_bdi_page_loop(
        uint32_t* dst_page_4kb,
        const uint32_t* src_slab_ptr,
        uint32_t my_bw_code,
        uint32_t my_chunk_offset) {
    for (uint32_t c = 0u; c < VRAMX_BDI_CHUNKS; ++c) {
        uint32_t c_bw_code = __shfl_sync(0xFFFFFFFFu, my_bw_code, static_cast<int>(c));
        uint32_t c_off = __shfl_sync(0xFFFFFFFFu, my_chunk_offset, static_cast<int>(c));
        bdi_decode_chunk_warp_typed<Domain>(
            dst_page_4kb + c * 32u,
            src_slab_ptr + c_off,
            c_bw_code);
    }
}

// Decompress a CODEC_BDI_PACKED 4 KB page from Zone 2 (`src_slab_ptr`) into
// caller-supplied 4 KB Shared Memory (`dst_page_4kb`, 16-byte aligned).
VRAMX_D bool decompress_bdi_page(
        uint32_t* dst_page_4kb,
        const uint32_t* src_slab_ptr) {
    uint32_t lane = threadIdx.x & 31u;

    uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
    if (lane == 0u) {
        hdr = *reinterpret_cast<const uint4*>(src_slab_ptr);
    }
    hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, 0);
    hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, 0);
    hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, 0);
    hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, 0);

    if ((hdr.x & 0xFFu) != VRAMX_BDI_MAGIC) {
        return false;
    }
    BdiDomain domain = static_cast<BdiDomain>((hdr.x >> 8) & 0xFFu);

    uint32_t my_bw_code = unpack_bw_code_96b(hdr.y, hdr.z, hdr.w);
    uint32_t my_chunk_words = 1u + bw_from_code(my_bw_code);
    uint32_t prefix_words = warp_inclusive_scan_u32(my_chunk_words);
    uint32_t my_chunk_offset = VRAMX_BDI_HEADER_WORDS + (prefix_words - my_chunk_words);

    if (domain == BDI_SIGNED_I32) {
        decompress_bdi_page_loop<BDI_SIGNED_I32>(
            dst_page_4kb, src_slab_ptr, my_bw_code, my_chunk_offset);
    } else if (domain == BDI_FLOAT_F32) {
        decompress_bdi_page_loop<BDI_FLOAT_F32>(
            dst_page_4kb, src_slab_ptr, my_bw_code, my_chunk_offset);
    } else {
        decompress_bdi_page_loop<BDI_UNSIGNED_U32>(
            dst_page_4kb, src_slab_ptr, my_bw_code, my_chunk_offset);
    }
    __syncwarp(0xFFFFFFFFu);
    return true;
}

#endif // __CUDACC__ || __CUDACC_RTC__

} // namespace vramx
