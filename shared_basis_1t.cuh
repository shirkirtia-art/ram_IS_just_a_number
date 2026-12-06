#pragma once

#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

#if !defined(__CUDACC_RTC__)
#include <cstring>
#endif

namespace vramx {

// True 512x512 Macro-Tile Shared-Basis Parameters (416 B payload quantized to 16 bursts = 512 B)
// 4,096 stored bits / 262,144 actual weights = 0.015625 bits/weight (no virtual multipliers).
constexpr uint32_t VRAMX_SB512_MAGIC = 0x53423532u; // "SB52"
constexpr uint32_t VRAMX_SB512_DIM = 512u;
constexpr uint32_t VRAMX_SB512_BASIS_WORDS = 8u;    // 8 x uint64_t = 512 bits per basis vector
constexpr uint32_t VRAMX_SB512_DICT_K = 1024u;      // 1,024 pairs = 128 KiB total in VRAM
constexpr uint32_t VRAMX_SB512_MAX_RANK = 8u;
constexpr uint32_t VRAMX_SB512_MAX_OUTLIERS = 48u;
constexpr uint32_t VRAMX_SB512_NUM_SCALES = 32u;    // Block-of-16 channel scales (512 / 16 = 32)
constexpr uint32_t VRAMX_SB512_BURSTS = 16u;        // 16 x 32 B = 512 B allocated in Zone 2

// Portable IEEE-754 binary16 <-> float32 helpers without <cuda_fp16.h>
VRAMX_HD float fp16_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    float out = 0.0f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant != 0u) {
            int e = -1;
            uint32_t m = mant;
            do {
                e++;
                m <<= 1;
            } while ((m & 0x0400u) == 0u);
            mant = m & 0x03FFu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (mant << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

VRAMX_HD uint16_t f32_to_fp16(float f) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    uint16_t h = 0u;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0u;
            exp++;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
#endif
}

// Portable OCP FP8 E4M3FN <-> float32 helpers (bias=7; exp=15,mant=7 is NaN; satfinite +-448.0).
// Pure integer bit-manipulation works identically on sm_86 host and NVRTC/nvcc device code.
VRAMX_HD float fp8_e4m3_to_f32(uint8_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x80u) << 24;
    uint32_t exp = (h >> 3) & 0x0Fu;
    uint32_t mant = h & 0x07u;
    uint32_t bits = 0u;
    if (exp == 15u && mant == 7u) {
        bits = sign | 0x7FC00000u;
    } else if (exp == 0u) {
        if (mant != 0u) {
            int e = -1;
            uint32_t m = mant;
            do {
                e++;
                m <<= 1;
            } while ((m & 0x08u) == 0u);
            mant = m & 0x07u;
            bits = sign | (static_cast<uint32_t>(127 - 7 - e) << 23) | (mant << 20);
        } else {
            bits = sign;
        }
    } else {
        bits = sign | ((exp + 120u) << 23) | (mant << 20);
    }
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    return __int_as_float(static_cast<int>(bits));
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

VRAMX_HD uint8_t f32_to_fp8_e4m3(float f) {
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)
    uint32_t bits = static_cast<uint32_t>(__float_as_int(f));
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
#endif
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t f_exp = (bits >> 23) & 0xFFu;
    uint32_t f_mant = bits & 0x007FFFFFu;

    if (f_exp == 0xFFu) {
        // NaN -> 0x7F/0xFF; +-Inf saturates cleanly to max finite +-448.0 (0x7E/0xFE)
        return static_cast<uint8_t>(sign | (f_mant != 0u ? 0x7Fu : 0x7Eu));
    }

    int32_t exp = static_cast<int32_t>(f_exp) - 127 + 7;
    if (exp <= 0) {
        // Subnormals represent 2^-9 * mant (biased exp = -2); half-way rounding at 2^-10 (exp = -3)
        if (exp < -3) return static_cast<uint8_t>(sign);
        uint32_t sig = 0x00800000u | f_mant;
        uint32_t shift = static_cast<uint32_t>(21 - exp);
        uint32_t m8 = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (m8 & 1u))) {
            m8++;
        }
        return static_cast<uint8_t>(sign | m8);
    }

    if (exp > 15) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }

    uint32_t m3 = f_mant >> 20;
    uint32_t rem = f_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3++;
        if (m3 == 8u) {
            m3 = 0u;
            exp++;
        }
    }
    if (exp > 15 || (exp == 15 && m3 >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | m3);
}

// Global 512-bit binary basis dictionaries pinned in GPU VRAM (K=1,024 pairs = 128 KiB).
// Each vector occupies 8 contiguous uint64_t words storing 512 signs in {-1, +1}.
struct SharedBinaryDictionary {
    const uint64_t* basis_u_bits; // [num_basis * 8]
    const uint64_t* basis_v_bits; // [num_basis * 8]
    uint32_t num_basis;
};

// True 512x512 Macro-Tile Slab (416 B payload quantized to 16 bursts = 512 B in Zone 2).
// Represents 262,144 real executed weights -> 0.015625 bits/weight.
struct VRAMX_ALIGN(16) SharedBasisMacroSlab {
    uint32_t magic;                               // 0..3:   VRAMX_SB512_MAGIC (0x53423532u)
    uint16_t rank;                                // 4..5:   Active low-rank terms (0..8)
    uint16_t num_outliers;                        // 6..7:   Sparse FP16 residuals (0..48)
    uint32_t reserved_hdr[2];                     // 8..15:  Reserved (zero)
    uint16_t u_idx[VRAMX_SB512_MAX_RANK];         // 16..31: Left basis indices
    uint16_t v_idx[VRAMX_SB512_MAX_RANK];         // 32..47: Right basis indices
    uint16_t lambda_fp16[VRAMX_SB512_MAX_RANK];   // 48..63: Mixing scalars (FP16)
    uint8_t h_scale_fp8[VRAMX_SB512_NUM_SCALES];  // 64..95: Row block-of-16 scales (FP8 E4M3)
    uint8_t g_scale_fp8[VRAMX_SB512_NUM_SCALES];  // 96..127: Col block-of-16 scales (FP8 E4M3)
    uint32_t out_rc[VRAMX_SB512_MAX_OUTLIERS];    // 128..319: Packed (row << 9) | col
    uint16_t out_val_fp16[VRAMX_SB512_MAX_OUTLIERS]; // 320..415: Sparse residuals (FP16)
    uint32_t pad[24];                             // 416..511: Zero pad to 16 bursts (512 B)
};

static_assert(sizeof(SharedBasisMacroSlab) == 512, "SharedBasisMacroSlab must be 512 bytes");
static_assert(alignof(SharedBasisMacroSlab) == 16, "SharedBasisMacroSlab must be 16-byte aligned");

// Reference reconstruction of W^(l,e) in R^{512x512} for calibration/verification ONLY.
// Never call inside VRAM decode kernels.
VRAMX_HD void reconstruct_shared_basis_macro_512x512(
        const SharedBasisMacroSlab& slab,
        const SharedBinaryDictionary& dict,
        float* dst_512x512_row_major) {
    constexpr uint32_t N = VRAMX_SB512_DIM;
    for (uint32_t i = 0u; i < N * N; ++i) {
        dst_512x512_row_major[i] = 0.0f;
    }
    if (slab.magic != VRAMX_SB512_MAGIC || dict.num_basis == 0u) return;

    uint32_t rank = slab.rank;
    if (rank > VRAMX_SB512_MAX_RANK) rank = VRAMX_SB512_MAX_RANK;

    for (uint32_t k = 0u; k < rank; ++k) {
        uint32_t uid = static_cast<uint32_t>(slab.u_idx[k]) % dict.num_basis;
        uint32_t vid = static_cast<uint32_t>(slab.v_idx[k]) % dict.num_basis;
        const uint64_t* bu = dict.basis_u_bits + static_cast<size_t>(uid) * VRAMX_SB512_BASIS_WORDS;
        const uint64_t* bv = dict.basis_v_bits + static_cast<size_t>(vid) * VRAMX_SB512_BASIS_WORDS;
        float lam = fp16_to_f32(slab.lambda_fp16[k]);
        for (uint32_t r = 0u; r < N; ++r) {
            float su = ((bu[r >> 6] >> (r & 63u)) & 1ULL) ? 1.0f : -1.0f;
            float lsu = lam * su;
            for (uint32_t c = 0u; c < N; ++c) {
                float sv = ((bv[c >> 6] >> (c & 63u)) & 1ULL) ? 1.0f : -1.0f;
                dst_512x512_row_major[static_cast<size_t>(r) * N + c] += lsu * sv;
            }
        }
    }

    for (uint32_t r = 0u; r < N; ++r) {
        float h = fp8_e4m3_to_f32(slab.h_scale_fp8[r >> 4]);
        for (uint32_t c = 0u; c < N; ++c) {
            float g = fp8_e4m3_to_f32(slab.g_scale_fp8[c >> 4]);
            dst_512x512_row_major[static_cast<size_t>(r) * N + c] *= (h * g);
        }
    }

    uint32_t n_out = slab.num_outliers;
    if (n_out > VRAMX_SB512_MAX_OUTLIERS) n_out = VRAMX_SB512_MAX_OUTLIERS;
    for (uint32_t s = 0u; s < n_out; ++s) {
        uint32_t rc = slab.out_rc[s];
        uint32_t r = (rc >> 9) & 511u;
        uint32_t c = rc & 511u;
        dst_512x512_row_major[static_cast<size_t>(r) * N + c] += fp16_to_f32(slab.out_val_fp16[s]);
    }
}

// Plain Symmetric 4-Bit (0.50 B/weight) Baseline for Equal-Bytes Comparisons
// ============================================================================
// Each 512x512 row stores 256 packed bytes (64 x uint32_t, 8 unsigned nibbles [1..15] mapped to
// signed [-7..+7] via q - 8). Total tile payload = 131,072 B (0.50 B/weight, 256x a 512 B macro-slab).
constexpr uint32_t VRAMX_Q4_BYTES_PER_TILE = (VRAMX_SB512_DIM * VRAMX_SB512_DIM) / 2u; // 131,072 B
constexpr uint32_t VRAMX_Q4_U32_PER_ROW = VRAMX_SB512_DIM / 8u;                      // 64 words (256 B)
constexpr uint32_t VRAMX_Q4_U32_PER_TILE = VRAMX_SB512_DIM * VRAMX_Q4_U32_PER_ROW;   // 32,768 words

// Host/device plain symmetric 4-bit quantization of a full 512x512 matrix (131,072 B, 0.50 B/weight)
// and an equal-bytes 512 B 4-bit block baseline (32x31 = 992 entries @ 4-bit = 496 B + 16 B header).
VRAMX_HD void plain_int4_quantize_and_reconstruct_512x512(
        const float* src_512x512,
        uint32_t* dst_q4_u32,
        float* out_scale,
        float* dst_reconstructed,
        float* dst_equal_512b_reconstructed) {
    constexpr uint32_t N = VRAMX_SB512_DIM;
    constexpr uint32_t U32_PER_ROW = N / 8u;
    float max_abs = 0.0f;
    for (uint32_t i = 0u; i < N * N; ++i) {
        float av = src_512x512[i] >= 0.0f ? src_512x512[i] : -src_512x512[i];
        if (av > max_abs) max_abs = av;
    }
    float scale = (max_abs > 1.0e-12f) ? (max_abs / 7.0f) : 1.0f;
    *out_scale = scale;
    float inv_s = 1.0f / scale;

    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t w = 0u; w < U32_PER_ROW; ++w) {
            uint32_t packed = 0u;
            uint32_t row_base = r * N + w * 8u;
            for (uint32_t nib = 0u; nib < 8u; ++nib) {
                float scaled = src_512x512[row_base + nib] * inv_s;
                int q = static_cast<int>(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
                if (q < -7) q = -7;
                if (q > 7) q = 7;
                uint32_t uq = static_cast<uint32_t>(q + 8) & 0xFu;
                packed |= (uq << (nib * 4u));
                if (dst_reconstructed != nullptr) {
                    dst_reconstructed[row_base + nib] = static_cast<float>(q) * scale;
                }
            }
            dst_q4_u32[r * U32_PER_ROW + w] = packed;
        }
    }

    // Equal-bytes 512 B 4-bit block baseline: keeps the densest 32x31 block (992 weights = 496 B + 16 B hdr)
    if (dst_equal_512b_reconstructed != nullptr) {
        for (uint32_t i = 0u; i < N * N; ++i) dst_equal_512b_reconstructed[i] = 0.0f;
        uint32_t best_br = 0u, best_bc = 0u;
        float best_e = -1.0f;
        for (uint32_t br = 0u; br < 16u; ++br) {
            for (uint32_t bc = 0u; bc < 16u; ++bc) {
                float e = 0.0f;
                for (uint32_t dr = 0u; dr < 32u; ++dr) {
                    uint32_t r = br * 32u + dr;
                    for (uint32_t dc = 0u; dc < 31u; ++dc) {
                        float v = src_512x512[r * N + bc * 32u + dc];
                        e += v * v;
                    }
                }
                if (e > best_e) { best_e = e; best_br = br; best_bc = bc; }
            }
        }
        float bmax = 0.0f;
        for (uint32_t dr = 0u; dr < 32u; ++dr) {
            uint32_t r = best_br * 32u + dr;
            for (uint32_t dc = 0u; dc < 31u; ++dc) {
                float v = src_512x512[r * N + best_bc * 32u + dc];
                float av = v >= 0.0f ? v : -v;
                if (av > bmax) bmax = av;
            }
        }
        float bs = (bmax > 1.0e-12f) ? (bmax / 7.0f) : 1.0f;
        for (uint32_t dr = 0u; dr < 32u; ++dr) {
            uint32_t r = best_br * 32u + dr;
            for (uint32_t dc = 0u; dc < 31u; ++dc) {
                uint32_t idx = r * N + best_bc * 32u + dc;
                float sc = src_512x512[idx] / bs;
                int q = static_cast<int>(sc >= 0.0f ? (sc + 0.5f) : (sc - 0.5f));
                if (q < -7) q = -7;
                if (q > 7) q = 7;
                dst_equal_512b_reconstructed[idx] = static_cast<float>(q) * bs;
            }
        }
    }
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

// Warp-uniform allocator & Zone 2 writer for a 512-byte SharedBasisMacroSlab.
VRAMX_D VramxPTE store_shared_basis_macro_and_alloc(
        Zone2SlabAllocator& alloc,
        const SharedBasisMacroSlab& slab_src,
        bool is_dirty = false,
        uint32_t epoch = 0u,
        bool* alloc_failed = nullptr) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slab_idx = 0u;
    if (lane == 0u) {
        slab_idx = alloc.alloc_slab(VRAMX_SB512_BURSTS);
    }
    slab_idx = __shfl_sync(0xFFFFFFFFu, slab_idx, 0);
    if (slab_idx == VRAMX_ALLOC_FAIL) {
        if (alloc_failed != nullptr) *alloc_failed = true;
        return VramxPTE::make_zero_elided(epoch);
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(&slab_src);
    uint4* dst_u4 = reinterpret_cast<uint4*>(
        alloc.zone2_base + (static_cast<uint64_t>(slab_idx) << VRAMX_BURST_SHIFT));
    dst_u4[lane] = src_u4[lane];
    __syncwarp(0xFFFFFFFFu);

    if (alloc_failed != nullptr) *alloc_failed = false;
    return VramxPTE::make_vram_compressed(
        slab_idx, VRAMX_SB512_BURSTS, CODEC_LOWRANK_1BIT, is_dirty, epoch);
}

// Warp-uniform fused on-chip SRAM GEMV/GEMM across all 262,144 weights of a 512x512 macro-tile.
// Each of the 32 lanes processes one contiguous block of 16 elements ([lane*16 .. lane*16 + 15]),
// matching the block-of-16 FP8 E4M3 scale layout and extracting 16 basis bits per lane cleanly.
// `smem_x` ([M * 512]) and `smem_y` ([M * 512]) must be non-aliasing Shared Memory buffers.
template <uint32_t MAX_M = 4u>
VRAMX_D bool shared_basis_gemv_512x512_warp(
        WarpTlbEntry* my_tlb,
        const VramxPTE* pte_table,
        uint32_t vpage_id,
        const uint8_t* zone2_base,
        const SharedBinaryDictionary& dict,
        const float* smem_x,
        float* smem_y,
        uint32_t M,
        SharedBasisMacroSlab* smem_slab_scratch,
        bool accumulate = false) {
    uint32_t lane = threadIdx.x & 31u;
    if (M == 0u || M > MAX_M || dict.num_basis == 0u) return false;

    uint32_t elem_base = lane * 16u;
    VramxPTE pte = warp_tlb_lookup(my_tlb, pte_table, vpage_id);
    uint32_t res = pte.residency();

    if (res == RES_ZERO_ELIDED) {
        if (!accumulate) {
            for (uint32_t m = 0u; m < M; ++m) {
                uint32_t off = m * VRAMX_SB512_DIM + elem_base;
                #pragma unroll
                for (uint32_t p = 0u; p < 16u; ++p) {
                    smem_y[off + p] = 0.0f;
                }
            }
            __syncwarp(0xFFFFFFFFu);
        }
        return true;
    }

    if (res != RES_VRAM_COMPRESSED || pte.codec() != CODEC_LOWRANK_1BIT) {
        return false;
    }

    // Coalesced 512 B fetch across all 32 lanes (16 B/lane) into SMEM scratch
    const uint4* src_u4 = reinterpret_cast<const uint4*>(pte.zone2_ptr(zone2_base));
    uint4* dst_u4 = reinterpret_cast<uint4*>(smem_slab_scratch);
    dst_u4[lane] = src_u4[lane];
    __syncwarp(0xFFFFFFFFu);

    if (smem_slab_scratch->magic != VRAMX_SB512_MAGIC) {
        return false;
    }

    float g_s = fp8_e4m3_to_f32(smem_slab_scratch->g_scale_fp8[lane]);
    float h_s = fp8_e4m3_to_f32(smem_slab_scratch->h_scale_fp8[lane]);

    float gx[MAX_M][16];
    float acc[MAX_M][16];
    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t off = m * VRAMX_SB512_DIM + elem_base;
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            gx[m][p] = g_s * smem_x[off + p];
            acc[m][p] = 0.0f;
        }
    }

    uint32_t rank = smem_slab_scratch->rank;
    if (rank > VRAMX_SB512_MAX_RANK) rank = VRAMX_SB512_MAX_RANK;
    uint32_t word_idx = lane >> 2;         // 0..7 (4 lanes x 16 bits = 64 bits)
    uint32_t bit_base = (lane & 3u) << 4;  // 0, 16, 32, or 48

    for (uint32_t k = 0u; k < rank; ++k) {
        uint32_t uid = static_cast<uint32_t>(smem_slab_scratch->u_idx[k]) % dict.num_basis;
        uint32_t vid = static_cast<uint32_t>(smem_slab_scratch->v_idx[k]) % dict.num_basis;
        float lam = fp16_to_f32(smem_slab_scratch->lambda_fp16[k]);

        uint64_t bu_w = dict.basis_u_bits[static_cast<size_t>(uid) * VRAMX_SB512_BASIS_WORDS + word_idx];
        uint64_t bv_w = dict.basis_v_bits[static_cast<size_t>(vid) * VRAMX_SB512_BASIS_WORDS + word_idx];
        uint32_t su_bits = static_cast<uint32_t>((bu_w >> bit_base) & 0xFFFFu);
        uint32_t sv_bits = static_cast<uint32_t>((bv_w >> bit_base) & 0xFFFFu);

        for (uint32_t m = 0u; m < M; ++m) {
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                float sv = ((sv_bits >> p) & 1u) ? 1.0f : -1.0f;
                dot += sv * gx[m][p];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float s = lam * dot;
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                float su = ((su_bits >> p) & 1u) ? 1.0f : -1.0f;
                acc[m][p] += su * s;
            }
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t off = m * VRAMX_SB512_DIM + elem_base;
        if (accumulate) {
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                smem_y[off + p] += h_s * acc[m][p];
            }
        } else {
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                smem_y[off + p] = h_s * acc[m][p];
            }
        }
    }
    __syncwarp(0xFFFFFFFFu);

    uint32_t n_out = smem_slab_scratch->num_outliers;
    if (n_out > VRAMX_SB512_MAX_OUTLIERS) n_out = VRAMX_SB512_MAX_OUTLIERS;
    for (uint32_t s = lane; s < n_out; s += 32u) {
        uint32_t rc = smem_slab_scratch->out_rc[s];
        uint32_t r = (rc >> 9) & 511u;
        uint32_t c = rc & 511u;
        float val = fp16_to_f32(smem_slab_scratch->out_val_fp16[s]);
        for (uint32_t m = 0u; m < M; ++m) {
            atomicAdd(&smem_y[m * VRAMX_SB512_DIM + r], val * smem_x[m * VRAMX_SB512_DIM + c]);
        }
    }
    __syncwarp(0xFFFFFFFFu);
    return true;
}

// CTA-parallel coalesced plain 4-bit GEMV over one full 512x512 tile (131,072 B).
// All warps in the CTA (typically 8 warps = 256 threads) split the 512 rows evenly and fetch
// 2 rows (512 B = 32 x uint4) per warp iteration with 16-lane row reductions.
template <uint32_t MAX_M = 4u>
VRAMX_D void plain_int4_gemv_512x512_cta(
        const uint32_t* __restrict__ w_q4_packed,
        float scale,
        const float* smem_x,
        float* smem_y,
        uint32_t M,
        bool accumulate = false) {
    uint32_t wib = threadIdx.x >> 5;
    uint32_t num_warps = blockDim.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pair_row = lane >> 4;   // 0 or 1 (two rows fetched concurrently per warp step)
    uint32_t col_blk = lane & 15u;   // 0..15 (16 x 32 cols = 512 cols across row)
    uint32_t col_base = col_blk * 32u;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q4_packed);
    for (uint32_t r0 = wib * 2u; r0 < VRAMX_SB512_DIM; r0 += num_warps * 2u) {
        // 32 lanes fetch 2 contiguous rows (512 B) in one coalesced transaction
        uint4 pack = w_u4[(r0 >> 1) * 32u + lane];
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};

        for (uint32_t m = 0u; m < M; ++m) {
            uint32_t x_off = m * VRAMX_SB512_DIM + col_base;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w_i = 0u; w_i < 4u; ++w_i) {
                uint32_t u = words[w_i];
                uint32_t c0 = x_off + w_i * 8u;
                #pragma unroll
                for (uint32_t nib = 0u; nib < 8u; ++nib) {
                    int q = static_cast<int>((u >> (nib * 4u)) & 0xFu) - 8;
                    sum += static_cast<float>(q) * smem_x[c0 + nib];
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
            }
            if (col_blk == 0u) {
                uint32_t row = r0 + pair_row;
                float val = scale * sum;
                if (accumulate) {
                    smem_y[m * VRAMX_SB512_DIM + row] += val;
                } else {
                    smem_y[m * VRAMX_SB512_DIM + row] = val;
                }
            }
        }
    }
    __syncthreads();
}

#endif // __CUDACC__ || __CUDACC_RTC__

} // namespace vramx
