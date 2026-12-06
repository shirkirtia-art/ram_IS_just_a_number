#pragma once

#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

#if !defined(__CUDACC_RTC__)
#include <cstring>
#endif

namespace vramx {

constexpr uint32_t VRAMX_SB1T_MAGIC = 0x53423154u; // "SB1T"
constexpr uint32_t VRAMX_SB1T_DIM = 64u;           // 64x64 micro-expert tile (4,096 weights)
constexpr uint32_t VRAMX_SB1T_MAX_RANK = 16u;
constexpr uint32_t VRAMX_SB1T_MAX_OUTLIERS = 32u;
constexpr uint32_t VRAMX_SB1T_BURSTS = 16u;        // 16 x 32 B = 512 B per slab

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

// Global 1-bit binary basis dictionaries pinned once in Zone 2 VRAM (~8.8 MiB).
// Each uint64_t stores 64 coordinates in {-1, +1} (bit=1 -> +1.0f, bit=0 -> -1.0f).
struct SharedBinaryDictionary {
    const uint64_t* basis_u_bits;
    const uint64_t* basis_v_bits;
    uint32_t num_basis;
};

// Fixed 512-byte (16 x 32 B bursts, 16-byte aligned) Shared-Basis micro-expert slab.
// Coalesced single uint4 load per warp lane unpacks the entire tile into SMEM.
struct VRAMX_ALIGN(16) SharedBasisTileSlab {
    uint32_t magic;                             // VRAMX_SB1T_MAGIC (0x53423154u)
    uint16_t rank;                              // Active low-rank terms (0..16)
    uint16_t num_outliers;                      // Sparse FP16 residuals (0..32)
    uint32_t u_bank_off;                        // Base offset into SharedBinaryDictionary::basis_u_bits
    uint32_t v_bank_off;                        // Base offset into SharedBinaryDictionary::basis_v_bits
    uint16_t u_idx[VRAMX_SB1T_MAX_RANK];        // Left binary basis indices
    uint16_t v_idx[VRAMX_SB1T_MAX_RANK];        // Right binary basis indices
    uint16_t lambda[VRAMX_SB1T_MAX_RANK];       // Spectral mixing weights (FP16)
    uint16_t h_scale[VRAMX_SB1T_DIM];           // Output row channel scales (FP16)
    uint16_t g_scale[VRAMX_SB1T_DIM];           // Input column channel scales (FP16)
    uint16_t out_rc[VRAMX_SB1T_MAX_OUTLIERS];   // Packed (row << 6) | col
    uint16_t out_val[VRAMX_SB1T_MAX_OUTLIERS];  // Sparse outlier weights (FP16)
    uint32_t reserved[4];                       // Pad struct to exact 512 B (16 bursts)
};

static_assert(sizeof(SharedBasisTileSlab) == 512, "SharedBasisTileSlab must be 512 bytes");
static_assert(alignof(SharedBasisTileSlab) == 16, "SharedBasisTileSlab must be 16-byte aligned");

// Reference reconstruction of W^(l,e) = diag(h) * (sum_k lambda_k b_u b_v^T) * diag(g) + S_sparse
// Intended only for small-sample verification (never call in VRAM decode path).
VRAMX_HD void reconstruct_shared_basis_tile_64x64(
        const SharedBasisTileSlab& slab,
        const SharedBinaryDictionary& dict,
        float* dst_64x64_row_major) {
    for (uint32_t i = 0u; i < VRAMX_SB1T_DIM * VRAMX_SB1T_DIM; ++i) {
        dst_64x64_row_major[i] = 0.0f;
    }
    if (slab.magic != VRAMX_SB1T_MAGIC || dict.num_basis == 0u) return;

    uint32_t rank = slab.rank;
    if (rank > VRAMX_SB1T_MAX_RANK) rank = VRAMX_SB1T_MAX_RANK;

    for (uint32_t k = 0u; k < rank; ++k) {
        uint32_t uid = (slab.u_bank_off + static_cast<uint32_t>(slab.u_idx[k])) % dict.num_basis;
        uint32_t vid = (slab.v_bank_off + static_cast<uint32_t>(slab.v_idx[k])) % dict.num_basis;
        uint64_t bu = dict.basis_u_bits[uid];
        uint64_t bv = dict.basis_v_bits[vid];
        float lam = fp16_to_f32(slab.lambda[k]);
        for (uint32_t r = 0u; r < VRAMX_SB1T_DIM; ++r) {
            float su = ((bu >> r) & 1ULL) ? 1.0f : -1.0f;
            float lsu = lam * su;
            for (uint32_t c = 0u; c < VRAMX_SB1T_DIM; ++c) {
                float sv = ((bv >> c) & 1ULL) ? 1.0f : -1.0f;
                dst_64x64_row_major[r * VRAMX_SB1T_DIM + c] += lsu * sv;
            }
        }
    }

    for (uint32_t r = 0u; r < VRAMX_SB1T_DIM; ++r) {
        float h = fp16_to_f32(slab.h_scale[r]);
        for (uint32_t c = 0u; c < VRAMX_SB1T_DIM; ++c) {
            float g = fp16_to_f32(slab.g_scale[c]);
            dst_64x64_row_major[r * VRAMX_SB1T_DIM + c] *= (h * g);
        }
    }

    uint32_t n_out = slab.num_outliers;
    if (n_out > VRAMX_SB1T_MAX_OUTLIERS) n_out = VRAMX_SB1T_MAX_OUTLIERS;
    for (uint32_t s = 0u; s < n_out; ++s) {
        uint32_t rc = slab.out_rc[s];
        uint32_t r = (rc >> 6) & 63u;
        uint32_t c = rc & 63u;
        dst_64x64_row_major[r * VRAMX_SB1T_DIM + c] += fp16_to_f32(slab.out_val[s]);
    }
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

// Warp-uniform allocator & Zone 2 writer for a 512-byte SharedBasisTileSlab.
// Copies all 512 B cleanly across 32 lanes (16 B/lane) and returns a CODEC_LOWRANK_1BIT PTE.
VRAMX_D VramxPTE store_shared_basis_tile_and_alloc(
        Zone2SlabAllocator& alloc,
        const SharedBasisTileSlab& slab_src,
        bool is_dirty = false,
        uint32_t epoch = 0u,
        bool* alloc_failed = nullptr) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slab_idx = 0u;
    if (lane == 0u) {
        slab_idx = alloc.alloc_slab(VRAMX_SB1T_BURSTS);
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
        slab_idx, VRAMX_SB1T_BURSTS, CODEC_LOWRANK_1BIT, is_dirty, epoch);
}

// Warp-uniform fused on-chip SRAM GEMV/GEMM (single-token M=1 or speculative batch M<=MAX_M).
// Never materializes dense W^(l,e) in global GDDR6 VRAM.
// `smem_x` ([M * 64]) and `smem_y` ([M * 64]) must be non-aliasing Shared Memory buffers.
template <uint32_t MAX_M = 4u>
VRAMX_D bool shared_basis_gemv_64x64_warp(
        WarpTlbEntry* my_tlb,
        const VramxPTE* pte_table,
        uint32_t vpage_id,
        const uint8_t* zone2_base,
        const SharedBinaryDictionary& dict,
        const float* smem_x,
        float* smem_y,
        uint32_t M,
        SharedBasisTileSlab* smem_slab_scratch,
        bool accumulate = false) {
    uint32_t lane = threadIdx.x & 31u;
    if (M == 0u || M > MAX_M || dict.num_basis == 0u) return false;

    VramxPTE pte = warp_tlb_lookup(my_tlb, pte_table, vpage_id);
    uint32_t res = pte.residency();

    if (res == RES_ZERO_ELIDED) {
        if (!accumulate) {
            for (uint32_t m = 0u; m < M; ++m) {
                smem_y[m * VRAMX_SB1T_DIM + lane] = 0.0f;
                smem_y[m * VRAMX_SB1T_DIM + lane + 32u] = 0.0f;
            }
            __syncwarp(0xFFFFFFFFu);
        }
        return true;
    }

    if (res != RES_VRAM_COMPRESSED || pte.codec() != CODEC_LOWRANK_1BIT) {
        return false;
    }

    // Coalesced 512 B fetch across all 32 lanes (16 B/lane) directly into SMEM
    const uint4* src_u4 = reinterpret_cast<const uint4*>(pte.zone2_ptr(zone2_base));
    uint4* dst_u4 = reinterpret_cast<uint4*>(smem_slab_scratch);
    dst_u4[lane] = src_u4[lane];
    __syncwarp(0xFFFFFFFFu);

    if (smem_slab_scratch->magic != VRAMX_SB1T_MAGIC) {
        return false;
    }

    float g0 = fp16_to_f32(smem_slab_scratch->g_scale[lane]);
    float g1 = fp16_to_f32(smem_slab_scratch->g_scale[lane + 32u]);
    float h0 = fp16_to_f32(smem_slab_scratch->h_scale[lane]);
    float h1 = fp16_to_f32(smem_slab_scratch->h_scale[lane + 32u]);

    float gx0[MAX_M];
    float gx1[MAX_M];
    float acc0[MAX_M];
    float acc1[MAX_M];
    for (uint32_t m = 0u; m < M; ++m) {
        gx0[m] = g0 * smem_x[m * VRAMX_SB1T_DIM + lane];
        gx1[m] = g1 * smem_x[m * VRAMX_SB1T_DIM + lane + 32u];
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    uint32_t rank = smem_slab_scratch->rank;
    if (rank > VRAMX_SB1T_MAX_RANK) rank = VRAMX_SB1T_MAX_RANK;
    uint32_t u_bank = smem_slab_scratch->u_bank_off;
    uint32_t v_bank = smem_slab_scratch->v_bank_off;

    for (uint32_t k = 0u; k < rank; ++k) {
        uint32_t uid = (u_bank + static_cast<uint32_t>(smem_slab_scratch->u_idx[k])) % dict.num_basis;
        uint32_t vid = (v_bank + static_cast<uint32_t>(smem_slab_scratch->v_idx[k])) % dict.num_basis;
        float lam = fp16_to_f32(smem_slab_scratch->lambda[k]);
        uint64_t bu = dict.basis_u_bits[uid];
        uint64_t bv = dict.basis_v_bits[vid];

        float su0 = ((bu >> lane) & 1ULL) ? 1.0f : -1.0f;
        float su1 = ((bu >> (lane + 32u)) & 1ULL) ? 1.0f : -1.0f;
        float sv0 = ((bv >> lane) & 1ULL) ? 1.0f : -1.0f;
        float sv1 = ((bv >> (lane + 32u)) & 1ULL) ? 1.0f : -1.0f;

        for (uint32_t m = 0u; m < M; ++m) {
            float dot = sv0 * gx0[m] + sv1 * gx1[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float s = lam * dot;
            acc0[m] += su0 * s;
            acc1[m] += su1 * s;
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        float y0 = h0 * acc0[m];
        float y1 = h1 * acc1[m];
        if (accumulate) {
            smem_y[m * VRAMX_SB1T_DIM + lane] += y0;
            smem_y[m * VRAMX_SB1T_DIM + lane + 32u] += y1;
        } else {
            smem_y[m * VRAMX_SB1T_DIM + lane] = y0;
            smem_y[m * VRAMX_SB1T_DIM + lane + 32u] = y1;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    uint32_t n_out = smem_slab_scratch->num_outliers;
    if (n_out > VRAMX_SB1T_MAX_OUTLIERS) n_out = VRAMX_SB1T_MAX_OUTLIERS;
    if (lane < n_out) {
        uint32_t rc = smem_slab_scratch->out_rc[lane];
        uint32_t r = (rc >> 6) & 63u;
        uint32_t c = rc & 63u;
        float val = fp16_to_f32(smem_slab_scratch->out_val[lane]);
        for (uint32_t m = 0u; m < M; ++m) {
            atomicAdd(&smem_y[m * VRAMX_SB1T_DIM + r], val * smem_x[m * VRAMX_SB1T_DIM + c]);
        }
    }
    __syncwarp(0xFFFFFFFFu);
    return true;
}

#endif // __CUDACC__ || __CUDACC_RTC__

} // namespace vramx
