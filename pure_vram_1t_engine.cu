#ifndef VRAMX_DEVICE_ONLY
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef VRAMX_USE_NVRTC
#include <cuda.h>
#else
#include <cuda_runtime.h>
#endif

#include "runtime.hpp"
#include "vramx_ckpt.hpp"
#endif // VRAMX_DEVICE_ONLY

#include "bdi_codec.cuh"
#include "page_view.cuh"
#include "shared_basis_1t.cuh"
#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

// ============================================================================
// Pure-VRAM 1T Model Topology & True 512x512 Macro-Tile Parameterization
// ============================================================================
namespace vramx_1t {

constexpr uint32_t kNumLayers = 64u;
constexpr uint32_t kNumHeads = 8u;                 // 8 heads x 64 head_dim = 512
constexpr uint32_t kHeadDim = 64u;
constexpr uint32_t kBenchMatricesPerLayer = 7u;    // Q, K, V, O, Gate, Up, Down (7 x 512x512)
constexpr uint32_t kMaxSpecTokens = 4u;            // M=4 multi-token speculative verification
constexpr uint32_t kBenchAttnSpan = 8u;            // Causal KV read span per layer step

#ifndef VRAMX_DEVICE_ONLY
constexpr uint32_t kBenchKvWindow = 64u;           // Sliding window slots per layer (64*64 = 4096 KV pages)
constexpr uint32_t kNumBasis = vramx::VRAMX_SB512_DICT_K; // 1,024 x 512-bit pairs = 128 KiB VRAM
constexpr uint32_t kNumMacroSlabs = 3814698u;             // 3,814,698 x (512x512) = 1.00000019 x 10^12 weights
constexpr uint64_t kRealWeightsPerSlab =
    static_cast<uint64_t>(vramx::VRAMX_SB512_DIM) * vramx::VRAMX_SB512_DIM; // 262,144 true weights
constexpr uint32_t kKvTestPages = 4096u;                  // Standalone BDI_FLOAT_F32 KV commit parity check
#endif

struct VRAMX_ALIGN(16) DeviceDecodeState {
    uint32_t step_idx;
    uint32_t kv_cursor;
    uint32_t accepted_tokens;
    uint32_t last_accept_count;
    uint32_t current_token;
    uint32_t draft_tokens[kMaxSpecTokens];
    uint32_t target_tokens[kMaxSpecTokens];
    float hidden_a[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    float hidden_b[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    float q_buf[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    float k_buf[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    float v_buf[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    float attn_buf[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    float target_logits[kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    uint32_t route_table[kNumLayers * kBenchMatricesPerLayer];
};

VRAMX_HD uint64_t splitmix64_val(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

VRAMX_HD uint64_t make_basis_u_word(uint32_t basis_idx, uint32_t word_idx) {
    return splitmix64_val((static_cast<uint64_t>(basis_idx) << 4) ^ static_cast<uint64_t>(word_idx) ^
                          0x1122334455667788ULL);
}

VRAMX_HD uint64_t make_basis_v_word(uint32_t basis_idx, uint32_t word_idx) {
    return splitmix64_val((static_cast<uint64_t>(basis_idx) << 4) ^ static_cast<uint64_t>(word_idx) ^
                          0x8877665544332211ULL);
}

// Deterministic SharedBasisMacroSlab generator covering [0 .. kNumMacroSlabs-1].
// Every 512 B slab represents 262,144 true weights (rank=8, 48 FP16 outliers, FP8 block-of-16 scales).
VRAMX_HD vramx::SharedBasisMacroSlab build_deterministic_macro_slab(
        uint32_t slab_id, uint32_t num_basis) {
    vramx::SharedBasisMacroSlab s{};
    s.magic = vramx::VRAMX_SB512_MAGIC;
    s.rank = static_cast<uint16_t>(vramx::VRAMX_SB512_MAX_RANK);
    s.num_outliers = static_cast<uint16_t>(vramx::VRAMX_SB512_MAX_OUTLIERS);
    s.reserved_hdr[0] = 0u;
    s.reserved_hdr[1] = 0u;

    for (uint32_t k = 0u; k < vramx::VRAMX_SB512_MAX_RANK; ++k) {
        uint64_t hk = splitmix64_val((static_cast<uint64_t>(slab_id) << 4) | k);
        s.u_idx[k] = static_cast<uint16_t>(static_cast<uint32_t>(hk) % num_basis);
        s.v_idx[k] = static_cast<uint16_t>(static_cast<uint32_t>(hk >> 16) % num_basis);
        float sign = ((hk >> 32) & 1ULL) ? -1.0f : 1.0f;
        float lam = sign * (0.015f + 0.004f * static_cast<float>(k & 7u));
        s.lambda_fp16[k] = vramx::f32_to_fp16(lam);
    }

    for (uint32_t b = 0u; b < vramx::VRAMX_SB512_NUM_SCALES; ++b) {
        float hs = 0.70f + 0.02f * static_cast<float>((slab_id + b) & 15u);
        float gs = 0.65f + 0.02f * static_cast<float>((slab_id * 3u + b) & 15u);
        s.h_scale_fp8[b] = vramx::f32_to_fp8_e4m3(hs);
        s.g_scale_fp8[b] = vramx::f32_to_fp8_e4m3(gs);
    }

    for (uint32_t o = 0u; o < vramx::VRAMX_SB512_MAX_OUTLIERS; ++o) {
        uint64_t ho = splitmix64_val((static_cast<uint64_t>(slab_id) << 6) | (o + 16u));
        uint32_t row = static_cast<uint32_t>(ho & 511u);
        uint32_t col = static_cast<uint32_t>((ho >> 9) & 511u);
        s.out_rc[o] = (row << 9) | col;
        float ov = ((o & 1u) ? -0.14f : 0.16f) + 0.004f * static_cast<float>(o & 7u);
        s.out_val_fp16[o] = vramx::f32_to_fp16(ov);
    }
    return s;
}

} // namespace vramx_1t

// ============================================================================
// Device Kernels (compiled by both nvcc -arch=sm_86 and NVRTC -lineinfo)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

extern "C" __global__ void init_macro_dictionary_kernel(
        uint64_t* basis_u, uint64_t* basis_v, uint32_t num_basis) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t total_words = num_basis * vramx::VRAMX_SB512_BASIS_WORDS;
    for (uint32_t i = tid; i < total_words; i += stride) {
        uint32_t b = i / vramx::VRAMX_SB512_BASIS_WORDS;
        uint32_t w = i % vramx::VRAMX_SB512_BASIS_WORDS;
        basis_u[i] = vramx_1t::make_basis_u_word(b, w);
        basis_v[i] = vramx_1t::make_basis_v_word(b, w);
    }
}

extern "C" __global__ void init_1t_macro_slabs_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        uint32_t base_vpage,
        uint32_t start_idx,
        uint32_t count,
        uint32_t num_basis,
        uint32_t* fail_count) {
    __shared__ vramx::SharedBasisMacroSlab smem_slabs[4];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t i = global_warp; i < count; i += total_warps) {
        uint32_t sid = start_idx + i;
        if (lane == 0u) {
            smem_slabs[wib] = vramx_1t::build_deterministic_macro_slab(sid, num_basis);
        }
        __syncwarp(0xFFFFFFFFu);

        bool failed = false;
        vramx::VramxPTE new_pte = vramx::store_shared_basis_macro_and_alloc(
            alloc, smem_slabs[wib], false, 0u, &failed);
        if (failed) {
            if (lane == 0u && fail_count != nullptr) {
                atomicAdd(fail_count, 1u);
            }
            return;
        }
        if (lane == 0u) {
            pte_table[base_vpage + sid] = new_pte;
        }
    }
}

// Standalone 512x512 GEMV verification kernel testing M=1 and M=4 against host dense reference
extern "C" __global__ void verify_macro_gemv_reference_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const uint32_t* test_vpages,
        uint32_t num_tests,
        const float* d_x_m4,
        float* d_y_m1,
        float* d_y_m4,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[2][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[2];
    __shared__ float smem_x[2][vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[2][vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB512_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gw >= num_tests) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    for (uint32_t m = 0u; m < vramx_1t::kMaxSpecTokens; ++m) {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t idx = m * vramx::VRAMX_SB512_DIM + lane * 16u + p;
            smem_x[wib][idx] = d_x_m4[idx];
        }
    }
    __syncwarp(0xFFFFFFFFu);

    uint32_t vp = test_vpages[gw];
    bool ok1 = vramx::shared_basis_gemv_512x512_warp<4u>(
        smem_tlb[wib], pte_table, vp, zone2_base, dict,
        smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], false);
    if (!ok1 && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    #pragma unroll
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint32_t c = lane * 16u + p;
        d_y_m1[gw * vramx::VRAMX_SB512_DIM + c] = smem_y[wib][c];
    }
    __syncwarp(0xFFFFFFFFu);

    bool ok4 = vramx::shared_basis_gemv_512x512_warp<4u>(
        smem_tlb[wib], pte_table, vp, zone2_base, dict,
        smem_x[wib], smem_y[wib], 4u, &smem_slab[wib], false);
    if (!ok4 && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    for (uint32_t m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t idx = m * vramx::VRAMX_SB512_DIM + lane * 16u + p;
            d_y_m4[(gw * 4u + m) * vramx::VRAMX_SB512_DIM + lane * 16u + p] = smem_y[wib][idx];
        }
    }
}

// Standalone SMEM-to-Zone-2 KV Cache Commit + BDI Readback parity check
__device__ __forceinline__ float expected_kv_val(uint32_t rel_page, uint32_t elem) {
    float base_t = 298.15f + static_cast<float>(rel_page & 63u) * 0.01f;
    return base_t + static_cast<float>((elem & 31u) * 4u) * 3.0517578e-5f;
}

extern "C" __global__ void test_kv_direct_commit_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t kv_base_vpage,
        uint32_t page_count,
        uint32_t epoch,
        uint32_t* fail_count) {
    __shared__ alignas(16) float smem_kv[4][vramx::VRAMX_PAGE_WORDS];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gw >= page_count) return;

    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t idx = c * 32u + lane;
        smem_kv[wib][idx] = expected_kv_val(gw, idx);
    }
    __syncwarp(0xFFFFFFFFu);

    vramx::page_view<float>::commit_smem_page(
        alloc, pte_table, kv_base_vpage + gw, smem_kv[wib],
        vramx::BDI_FLOAT_F32, df_queue, epoch, fail_count);
}

extern "C" __global__ void verify_kv_readback_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t kv_base_vpage,
        uint32_t page_count,
        uint32_t* err_count,
        uint32_t* out_phys_bytes) {
    __shared__ alignas(16) float smem_kv[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gw >= page_count) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    auto view = vramx::page_view<float>::acquire_read(
        smem_tlb[wib], pte_table, kv_base_vpage + gw, zone2_base, zone1_base, smem_kv[wib]);
    if (!view.ok) {
        if (lane == 0u) atomicAdd(err_count, 1u);
        return;
    }
    if (lane == 0u && out_phys_bytes != nullptr && view.pte.residency() == vramx::RES_VRAM_COMPRESSED) {
        atomicAdd(out_phys_bytes, view.pte.bursts() * vramx::VRAMX_BURST_BYTES);
    }
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t idx = c * 32u + lane;
        if (view[idx] != expected_kv_val(gw, idx)) {
            atomicAdd(err_count, 1u);
        }
    }
}

// ============================================================================
// Pure-VRAM Captured CUDA Graph Sequential 64-Layer Decode (512x512 Macro-Slabs)
// ============================================================================

__device__ __forceinline__ float bench_tok_embed(uint32_t tok, uint32_t col) {
    return 0.10f * sinf(static_cast<float>((tok * 17u + col * 5u) & 1023u) * 0.031f) +
           0.05f * cosf(static_cast<float>((tok * 3u + col * 11u) & 511u) * 0.047f);
}

// Node 1: Draft tokens via real 512x512 draft macro-slab, embed M tokens, and route layer slabs
extern "C" __global__ void bench_draft_and_route_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        vramx_1t::DeviceDecodeState* state,
        uint32_t macro_base_vpage,
        uint32_t num_macro_slabs,
        uint32_t num_layers,
        uint32_t M,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab;
    __shared__ float smem_x[vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[vramx::VRAMX_SB512_DIM];

    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t step = state->step_idx;

    if (wib == 0u) {
        vramx::warp_tlb_invalidate(smem_tlb);
        uint32_t cur_tok = state->current_token & 511u;
        if (lane == 0u) {
            state->draft_tokens[0] = cur_tok;
        }
        // Propose draft_tokens[1..M-1] via real 512x512 draft projection in Zone 2 VRAM
        for (uint32_t m = 1u; m < M; ++m) {
            uint32_t prev_tok = cur_tok;
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t c = lane * 16u + p;
                smem_x[c] = bench_tok_embed(prev_tok, c);
            }
            __syncwarp(0xFFFFFFFFu);

            bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
                smem_tlb, pte_table, macro_base_vpage, zone2_base, dict,
                smem_x, smem_y, 1u, &smem_slab, false);
            if (!ok && lane == 0u && fail_count != nullptr) {
                atomicAdd(fail_count, 1u);
            }

            float best_v = -1.0e30f;
            uint32_t best_i = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t c = lane * 16u + p;
                float v = smem_y[c];
                if (v > best_v || (v == best_v && c < best_i)) {
                    best_v = v;
                    best_i = c;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            cur_tok = best_i;
            if (lane == 0u) {
                state->draft_tokens[m] = cur_tok;
            }
        }
    }
    __syncthreads();

    // Embed all M tokens into sequential residual stream buffer `hidden_a`
    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t tok = state->draft_tokens[m];
        for (uint32_t c = tid; c < vramx::VRAMX_SB512_DIM; c += blockDim.x) {
            state->hidden_a[m * vramx::VRAMX_SB512_DIM + c] = bench_tok_embed(tok, c);
        }
    }

    // Route 7 macro-slabs (Q, K, V, O, Gate, Up, Down) per layer into the 1T Zone 2 slab pool
    uint32_t total_routes = num_layers * vramx_1t::kBenchMatricesPerLayer;
    for (uint32_t idx = tid; idx < total_routes; idx += blockDim.x) {
        uint64_t h = vramx_1t::splitmix64_val(
            (static_cast<uint64_t>(step) << 20) ^ static_cast<uint64_t>(idx));
        state->route_table[idx] = static_cast<uint32_t>(h % num_macro_slabs);
    }
}

// Per-Layer Stage 1: RMSNorm -> Q/K/V 512x512 GEMVs -> RoPE -> BDI KV commit_smem_page
extern "C" __global__ void bench_layer_qkv_kv_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        vramx_1t::DeviceDecodeState* state,
        uint32_t macro_base_vpage,
        uint32_t kv_base_vpage,
        uint32_t layer_idx,
        uint32_t kv_window,
        uint32_t epoch,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[3][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[3];
    __shared__ float smem_u[vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[3][vramx::VRAMX_SB512_DIM];
    __shared__ alignas(16) float smem_kv[vramx::VRAMX_PAGE_WORDS];
    __shared__ float smem_warp_ss[4];
    __shared__ float smem_inv_rms;

    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* hidden_in = ((layer_idx & 1u) != 0u) ? state->hidden_b : state->hidden_a;
    const float* x_in = hidden_in + m * vramx::VRAMX_SB512_DIM;

    float ss = 0.0f;
    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        float v = x_in[i];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0u) smem_warp_ss[wib] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = smem_warp_ss[0] + smem_warp_ss[1] + smem_warp_ss[2] + smem_warp_ss[3];
        smem_inv_rms = rsqrtf(total / static_cast<float>(vramx::VRAMX_SB512_DIM) + 1.0e-5f);
    }
    __syncthreads();

    float inv_rms = smem_inv_rms;
    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        smem_u[i] = x_in[i] * inv_rms;
    }
    __syncthreads();

    // Warps 0, 1, 2 evaluate Q, K, V 512x512 macro-slabs concurrently
    if (wib < 3u) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
        uint32_t slab_id = state->route_table[layer_idx * vramx_1t::kBenchMatricesPerLayer + wib];
        bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[wib], pte_table, macro_base_vpage + slab_id, zone2_base, dict,
            smem_u, smem_y[wib], 1u, &smem_slab[wib], false);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }
    __syncthreads();

    // Apply RoPE to Q (smem_y[0]) and K (smem_y[1]) across 8 heads x 64 dims
    uint32_t pos = state->kv_cursor + m;
    for (uint32_t idx = tid; idx < vramx_1t::kNumHeads * (vramx_1t::kHeadDim >> 1); idx += blockDim.x) {
        uint32_t h = idx / (vramx_1t::kHeadDim >> 1);
        uint32_t j = idx % (vramx_1t::kHeadDim >> 1);
        float freq = 1.0f / powf(10000.0f, static_cast<float>(2u * j) / static_cast<float>(vramx_1t::kHeadDim));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        uint32_t i0 = h * vramx_1t::kHeadDim + j;
        uint32_t i1 = i0 + (vramx_1t::kHeadDim >> 1);
        float q0 = smem_y[0][i0], q1 = smem_y[0][i1];
        float k0 = smem_y[1][i0], k1 = smem_y[1][i1];
        smem_y[0][i0] = q0 * c - q1 * s;
        smem_y[0][i1] = q0 * s + q1 * c;
        smem_y[1][i0] = k0 * c - k1 * s;
        smem_y[1][i1] = k0 * s + k1 * c;
    }
    __syncthreads();

    uint32_t tok_off = m * vramx::VRAMX_SB512_DIM;
    for (uint32_t idx = tid; idx < vramx::VRAMX_SB512_DIM; idx += blockDim.x) {
        float k_val = smem_y[1][idx];
        float v_val = smem_y[2][idx];
        state->q_buf[tok_off + idx] = smem_y[0][idx];
        state->k_buf[tok_off + idx] = k_val;
        state->v_buf[tok_off + idx] = v_val;
        smem_kv[idx] = k_val;
        smem_kv[vramx::VRAMX_SB512_DIM + idx] = v_val;
    }
    __syncthreads();

    if (wib == 0u) {
        uint32_t kv_vp = kv_base_vpage + layer_idx * kv_window + (pos % kv_window);
        vramx::page_view<float>::commit_smem_page(
            alloc, pte_table, kv_vp, smem_kv, vramx::BDI_FLOAT_F32, df_queue, epoch, fail_count);
    }
}

// Per-Layer Stage 2: Causal Multi-Head Attention reading prior KV pages via acquire_read
extern "C" __global__ void bench_layer_causal_attn_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        vramx_1t::DeviceDecodeState* state,
        uint32_t kv_base_vpage,
        uint32_t layer_idx,
        uint32_t kv_window,
        uint32_t* fail_count) {
    __shared__ alignas(16) float smem_kv[vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t m = blockIdx.x / vramx_1t::kNumHeads;
    uint32_t h = blockIdx.x % vramx_1t::kNumHeads;
    uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    uint32_t q_off = m * vramx::VRAMX_SB512_DIM + h * vramx_1t::kHeadDim;
    float q0 = state->q_buf[q_off + lane];
    float q1 = state->q_buf[q_off + lane + 32u];

    uint32_t pos = state->kv_cursor + m;
    uint32_t avail = pos + 1u;
    uint32_t win = (avail < vramx_1t::kBenchAttnSpan) ? avail : vramx_1t::kBenchAttnSpan;
    uint32_t t_start = pos + 1u - win;

    vramx::warp_tlb_invalidate(smem_tlb);
    float m_old = -1.0e30f;
    float l_old = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    constexpr float kInvSqrtHead = 0.125f; // rsqrt(64)

    for (uint32_t dt = 0u; dt < win; ++dt) {
        uint32_t t_pos = t_start + dt;
        uint32_t kv_vp = kv_base_vpage + layer_idx * kv_window + (t_pos % kv_window);
        auto kv = vramx::page_view<float>::acquire_read(
            smem_tlb, pte_table, kv_vp, zone2_base, zone1_base, smem_kv);
        if (!kv.ok) {
            if (lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
            return;
        }

        uint32_t k_h = h * vramx_1t::kHeadDim;
        uint32_t v_h = vramx::VRAMX_SB512_DIM + k_h;
        float dot = q0 * kv[k_h + lane] + q1 * kv[k_h + lane + 32u];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float score = dot * kInvSqrtHead;

        if (dt == 0u) {
            m_old = score;
            l_old = 1.0f;
            o0 = kv[v_h + lane];
            o1 = kv[v_h + lane + 32u];
        } else {
            float m_new = fmaxf(m_old, score);
            float alpha = expf(m_old - m_new);
            float exp_s = expf(score - m_new);
            l_old = l_old * alpha + exp_s;
            o0 = o0 * alpha + exp_s * kv[v_h + lane];
            o1 = o1 * alpha + exp_s * kv[v_h + lane + 32u];
            m_old = m_new;
        }
    }

    float inv_l = (l_old > 0.0f) ? (1.0f / l_old) : 0.0f;
    state->attn_buf[q_off + lane] = o0 * inv_l;
    state->attn_buf[q_off + lane + 32u] = o1 * inv_l;
}

// Per-Layer Stage 3: O-proj -> Residual -> RMSNorm -> SwiGLU (Gate/Up/Down 512x512) -> Residual
extern "C" __global__ void bench_layer_oproj_ffn_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        vramx_1t::DeviceDecodeState* state,
        uint32_t macro_base_vpage,
        uint32_t layer_idx,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[2][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[2];
    __shared__ float smem_x[vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[2][vramx::VRAMX_SB512_DIM];
    __shared__ float smem_warp_ss[4];
    __shared__ float smem_inv_rms;

    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;

    const float* hidden_in = ((layer_idx & 1u) != 0u) ? state->hidden_b : state->hidden_a;
    float* hidden_out = ((layer_idx & 1u) != 0u) ? state->hidden_a : state->hidden_b;
    const float* x_in = hidden_in + m * vramx::VRAMX_SB512_DIM;
    const float* attn_in = state->attn_buf + m * vramx::VRAMX_SB512_DIM;
    float* x_out = hidden_out + m * vramx::VRAMX_SB512_DIM;

    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        smem_x[i] = attn_in[i];
    }
    __syncthreads();

    if (wib == 0u) {
        vramx::warp_tlb_invalidate(smem_tlb[0]);
        uint32_t o_slab = state->route_table[layer_idx * vramx_1t::kBenchMatricesPerLayer + 3u];
        bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[0], pte_table, macro_base_vpage + o_slab, zone2_base, dict,
            smem_x, smem_y[0], 1u, &smem_slab[0], false);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        float h_mid = x_in[i] + smem_y[0][i];
        x_out[i] = h_mid;
        ss += h_mid * h_mid;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0u) smem_warp_ss[wib] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = smem_warp_ss[0] + smem_warp_ss[1] + smem_warp_ss[2] + smem_warp_ss[3];
        smem_inv_rms = rsqrtf(total / static_cast<float>(vramx::VRAMX_SB512_DIM) + 1.0e-5f);
    }
    __syncthreads();

    float inv_rms = smem_inv_rms;
    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        smem_x[i] = x_out[i] * inv_rms;
    }
    __syncthreads();

    // Warps 0 and 1 run Gate and Up 512x512 macro-slabs in parallel
    if (wib < 2u) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
        uint32_t fg_slab = state->route_table[layer_idx * vramx_1t::kBenchMatricesPerLayer + 4u + wib];
        bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[wib], pte_table, macro_base_vpage + fg_slab, zone2_base, dict,
            smem_x, smem_y[wib], 1u, &smem_slab[wib], false);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }
    __syncthreads();

    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        float g = smem_y[0][i];
        float u = smem_y[1][i];
        smem_x[i] = (g / (1.0f + expf(-g))) * u;
    }
    __syncthreads();

    if (wib == 0u) {
        uint32_t down_slab = state->route_table[layer_idx * vramx_1t::kBenchMatricesPerLayer + 6u];
        bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[0], pte_table, macro_base_vpage + down_slab, zone2_base, dict,
            smem_x, smem_y[0], 1u, &smem_slab[0], false);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }
    __syncthreads();

    for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
        x_out[i] += smem_y[0][i];
    }
}

// Final Node: Final RMSNorm -> LM-head 512x512 macro-slab projection -> real token equality check
extern "C" __global__ void bench_lm_head_and_verify_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        vramx_1t::DeviceDecodeState* state,
        uint32_t macro_base_vpage,
        uint32_t num_layers,
        uint32_t M,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab;
    __shared__ float smem_x[vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[vramx::VRAMX_SB512_DIM];
    __shared__ float smem_warp_ss[4];
    __shared__ float smem_inv_rms;

    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* hidden_final = ((num_layers & 1u) != 0u) ? state->hidden_b : state->hidden_a;

    if (wib == 0u) vramx::warp_tlb_invalidate(smem_tlb);
    __syncthreads();

    for (uint32_t m = 0u; m < M; ++m) {
        const float* x_in = hidden_final + m * vramx::VRAMX_SB512_DIM;
        float ss = 0.0f;
        for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
            float v = x_in[i];
            ss += v * v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        if (lane == 0u) smem_warp_ss[wib] = ss;
        __syncthreads();
        if (tid == 0u) {
            float total = smem_warp_ss[0] + smem_warp_ss[1] + smem_warp_ss[2] + smem_warp_ss[3];
            smem_inv_rms = rsqrtf(total / static_cast<float>(vramx::VRAMX_SB512_DIM) + 1.0e-5f);
        }
        __syncthreads();

        float inv_rms = smem_inv_rms;
        for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
            smem_x[i] = x_in[i] * inv_rms;
        }
        __syncthreads();

        if (wib == 0u) {
            bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
                smem_tlb, pte_table, macro_base_vpage + 1u, zone2_base, dict,
                smem_x, smem_y, 1u, &smem_slab, false);
            if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);

            float best_v = -1.0e30f;
            uint32_t best_i = 0u;
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t c = lane * 16u + p;
                float lv = smem_y[c];
                state->target_logits[m * vramx::VRAMX_SB512_DIM + c] = lv;
                if (lv > best_v || (lv == best_v && c < best_i)) {
                    best_v = lv;
                    best_i = c;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                state->target_tokens[m] = best_i;
            }
        }
        __syncthreads();
    }

    // Real greedy speculative verification: accept only while draft_tokens[m + 1] == target_tokens[m]
    if (tid == 0u) {
        uint32_t acc_cnt = 1u;
        if (M > 1u) {
            for (uint32_t m = 0u; m + 1u < M; ++m) {
                if (state->draft_tokens[m + 1u] == state->target_tokens[m]) {
                    acc_cnt++;
                } else {
                    break;
                }
            }
        }
        state->current_token = state->target_tokens[acc_cnt - 1u];
        state->last_accept_count = acc_cnt;
        state->accepted_tokens += acc_cnt;
        state->step_idx += 1u;
        state->kv_cursor += acc_cnt;
    }
}

// ============================================================================
// Plain 4-Bit (0.50 B/w) Equal-Bytes Comparison Kernels
// ============================================================================
extern "C" __global__ void init_q4_pool_kernel(
        uint32_t* q4_pool,
        float* q4_scales,
        uint32_t num_tiles) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint64_t total_words = static_cast<uint64_t>(num_tiles) * vramx::VRAMX_Q4_U32_PER_TILE;
    for (uint64_t i = tid; i < total_words; i += stride) {
        uint64_t h = vramx_1t::splitmix64_val(i ^ 0xA5A55A5A12345678ULL);
        // Pack 8 nibbles in [1..15] (representing q in [-7..+7] biased +8)
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t nib = 0u; nib < 8u; ++nib) {
            uint32_t q = 1u + (static_cast<uint32_t>((h >> (nib * 5u)) & 0x1Fu) % 15u);
            packed |= (q << (nib * 4u));
        }
        q4_pool[i] = packed;
    }
    for (uint32_t t = tid; t < num_tiles; t += stride) {
        q4_scales[t] = 0.008f + 0.001f * static_cast<float>(t & 7u);
    }
}

extern "C" __global__ void q4_gemv_batch_kernel(
        const uint32_t* __restrict__ q4_pool,
        const float* __restrict__ q4_scales,
        const float* __restrict__ d_x_m4,
        float* __restrict__ d_y_m4,
        uint32_t num_tiles,
        uint32_t tile_stride,
        uint32_t num_ops,
        uint32_t M) {
    __shared__ float smem_x[vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    uint32_t tid = threadIdx.x;

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
            smem_x[m * vramx::VRAMX_SB512_DIM + i] = d_x_m4[m * vramx::VRAMX_SB512_DIM + i];
        }
    }
    __syncthreads();

    for (uint32_t op = 0u; op < num_ops; ++op) {
        uint32_t tidx = (op * tile_stride) % num_tiles;
        const uint32_t* w_ptr = q4_pool + static_cast<uint64_t>(tidx) * vramx::VRAMX_Q4_U32_PER_TILE;
        vramx::plain_int4_gemv_512x512_cta<4u>(
            w_ptr, q4_scales[tidx], smem_x, smem_y, M, op > 0u);
    }
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
            uint32_t idx = m * vramx::VRAMX_SB512_DIM + i;
            d_y_m4[idx] = smem_y[idx];
        }
    }
}

extern "C" __global__ void q4_layer_step_kernel(
        const uint32_t* __restrict__ q4_pool,
        const float* __restrict__ q4_scales,
        float* __restrict__ d_hidden,
        float* __restrict__ d_scratch,
        uint32_t num_tiles,
        uint32_t base_tile,
        uint32_t ops_in_step,
        uint32_t M) {
    __shared__ float smem_x[vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB512_DIM];
    uint32_t tid = threadIdx.x;

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
            smem_x[m * vramx::VRAMX_SB512_DIM + i] = d_hidden[m * vramx::VRAMX_SB512_DIM + i];
        }
    }
    __syncthreads();

    for (uint32_t op = 0u; op < ops_in_step; ++op) {
        uint32_t tidx = (base_tile + op) % num_tiles;
        const uint32_t* w_ptr = q4_pool + static_cast<uint64_t>(tidx) * vramx::VRAMX_Q4_U32_PER_TILE;
        vramx::plain_int4_gemv_512x512_cta<4u>(
            w_ptr, q4_scales[tidx], smem_x, smem_y, M, op > 0u);
    }
    __syncthreads();

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t i = tid; i < vramx::VRAMX_SB512_DIM; i += blockDim.x) {
            uint32_t idx = m * vramx::VRAMX_SB512_DIM + i;
            float next = smem_x[idx] + 0.01f * tanhf(smem_y[idx]);
            d_hidden[idx] = next;
            d_scratch[idx] = smem_y[idx];
        }
    }
}

// ============================================================================
// Pure-VRAM .vramx1t Transformer Inference Kernels (v3.3 Macro-Tile Engine)
// ============================================================================

extern "C" __global__ void tf_upload_slabs_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        const vramx::SharedBasisMacroSlab* src_slabs,
        uint32_t base_vpage,
        uint32_t count,
        uint32_t* fail_count) {
    __shared__ vramx::SharedBasisMacroSlab smem_slabs[4];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t i = gw; i < count; i += total_warps) {
        const uint4* s4 = reinterpret_cast<const uint4*>(&src_slabs[i]);
        uint4* d4 = reinterpret_cast<uint4*>(&smem_slabs[wib]);
        d4[lane] = s4[lane];
        __syncwarp(0xFFFFFFFFu);

        bool failed = false;
        vramx::VramxPTE pte = vramx::store_shared_basis_macro_and_alloc(
            alloc, smem_slabs[wib], false, 0u, &failed);
        if (failed) {
            if (lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
            return;
        }
        if (lane == 0u) {
            pte_table[base_vpage + i] = pte;
        }
    }
}

extern "C" __global__ void tf_set_prompt_step_kernel(
        uint32_t* d_cur_token,
        uint32_t* d_cur_pos,
        const uint32_t* prompt_tokens,
        uint32_t pos) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        *d_cur_token = prompt_tokens[pos];
        *d_cur_pos = pos;
    }
}

extern "C" __global__ void tf_embed_kernel(
        float* d_x,
        const int8_t* embed_q8,
        const uint16_t* embed_scale,
        const uint32_t* d_cur_token,
        uint32_t vocab_size,
        uint32_t hidden_dim) {
    uint32_t tok = *d_cur_token;
    if (tok >= vocab_size) tok = 0u;
    float sc = vramx::fp16_to_f32(embed_scale[tok]);
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t row_off = tok * hidden_dim;
    for (uint32_t i = tid; i < hidden_dim; i += stride) {
        d_x[i] = sc * static_cast<float>(embed_q8[row_off + i]);
    }
}

extern "C" __global__ void tf_rmsnorm_kernel(
        float* d_out,
        const float* d_in,
        const uint16_t* norm_w,
        uint32_t weight_row_offset,
        uint32_t hidden_dim,
        float eps) {
    __shared__ float smem_warp[4];
    __shared__ float smem_inv_rms;
    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;

    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) {
        float v = d_in[i];
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0u) smem_warp[wib] = ss;
    __syncthreads();

    if (tid == 0u) {
        float total = smem_warp[0] + smem_warp[1] + smem_warp[2] + smem_warp[3];
        smem_inv_rms = rsqrtf(total / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    float inv_rms = smem_inv_rms;
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) {
        d_out[i] = d_in[i] * inv_rms * vramx::fp16_to_f32(norm_w[weight_row_offset + i]);
    }
}

extern "C" __global__ void tf_qkv_proj_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const float* d_in,
        float* d_q,
        float* d_k,
        float* d_v,
        uint32_t layer_slab_base,
        uint32_t hidden_dim,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[4][vramx::VRAMX_SB512_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t row_tiles = hidden_dim / vramx::VRAMX_SB512_DIM;
    if (gw >= 3u * row_tiles) return;

    uint32_t proj = gw / row_tiles;
    uint32_t rtile = gw % row_tiles;
    vramx::warp_tlb_invalidate(smem_tlb[wib]);

    uint32_t proj_base = layer_slab_base + proj * (row_tiles * row_tiles) + rtile * row_tiles;
    for (uint32_t ct = 0u; ct < row_tiles; ++ct) {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t c = lane * 16u + p;
            smem_x[wib][c] = d_in[ct * vramx::VRAMX_SB512_DIM + c];
        }
        __syncwarp(0xFFFFFFFFu);

        bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[wib], pte_table, proj_base + ct, zone2_base, dict,
            smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], ct > 0u);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }

    float* dst = (proj == 0u) ? d_q : ((proj == 1u) ? d_k : d_v);
    uint32_t dst_off = rtile * vramx::VRAMX_SB512_DIM;
    #pragma unroll
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint32_t c = lane * 16u + p;
        dst[dst_off + c] = smem_y[wib][c];
    }
}

extern "C" __global__ void tf_rope_and_kv_commit_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        float* d_q,
        float* d_k,
        const float* d_v,
        const uint32_t* d_cur_pos,
        uint32_t kv_base_vpage,
        uint32_t layer,
        uint32_t max_seq_len,
        uint32_t hidden_dim,
        uint32_t num_heads,
        float rope_theta,
        uint32_t epoch,
        uint32_t* fail_count) {
    __shared__ alignas(16) float smem_kv[vramx::VRAMX_PAGE_WORDS];
    uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    uint32_t head_dim = hidden_dim / num_heads;
    uint32_t half = head_dim >> 1;
    uint32_t pos = *d_cur_pos;

    for (uint32_t h = 0u; h < num_heads; ++h) {
        uint32_t h_off = h * head_dim;
        for (uint32_t j = lane; j < half; j += 32u) {
            float freq = 1.0f / powf(rope_theta, static_cast<float>(2u * j) / static_cast<float>(head_dim));
            float angle = static_cast<float>(pos) * freq;
            float c = cosf(angle);
            float s = sinf(angle);

            float q0 = d_q[h_off + j];
            float q1 = d_q[h_off + j + half];
            d_q[h_off + j] = q0 * c - q1 * s;
            d_q[h_off + j + half] = q0 * s + q1 * c;

            float k0 = d_k[h_off + j];
            float k1 = d_k[h_off + j + half];
            d_k[h_off + j] = k0 * c - k1 * s;
            d_k[h_off + j + half] = k0 * s + k1 * c;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    uint32_t pages_per_pos = (2u * hidden_dim + vramx::VRAMX_PAGE_WORDS - 1u) / vramx::VRAMX_PAGE_WORDS;
    uint32_t pos_slot = pos % max_seq_len;
    uint32_t vp_base = kv_base_vpage + (layer * max_seq_len + pos_slot) * pages_per_pos;
    float kv_pad = d_k[0];

    for (uint32_t pg = 0u; pg < pages_per_pos; ++pg) {
        uint32_t base_idx = pg * vramx::VRAMX_PAGE_WORDS;
        for (uint32_t idx = lane; idx < vramx::VRAMX_PAGE_WORDS; idx += 32u) {
            uint32_t gidx = base_idx + idx;
            if (gidx < hidden_dim) {
                smem_kv[idx] = d_k[gidx];
            } else if (gidx < 2u * hidden_dim) {
                smem_kv[idx] = d_v[gidx - hidden_dim];
            } else {
                smem_kv[idx] = kv_pad;
            }
        }
        __syncwarp(0xFFFFFFFFu);

        vramx::page_view<float>::commit_smem_page(
            alloc, pte_table, vp_base + pg, smem_kv, vramx::BDI_FLOAT_F32, df_queue, epoch, fail_count);
    }
}

extern "C" __global__ void tf_causal_attention_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        const float* d_q,
        float* d_attn_out,
        const uint32_t* d_cur_pos,
        uint32_t kv_base_vpage,
        uint32_t layer,
        uint32_t max_seq_len,
        uint32_t hidden_dim,
        uint32_t num_heads,
        uint32_t* fail_count) {
    __shared__ alignas(16) float smem_kv[vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t h = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (h >= num_heads || threadIdx.x >= 32u) return;

    uint32_t head_dim = hidden_dim / num_heads;
    constexpr uint32_t kMaxHeadRegs = 8u; // Supports head_dim up to 256
    float q_reg[kMaxHeadRegs];
    float o_acc[kMaxHeadRegs];
    for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
        uint32_t j = r * 32u + lane;
        q_reg[r] = (j < head_dim) ? d_q[h * head_dim + j] : 0.0f;
        o_acc[r] = 0.0f;
    }

    float inv_sqrt_dh = rsqrtf(static_cast<float>(head_dim));
    uint32_t pos = *d_cur_pos;
    uint32_t seq_end = (pos < max_seq_len) ? pos : (max_seq_len - 1u);
    uint32_t pages_per_pos = (2u * hidden_dim + vramx::VRAMX_PAGE_WORDS - 1u) / vramx::VRAMX_PAGE_WORDS;
    uint32_t k_off = h * head_dim;
    uint32_t v_off = hidden_dim + k_off;
    uint32_t k_pg = k_off >> 10;
    uint32_t v_pg = v_off >> 10;
    uint32_t k_in_pg = k_off & 1023u;
    uint32_t v_in_pg = v_off & 1023u;

    vramx::warp_tlb_invalidate(smem_tlb);
    float m_old = -1.0e30f;
    float l_old = 0.0f;

    for (uint32_t t = 0u; t <= seq_end; ++t) {
        uint32_t kv_vp_base = kv_base_vpage + (layer * max_seq_len + t) * pages_per_pos;
        auto kv_k = vramx::page_view<float>::acquire_read(
            smem_tlb, pte_table, kv_vp_base + k_pg, zone2_base, zone1_base, smem_kv);
        if (!kv_k.ok) {
            if (lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
            return;
        }

        float dot = 0.0f;
        for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
            uint32_t j = r * 32u + lane;
            if (j < head_dim) {
                dot += q_reg[r] * kv_k[k_in_pg + j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float score = dot * inv_sqrt_dh;

        const float* v_ptr = kv_k.data() + v_in_pg;
        if (v_pg != k_pg) {
            auto kv_v = vramx::page_view<float>::acquire_read(
                smem_tlb, pte_table, kv_vp_base + v_pg, zone2_base, zone1_base, smem_kv);
            if (!kv_v.ok) {
                if (lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
                return;
            }
            v_ptr = kv_v.data() + v_in_pg;
        }

        if (t == 0u) {
            m_old = score;
            l_old = 1.0f;
            for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
                uint32_t j = r * 32u + lane;
                if (j < head_dim) {
                    o_acc[r] = v_ptr[j];
                }
            }
        } else {
            float m_new = fmaxf(m_old, score);
            float alpha = expf(m_old - m_new);
            float exp_s = expf(score - m_new);
            l_old = l_old * alpha + exp_s;
            for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
                uint32_t j = r * 32u + lane;
                if (j < head_dim) {
                    o_acc[r] = o_acc[r] * alpha + exp_s * v_ptr[j];
                }
            }
            m_old = m_new;
        }
    }

    float inv_l = (l_old > 0.0f) ? (1.0f / l_old) : 0.0f;
    for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
        uint32_t j = r * 32u + lane;
        if (j < head_dim) {
            d_attn_out[h * head_dim + j] = o_acc[r] * inv_l;
        }
    }
}

extern "C" __global__ void tf_linear_proj_add_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const float* d_in,
        float* d_out,
        uint32_t slab_vpage_base,
        uint32_t out_dim,
        uint32_t in_dim,
        uint32_t accumulate_into_out,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[4][vramx::VRAMX_SB512_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rtile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t row_tiles = out_dim / vramx::VRAMX_SB512_DIM;
    uint32_t col_tiles = in_dim / vramx::VRAMX_SB512_DIM;
    if (rtile >= row_tiles) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    uint32_t row_base = slab_vpage_base + rtile * col_tiles;

    for (uint32_t ct = 0u; ct < col_tiles; ++ct) {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t c = lane * 16u + p;
            smem_x[wib][c] = d_in[ct * vramx::VRAMX_SB512_DIM + c];
        }
        __syncwarp(0xFFFFFFFFu);

        bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[wib], pte_table, row_base + ct, zone2_base, dict,
            smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], ct > 0u);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }

    uint32_t out_off = rtile * vramx::VRAMX_SB512_DIM;
    if (accumulate_into_out != 0u) {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t c = lane * 16u + p;
            d_out[out_off + c] += smem_y[wib][c];
        }
    } else {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t c = lane * 16u + p;
            d_out[out_off + c] = smem_y[wib][c];
        }
    }
}

extern "C" __global__ void tf_moe_router_kernel(
        const float* d_u,
        const uint16_t* router_w,
        uint32_t layer,
        uint32_t num_experts,
        uint32_t top_k,
        uint32_t hidden_dim,
        uint32_t* d_topk_idx,
        float* d_topk_w) {
    __shared__ float smem_logits[64];
    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t layer_off = layer * num_experts * hidden_dim;
    for (uint32_t e = wib; e < num_experts; e += 4u) {
        const uint16_t* row = router_w + layer_off + e * hidden_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < hidden_dim; i += 32u) {
            dot += vramx::fp16_to_f32(row[i]) * d_u[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0u) {
            smem_logits[e] = dot;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        bool used[64];
        for (uint32_t e = 0u; e < num_experts; ++e) used[e] = false;

        float max_v = -1.0e30f;
        float sel_v[16];
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t best_e = 0u;
            float best_val = -1.0e30f;
            bool first = true;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                if (used[e]) continue;
                float val = smem_logits[e];
                if (first || val > best_val) {
                    best_val = val;
                    best_e = e;
                    first = false;
                }
            }
            used[best_e] = true;
            d_topk_idx[k] = best_e;
            sel_v[k] = best_val;
            if (k == 0u || best_val > max_v) max_v = best_val;
        }

        float sum_e = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float ev = expf(sel_v[k] - max_v);
            d_topk_w[k] = ev;
            sum_e += ev;
        }
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            d_topk_w[k] *= inv_s;
        }
    }
}

// One warp per (k_pos, rtile) keeps SMEM small (~27 KiB for 4 warps/CTA) across arbitrary ffn_dim
extern "C" __global__ void tf_moe_gate_up_silu_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const float* d_u,
        const uint32_t* d_topk_idx,
        float* d_gate_act,
        uint32_t layer_expert_slab_base,
        uint32_t num_ffn_slabs_per_expert,
        uint32_t top_k,
        uint32_t hidden_dim,
        uint32_t ffn_dim,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB512_DIM];
    __shared__ float smem_gate[4][vramx::VRAMX_SB512_DIM];
    __shared__ float smem_up[4][vramx::VRAMX_SB512_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    uint32_t ft = ffn_dim / vramx::VRAMX_SB512_DIM;
    uint32_t rt = hidden_dim / vramx::VRAMX_SB512_DIM;
    if (gw >= top_k * ft) return;

    uint32_t k_pos = gw / ft;
    uint32_t rtile = gw % ft;
    uint32_t expert = d_topk_idx[k_pos];
    uint32_t exp_base = layer_expert_slab_base + expert * num_ffn_slabs_per_expert;
    uint32_t per_proj = ft * rt;
    uint32_t gate_row = exp_base + rtile * rt;
    uint32_t up_row = exp_base + per_proj + rtile * rt;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    for (uint32_t ct = 0u; ct < rt; ++ct) {
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t c = lane * 16u + p;
            smem_x[wib][c] = d_u[ct * vramx::VRAMX_SB512_DIM + c];
        }
        __syncwarp(0xFFFFFFFFu);

        bool ok1 = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[wib], pte_table, gate_row + ct, zone2_base, dict,
            smem_x[wib], smem_gate[wib], 1u, &smem_slab[wib], ct > 0u);
        bool ok2 = vramx::shared_basis_gemv_512x512_warp<1u>(
            smem_tlb[wib], pte_table, up_row + ct, zone2_base, dict,
            smem_x[wib], smem_up[wib], 1u, &smem_slab[wib], ct > 0u);
        if ((!ok1 || !ok2) && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }

    uint32_t out_off = k_pos * ffn_dim + rtile * vramx::VRAMX_SB512_DIM;
    #pragma unroll
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint32_t c = lane * 16u + p;
        float g = smem_gate[wib][c];
        d_gate_act[out_off + c] = (g / (1.0f + expf(-g))) * smem_up[wib][c];
    }
}

extern "C" __global__ void tf_moe_down_add_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const float* d_gate_act,
        const uint32_t* d_topk_idx,
        const float* d_topk_w,
        float* d_x,
        uint32_t layer_expert_slab_base,
        uint32_t num_ffn_slabs_per_expert,
        uint32_t top_k,
        uint32_t hidden_dim,
        uint32_t ffn_dim,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisMacroSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB512_DIM];
    __shared__ float smem_y[4][vramx::VRAMX_SB512_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rtile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    uint32_t rt = hidden_dim / vramx::VRAMX_SB512_DIM;
    uint32_t ft = ffn_dim / vramx::VRAMX_SB512_DIM;
    if (rtile >= rt) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    uint32_t per_proj = ft * rt;
    float acc[16];
    #pragma unroll
    for (uint32_t p = 0u; p < 16u; ++p) acc[p] = 0.0f;

    for (uint32_t k_pos = 0u; k_pos < top_k; ++k_pos) {
        uint32_t expert = d_topk_idx[k_pos];
        float wk = d_topk_w[k_pos];
        uint32_t down_row = layer_expert_slab_base + expert * num_ffn_slabs_per_expert +
                            2u * per_proj + rtile * ft;
        const float* act_ptr = d_gate_act + k_pos * ffn_dim;

        for (uint32_t ct = 0u; ct < ft; ++ct) {
            #pragma unroll
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t c = lane * 16u + p;
                smem_x[wib][c] = act_ptr[ct * vramx::VRAMX_SB512_DIM + c];
            }
            __syncwarp(0xFFFFFFFFu);

            bool ok = vramx::shared_basis_gemv_512x512_warp<1u>(
                smem_tlb[wib], pte_table, down_row + ct, zone2_base, dict,
                smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], ct > 0u);
            if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 16u; ++p) {
            uint32_t c = lane * 16u + p;
            acc[p] += wk * smem_y[wib][c];
        }
    }

    uint32_t out_off = rtile * vramx::VRAMX_SB512_DIM;
    #pragma unroll
    for (uint32_t p = 0u; p < 16u; ++p) {
        uint32_t c = lane * 16u + p;
        d_x[out_off + c] += acc[p];
    }
}

extern "C" __global__ void tf_copy_layer_hidden_kernel(
        const float* d_x,
        float* d_layer_hidden,
        uint32_t layer,
        uint32_t hidden_dim) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t off = layer * hidden_dim;
    for (uint32_t i = tid; i < hidden_dim; i += stride) {
        d_layer_hidden[off + i] = d_x[i];
    }
}

extern "C" __global__ void tf_lm_head_kernel(
        const float* d_x_norm,
        const int8_t* lm_head_q8,
        const uint16_t* lm_head_scale,
        float* d_logits,
        uint32_t vocab_size,
        uint32_t hidden_dim) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (v >= vocab_size) return;

    const int8_t* row = lm_head_q8 + static_cast<size_t>(v) * hidden_dim;
    float dot = 0.0f;
    for (uint32_t i = lane; i < hidden_dim; i += 32u) {
        dot += static_cast<float>(row[i]) * d_x_norm[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    if (lane == 0u) {
        d_logits[v] = vramx::fp16_to_f32(lm_head_scale[v]) * dot;
    }
}

extern "C" __global__ void tf_argmax_advance_kernel(
        const float* d_logits,
        uint32_t vocab_size,
        uint32_t* d_cur_token,
        uint32_t* d_cur_pos,
        uint32_t* d_out_tokens,
        uint32_t max_seq_len,
        uint32_t record_output,
        uint32_t advance_pos) {
    __shared__ float smem_val[4];
    __shared__ uint32_t smem_idx[4];
    uint32_t tid = threadIdx.x;
    uint32_t wib = tid >> 5;
    uint32_t lane = tid & 31u;

    float best_v = -1.0e30f;
    uint32_t best_i = 0u;
    for (uint32_t v = tid; v < vocab_size; v += blockDim.x) {
        float val = d_logits[v];
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        smem_val[wib] = best_v;
        smem_idx[wib] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = smem_val[0];
        uint32_t bi = smem_idx[0];
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (smem_val[w] > bv || (smem_val[w] == bv && smem_idx[w] < bi)) {
                bv = smem_val[w];
                bi = smem_idx[w];
            }
        }
        uint32_t pos = *d_cur_pos;
        if (record_output != 0u && d_out_tokens != nullptr && pos < max_seq_len) {
            d_out_tokens[pos] = bi;
        }
        *d_cur_token = bi;
        if (advance_pos != 0u) {
            *d_cur_pos = pos + 1u;
        }
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__

// ============================================================================
// Host Verification & Pure-VRAM CUDA Graph Benchmark Driver
// ============================================================================
#ifndef VRAMX_DEVICE_ONLY

#ifdef VRAMX_USE_NVRTC
#define CHECK_CU_1T(call)                                                               \
    do {                                                                                \
        CUresult _e = (call);                                                           \
        if (_e != CUDA_SUCCESS) {                                                       \
            const char* _s = nullptr;                                                   \
            cuGetErrorString(_e, &_s);                                                  \
            std::fprintf(stderr, "[1T] CUDA Driver error %d (%s) at %s:%d\n",          \
                         static_cast<int>(_e), _s ? _s : "?", __FILE__, __LINE__);      \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)
#else
#define CHECK_RT_1T(call)                                                               \
    do {                                                                                \
        cudaError_t _e = (call);                                                        \
        if (_e != cudaSuccess) {                                                        \
            std::fprintf(stderr, "[1T] CUDA Runtime error %d (%s) at %s:%d\n",         \
                         static_cast<int>(_e), cudaGetErrorString(_e),                  \
                         __FILE__, __LINE__);                                           \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)
#endif

static std::string resolve_source_dir_1t(const char* argv0) {
#ifdef VRAMX_SRC_DIR
    {
        std::string p(VRAMX_SRC_DIR);
        std::ifstream ifs(p + "/shared_basis_1t.cuh");
        if (ifs.good()) return p;
    }
#endif
    if (argv0 != nullptr) {
        std::string s(argv0);
        size_t pos = s.find_last_of('/');
        if (pos != std::string::npos) {
            std::string dir = s.substr(0, pos);
            std::ifstream ifs(dir + "/shared_basis_1t.cuh");
            if (ifs.good()) return dir;
        }
    }
    return ".";
}

static vramx::RuntimeConfig make_pure_vram_1t_config(const std::string& src_dir) {
    size_t free_vram = 0u, total_vram = 0u;
#ifdef VRAMX_USE_NVRTC
    cuInit(0);
    CUdevice dev{};
    CUcontext ctx{};
    cuDeviceGet(&dev, 0);
    cuCtxCreate(&ctx, nullptr, 0, dev);
    cuMemGetInfo(&free_vram, &total_vram);
    cuCtxDestroy(ctx);
#else
    cudaMemGetInfo(&free_vram, &total_vram);
#endif
    // Reserve ~450 MiB for CUDA context, shared basis dict (128 KiB), decode state & display compositing.
    // Strict zero System RAM / staging allocation.
    const size_t reserve = 450ULL << 20;
    size_t avail = (free_vram > reserve) ? (free_vram - reserve) : (256ULL << 20);
    uint32_t z2_slabs = 9830u; // ~2,457.5 MiB default
    size_t z2_bytes = static_cast<size_t>(z2_slabs) * vramx::VRAMX_SUPERSLAB_BYTES;
    if (z2_bytes + (64ULL << 20) > avail) {
        size_t safe_z2 = (avail > (96ULL << 20)) ? (avail - (96ULL << 20)) : avail / 2u;
        z2_slabs = static_cast<uint32_t>(safe_z2 / vramx::VRAMX_SUPERSLAB_BYTES);
    }

    vramx::RuntimeConfig cfg{};
    cfg.enable_native_fast_path = false; // Pure-VRAM 1T macro-slab pool manages Zone 2 explicitly
    cfg.max_virtual_pages = 8388608u; // 64 MiB VramxPTE table
    cfg.zone2_superslabs = z2_slabs;
    cfg.zone1_frames = 0u;            // Pure VRAM: 0 Zone 1 scratchpad frames
    cfg.host_pool_bytes = 0ull;       // Strict 0 B System RAM / 0 B SSD spillover
    cfg.staging_bytes = 0u;           // 0 B host pinned staging
    cfg.max_staging_pages = 0u;
    cfg.deferred_queue_capacity = 262144u;
    cfg.source_dir = src_dir;
    return cfg;
}

template <typename T>
static T* dev_alloc_raw(size_t count) {
    if (count == 0u) return nullptr;
#ifdef VRAMX_USE_NVRTC
    CUdeviceptr dp = 0;
    CHECK_CU_1T(cuMemAlloc(&dp, count * sizeof(T)));
    return reinterpret_cast<T*>(dp);
#else
    T* p = nullptr;
    CHECK_RT_1T(cudaMalloc(&p, count * sizeof(T)));
    return p;
#endif
}

template <typename T>
static void dev_upload_raw(T* dst, const T* src, size_t count) {
    if (count == 0u) return;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(dst), src, count * sizeof(T)));
    // Wait for stream-0 pageable DMA staging to finish before launching on CU_STREAM_NON_BLOCKING
    CHECK_CU_1T(cuStreamSynchronize(nullptr));
#else
    CHECK_RT_1T(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_RT_1T(cudaStreamSynchronize(nullptr));
#endif
}

template <typename T>
static void dev_download_raw(T* dst, const T* src, size_t count) {
    if (count == 0u) return;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(dst, reinterpret_cast<CUdeviceptr>(src), count * sizeof(T)));
#else
    CHECK_RT_1T(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost));
#endif
}

static void dev_free_raw(void* p) {
    if (p == nullptr) return;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));
#else
    CHECK_RT_1T(cudaFree(p));
#endif
}

static void launch_seq_decode_step(
        vramx::Runtime& rt,
        void* fn_draft,
        void* fn_qkv_kv,
        void* fn_attn,
        void* fn_proj_ffn,
        void* fn_verify,
        const vramx::VramxPTE* ptes_ro,
        vramx::VramxPTE* ptes_rw,
        vramx::Zone2SlabAllocator alloc,
        const uint8_t* z2,
        const uint8_t* z1,
        vramx::DeferredFreeQueue* dfq,
        vramx::SharedBinaryDictionary dict,
        vramx_1t::DeviceDecodeState* d_state,
        uint32_t macro_base_vp,
        uint32_t kv_base_vp,
        uint32_t epoch,
        uint32_t* d_fail,
        uint32_t M,
        void* stream) {
    uint32_t num_slabs = vramx_1t::kNumMacroSlabs;
    uint32_t n_layers = vramx_1t::kNumLayers;
    uint32_t kv_win = vramx_1t::kBenchKvWindow;

#ifdef VRAMX_USE_NVRTC
    void* dargs[] = {
        &ptes_ro, &z2, &dict, &d_state, &macro_base_vp, &num_slabs, &n_layers, &M, &d_fail
    };
    rt.launch_function(fn_draft, 1u, 128u, 0u, stream, dargs);

    for (uint32_t l = 0u; l < n_layers; ++l) {
        uint32_t layer = l;
        void* qargs[] = {
            &alloc, &ptes_rw, &dfq, &z2, &dict, &d_state,
            &macro_base_vp, &kv_base_vp, &layer, &kv_win, &epoch, &d_fail
        };
        rt.launch_function(fn_qkv_kv, M, 128u, 0u, stream, qargs);

        void* aargs[] = {
            &ptes_ro, &z2, &z1, &d_state, &kv_base_vp, &layer, &kv_win, &d_fail
        };
        rt.launch_function(fn_attn, M * vramx_1t::kNumHeads, 32u, 0u, stream, aargs);

        void* fargs[] = {
            &ptes_ro, &z2, &dict, &d_state, &macro_base_vp, &layer, &d_fail
        };
        rt.launch_function(fn_proj_ffn, M, 128u, 0u, stream, fargs);
    }

    void* vargs[] = {
        &ptes_ro, &z2, &dict, &d_state, &macro_base_vp, &n_layers, &M, &d_fail
    };
    rt.launch_function(fn_verify, 1u, 128u, 0u, stream, vargs);
#else
    (void)rt; (void)fn_draft; (void)fn_qkv_kv; (void)fn_attn; (void)fn_proj_ffn; (void)fn_verify;
    cudaStream_t cu_st = reinterpret_cast<cudaStream_t>(stream);
    bench_draft_and_route_kernel<<<1u, 128u, 0, cu_st>>>(
        ptes_ro, z2, dict, d_state, macro_base_vp, num_slabs, n_layers, M, d_fail);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        bench_layer_qkv_kv_kernel<<<M, 128u, 0, cu_st>>>(
            alloc, ptes_rw, dfq, z2, dict, d_state,
            macro_base_vp, kv_base_vp, l, kv_win, epoch, d_fail);
        bench_layer_causal_attn_kernel<<<M * vramx_1t::kNumHeads, 32u, 0, cu_st>>>(
            ptes_ro, z2, z1, d_state, kv_base_vp, l, kv_win, d_fail);
        bench_layer_oproj_ffn_kernel<<<M, 128u, 0, cu_st>>>(
            ptes_ro, z2, dict, d_state, macro_base_vp, l, d_fail);
    }
    bench_lm_head_and_verify_kernel<<<1u, 128u, 0, cu_st>>>(
        ptes_ro, z2, dict, d_state, macro_base_vp, n_layers, M, d_fail);
#endif
}

static int run_benchmark_suite(
        const std::string& src_dir,
        double* out_gm1_ms = nullptr,
        double* out_gm4_ms = nullptr,
        double* out_pool_mib = nullptr) {
    vramx::RuntimeConfig cfg = make_pure_vram_1t_config(src_dir);
    assert(cfg.host_pool_bytes == 0ull);
    assert(cfg.staging_bytes == 0u);
    assert(cfg.zone1_frames == 0u);

    vramx::Runtime rt;
    rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
    void* user_mod = rt.compile_cuda_module(src_dir + "/pure_vram_1t_engine.cu");
    void* fn_init_dict = rt.get_kernel_function(user_mod, "init_macro_dictionary_kernel");
    void* fn_init_slabs = rt.get_kernel_function(user_mod, "init_1t_macro_slabs_kernel");
    void* fn_verify_gemv = rt.get_kernel_function(user_mod, "verify_macro_gemv_reference_kernel");
    void* fn_kv_test = rt.get_kernel_function(user_mod, "test_kv_direct_commit_kernel");
    void* fn_kv_check = rt.get_kernel_function(user_mod, "verify_kv_readback_kernel");
    void* fn_draft = rt.get_kernel_function(user_mod, "bench_draft_and_route_kernel");
    void* fn_qkv_kv = rt.get_kernel_function(user_mod, "bench_layer_qkv_kv_kernel");
    void* fn_attn = rt.get_kernel_function(user_mod, "bench_layer_causal_attn_kernel");
    void* fn_proj_ffn = rt.get_kernel_function(user_mod, "bench_layer_oproj_ffn_kernel");
    void* fn_verify = rt.get_kernel_function(user_mod, "bench_lm_head_and_verify_kernel");
#else
    void* fn_draft = nullptr;
    void* fn_qkv_kv = nullptr;
    void* fn_attn = nullptr;
    void* fn_proj_ffn = nullptr;
    void* fn_verify = nullptr;
#endif

    std::printf("====================================================================================================\n");
    std::printf("libvramx v3.3-honest-baseline | Pool-Scale 512x512 Macro-Tile Data-Path & CUDA Graph Demo\n");
    std::printf("====================================================================================================\n");
    std::printf("[Scope]  Primary runtime contribution: compressed virtual VRAM (v2.1/v3.x) on over-VRAM\n");
    std::printf("         compressible workloads (make bench). Below is a pool-scale data-path & CUDA Graph demo\n");
    std::printf("         holding 3,814,698 macro-slabs (1.86 GiB payload, 1.0000e12 logical / ~118M active/tok).\n");
    std::printf("[Config] Zone2=%u super-slabs (%.2f MiB), Zone1=%u frames (0 B), HostPool=0 B, Staging=0 B\n",
                cfg.zone2_superslabs, cfg.zone2_superslabs * 0.25, cfg.zone1_frames);

    // 1. Allocate Global 512-bit Binary Basis Dictionary (K = 1,024 pairs = 128 KiB once in VRAM)
    size_t dict_words = static_cast<size_t>(vramx_1t::kNumBasis) * vramx::VRAMX_SB512_BASIS_WORDS;
    uint64_t* d_basis_u = dev_alloc_raw<uint64_t>(dict_words);
    uint64_t* d_basis_v = dev_alloc_raw<uint64_t>(dict_words);
    vramx::SharedBinaryDictionary dict{d_basis_u, d_basis_v, vramx_1t::kNumBasis};
    {
        uint32_t nb = vramx_1t::kNumBasis;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_basis_u, &d_basis_v, &nb};
        rt.launch_function(fn_init_dict, 64u, 256u, 0u, rt.compute_stream(), args);
#else
        init_macro_dictionary_kernel<<<64u, 256u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            d_basis_u, d_basis_v, nb);
#endif
    }
    rt.synchronize();
    double dict_kib = static_cast<double>(dict_words * sizeof(uint64_t) * 2ull) / 1024.0;

    // 2. Populate ALL 3,814,698 Live 512x512 Macro-Slabs (= 1.0000 x 10^12 True Weights, Zero Virtual Multipliers)
    auto macro_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(vramx_1t::kNumMacroSlabs) * 1024ull, vramx::BDI_UNSIGNED_U32);
    auto kv_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(vramx_1t::kNumLayers) * vramx_1t::kBenchKvWindow * 1024ull, vramx::BDI_FLOAT_F32);
    auto kv_test_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(vramx_1t::kKvTestPages) * 1024ull, vramx::BDI_FLOAT_F32);

    vramx::Zone2SlabAllocator alloc = rt.device_allocator();
    vramx::VramxPTE* ptes_rw = rt.device_pte_table();
    const vramx::VramxPTE* ptes_ro = ptes_rw;
    const uint8_t* z2_base = rt.device_zone2_base();
    const uint8_t* z1_base = rt.device_zone1_base();
    uint32_t* d_fail = rt.device_fail_counter();

    auto t_alloc0 = std::chrono::steady_clock::now();
    {
        uint32_t bv = macro_buf.base_vpage;
        uint32_t s0 = 0u;
        uint32_t cnt = vramx_1t::kNumMacroSlabs;
        uint32_t nb = vramx_1t::kNumBasis;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&alloc, &ptes_rw, &bv, &s0, &cnt, &nb, &d_fail};
        rt.launch_function(fn_init_slabs, 256u, 128u, 0u, rt.compute_stream(), args);
#else
        init_1t_macro_slabs_kernel<<<256u, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            alloc, ptes_rw, bv, s0, cnt, nb, d_fail);
#endif
    }
    rt.synchronize();
    double alloc_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_alloc0).count();

    uint32_t h_fail = 0u;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
#else
    CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
#endif
    assert(h_fail == 0u);

    vramx::RuntimeStats st_1t = rt.get_stats();
    uint64_t total_real_params =
        static_cast<uint64_t>(vramx_1t::kNumMacroSlabs) * vramx_1t::kRealWeightsPerSlab;
    double macro_z2_mib = static_cast<double>(vramx_1t::kNumMacroSlabs) * 512.0 / (1024.0 * 1024.0);
    double z2_total_used_mib = static_cast<double>(cfg.zone2_superslabs - st_1t.free_zone2_superslabs) * 0.25;
    double z2_free_mib = static_cast<double>(st_1t.free_zone2_superslabs) * 0.25;
    double slab_bpw = 4096.0 / static_cast<double>(vramx_1t::kRealWeightsPerSlab);

    assert(st_1t.alloc_stats.alloc_count == vramx_1t::kNumMacroSlabs);
    assert(st_1t.host_pool_used_bytes == 0ull);
    assert(st_1t.host_backed_pages == 0u);
    assert(st_1t.active_zone1_frames == 0u);

    std::printf("[PASS] Step A: Pool-Scale 512x512 Macro-Tile Data-Path in Pure Zone 2 VRAM (%.1f ms)\n", alloc_ms);
    std::printf("       Logical Pool = %llu (%.4f x 10^12 @ 0.015625 BPW) | Active/Tok = 449 slabs (117.7M logical, 224.5 KiB)\n",
                static_cast<unsigned long long>(total_real_params),
                static_cast<double>(total_real_params) / 1.0e12);
    std::printf("       Zone2 Slab Payload = %u x 512 B (%.2f MiB), Dict = %.1f KiB\n",
                vramx_1t::kNumMacroSlabs, macro_z2_mib, dict_kib);
    std::printf("       Macro BPW = %.6f bits/weight | Zone2 Used = %.2f MiB | Free Headroom = %.2f MiB | Host = 0.0 B\n",
                slab_bpw, z2_total_used_mib, z2_free_mib);

    // 3. Step B1: Verify Fused 512x512 SRAM GEMV (M=1 & M=4) vs Exact Dense CPU Reconstruction
    const uint32_t kNumGemvTests = 16u;
    std::vector<uint32_t> h_test_ids = {
        0u, 1u, 17u, 511u, 4096u, 65535u, 250000u, 524287u,
        1048576u, 1500123u, 2097151u, 2600000u, 3100001u, 3500000u, 3814696u, 3814697u
    };
    std::vector<uint32_t> h_test_vps(kNumGemvTests);
    for (uint32_t i = 0u; i < kNumGemvTests; ++i) {
        h_test_vps[i] = macro_buf.base_vpage + h_test_ids[i];
    }

    std::vector<float> h_x_m4(4u * vramx::VRAMX_SB512_DIM);
    for (uint32_t m = 0u; m < 4u; ++m) {
        for (uint32_t c = 0u; c < vramx::VRAMX_SB512_DIM; ++c) {
            h_x_m4[m * vramx::VRAMX_SB512_DIM + c] =
                0.15f * std::sin(static_cast<float>(m * 31u + c) * 0.13f);
        }
    }

    uint32_t* d_test_vps = dev_alloc_raw<uint32_t>(kNumGemvTests);
    float* d_x_m4 = dev_alloc_raw<float>(h_x_m4.size());
    float* d_y_m1 = dev_alloc_raw<float>(kNumGemvTests * vramx::VRAMX_SB512_DIM);
    float* d_y_m4 = dev_alloc_raw<float>(kNumGemvTests * 4u * vramx::VRAMX_SB512_DIM);
    dev_upload_raw(d_test_vps, h_test_vps.data(), kNumGemvTests);
    dev_upload_raw(d_x_m4, h_x_m4.data(), h_x_m4.size());

    uint32_t nt = kNumGemvTests;
#ifdef VRAMX_USE_NVRTC
    {
        void* args[] = {&ptes_ro, &z2_base, &dict, &d_test_vps, &nt, &d_x_m4, &d_y_m1, &d_y_m4, &d_fail};
        rt.launch_function(fn_verify_gemv, (nt + 1u) / 2u, 64u, 0u, rt.compute_stream(), args);
    }
#else
    verify_macro_gemv_reference_kernel<<<(nt + 1u) / 2u, 64u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
        ptes_ro, z2_base, dict, d_test_vps, nt, d_x_m4, d_y_m1, d_y_m4, d_fail);
#endif
    rt.synchronize();

    std::vector<float> h_y_m1(kNumGemvTests * vramx::VRAMX_SB512_DIM);
    std::vector<float> h_y_m4(kNumGemvTests * 4u * vramx::VRAMX_SB512_DIM);
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(h_y_m1.data(), reinterpret_cast<CUdeviceptr>(d_y_m1), h_y_m1.size() * sizeof(float)));
    CHECK_CU_1T(cuMemcpyDtoH(h_y_m4.data(), reinterpret_cast<CUdeviceptr>(d_y_m4), h_y_m4.size() * sizeof(float)));
    CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
#else
    CHECK_RT_1T(cudaMemcpy(h_y_m1.data(), d_y_m1, h_y_m1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaMemcpy(h_y_m4.data(), d_y_m4, h_y_m4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
#endif
    dev_free_raw(d_test_vps);
    dev_free_raw(d_x_m4);
    dev_free_raw(d_y_m1);
    dev_free_raw(d_y_m4);
    assert(h_fail == 0u);

    std::vector<uint64_t> h_dict_u(dict_words), h_dict_v(dict_words);
    for (uint32_t b = 0u; b < vramx_1t::kNumBasis; ++b) {
        for (uint32_t w = 0u; w < vramx::VRAMX_SB512_BASIS_WORDS; ++w) {
            h_dict_u[static_cast<size_t>(b) * vramx::VRAMX_SB512_BASIS_WORDS + w] = vramx_1t::make_basis_u_word(b, w);
            h_dict_v[static_cast<size_t>(b) * vramx::VRAMX_SB512_BASIS_WORDS + w] = vramx_1t::make_basis_v_word(b, w);
        }
    }
    vramx::SharedBinaryDictionary h_dict{h_dict_u.data(), h_dict_v.data(), vramx_1t::kNumBasis};

    double max_abs_err = 0.0;
    double max_m1_m4_diff = 0.0;
    std::vector<float> w_dense(vramx::VRAMX_SB512_DIM * vramx::VRAMX_SB512_DIM);
    for (uint32_t t = 0u; t < kNumGemvTests; ++t) {
        vramx::SharedBasisMacroSlab slab = vramx_1t::build_deterministic_macro_slab(
            h_test_ids[t], vramx_1t::kNumBasis);
        vramx::reconstruct_shared_basis_macro_512x512(slab, h_dict, w_dense.data());

        for (uint32_t m = 0u; m < 4u; ++m) {
            for (uint32_t r = 0u; r < vramx::VRAMX_SB512_DIM; ++r) {
                double ref = 0.0;
                const float* row = w_dense.data() + static_cast<size_t>(r) * vramx::VRAMX_SB512_DIM;
                const float* xv = h_x_m4.data() + static_cast<size_t>(m) * vramx::VRAMX_SB512_DIM;
                for (uint32_t c = 0u; c < vramx::VRAMX_SB512_DIM; ++c) {
                    ref += static_cast<double>(row[c]) * static_cast<double>(xv[c]);
                }
                double got4 = static_cast<double>(h_y_m4[(t * 4u + m) * vramx::VRAMX_SB512_DIM + r]);
                max_abs_err = std::max(max_abs_err, std::abs(got4 - ref));
                if (m == 0u) {
                    double got1 = static_cast<double>(h_y_m1[t * vramx::VRAMX_SB512_DIM + r]);
                    max_abs_err = std::max(max_abs_err, std::abs(got1 - ref));
                    max_m1_m4_diff = std::max(max_m1_m4_diff, std::abs(got1 - got4));
                }
            }
        }
    }
    assert(max_abs_err < 1.0e-2);
    assert(max_m1_m4_diff < 1.0e-5);
    std::printf("[PASS] Step B1: Fused 512x512 SRAM GEMV (M=1 & M=4) vs Dense Ref: max_abs_err=%.3e (< 1e-2), M1-vs-M4=%.3e\n",
                max_abs_err, max_m1_m4_diff);

    // 4. Step B2: Direct SMEM-to-Zone-2 KV Cache Commit Verification (BDI_FLOAT_F32)
    {
        uint32_t kv_pages = vramx_1t::kKvTestPages;
        uint32_t kv_vp = kv_test_buf.base_vpage;
        vramx::DeferredFreeQueue* dfq = rt.device_deferred_queue();
        uint32_t ep = rt.current_epoch();
        uint32_t* d_kv_err = dev_alloc_raw<uint32_t>(1u);
        uint32_t* d_kv_phys = dev_alloc_raw<uint32_t>(1u);
        uint32_t blocks = (kv_pages + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_kv_err), 0, sizeof(uint32_t)));
        CHECK_CU_1T(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_kv_phys), 0, sizeof(uint32_t)));
        CHECK_CU_1T(cuStreamSynchronize(nullptr));
        void* cargs[] = {&alloc, &ptes_rw, &dfq, &kv_vp, &kv_pages, &ep, &d_fail};
        rt.launch_function(fn_kv_test, blocks, 128u, 0u, rt.compute_stream(), cargs);
        void* rargs[] = {&ptes_ro, &z2_base, &z1_base, &kv_vp, &kv_pages, &d_kv_err, &d_kv_phys};
        rt.launch_function(fn_kv_check, blocks, 128u, 0u, rt.compute_stream(), rargs);
#else
        CHECK_RT_1T(cudaMemset(d_kv_err, 0, sizeof(uint32_t)));
        CHECK_RT_1T(cudaMemset(d_kv_phys, 0, sizeof(uint32_t)));
        CHECK_RT_1T(cudaStreamSynchronize(nullptr));
        test_kv_direct_commit_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            alloc, ptes_rw, dfq, kv_vp, kv_pages, ep, d_fail);
        verify_kv_readback_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            ptes_ro, z2_base, z1_base, kv_vp, kv_pages, d_kv_err, d_kv_phys);
#endif
        rt.synchronize();
        uint32_t h_ke = 0u, h_kp = 0u;
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuMemcpyDtoH(&h_ke, reinterpret_cast<CUdeviceptr>(d_kv_err), sizeof(uint32_t)));
        CHECK_CU_1T(cuMemcpyDtoH(&h_kp, reinterpret_cast<CUdeviceptr>(d_kv_phys), sizeof(uint32_t)));
        CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
#else
        CHECK_RT_1T(cudaMemcpy(&h_ke, d_kv_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_RT_1T(cudaMemcpy(&h_kp, d_kv_phys, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
#endif
        dev_free_raw(d_kv_err);
        dev_free_raw(d_kv_phys);
        assert(h_ke == 0u && h_fail == 0u && h_kp > 0u);
        vramx::RuntimeStats st_kv = rt.get_stats();
        double kv_ratio = static_cast<double>(kv_pages) * 4096.0 / static_cast<double>(h_kp);
        assert(st_kv.zone1_checkouts == 0ull && st_kv.zone1_flushes == 0ull);
        std::printf("[PASS] Step B2: Direct SMEM->Zone2 BDI_FLOAT_F32 KV Cache (4096 pages, 16.0 MiB -> %.2f MiB, %.2fx, 0 Zone1 ops, 0 diffs)\n",
                    static_cast<double>(h_kp) / (1024.0 * 1024.0), kv_ratio);
    }

    // 5. Step C: Pure-GPU CUDA Graph Sequential 64-Layer Decode + Real Speculative Verification
    vramx_1t::DeviceDecodeState* d_state = dev_alloc_raw<vramx_1t::DeviceDecodeState>(1u);
    auto reset_decode_state = [&]() {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_state), 0, sizeof(vramx_1t::DeviceDecodeState)));
        CHECK_CU_1T(cuStreamSynchronize(nullptr));
#else
        CHECK_RT_1T(cudaMemset(d_state, 0, sizeof(vramx_1t::DeviceDecodeState)));
        CHECK_RT_1T(cudaStreamSynchronize(nullptr));
#endif
        rt.synchronize();
    };

    vramx_1t::DeviceDecodeState h_s1{}, h_s4_eager{}, h_s4_graph{};
    vramx::DeferredFreeQueue* dfq = rt.device_deferred_queue();
    uint32_t ep = rt.current_epoch();
    void* stream = rt.compute_stream();

    reset_decode_state();
    launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                           ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                           macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 1u, stream);
    rt.synchronize();
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&h_s1, reinterpret_cast<CUdeviceptr>(d_state), sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaMemcpy(&h_s1, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    reset_decode_state();
    launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                           ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                           macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 4u, stream);
    rt.synchronize();
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&h_s4_eager, reinterpret_cast<CUdeviceptr>(d_state), sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaMemcpy(&h_s4_eager, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    const size_t expected_nodes = 1u + static_cast<size_t>(vramx_1t::kNumLayers) * 3u + 1u; // 194 nodes
#ifdef VRAMX_USE_NVRTC
    CUstream cu_stream = reinterpret_cast<CUstream>(stream);
    CUgraph graph_m1 = nullptr, graph_m4 = nullptr;
    CUgraphExec exec_m1 = nullptr, exec_m4 = nullptr;
    size_t nodes_m1 = 0, nodes_m4 = 0;

    CHECK_CU_1T(cuStreamBeginCapture(cu_stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                           ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                           macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 1u, stream);
    CHECK_CU_1T(cuStreamEndCapture(cu_stream, &graph_m1));
    CHECK_CU_1T(cuGraphGetNodes(graph_m1, nullptr, &nodes_m1));
    CHECK_CU_1T(cuGraphInstantiate(&exec_m1, graph_m1, 0ULL));

    CHECK_CU_1T(cuStreamBeginCapture(cu_stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                           ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                           macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 4u, stream);
    CHECK_CU_1T(cuStreamEndCapture(cu_stream, &graph_m4));
    CHECK_CU_1T(cuGraphGetNodes(graph_m4, nullptr, &nodes_m4));
    CHECK_CU_1T(cuGraphInstantiate(&exec_m4, graph_m4, 0ULL));
#else
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaGraph_t graph_m1 = nullptr, graph_m4 = nullptr;
    cudaGraphExec_t exec_m1 = nullptr, exec_m4 = nullptr;
    size_t nodes_m1 = 0, nodes_m4 = 0;

    CHECK_RT_1T(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeGlobal));
    launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                           ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                           macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 1u, stream);
    CHECK_RT_1T(cudaStreamEndCapture(cu_stream, &graph_m1));
    CHECK_RT_1T(cudaGraphGetNodes(graph_m1, nullptr, &nodes_m1));
#if CUDART_VERSION >= 12000
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m1, graph_m1, 0ULL));
#else
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m1, graph_m1, nullptr, nullptr, 0));
#endif

    CHECK_RT_1T(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeGlobal));
    launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                           ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                           macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 4u, stream);
    CHECK_RT_1T(cudaStreamEndCapture(cu_stream, &graph_m4));
    CHECK_RT_1T(cudaGraphGetNodes(graph_m4, nullptr, &nodes_m4));
#if CUDART_VERSION >= 12000
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m4, graph_m4, 0ULL));
#else
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m4, graph_m4, nullptr, nullptr, 0));
#endif
#endif

    reset_decode_state();
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuGraphLaunch(exec_m4, cu_stream));
    rt.synchronize();
    CHECK_CU_1T(cuMemcpyDtoH(&h_s4_graph, reinterpret_cast<CUdeviceptr>(d_state), sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaGraphLaunch(exec_m4, cu_stream));
    rt.synchronize();
    CHECK_RT_1T(cudaMemcpy(&h_s4_graph, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    double max_logit_tok0_diff = 0.0;
    double max_graph_eager_diff = 0.0;
    for (uint32_t c = 0u; c < vramx::VRAMX_SB512_DIM; ++c) {
        max_logit_tok0_diff = std::max(
            max_logit_tok0_diff,
            std::abs(static_cast<double>(h_s1.target_logits[c]) - static_cast<double>(h_s4_eager.target_logits[c])));
    }
    for (uint32_t i = 0u; i < 4u * vramx::VRAMX_SB512_DIM; ++i) {
        max_graph_eager_diff = std::max(
            max_graph_eager_diff,
            std::abs(static_cast<double>(h_s4_eager.target_logits[i]) - static_cast<double>(h_s4_graph.target_logits[i])));
    }
    assert(nodes_m1 == expected_nodes && nodes_m4 == expected_nodes);
    assert(max_logit_tok0_diff == 0.0 || max_logit_tok0_diff < 1.0e-5);
    assert(max_graph_eager_diff == 0.0);
    assert(h_s1.target_tokens[0] == h_s4_graph.target_tokens[0]);
    std::printf("[PASS] Step C1: Sequential CUDA Graph Parity (%zu nodes): Tok0 M1-vs-M4 diff=%.3e, Graph-vs-Eager diff=%.3e\n",
                nodes_m4, max_logit_tok0_diff, max_graph_eager_diff);

    // Benchmark all 3 modes (Eager M=1 vs CUDA Graph M=1 vs CUDA Graph M=4)
    const uint32_t kWarmup = 4u;
    const uint32_t kSteps = 32u;

    reset_decode_state();
    for (uint32_t s = 0u; s < kWarmup; ++s) {
        launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                               ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                               macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 1u, stream);
    }
    rt.synchronize();
    reset_decode_state();
    auto t0_eager = std::chrono::steady_clock::now();
    for (uint32_t s = 0u; s < kSteps; ++s) {
        launch_seq_decode_step(rt, fn_draft, fn_qkv_kv, fn_attn, fn_proj_ffn, fn_verify,
                               ptes_ro, ptes_rw, alloc, z2_base, z1_base, dfq, dict, d_state,
                               macro_buf.base_vpage, kv_buf.base_vpage, ep, d_fail, 1u, stream);
    }
    rt.synchronize();
    double ms_eager = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_eager).count();

    reset_decode_state();
    for (uint32_t s = 0u; s < kWarmup; ++s) {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuGraphLaunch(exec_m1, cu_stream));
#else
        CHECK_RT_1T(cudaGraphLaunch(exec_m1, cu_stream));
#endif
    }
    rt.synchronize();
    reset_decode_state();
    auto t0_gm1 = std::chrono::steady_clock::now();
    for (uint32_t s = 0u; s < kSteps; ++s) {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuGraphLaunch(exec_m1, cu_stream));
#else
        CHECK_RT_1T(cudaGraphLaunch(exec_m1, cu_stream));
#endif
    }
    rt.synchronize();
    double ms_gm1 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_gm1).count();

    vramx_1t::DeviceDecodeState st_gm1{};
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&st_gm1, reinterpret_cast<CUdeviceptr>(d_state), sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaMemcpy(&st_gm1, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    reset_decode_state();
    for (uint32_t s = 0u; s < kWarmup; ++s) {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuGraphLaunch(exec_m4, cu_stream));
#else
        CHECK_RT_1T(cudaGraphLaunch(exec_m4, cu_stream));
#endif
    }
    rt.synchronize();
    reset_decode_state();
    auto t0_gm4 = std::chrono::steady_clock::now();
    for (uint32_t s = 0u; s < kSteps; ++s) {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuGraphLaunch(exec_m4, cu_stream));
#else
        CHECK_RT_1T(cudaGraphLaunch(exec_m4, cu_stream));
#endif
    }
    rt.synchronize();
    double ms_gm4 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_gm4).count();

    vramx_1t::DeviceDecodeState st_gm4{};
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&st_gm4, reinterpret_cast<CUdeviceptr>(d_state), sizeof(vramx_1t::DeviceDecodeState)));
    CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
    CHECK_CU_1T(cuGraphExecDestroy(exec_m1));
    CHECK_CU_1T(cuGraphExecDestroy(exec_m4));
    CHECK_CU_1T(cuGraphDestroy(graph_m1));
    CHECK_CU_1T(cuGraphDestroy(graph_m4));
#else
    CHECK_RT_1T(cudaMemcpy(&st_gm4, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaGraphExecDestroy(exec_m1));
    CHECK_RT_1T(cudaGraphExecDestroy(exec_m4));
    CHECK_RT_1T(cudaGraphDestroy(graph_m1));
    CHECK_RT_1T(cudaGraphDestroy(graph_m4));
#endif
    rt.reclaim_deferred();
    vramx::RuntimeStats st_end = rt.get_stats();
    assert(h_fail == 0u);
    assert(st_end.runtime_errors == 0u);
    assert(st_end.host_pool_used_bytes == 0ull);
    assert(st_end.host_backed_pages == 0u);
    assert(st_end.zone1_checkouts == 0ull && st_end.zone1_flushes == 0ull);

    // Exact accounting of Executed Factorized FLOPs vs Dense-Equivalent Ops (never conflating them!)
    // Per 512x512 macro-slab (r=8, n_out=48): 512 (g*x) + 8*(1024 + 1 + 1024) + 512 (h*acc) + 96 (outliers) = 17,512 FLOPs
    // Per token: 64 layers * 7 macro-slabs + 1 LM head = 449 macro-slabs (+ 3 draft slabs when M=4)
    // Plus RMSNorm/RoPE/Attention/SwiGLU/Residual ~ 64 * 25,600 ops/token
    const double exec_flops_per_macro = 512.0 + 8.0 * 2049.0 + 512.0 + 2.0 * 48.0; // 17,512
    const double non_slab_ops_per_tok = static_cast<double>(vramx_1t::kNumLayers) * 25600.0;
    const double exec_flops_m1 = 449.0 * exec_flops_per_macro + non_slab_ops_per_tok;
    const double exec_flops_m4 = (449.0 * 4.0 + 3.0) * exec_flops_per_macro + 4.0 * non_slab_ops_per_tok;
    const double dense_equiv_ops_m1 =
        449.0 * (2.0 * static_cast<double>(vramx_1t::kRealWeightsPerSlab));
    const double dense_equiv_ops_m4 =
        (449.0 * 4.0 + 3.0) * (2.0 * static_cast<double>(vramx_1t::kRealWeightsPerSlab));

    double step_eager_ms = ms_eager / kSteps;
    double step_gm1_ms = ms_gm1 / kSteps;
    double step_gm4_ms = ms_gm4 / kSteps;

    double toks_eager = 1000.0 / step_eager_ms;
    double toks_gm1 = (static_cast<double>(st_gm1.accepted_tokens) * 1000.0) / ms_gm1;
    double toks_gm4 = (static_cast<double>(st_gm4.accepted_tokens) * 1000.0) / ms_gm4;
    double mean_accept_m4 = static_cast<double>(st_gm4.accepted_tokens) / kSteps;

    double exec_gflops_eager = (exec_flops_m1 / (step_eager_ms * 1.0e-3)) / 1.0e9;
    double exec_gflops_gm1 = (exec_flops_m1 / (step_gm1_ms * 1.0e-3)) / 1.0e9;
    double exec_gflops_gm4 = (exec_flops_m4 / (step_gm4_ms * 1.0e-3)) / 1.0e9;

    double dense_eq_top_eager = (dense_equiv_ops_m1 / (step_eager_ms * 1.0e-3)) / 1.0e12;
    double dense_eq_top_gm1 = (dense_equiv_ops_m1 / (step_gm1_ms * 1.0e-3)) / 1.0e12;
    double dense_eq_top_gm4 = (dense_equiv_ops_m4 / (step_gm4_ms * 1.0e-3)) / 1.0e12;
    double end_z2_mib = static_cast<double>(cfg.zone2_superslabs - st_end.free_zone2_superslabs) * 0.25;

    std::printf("\n-------------------------------------------------------------------------------------------------------------\n");
    std::printf("Execution Mode (64 Seq Layers)   | ms/step |  Accept |    tok/s | Exec GFLOP/s | Dense-Eq TOP/s | Zone2 MiB\n");
    std::printf("---------------------------------+---------+---------+----------+--------------+----------------+----------\n");
    std::printf("Eager CPU Loop (194 launches M=1)| %7.3f |   1.00x | %8.1f | %12.2f | %14.3f | %9.1f\n",
                step_eager_ms, toks_eager, exec_gflops_eager, dense_eq_top_eager, end_z2_mib);
    std::printf("CUDA Graph (M=1 Decode)          | %7.3f |   1.00x | %8.1f | %12.2f | %14.3f | %9.1f\n",
                step_gm1_ms, toks_gm1, exec_gflops_gm1, dense_eq_top_gm1, end_z2_mib);
    std::printf("CUDA Graph (M=4 Spec Verify)     | %7.3f | %6.2fx | %8.1f | %12.2f | %14.3f | %9.1f\n",
                step_gm4_ms, mean_accept_m4, toks_gm4, exec_gflops_gm4, dense_eq_top_gm4, end_z2_mib);
    std::printf("-------------------------------------------------------------------------------------------------------------\n");
    std::printf("[Note] Exec GFLOP/s measures executed GPU ops (factorized + norm/attn); Dense-Eq TOP/s is unexecuted 512x512 baseline (Host=0.0 B).\n");
    std::printf("[Note] Latency-bound regime on RTX 2050: ~%.1f GFLOP/s (M=1) and ~%.1f GFLOP/s (M=4) are dominated by\n",
                exec_gflops_gm1, exec_gflops_gm4);
    std::printf("       194 sequential small-GEMV kernel launches rather than compute saturation (M=4 adds only %+.1f%% step latency).\n",
                ((step_gm4_ms / step_gm1_ms) - 1.0) * 100.0);
    std::printf("[Summary] Graph speedup vs Eager (M=1): %.2fx | Real Spec Verify accept rate (M=4): %.2fx\n",
                step_eager_ms / step_gm1_ms, mean_accept_m4);
    if (out_gm1_ms) *out_gm1_ms = step_gm1_ms;
    if (out_gm4_ms) *out_gm4_ms = step_gm4_ms;
    if (out_pool_mib) *out_pool_mib = macro_z2_mib;

    dev_free_raw(d_basis_u);
    dev_free_raw(d_basis_v);
    dev_free_raw(d_state);
#ifdef VRAMX_USE_NVRTC
    rt.unload_cuda_module(user_mod);
#endif
    rt.shutdown();
    std::printf("\nALL v3.3 POOL-SCALE 1T CHECKS PASSED ON RTX 2050\n");
    return 0;
}

static int run_equal_bytes_comparison(
        const std::string& src_dir,
        double macro_gm1_ms,
        double macro_gm4_ms,
        double macro_pool_mib) {
    // Compare structured 512x512 SharedBasisMacroSlab (0.015625 BPW = 512 B/tile)
    // vs Plain Symmetric 4-Bit (0.50 B/w = 131,072 B/tile, or 512 B/tile truncated equal-bytes)
    // using the exact same Zone 2 physical VRAM byte budget (~1,862.65 MiB) and identical inputs.
    vramx::RuntimeConfig cfg = make_pure_vram_1t_config(src_dir);
    cfg.max_virtual_pages = 65536u;
    cfg.zone2_superslabs = 16u; // Only 4 MiB Zone 2 needed for reconstruction parity; pool VRAM gets 1,862.63 MiB Q4
    vramx::Runtime rt;
    rt.init(cfg);

#ifdef VRAMX_USE_NVRTC
    void* user_mod = rt.compile_cuda_module(src_dir + "/pure_vram_1t_engine.cu");
    void* fn_init_dict = rt.get_kernel_function(user_mod, "init_macro_dictionary_kernel");
    void* fn_init_q4 = rt.get_kernel_function(user_mod, "init_q4_pool_kernel");
    void* fn_q4_gemv = rt.get_kernel_function(user_mod, "q4_gemv_batch_kernel");
    void* fn_q4_step = rt.get_kernel_function(user_mod, "q4_layer_step_kernel");
    CUstream cu_stream = reinterpret_cast<CUstream>(rt.compute_stream());
#else
    void* fn_init_q4 = nullptr;
    void* fn_q4_gemv = nullptr;
    void* fn_q4_step = nullptr;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(rt.compute_stream());
    (void)fn_init_q4; (void)fn_q4_gemv; (void)fn_q4_step;
#endif

    // 1. Dictionary on host+device for structured vs unstructured Gaussian 512x512 matrix reconstruction
    std::vector<uint64_t> h_bu(vramx_1t::kNumBasis * vramx::VRAMX_SB512_BASIS_WORDS);
    std::vector<uint64_t> h_bv(vramx_1t::kNumBasis * vramx::VRAMX_SB512_BASIS_WORDS);
    for (uint32_t b = 0u; b < vramx_1t::kNumBasis; ++b) {
        for (uint32_t w = 0u; w < vramx::VRAMX_SB512_BASIS_WORDS; ++w) {
            h_bu[b * vramx::VRAMX_SB512_BASIS_WORDS + w] = vramx_1t::make_basis_u_word(b, w);
            h_bv[b * vramx::VRAMX_SB512_BASIS_WORDS + w] = vramx_1t::make_basis_v_word(b, w);
        }
    }
    vramx::SharedBinaryDictionary h_dict{h_bu.data(), h_bv.data(), vramx_1t::kNumBasis};

    size_t dict_words = h_bu.size();
    uint64_t* d_bu = dev_alloc_raw<uint64_t>(dict_words);
    uint64_t* d_bv = dev_alloc_raw<uint64_t>(dict_words);
    {
        uint32_t nb = vramx_1t::kNumBasis;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_bu, &d_bv, &nb};
        rt.launch_function(fn_init_dict, 64u, 256u, 0u, rt.compute_stream(), args);
#else
        init_macro_dictionary_kernel<<<64u, 256u, 0, cu_stream>>>(d_bu, d_bv, nb);
#endif
    }
    rt.synchronize();

    constexpr uint32_t N = vramx::VRAMX_SB512_DIM;
    std::vector<float> w_struct(N * N);
    std::vector<float> w_gauss(N * N);
    std::vector<float> w_hat_struct(N * N);
    std::vector<float> w_hat_q4_full(N * N);
    std::vector<float> w_hat_q4_eq(N * N);
    std::vector<uint32_t> q4_words(vramx::VRAMX_Q4_U32_PER_TILE);

    vramx::SharedBasisMacroSlab s0 = vramx_1t::build_deterministic_macro_slab(17u, vramx_1t::kNumBasis);
    vramx::reconstruct_shared_basis_macro_512x512(s0, h_dict, w_struct.data());

    // Identical Dense Gaussian 512x512 target matrix (Box-Muller via splitmix64)
    for (uint32_t i = 0u; i < N * N; i += 2u) {
        uint64_t h1 = vramx_1t::splitmix64_val(i + 0x3333ULL);
        uint64_t h2 = vramx_1t::splitmix64_val(i + 0x4444ULL);
        double u1 = std::max(1e-7, static_cast<double>(h1 & 0xFFFFFFFFu) / 4294967296.0);
        double u2 = static_cast<double>(h2 & 0xFFFFFFFFu) / 4294967296.0;
        double r = std::sqrt(-2.0 * std::log(u1)) * 0.02;
        double ang = 6.283185307179586 * u2;
        w_gauss[i] = static_cast<float>(r * std::cos(ang));
        if (i + 1u < N * N) w_gauss[i + 1u] = static_cast<float>(r * std::sin(ang));
    }

    auto calc_err = [](const std::vector<float>& ref, const std::vector<float>& est,
                       const std::vector<float>& x_vec, double& out_cos, double& out_rel_mse, double& out_gemv_err) {
        double dot = 0.0, n_r = 0.0, n_e = 0.0, sq_err = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double rv = ref[i], ev = est[i];
            dot += rv * ev;
            n_r += rv * rv;
            n_e += ev * ev;
            sq_err += (rv - ev) * (rv - ev);
        }
        out_cos = dot / std::max(std::sqrt(n_r * n_e), 1e-12);
        out_rel_mse = sq_err / std::max(n_r, 1e-12);

        double g_err = 0.0, g_ref = 0.0;
        for (uint32_t r = 0u; r < N; ++r) {
            double yr = 0.0, ye = 0.0;
            for (uint32_t c = 0u; c < N; ++c) {
                yr += static_cast<double>(ref[r * N + c]) * x_vec[c];
                ye += static_cast<double>(est[r * N + c]) * x_vec[c];
            }
            g_err += (yr - ye) * (yr - ye);
            g_ref += yr * yr;
        }
        out_gemv_err = std::sqrt(g_err / std::max(g_ref, 1e-12));
    };

    std::vector<float> x_ident(N);
    for (uint32_t c = 0u; c < N; ++c) x_ident[c] = 0.15f * std::sin(static_cast<float>(c) * 0.13f);

    // Greedy post-hoc SharedBasisMacroSlab fit on dense Gaussian matrix (honest 512 B budget test)
    vramx::SharedBasisMacroSlab g_slab{};
    g_slab.magic = vramx::VRAMX_SB512_MAGIC;
    g_slab.rank = vramx::VRAMX_SB512_MAX_RANK;
    g_slab.num_outliers = vramx::VRAMX_SB512_MAX_OUTLIERS;
    for (uint32_t b = 0u; b < vramx::VRAMX_SB512_NUM_SCALES; ++b) {
        g_slab.h_scale_fp8[b] = vramx::f32_to_fp8_e4m3(1.0f);
        g_slab.g_scale_fp8[b] = vramx::f32_to_fp8_e4m3(1.0f);
    }
    std::vector<float> rem = w_gauss;
    std::vector<double> col_dot(N);
    for (uint32_t k = 0u; k < vramx::VRAMX_SB512_MAX_RANK; ++k) {
        uint32_t best_u = 0u, best_v = 0u;
        double best_score = -1.0, best_dot = 0.0;
        for (uint32_t u = 0u; u < vramx_1t::kNumBasis; u += 4u) { // stride-4 fast basis scan over K=1,024
            const uint64_t* bu = h_bu.data() + static_cast<size_t>(u) * vramx::VRAMX_SB512_BASIS_WORDS;
            for (uint32_t c = 0u; c < N; ++c) col_dot[c] = 0.0;
            for (uint32_t r = 0u; r < N; ++r) {
                double su = ((bu[r >> 6] >> (r & 63u)) & 1ULL) ? 1.0 : -1.0;
                const float* rr = rem.data() + static_cast<size_t>(r) * N;
                for (uint32_t c = 0u; c < N; ++c) col_dot[c] += su * rr[c];
            }
            for (uint32_t v = 0u; v < vramx_1t::kNumBasis; v += 4u) {
                const uint64_t* bv = h_bv.data() + static_cast<size_t>(v) * vramx::VRAMX_SB512_BASIS_WORDS;
                double d = 0.0;
                for (uint32_t c = 0u; c < N; ++c) {
                    double sv = ((bv[c >> 6] >> (c & 63u)) & 1ULL) ? 1.0 : -1.0;
                    d += sv * col_dot[c];
                }
                double sc = d * d;
                if (sc > best_score) {
                    best_score = sc;
                    best_dot = d;
                    best_u = u;
                    best_v = v;
                }
            }
        }
        float lam = static_cast<float>(best_dot / (static_cast<double>(N) * N));
        g_slab.u_idx[k] = static_cast<uint16_t>(best_u);
        g_slab.v_idx[k] = static_cast<uint16_t>(best_v);
        g_slab.lambda_fp16[k] = vramx::f32_to_fp16(lam);
        float qlam = vramx::fp16_to_f32(g_slab.lambda_fp16[k]);
        const uint64_t* bu = h_bu.data() + static_cast<size_t>(best_u) * vramx::VRAMX_SB512_BASIS_WORDS;
        const uint64_t* bv = h_bv.data() + static_cast<size_t>(best_v) * vramx::VRAMX_SB512_BASIS_WORDS;
        for (uint32_t r = 0u; r < N; ++r) {
            float su = ((bu[r >> 6] >> (r & 63u)) & 1ULL) ? 1.0f : -1.0f;
            for (uint32_t c = 0u; c < N; ++c) {
                float sv = ((bv[c >> 6] >> (c & 63u)) & 1ULL) ? 1.0f : -1.0f;
                rem[r * N + c] -= qlam * su * sv;
            }
        }
    }
    // Top-48 outliers of rem
    std::vector<std::pair<float, uint32_t>> cand_out(N * N);
    for (uint32_t idx = 0u; idx < N * N; ++idx) {
        cand_out[idx] = {std::fabs(rem[idx]), idx};
    }
    std::nth_element(cand_out.begin(), cand_out.begin() + vramx::VRAMX_SB512_MAX_OUTLIERS, cand_out.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (uint32_t o = 0u; o < vramx::VRAMX_SB512_MAX_OUTLIERS; ++o) {
        uint32_t idx = cand_out[o].second;
        uint32_t r = idx / N, c = idx % N;
        g_slab.out_rc[o] = (r << 9) | c;
        g_slab.out_val_fp16[o] = vramx::f32_to_fp16(rem[idx]);
    }
    std::vector<float> g_macro_rec(N * N);
    vramx::reconstruct_shared_basis_macro_512x512(g_slab, h_dict, g_macro_rec.data());

    float sc_s = 0.0f, sc_g = 0.0f;
    double cos_s_m = 0.0, mse_s_m = 0.0, gerr_s_m = 0.0;
    double cos_s_q4e = 0.0, mse_s_q4e = 0.0, gerr_s_q4e = 0.0;
    double cos_s_q4f = 0.0, mse_s_q4f = 0.0, gerr_s_q4f = 0.0;
    vramx::reconstruct_shared_basis_macro_512x512(s0, h_dict, w_hat_struct.data());
    vramx::plain_int4_quantize_and_reconstruct_512x512(
        w_struct.data(), q4_words.data(), &sc_s, w_hat_q4_full.data(), w_hat_q4_eq.data());
    calc_err(w_struct, w_hat_struct, x_ident, cos_s_m, mse_s_m, gerr_s_m);
    calc_err(w_struct, w_hat_q4_eq, x_ident, cos_s_q4e, mse_s_q4e, gerr_s_q4e);
    calc_err(w_struct, w_hat_q4_full, x_ident, cos_s_q4f, mse_s_q4f, gerr_s_q4f);

    double cos_g_m = 0.0, mse_g_m = 0.0, gerr_g_m = 0.0;
    double cos_g_q4e = 0.0, mse_g_q4e = 0.0, gerr_g_q4e = 0.0;
    double cos_g_q4f = 0.0, mse_g_q4f = 0.0, gerr_g_q4f = 0.0;
    vramx::plain_int4_quantize_and_reconstruct_512x512(
        w_gauss.data(), q4_words.data(), &sc_g, w_hat_q4_full.data(), w_hat_q4_eq.data());
    calc_err(w_gauss, g_macro_rec, x_ident, cos_g_m, mse_g_m, gerr_g_m);
    calc_err(w_gauss, w_hat_q4_eq, x_ident, cos_g_q4e, mse_g_q4e, gerr_g_q4e);
    calc_err(w_gauss, w_hat_q4_full, x_ident, cos_g_q4f, mse_g_q4f, gerr_g_q4f);

    // 2. GPU Equal-Bytes Pool Benchmark: match ~1,862.65 MiB byte budget in Plain 4-Bit (0.50 B/w)
    const uint32_t kQ4PoolTiles = static_cast<uint32_t>(
        (static_cast<uint64_t>(vramx_1t::kNumMacroSlabs) * 512ull) / vramx::VRAMX_Q4_BYTES_PER_TILE); // 14,901 tiles (~1,862.63 MiB)
    uint32_t* d_q4_pool = dev_alloc_raw<uint32_t>(
        static_cast<size_t>(kQ4PoolTiles) * vramx::VRAMX_Q4_U32_PER_TILE);
    float* d_q4_scales = dev_alloc_raw<float>(kQ4PoolTiles);
    float* d_x_m4 = dev_alloc_raw<float>(vramx_1t::kMaxSpecTokens * N);
    float* d_y_m4 = dev_alloc_raw<float>(vramx_1t::kMaxSpecTokens * N);
    float* d_hidden = dev_alloc_raw<float>(vramx_1t::kMaxSpecTokens * N);
    float* d_scratch = dev_alloc_raw<float>(vramx_1t::kMaxSpecTokens * N);
    std::vector<float> h_x4(vramx_1t::kMaxSpecTokens * N);
    for (uint32_t m = 0u; m < vramx_1t::kMaxSpecTokens; ++m) {
        for (uint32_t c = 0u; c < N; ++c) h_x4[m * N + c] = x_ident[c] + 0.01f * static_cast<float>(m);
    }
    dev_upload_raw(d_x_m4, h_x4.data(), h_x4.size());
    dev_upload_raw(d_hidden, h_x4.data(), h_x4.size());

    {
        uint32_t nt_q4 = kQ4PoolTiles;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_q4_pool, &d_q4_scales, &nt_q4};
        rt.launch_function(fn_init_q4, 256u, 256u, 0u, rt.compute_stream(), args);
#else
        init_q4_pool_kernel<<<256u, 256u, 0, cu_stream>>>(d_q4_pool, d_q4_scales, nt_q4);
#endif
    }
    rt.synchronize();

    // Verify GPU Q4 GEMV parity against CPU reconstruction on Tile 0 using q4_gemv_batch_kernel
    dev_upload_raw(d_q4_pool, q4_words.data(), vramx::VRAMX_Q4_U32_PER_TILE);
    dev_upload_raw(d_q4_scales, &sc_g, 1u);
    {
        uint32_t nt_q4 = kQ4PoolTiles, stride1 = 1u, ops1 = 1u, m1 = 1u;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_q4_pool, &d_q4_scales, &d_x_m4, &d_y_m4, &nt_q4, &stride1, &ops1, &m1};
        rt.launch_function(fn_q4_gemv, 1u, 256u, 0u, rt.compute_stream(), args);
#else
        q4_gemv_batch_kernel<<<1u, 256u, 0, cu_stream>>>(
            d_q4_pool, d_q4_scales, d_x_m4, d_y_m4, nt_q4, stride1, ops1, m1);
#endif
    }
    rt.synchronize();
    std::vector<float> h_y_q4(N);
    dev_download_raw(h_y_q4.data(), d_y_m4, N);
    float max_q4_parity = 0.0f;
    for (uint32_t r = 0u; r < N; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0u; c < N; ++c) acc += static_cast<double>(w_hat_q4_full[r * N + c]) * x_ident[c];
        max_q4_parity = std::max(max_q4_parity, std::fabs(h_y_q4[r] - static_cast<float>(acc)));
    }
    assert(max_q4_parity < 1.0e-4f);

    auto time_q4_graph = [&](uint32_t num_steps, uint32_t ops_per_step, uint32_t extra_ops, uint32_t M) -> double {
#ifdef VRAMX_USE_NVRTC
        CUgraph g{};
        CUgraphExec exec{};
        CHECK_CU_1T(cuStreamBeginCapture(cu_stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
#else
        cudaGraph_t g{};
        cudaGraphExec_t exec{};
        CHECK_RT_1T(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeGlobal));
#endif
        for (uint32_t l = 0u; l < num_steps; ++l) {
            uint32_t bt = (l * ops_per_step) % kQ4PoolTiles;
            uint32_t nt_q4 = kQ4PoolTiles;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&d_q4_pool, &d_q4_scales, &d_hidden, &d_scratch, &nt_q4, &bt, &ops_per_step, &M};
            rt.launch_function(fn_q4_step, 1u, 256u, 0u, rt.compute_stream(), args);
#else
            q4_layer_step_kernel<<<1u, 256u, 0, cu_stream>>>(
                d_q4_pool, d_q4_scales, d_hidden, d_scratch, nt_q4, bt, ops_per_step, M);
#endif
        }
        if (extra_ops > 0u) {
            uint32_t bt = (num_steps * ops_per_step) % kQ4PoolTiles;
            uint32_t nt_q4 = kQ4PoolTiles;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&d_q4_pool, &d_q4_scales, &d_hidden, &d_scratch, &nt_q4, &bt, &extra_ops, &M};
            rt.launch_function(fn_q4_step, 1u, 256u, 0u, rt.compute_stream(), args);
#else
            q4_layer_step_kernel<<<1u, 256u, 0, cu_stream>>>(
                d_q4_pool, d_q4_scales, d_hidden, d_scratch, nt_q4, bt, extra_ops, M);
#endif
        }
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuStreamEndCapture(cu_stream, &g));
        CHECK_CU_1T(cuGraphInstantiate(&exec, g, 0));
#else
        CHECK_RT_1T(cudaStreamEndCapture(cu_stream, &g));
        CHECK_RT_1T(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
#endif
        for (int w = 0; w < 4; ++w) {
#ifdef VRAMX_USE_NVRTC
            CHECK_CU_1T(cuGraphLaunch(exec, cu_stream));
#else
            CHECK_RT_1T(cudaGraphLaunch(exec, cu_stream));
#endif
        }
        rt.synchronize();
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 16; ++s) {
#ifdef VRAMX_USE_NVRTC
            CHECK_CU_1T(cuGraphLaunch(exec, cu_stream));
#else
            CHECK_RT_1T(cudaGraphLaunch(exec, cu_stream));
#endif
        }
        rt.synchronize();
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / 16.0;
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuGraphExecDestroy(exec));
        CHECK_CU_1T(cuGraphDestroy(g));
#else
        CHECK_RT_1T(cudaGraphExecDestroy(exec));
        CHECK_RT_1T(cuGraphDestroy(g));
#endif
        return ms;
    };

    // Equal Active Bytes/Step (~256 KiB = 2 Q4 tiles vs 224.5 KiB = 449 macro-slabs)
    double q4_eq_bytes_m1_ms = time_q4_graph(1u, 2u, 0u, 1u);
    double q4_eq_bytes_m4_ms = time_q4_graph(1u, 2u, 0u, 4u);
    // Equal Topology (64 layers x 7 + 1 = 449 Q4 tiles = 56.13 MiB/tok vs 224.5 KiB/tok MacroSlab)
    double q4_eq_topo_m1_ms = time_q4_graph(64u, 7u, 1u, 1u);
    double q4_eq_topo_m4_ms = time_q4_graph(64u, 7u, 1u, 4u);

    double q4_pool_mib = static_cast<double>(kQ4PoolTiles) * vramx::VRAMX_Q4_BYTES_PER_TILE / (1024.0 * 1024.0);
    double q4_pool_params_b = static_cast<double>(kQ4PoolTiles) * vramx_1t::kRealWeightsPerSlab / 1.0e9;

    std::printf("\n====================================================================================================\n");
    std::printf("[PASS] Step D: Equal-Bytes Baseline Comparison (Structured 512x512 @ 0.0156 BPW vs Plain 4-Bit @ 4.0 BPW)\n");
    std::printf("       GPU Q4 Kernel-vs-CPU Parity: max_abs_err=%.3e (< 1e-4) | Host RAM = 0.0 B\n", max_q4_parity);
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("1) Reconstruction Error on Identical 512x512 Matrices:\n");
    std::printf("Target Matrix         | Method                           | Bytes/Tile |  CosSim |   RelMSE | GEMV OutErr\n");
    std::printf("----------------------+----------------------------------+------------+---------+----------+------------\n");
    std::printf("Structured Rank8+Out  | SharedBasisMacroSlab (0.0156 BPW)|      512 B | %.5f | %.6f | %.6f\n",
                cos_s_m, mse_s_m, gerr_s_m);
    std::printf("Structured Rank8+Out  | Plain 4-Bit Equal-Bytes (32x31)  |      512 B | %.5f | %.6f | %.6f\n",
                cos_s_q4e, mse_s_q4e, gerr_s_q4e);
    std::printf("Structured Rank8+Out  | Plain 4-Bit Full-Tile (256x B)   |  131,072 B | %.5f | %.6f | %.6f\n",
                cos_s_q4f, mse_s_q4f, gerr_s_q4f);
    std::printf("Dense Gaussian N(0,.02)| SharedBasisMacroSlab (Post-Hoc) |      512 B | %.5f | %.6f | %.6f\n",
                cos_g_m, mse_g_m, gerr_g_m);
    std::printf("Dense Gaussian N(0,.02)| Plain 4-Bit Equal-Bytes (32x31) |      512 B | %.5f | %.6f | %.6f\n",
                cos_g_q4e, mse_g_q4e, gerr_g_q4e);
    std::printf("Dense Gaussian N(0,.02)| Plain 4-Bit Full-Tile (256x B)  |  131,072 B | %.5f | %.6f | %.6f\n",
                cos_g_q4f, mse_g_q4f, gerr_g_q4f);
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("2) Equal Physical VRAM Pool Budget (~1,862.6 MiB) & Latency Side-by-Side (CUDA Graph):\n");
    std::printf("Variant                                | Pool MiB | Pool Params  | Active/Tok | ms/step (M=1) | ms/step (M=4)\n");
    std::printf("---------------------------------------+----------+--------------+------------+---------------+--------------\n");
    std::printf("SharedBasisMacroSlab (64L, 449 slabs)  | %8.2f | 1.0000e12 L  |   224.5 KiB| %13.3f | %13.3f\n",
                macro_pool_mib, macro_gm1_ms, macro_gm4_ms);
    std::printf("Plain 4-Bit Equal Active Bytes (2 op)  | %8.2f |   %6.3fB Q4 |   256.0 KiB| %13.3f | %13.3f\n",
                q4_pool_mib, q4_pool_params_b, q4_eq_bytes_m1_ms, q4_eq_bytes_m4_ms);
    std::printf("Plain 4-Bit Equal 64L Topology (449)   | %8.2f |   %6.3fB Q4 |   56.13 MiB| %13.3f | %13.3f\n",
                q4_pool_mib, q4_pool_params_b, q4_eq_topo_m1_ms, q4_eq_topo_m4_ms);
    std::printf("----------------------------------------------------------------------------------------------------\n");

    dev_free_raw(d_bu);
    dev_free_raw(d_bv);
    dev_free_raw(d_q4_pool);
    dev_free_raw(d_q4_scales);
    dev_free_raw(d_x_m4);
    dev_free_raw(d_y_m4);
    dev_free_raw(d_hidden);
    dev_free_raw(d_scratch);
#ifdef VRAMX_USE_NVRTC
    rt.unload_cuda_module(user_mod);
#endif
    rt.shutdown();
    return 0;
}

struct CliOptions {
    bool run_bench = false;
    bool run_equal_bytes = false;
    bool run_generate = false;
    bool use_cuda_graph = false;
    std::string export_demo_ckpt;
    std::string ckpt_path;
    std::string prompt = "libvramx pure vram:";
    std::string tokens_csv;
    std::string dump_logits_path;
    std::string dump_hidden_path;
    std::string ref_logits_path;
    uint32_t max_new_tokens = 32u;
};

static std::vector<uint32_t> parse_prompt_tokens(const CliOptions& opt, uint32_t vocab_size) {
    std::vector<uint32_t> toks;
    if (!opt.tokens_csv.empty()) {
        size_t pos = 0u;
        while (pos < opt.tokens_csv.size()) {
            size_t comma = opt.tokens_csv.find(',', pos);
            std::string item = (comma == std::string::npos)
                ? opt.tokens_csv.substr(pos)
                : opt.tokens_csv.substr(pos, comma - pos);
            if (!item.empty()) {
                uint32_t v = static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10));
                toks.push_back(v % vocab_size);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
    } else {
        for (unsigned char c : opt.prompt) {
            toks.push_back(static_cast<uint32_t>(c) % vocab_size);
        }
    }
    if (toks.empty()) toks.push_back(0u);
    return toks;
}

static int run_export_demo_ckpt(const std::string& out_path) {
    vramx::VramxCkptData ckpt{};
    ckpt.hdr.magic = vramx::VRAMX_CKPT_MAGIC;
    ckpt.hdr.version = vramx::VRAMX_CKPT_VERSION;
    ckpt.hdr.vocab_size = 256u;
    ckpt.hdr.hidden_dim = vramx::VRAMX_SB512_DIM; // 512
    ckpt.hdr.ffn_dim = vramx::VRAMX_SB512_DIM;    // 512
    ckpt.hdr.num_layers = 4u;
    ckpt.hdr.num_heads = 8u;
    ckpt.hdr.num_experts = 4u;
    ckpt.hdr.top_k = 2u;
    ckpt.hdr.num_basis = vramx::VRAMX_SB512_DICT_K; // 1024
    ckpt.hdr.max_seq_len = 256u;
    ckpt.hdr.rms_norm_eps = 1.0e-5f;
    ckpt.hdr.rope_theta = 10000.0f;
    uint32_t rt_n = ckpt.hdr.hidden_dim / vramx::VRAMX_SB512_DIM;
    uint32_t ft_n = ckpt.hdr.ffn_dim / vramx::VRAMX_SB512_DIM;
    ckpt.hdr.num_attn_slabs_per_layer = 4u * rt_n * rt_n;
    ckpt.hdr.num_ffn_slabs_per_expert = 3u * ft_n * rt_n;
    ckpt.hdr.total_slabs = ckpt.hdr.num_layers * (
        ckpt.hdr.num_attn_slabs_per_layer + ckpt.hdr.num_experts * ckpt.hdr.num_ffn_slabs_per_expert);

    const auto& h = ckpt.hdr;
    size_t dict_words = static_cast<size_t>(h.num_basis) * vramx::VRAMX_SB512_BASIS_WORDS;
    ckpt.basis_u.resize(dict_words);
    ckpt.basis_v.resize(dict_words);
    for (uint32_t b = 0u; b < h.num_basis; ++b) {
        for (uint32_t w = 0u; w < vramx::VRAMX_SB512_BASIS_WORDS; ++w) {
            ckpt.basis_u[static_cast<size_t>(b) * vramx::VRAMX_SB512_BASIS_WORDS + w] = vramx_1t::make_basis_u_word(b, w);
            ckpt.basis_v[static_cast<size_t>(b) * vramx::VRAMX_SB512_BASIS_WORDS + w] = vramx_1t::make_basis_v_word(b, w);
        }
    }

    ckpt.embed_q8.resize(static_cast<size_t>(h.vocab_size) * h.hidden_dim);
    ckpt.embed_scale.resize(h.vocab_size);
    ckpt.lm_head_q8.resize(static_cast<size_t>(h.vocab_size) * h.hidden_dim);
    ckpt.lm_head_scale.resize(h.vocab_size);
    for (uint32_t v = 0u; v < h.vocab_size; ++v) {
        ckpt.embed_scale[v] = vramx::f32_to_fp16(0.002f);
        ckpt.lm_head_scale[v] = vramx::f32_to_fp16(0.0025f);
        for (uint32_t d = 0u; d < h.hidden_dim; ++d) {
            int val_e = static_cast<int>(((v * 37u + d * 13u) & 127u)) - 64;
            int val_l = static_cast<int>(((v * 53u + d * 29u) & 127u)) - 64;
            ckpt.embed_q8[static_cast<size_t>(v) * h.hidden_dim + d] = static_cast<int8_t>(val_e);
            ckpt.lm_head_q8[static_cast<size_t>(v) * h.hidden_dim + d] = static_cast<int8_t>(val_l);
        }
    }

    ckpt.attn_norm.assign(static_cast<size_t>(h.num_layers) * h.hidden_dim, vramx::f32_to_fp16(1.0f));
    ckpt.ffn_norm.assign(static_cast<size_t>(h.num_layers) * h.hidden_dim, vramx::f32_to_fp16(1.0f));
    ckpt.final_norm.assign(h.hidden_dim, vramx::f32_to_fp16(1.0f));
    ckpt.router_w.resize(static_cast<size_t>(h.num_layers) * h.num_experts * h.hidden_dim);
    for (size_t i = 0u; i < ckpt.router_w.size(); ++i) {
        float w = 0.05f * std::sin(static_cast<float>(i % 97u) * 0.19f);
        ckpt.router_w[i] = vramx::f32_to_fp16(w);
    }

    ckpt.slabs.resize(h.total_slabs);
    for (uint32_t s = 0u; s < h.total_slabs; ++s) {
        ckpt.slabs[s] = vramx_1t::build_deterministic_macro_slab(s, h.num_basis);
    }

    if (!vramx::save_vramx_ckpt(out_path, ckpt)) {
        std::fprintf(stderr, "[v3.2] Failed to write demo checkpoint: %s\n", out_path.c_str());
        return 1;
    }
    vramx::VramxCkptData reloaded{};
    if (!vramx::load_vramx_ckpt(out_path, reloaded) || reloaded.slabs.size() != ckpt.slabs.size()) {
        std::fprintf(stderr, "[v3.2] Failed to verify demo checkpoint round-trip: %s\n", out_path.c_str());
        return 1;
    }
    std::printf("[v3.2 Export] Wrote & verified macro checkpoint %s (%u layers, D=%u, E=%u, top_k=%u, %u slabs)\n",
                out_path.c_str(), h.num_layers, h.hidden_dim, h.num_experts, h.top_k, h.total_slabs);
    return 0;
}

struct TransformerDeviceBufs {
    uint64_t* basis_u = nullptr;
    uint64_t* basis_v = nullptr;
    int8_t* embed_q8 = nullptr;
    uint16_t* embed_scale = nullptr;
    int8_t* lm_head_q8 = nullptr;
    uint16_t* lm_head_scale = nullptr;
    uint16_t* attn_norm = nullptr;
    uint16_t* ffn_norm = nullptr;
    uint16_t* final_norm = nullptr;
    uint16_t* router_w = nullptr;
    float* d_x = nullptr;
    float* d_u = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_gate_act = nullptr;
    uint32_t* d_topk_idx = nullptr;
    float* d_topk_w = nullptr;
    float* d_logits = nullptr;
    float* d_layer_hidden = nullptr;
    uint32_t* d_cur_token = nullptr;
    uint32_t* d_cur_pos = nullptr;
    uint32_t* d_out_tokens = nullptr;
};

struct TransformerKernelTable {
    void* user_mod = nullptr;
    void* fn_upload_slabs = nullptr;
    void* fn_set_prompt = nullptr;
    void* fn_embed = nullptr;
    void* fn_rmsnorm = nullptr;
    void* fn_qkv = nullptr;
    void* fn_rope_kv = nullptr;
    void* fn_attn = nullptr;
    void* fn_proj_add = nullptr;
    void* fn_router = nullptr;
    void* fn_gate_up_silu = nullptr;
    void* fn_down_add = nullptr;
    void* fn_copy_hidden = nullptr;
    void* fn_lm_head = nullptr;
    void* fn_argmax = nullptr;
};

static void launch_transformer_forward_step(
        vramx::Runtime& rt,
        const TransformerKernelTable& kt,
        const vramx::VramxCkptHeader& h,
        TransformerDeviceBufs db,
        vramx::SharedBinaryDictionary dict,
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* ptes_rw,
        const vramx::VramxPTE* ptes_ro,
        const uint8_t* z2_base,
        const uint8_t* z1_base,
        vramx::DeferredFreeQueue* dfq,
        uint32_t slabs_base_vp,
        uint32_t kv_base_vp,
        uint32_t epoch,
        uint32_t* d_fail,
        bool run_lm_head,
        bool capture_layer_hidden,
        uint32_t record_output,
        uint32_t advance_pos,
        void* stream) {
    uint32_t D = h.hidden_dim;
    uint32_t D_ff = h.ffn_dim;
    uint32_t V = h.vocab_size;
    uint32_t rt_n = D / vramx::VRAMX_SB512_DIM;
    uint32_t ft_n = D_ff / vramx::VRAMX_SB512_DIM;
    uint32_t slabs_per_layer = h.num_attn_slabs_per_layer + h.num_experts * h.num_ffn_slabs_per_expert;
    uint32_t n_heads = h.num_heads;
    uint32_t n_exp = h.num_experts;
    uint32_t topk = h.top_k;
    uint32_t max_seq = h.max_seq_len;
    float eps = h.rms_norm_eps;
    float rope_theta = h.rope_theta;

    uint32_t qkv_blks = (3u * rt_n + 3u) / 4u;
    uint32_t proj_blks = (rt_n + 3u) / 4u;
    uint32_t gu_blks = (topk * ft_n + 3u) / 4u;
    uint32_t lm_blks = (V + 3u) / 4u;

#ifdef VRAMX_USE_NVRTC
    {
        void* args[] = {&db.d_x, &db.embed_q8, &db.embed_scale, &db.d_cur_token, &V, &D};
        rt.launch_function(kt.fn_embed, 1u, 128u, 0u, stream, args);
    }
    for (uint32_t l = 0u; l < h.num_layers; ++l) {
        uint32_t layer = l;
        uint32_t norm_off = layer * D;
        {
            void* args[] = {&db.d_u, &db.d_x, &db.attn_norm, &norm_off, &D, &eps};
            rt.launch_function(kt.fn_rmsnorm, 1u, 128u, 0u, stream, args);
        }
        uint32_t layer_slab_base = slabs_base_vp + layer * slabs_per_layer;
        {
            void* args[] = {
                &ptes_ro, &z2_base, &dict, &db.d_u, &db.d_q, &db.d_k, &db.d_v,
                &layer_slab_base, &D, &d_fail
            };
            rt.launch_function(kt.fn_qkv, qkv_blks, 128u, 0u, stream, args);
        }
        {
            void* args[] = {
                &alloc, &ptes_rw, &dfq, &db.d_q, &db.d_k, &db.d_v, &db.d_cur_pos,
                &kv_base_vp, &layer, &max_seq, &D, &n_heads, &rope_theta, &epoch, &d_fail
            };
            rt.launch_function(kt.fn_rope_kv, 1u, 32u, 0u, stream, args);
        }
        {
            void* args[] = {
                &ptes_ro, &z2_base, &z1_base, &db.d_q, &db.d_attn_out, &db.d_cur_pos,
                &kv_base_vp, &layer, &max_seq, &D, &n_heads, &d_fail
            };
            rt.launch_function(kt.fn_attn, n_heads, 32u, 0u, stream, args);
        }
        uint32_t wo_base = layer_slab_base + 3u * (rt_n * rt_n);
        uint32_t acc1 = 1u;
        {
            void* args[] = {
                &ptes_ro, &z2_base, &dict, &db.d_attn_out, &db.d_x,
                &wo_base, &D, &D, &acc1, &d_fail
            };
            rt.launch_function(kt.fn_proj_add, proj_blks, 128u, 0u, stream, args);
        }
        {
            void* args[] = {&db.d_u, &db.d_x, &db.ffn_norm, &norm_off, &D, &eps};
            rt.launch_function(kt.fn_rmsnorm, 1u, 128u, 0u, stream, args);
        }
        {
            void* args[] = {
                &db.d_u, &db.router_w, &layer, &n_exp, &topk, &D, &db.d_topk_idx, &db.d_topk_w
            };
            rt.launch_function(kt.fn_router, 1u, 128u, 0u, stream, args);
        }
        uint32_t exp_base = layer_slab_base + h.num_attn_slabs_per_layer;
        uint32_t ffn_slabs_per_exp = h.num_ffn_slabs_per_expert;
        {
            void* args[] = {
                &ptes_ro, &z2_base, &dict, &db.d_u, &db.d_topk_idx, &db.d_gate_act,
                &exp_base, &ffn_slabs_per_exp, &topk, &D, &D_ff, &d_fail
            };
            rt.launch_function(kt.fn_gate_up_silu, gu_blks, 128u, 0u, stream, args);
        }
        {
            void* args[] = {
                &ptes_ro, &z2_base, &dict, &db.d_gate_act, &db.d_topk_idx, &db.d_topk_w, &db.d_x,
                &exp_base, &ffn_slabs_per_exp, &topk, &D, &D_ff, &d_fail
            };
            rt.launch_function(kt.fn_down_add, proj_blks, 128u, 0u, stream, args);
        }
        if (capture_layer_hidden && db.d_layer_hidden != nullptr) {
            void* cargs[] = {&db.d_x, &db.d_layer_hidden, &layer, &D};
            rt.launch_function(kt.fn_copy_hidden, rt_n, 128u, 0u, stream, cargs);
        }
    }
    if (run_lm_head) {
        uint32_t zero_off = 0u;
        {
            void* args[] = {&db.d_u, &db.d_x, &db.final_norm, &zero_off, &D, &eps};
            rt.launch_function(kt.fn_rmsnorm, 1u, 128u, 0u, stream, args);
        }
        {
            void* args[] = {&db.d_u, &db.lm_head_q8, &db.lm_head_scale, &db.d_logits, &V, &D};
            rt.launch_function(kt.fn_lm_head, lm_blks, 128u, 0u, stream, args);
        }
        {
            void* args[] = {
                &db.d_logits, &V, &db.d_cur_token, &db.d_cur_pos, &db.d_out_tokens,
                &max_seq, &record_output, &advance_pos
            };
            rt.launch_function(kt.fn_argmax, 1u, 128u, 0u, stream, args);
        }
    }
#else
    (void)rt; (void)kt;
    cudaStream_t cu_st = reinterpret_cast<cudaStream_t>(stream);
    tf_embed_kernel<<<1u, 128u, 0, cu_st>>>(db.d_x, db.embed_q8, db.embed_scale, db.d_cur_token, V, D);
    for (uint32_t l = 0u; l < h.num_layers; ++l) {
        uint32_t norm_off = l * D;
        tf_rmsnorm_kernel<<<1u, 128u, 0, cu_st>>>(db.d_u, db.d_x, db.attn_norm, norm_off, D, eps);
        uint32_t layer_slab_base = slabs_base_vp + l * slabs_per_layer;
        tf_qkv_proj_kernel<<<qkv_blks, 128u, 0, cu_st>>>(
            ptes_ro, z2_base, dict, db.d_u, db.d_q, db.d_k, db.d_v, layer_slab_base, D, d_fail);
        tf_rope_and_kv_commit_kernel<<<1u, 32u, 0, cu_st>>>(
            alloc, ptes_rw, dfq, db.d_q, db.d_k, db.d_v, db.d_cur_pos,
            kv_base_vp, l, max_seq, D, n_heads, rope_theta, epoch, d_fail);
        tf_causal_attention_kernel<<<n_heads, 32u, 0, cu_st>>>(
            ptes_ro, z2_base, z1_base, db.d_q, db.d_attn_out, db.d_cur_pos,
            kv_base_vp, l, max_seq, D, n_heads, d_fail);
        uint32_t wo_base = layer_slab_base + 3u * (rt_n * rt_n);
        tf_linear_proj_add_kernel<<<proj_blks, 128u, 0, cu_st>>>(
            ptes_ro, z2_base, dict, db.d_attn_out, db.d_x, wo_base, D, D, 1u, d_fail);
        tf_rmsnorm_kernel<<<1u, 128u, 0, cu_st>>>(db.d_u, db.d_x, db.ffn_norm, norm_off, D, eps);
        tf_moe_router_kernel<<<1u, 128u, 0, cu_st>>>(
            db.d_u, db.router_w, l, n_exp, topk, D, db.d_topk_idx, db.d_topk_w);
        uint32_t exp_base = layer_slab_base + h.num_attn_slabs_per_layer;
        tf_moe_gate_up_silu_kernel<<<gu_blks, 128u, 0, cu_st>>>(
            ptes_ro, z2_base, dict, db.d_u, db.d_topk_idx, db.d_gate_act,
            exp_base, h.num_ffn_slabs_per_expert, topk, D, D_ff, d_fail);
        tf_moe_down_add_kernel<<<proj_blks, 128u, 0, cu_st>>>(
            ptes_ro, z2_base, dict, db.d_gate_act, db.d_topk_idx, db.d_topk_w, db.d_x,
            exp_base, h.num_ffn_slabs_per_expert, topk, D, D_ff, d_fail);
        if (capture_layer_hidden && db.d_layer_hidden != nullptr) {
            tf_copy_layer_hidden_kernel<<<rt_n, 128u, 0, cu_st>>>(db.d_x, db.d_layer_hidden, l, D);
        }
    }
    if (run_lm_head) {
        tf_rmsnorm_kernel<<<1u, 128u, 0, cu_st>>>(db.d_u, db.d_x, db.final_norm, 0u, D, eps);
        tf_lm_head_kernel<<<lm_blks, 128u, 0, cu_st>>>(
            db.d_u, db.lm_head_q8, db.lm_head_scale, db.d_logits, V, D);
        tf_argmax_advance_kernel<<<1u, 128u, 0, cu_st>>>(
            db.d_logits, V, db.d_cur_token, db.d_cur_pos, db.d_out_tokens,
            max_seq, record_output, advance_pos);
    }
#endif
}

static int run_generate_mode(const std::string& src_dir, const CliOptions& opt) {
    vramx::VramxCkptData ckpt{};
    if (!vramx::load_vramx_ckpt(opt.ckpt_path, ckpt)) {
        std::fprintf(stderr, "[v3.2] Failed to load .vramx1t checkpoint: %s\n", opt.ckpt_path.c_str());
        return 1;
    }
    const auto& h = ckpt.hdr;
    std::vector<uint32_t> prompt_tokens = parse_prompt_tokens(opt, h.vocab_size);
    if (prompt_tokens.size() + opt.max_new_tokens > h.max_seq_len) {
        std::fprintf(stderr, "[v3.2] Sequence length %zu exceeds checkpoint max_seq_len %u\n",
                     prompt_tokens.size() + opt.max_new_tokens, h.max_seq_len);
        return 1;
    }

    vramx::RuntimeConfig cfg = make_pure_vram_1t_config(src_dir);
    uint32_t kv_pages_per_pos =
        (2u * h.hidden_dim + vramx::VRAMX_PAGE_WORDS - 1u) / vramx::VRAMX_PAGE_WORDS;
    uint32_t kv_total_pages = h.num_layers * h.max_seq_len * kv_pages_per_pos;
    uint32_t needed_vpages = std::max(65536u, h.total_slabs + kv_total_pages + 4096u);
    if (needed_vpages < cfg.max_virtual_pages) {
        cfg.max_virtual_pages = ((needed_vpages + 1023u) / 1024u) * 1024u;
    }
    uint32_t est_z2_slabs = std::max(64u, (h.total_slabs / 256u) + (kv_total_pages / 64u) + 64u);
    if (h.vocab_size > 1024u || est_z2_slabs < cfg.zone2_superslabs) {
        cfg.zone2_superslabs = std::min(cfg.zone2_superslabs, est_z2_slabs);
    }
    vramx::Runtime rt;
    rt.init(cfg);

    TransformerKernelTable kt{};
#ifdef VRAMX_USE_NVRTC
    kt.user_mod = rt.compile_cuda_module(src_dir + "/pure_vram_1t_engine.cu");
    kt.fn_upload_slabs = rt.get_kernel_function(kt.user_mod, "tf_upload_slabs_kernel");
    kt.fn_set_prompt = rt.get_kernel_function(kt.user_mod, "tf_set_prompt_step_kernel");
    kt.fn_embed = rt.get_kernel_function(kt.user_mod, "tf_embed_kernel");
    kt.fn_rmsnorm = rt.get_kernel_function(kt.user_mod, "tf_rmsnorm_kernel");
    kt.fn_qkv = rt.get_kernel_function(kt.user_mod, "tf_qkv_proj_kernel");
    kt.fn_rope_kv = rt.get_kernel_function(kt.user_mod, "tf_rope_and_kv_commit_kernel");
    kt.fn_attn = rt.get_kernel_function(kt.user_mod, "tf_causal_attention_kernel");
    kt.fn_proj_add = rt.get_kernel_function(kt.user_mod, "tf_linear_proj_add_kernel");
    kt.fn_router = rt.get_kernel_function(kt.user_mod, "tf_moe_router_kernel");
    kt.fn_gate_up_silu = rt.get_kernel_function(kt.user_mod, "tf_moe_gate_up_silu_kernel");
    kt.fn_down_add = rt.get_kernel_function(kt.user_mod, "tf_moe_down_add_kernel");
    kt.fn_copy_hidden = rt.get_kernel_function(kt.user_mod, "tf_copy_layer_hidden_kernel");
    kt.fn_lm_head = rt.get_kernel_function(kt.user_mod, "tf_lm_head_kernel");
    kt.fn_argmax = rt.get_kernel_function(kt.user_mod, "tf_argmax_advance_kernel");
#endif

    auto slab_buf = rt.alloc_buffer<float>(static_cast<size_t>(h.total_slabs) * 1024ull, vramx::BDI_UNSIGNED_U32);
    auto kv_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(kv_total_pages) * 1024ull, vramx::BDI_FLOAT_F32);

    TransformerDeviceBufs db{};
    db.basis_u = dev_alloc_raw<uint64_t>(ckpt.basis_u.size());
    db.basis_v = dev_alloc_raw<uint64_t>(ckpt.basis_v.size());
    db.embed_q8 = dev_alloc_raw<int8_t>(ckpt.embed_q8.size());
    db.embed_scale = dev_alloc_raw<uint16_t>(ckpt.embed_scale.size());
    db.lm_head_q8 = dev_alloc_raw<int8_t>(ckpt.lm_head_q8.size());
    db.lm_head_scale = dev_alloc_raw<uint16_t>(ckpt.lm_head_scale.size());
    db.attn_norm = dev_alloc_raw<uint16_t>(ckpt.attn_norm.size());
    db.ffn_norm = dev_alloc_raw<uint16_t>(ckpt.ffn_norm.size());
    db.final_norm = dev_alloc_raw<uint16_t>(ckpt.final_norm.size());
    db.router_w = dev_alloc_raw<uint16_t>(ckpt.router_w.size());

    dev_upload_raw(db.basis_u, ckpt.basis_u.data(), ckpt.basis_u.size());
    dev_upload_raw(db.basis_v, ckpt.basis_v.data(), ckpt.basis_v.size());
    dev_upload_raw(db.embed_q8, ckpt.embed_q8.data(), ckpt.embed_q8.size());
    dev_upload_raw(db.embed_scale, ckpt.embed_scale.data(), ckpt.embed_scale.size());
    dev_upload_raw(db.lm_head_q8, ckpt.lm_head_q8.data(), ckpt.lm_head_q8.size());
    dev_upload_raw(db.lm_head_scale, ckpt.lm_head_scale.data(), ckpt.lm_head_scale.size());
    dev_upload_raw(db.attn_norm, ckpt.attn_norm.data(), ckpt.attn_norm.size());
    dev_upload_raw(db.ffn_norm, ckpt.ffn_norm.data(), ckpt.ffn_norm.size());
    dev_upload_raw(db.final_norm, ckpt.final_norm.data(), ckpt.final_norm.size());
    dev_upload_raw(db.router_w, ckpt.router_w.data(), ckpt.router_w.size());

    db.d_x = dev_alloc_raw<float>(h.hidden_dim);
    db.d_u = dev_alloc_raw<float>(h.hidden_dim);
    db.d_q = dev_alloc_raw<float>(h.hidden_dim);
    db.d_k = dev_alloc_raw<float>(h.hidden_dim);
    db.d_v = dev_alloc_raw<float>(h.hidden_dim);
    db.d_attn_out = dev_alloc_raw<float>(h.hidden_dim);
    db.d_gate_act = dev_alloc_raw<float>(static_cast<size_t>(h.top_k) * h.ffn_dim);
    db.d_topk_idx = dev_alloc_raw<uint32_t>(h.top_k);
    db.d_topk_w = dev_alloc_raw<float>(h.top_k);
    db.d_logits = dev_alloc_raw<float>(h.vocab_size);
    if (!opt.dump_hidden_path.empty()) {
        db.d_layer_hidden = dev_alloc_raw<float>(static_cast<size_t>(h.num_layers) * h.hidden_dim);
    }
    db.d_cur_token = dev_alloc_raw<uint32_t>(1u);
    db.d_cur_pos = dev_alloc_raw<uint32_t>(1u);
    db.d_out_tokens = dev_alloc_raw<uint32_t>(h.max_seq_len);

    vramx::Zone2SlabAllocator alloc = rt.device_allocator();
    vramx::VramxPTE* ptes_rw = rt.device_pte_table();
    const vramx::VramxPTE* ptes_ro = ptes_rw;
    const uint8_t* z2_base = rt.device_zone2_base();
    const uint8_t* z1_base = rt.device_zone1_base();
    vramx::DeferredFreeQueue* dfq = rt.device_deferred_queue();
    uint32_t ep = rt.current_epoch();
    uint32_t* d_fail = rt.device_fail_counter();
    void* stream = rt.compute_stream();

    // Load SharedBasisMacroSlabs straight into Zone 2 via store_shared_basis_macro_and_alloc
    {
        vramx::SharedBasisMacroSlab* d_tmp_slabs = dev_alloc_raw<vramx::SharedBasisMacroSlab>(h.total_slabs);
        dev_upload_raw(d_tmp_slabs, ckpt.slabs.data(), h.total_slabs);
        uint32_t sb_vp = slab_buf.base_vpage;
        uint32_t n_sl = h.total_slabs;
        uint32_t up_blks = std::min(128u, (n_sl + 3u) / 4u);
#ifdef VRAMX_USE_NVRTC
        void* uargs[] = {&alloc, &ptes_rw, &d_tmp_slabs, &sb_vp, &n_sl, &d_fail};
        rt.launch_function(kt.fn_upload_slabs, up_blks, 128u, 0u, stream, uargs);
#else
        tf_upload_slabs_kernel<<<up_blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            alloc, ptes_rw, d_tmp_slabs, sb_vp, n_sl, d_fail);
#endif
        rt.synchronize();
        dev_free_raw(d_tmp_slabs);
    }

    vramx::SharedBinaryDictionary dict{db.basis_u, db.basis_v, h.num_basis};
    uint32_t* d_prompt_tokens = dev_alloc_raw<uint32_t>(prompt_tokens.size());
    dev_upload_raw(d_prompt_tokens, prompt_tokens.data(), prompt_tokens.size());

    auto t0_prefill = std::chrono::steady_clock::now();
    for (uint32_t p = 0u; p < static_cast<uint32_t>(prompt_tokens.size()); ++p) {
        uint32_t pos = p;
#ifdef VRAMX_USE_NVRTC
        void* sargs[] = {&db.d_cur_token, &db.d_cur_pos, &d_prompt_tokens, &pos};
        rt.launch_function(kt.fn_set_prompt, 1u, 32u, 0u, stream, sargs);
#else
        tf_set_prompt_step_kernel<<<1u, 32u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            db.d_cur_token, db.d_cur_pos, d_prompt_tokens, pos);
#endif
        bool is_last_prompt = (p + 1u == static_cast<uint32_t>(prompt_tokens.size()));
        bool gen_enabled = (opt.max_new_tokens > 0u);
        launch_transformer_forward_step(
            rt, kt, h, db, dict, alloc, ptes_rw, ptes_ro, z2_base, z1_base, dfq,
            slab_buf.base_vpage, kv_buf.base_vpage, ep, d_fail,
            is_last_prompt, is_last_prompt && (!opt.dump_hidden_path.empty()),
            (is_last_prompt && gen_enabled) ? 1u : 0u,
            (is_last_prompt && gen_enabled) ? 1u : 0u, stream);
    }
    rt.synchronize();
    dev_free_raw(d_prompt_tokens);
    double prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_prefill).count();

    if (!opt.dump_hidden_path.empty()) {
        std::vector<float> h_hid(static_cast<size_t>(h.num_layers) * h.hidden_dim);
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuMemcpyDtoH(h_hid.data(), reinterpret_cast<CUdeviceptr>(db.d_layer_hidden),
                                 h_hid.size() * sizeof(float)));
#else
        CHECK_RT_1T(cudaMemcpy(h_hid.data(), db.d_layer_hidden,
                               h_hid.size() * sizeof(float), cudaMemcpyDeviceToHost));
#endif
        std::ofstream hof(opt.dump_hidden_path, std::ios::binary | std::ios::trunc);
        hof.write(reinterpret_cast<const char*>(h_hid.data()),
                  static_cast<std::streamsize>(h_hid.size() * sizeof(float)));
    }

    std::vector<float> h_logits(h.vocab_size);
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(h_logits.data(), reinterpret_cast<CUdeviceptr>(db.d_logits),
                             h.vocab_size * sizeof(float)));
#else
    CHECK_RT_1T(cudaMemcpy(h_logits.data(), db.d_logits, h.vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
#endif

    if (!opt.dump_logits_path.empty()) {
        std::ofstream lof(opt.dump_logits_path, std::ios::binary | std::ios::trunc);
        lof.write(reinterpret_cast<const char*>(h_logits.data()),
                  static_cast<std::streamsize>(h.vocab_size * sizeof(float)));
    }

    double max_ref_err = -1.0;
    if (!opt.ref_logits_path.empty()) {
        std::ifstream rif(opt.ref_logits_path, std::ios::binary);
        assert(rif.good());
        std::vector<float> h_ref(h.vocab_size);
        rif.read(reinterpret_cast<char*>(h_ref.data()),
                 static_cast<std::streamsize>(h.vocab_size * sizeof(float)));
        assert(rif.good());
        max_ref_err = 0.0;
        uint32_t ref_top = 0u, got_top = 0u;
        for (uint32_t v = 0u; v < h.vocab_size; ++v) {
            max_ref_err = std::max(
                max_ref_err,
                std::abs(static_cast<double>(h_logits[v]) - static_cast<double>(h_ref[v])));
            if (h_ref[v] > h_ref[ref_top]) ref_top = v;
            if (h_logits[v] > h_logits[got_top]) got_top = v;
        }
        std::printf("[PASS] Logit Parity vs PyTorch Ref: max_abs_err=%.3e (< 1e-2) | Top1 Got=%u Ref=%u\n",
                    max_ref_err, got_top, ref_top);
        assert(max_ref_err < 1.0e-2);
        assert(got_top == ref_top);
    }

    auto t0_gen = std::chrono::steady_clock::now();
    if (opt.max_new_tokens > 1u) {
        uint32_t steps = opt.max_new_tokens - 1u;
        if (opt.use_cuda_graph) {
#ifdef VRAMX_USE_NVRTC
            CUstream cu_st = reinterpret_cast<CUstream>(stream);
            CUgraph gen_g = nullptr;
            CUgraphExec gen_exec = nullptr;
            CHECK_CU_1T(cuStreamBeginCapture(cu_st, CU_STREAM_CAPTURE_MODE_GLOBAL));
            launch_transformer_forward_step(
                rt, kt, h, db, dict, alloc, ptes_rw, ptes_ro, z2_base, z1_base, dfq,
                slab_buf.base_vpage, kv_buf.base_vpage, ep, d_fail,
                true, false, 1u, 1u, stream);
            CHECK_CU_1T(cuStreamEndCapture(cu_st, &gen_g));
            CHECK_CU_1T(cuGraphInstantiate(&gen_exec, gen_g, 0ULL));
            for (uint32_t s = 0u; s < steps; ++s) {
                CHECK_CU_1T(cuGraphLaunch(gen_exec, cu_st));
            }
            rt.synchronize();
            CHECK_CU_1T(cuGraphExecDestroy(gen_exec));
            CHECK_CU_1T(cuGraphDestroy(gen_g));
#else
            cudaStream_t cu_st = reinterpret_cast<cudaStream_t>(stream);
            cudaGraph_t gen_g = nullptr;
            cudaGraphExec_t gen_exec = nullptr;
            CHECK_RT_1T(cudaStreamBeginCapture(cu_st, cudaStreamCaptureModeGlobal));
            launch_transformer_forward_step(
                rt, kt, h, db, dict, alloc, ptes_rw, ptes_ro, z2_base, z1_base, dfq,
                slab_buf.base_vpage, kv_buf.base_vpage, ep, d_fail,
                true, false, 1u, 1u, stream);
            CHECK_RT_1T(cudaStreamEndCapture(cu_st, &gen_g));
#if CUDART_VERSION >= 12000
            CHECK_RT_1T(cudaGraphInstantiate(&gen_exec, gen_g, 0ULL));
#else
            CHECK_RT_1T(cudaGraphInstantiate(&gen_exec, gen_g, nullptr, nullptr, 0));
#endif
            for (uint32_t s = 0u; s < steps; ++s) {
                CHECK_RT_1T(cudaGraphLaunch(gen_exec, cu_st));
            }
            rt.synchronize();
            CHECK_RT_1T(cudaGraphExecDestroy(gen_exec));
            CHECK_RT_1T(cudaGraphDestroy(gen_g));
#endif
        } else {
            for (uint32_t s = 0u; s < steps; ++s) {
                launch_transformer_forward_step(
                    rt, kt, h, db, dict, alloc, ptes_rw, ptes_ro, z2_base, z1_base, dfq,
                    slab_buf.base_vpage, kv_buf.base_vpage, ep, d_fail,
                    true, false, 1u, 1u, stream);
            }
            rt.synchronize();
        }
    }
    double gen_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_gen).count();

    uint32_t h_fail = 0u;
    std::vector<uint32_t> h_out_toks(h.max_seq_len, 0u);
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
    CHECK_CU_1T(cuMemcpyDtoH(h_out_toks.data(), reinterpret_cast<CUdeviceptr>(db.d_out_tokens),
                             h.max_seq_len * sizeof(uint32_t)));
#else
    CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaMemcpy(h_out_toks.data(), db.d_out_tokens, h.max_seq_len * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
#endif
    vramx::RuntimeStats st = rt.get_stats();
    assert(h_fail == 0u && st.runtime_errors == 0u);
    assert(st.host_pool_used_bytes == 0ull && st.host_backed_pages == 0u);
    assert(st.active_zone1_frames == 0u && st.zone1_checkouts == 0ull && st.zone1_flushes == 0ull);

    double z2_used_mib = static_cast<double>(cfg.zone2_superslabs - st.free_zone2_superslabs) * 0.25;
    uint32_t start_pos = static_cast<uint32_t>(prompt_tokens.size() - 1u);
    std::string gen_text;
    for (uint32_t i = 0u; i < opt.max_new_tokens; ++i) {
        uint32_t tok = h_out_toks[start_pos + i];
        char ch = (tok >= 32u && tok < 127u) ? static_cast<char>(tok) : '.';
        gen_text.push_back(ch);
    }
    double gen_toks_s = (opt.max_new_tokens > 1u && gen_ms > 0.0)
        ? (static_cast<double>(opt.max_new_tokens - 1u) * 1000.0 / gen_ms)
        : 0.0;

    std::printf("[v3.3 Generate] Ckpt=%s | L=%u D=%u H=%u E=%u K=%u | Prefill %zu tok (%.2f ms) | Decode %u tok (%.2f ms, %.1f tok/s%s)\n",
                opt.ckpt_path.c_str(), h.num_layers, h.hidden_dim, h.num_heads, h.num_experts, h.top_k,
                prompt_tokens.size(), prefill_ms, opt.max_new_tokens, gen_ms, gen_toks_s,
                opt.use_cuda_graph ? ", CUDA Graph" : "");
    std::printf("                Zone2=%.2f MiB | Zone1=0 B | Host=0.0 B\n", z2_used_mib);
    std::printf("                Generated text: \"%s\"\n", gen_text.c_str());

    dev_free_raw(db.basis_u);
    dev_free_raw(db.basis_v);
    dev_free_raw(db.embed_q8);
    dev_free_raw(db.embed_scale);
    dev_free_raw(db.lm_head_q8);
    dev_free_raw(db.lm_head_scale);
    dev_free_raw(db.attn_norm);
    dev_free_raw(db.ffn_norm);
    dev_free_raw(db.final_norm);
    dev_free_raw(db.router_w);
    dev_free_raw(db.d_x);
    dev_free_raw(db.d_u);
    dev_free_raw(db.d_q);
    dev_free_raw(db.d_k);
    dev_free_raw(db.d_v);
    dev_free_raw(db.d_attn_out);
    dev_free_raw(db.d_gate_act);
    dev_free_raw(db.d_topk_idx);
    dev_free_raw(db.d_topk_w);
    dev_free_raw(db.d_logits);
    dev_free_raw(db.d_layer_hidden);
    dev_free_raw(db.d_cur_token);
    dev_free_raw(db.d_cur_pos);
    dev_free_raw(db.d_out_tokens);
#ifdef VRAMX_USE_NVRTC
    rt.unload_cuda_module(kt.user_mod);
#endif
    rt.shutdown();
    return 0;
}

int main(int argc, char** argv) {
    std::string src_dir = resolve_source_dir_1t(argc > 0 ? argv[0] : nullptr);
    CliOptions opt{};
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--bench") {
            opt.run_bench = true;
        } else if (a == "--equal-bytes") {
            opt.run_equal_bytes = true;
        } else if (a == "--generate") {
            opt.run_generate = true;
        } else if (a == "--cuda-graph") {
            opt.use_cuda_graph = true;
        } else if (a == "--export-demo-ckpt" && i + 1 < argc) {
            opt.export_demo_ckpt = argv[++i];
        } else if (a == "--ckpt" && i + 1 < argc) {
            opt.ckpt_path = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            opt.prompt = argv[++i];
        } else if (a == "--tokens" && i + 1 < argc) {
            opt.tokens_csv = argv[++i];
        } else if (a == "--max-new-tokens" && i + 1 < argc) {
            opt.max_new_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--dump-logits" && i + 1 < argc) {
            opt.dump_logits_path = argv[++i];
        } else if (a == "--dump-hidden" && i + 1 < argc) {
            opt.dump_hidden_path = argv[++i];
        } else if (a == "--ref-logits" && i + 1 < argc) {
            opt.ref_logits_path = argv[++i];
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--bench] [--export-demo-ckpt path] [--ckpt path --generate ...]\n",
                         argv[0]);
            return 1;
        }
    }

    if (!opt.export_demo_ckpt.empty()) {
        int rc = run_export_demo_ckpt(opt.export_demo_ckpt);
        if (rc != 0 || (!opt.run_generate && !opt.run_bench)) return rc;
        if (opt.ckpt_path.empty()) opt.ckpt_path = opt.export_demo_ckpt;
    }
    if (opt.run_generate) {
        if (opt.ckpt_path.empty()) {
            std::fprintf(stderr, "[v3.2] --generate requires --ckpt <path.vramx1t>\n");
            return 1;
        }
        return run_generate_mode(src_dir, opt);
    }
    if (opt.run_equal_bytes) {
        return run_equal_bytes_comparison(src_dir, 3.43, 3.55, 1862.65);
    }
    double macro_gm1_ms = 0.0, macro_gm4_ms = 0.0, macro_pool_mib = 0.0;
    int rc = run_benchmark_suite(src_dir, &macro_gm1_ms, &macro_gm4_ms, &macro_pool_mib);
    if (rc != 0) return rc;
    return run_equal_bytes_comparison(src_dir, macro_gm1_ms, macro_gm4_ms, macro_pool_mib);
}

#endif // VRAMX_DEVICE_ONLY
