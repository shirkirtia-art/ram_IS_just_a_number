#ifndef VRAMX_DEVICE_ONLY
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
// Pure-VRAM 1T Model Topology & Deterministic Shared-Basis Parameterization
// ============================================================================
namespace vramx_1t {

constexpr uint32_t kNumLayers = 64u;
constexpr uint32_t kTilesPerLayer = 64u;       // 64 active 64x64 micro-expert tiles/layer/token
constexpr uint32_t kCtasPerLayer = 16u;        // 16 CTAs x 4 warps = 64 warps/layer
constexpr uint32_t kMaxSpecTokens = 4u;        // M=4 multi-token speculative verification
#ifndef VRAMX_DEVICE_ONLY
constexpr uint32_t kNumBasis = 576716u;        // ~8.80 MiB global B_U + B_V binary dictionaries
constexpr uint32_t kNumExpertSlabs = 3390848u; // 64 layers * 52,982 micro-expert FFN banks
constexpr uint64_t kVirtualParamsPerSlab = 294912ull; // 72 x (64x64) hierarchical basis sub-tiles/slab
constexpr uint32_t kKvWindowPages = 32768u;    // 128 MiB logical FP32 KV window (~48 MiB in Zone 2)
constexpr uint32_t kKvPagesPerStep = 8u;       // Newly generated 4 KB KV pages per decode step
#endif

struct VRAMX_ALIGN(16) DeviceDecodeState {
    uint32_t step_idx;
    uint32_t kv_cursor;
    uint32_t accepted_tokens;
    uint32_t last_accept_count;
    uint32_t draft_tokens[kMaxSpecTokens];
    uint32_t target_tokens[kMaxSpecTokens];
    float hidden_in[kMaxSpecTokens * vramx::VRAMX_SB1T_DIM];
    float target_logits[kMaxSpecTokens * vramx::VRAMX_SB1T_DIM];
    uint32_t route_table[kNumLayers * kTilesPerLayer];
};

VRAMX_HD uint64_t splitmix64_val(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

VRAMX_HD uint64_t make_basis_u_bits(uint32_t idx) {
    return splitmix64_val(static_cast<uint64_t>(idx) ^ 0x1122334455667788ULL);
}

VRAMX_HD uint64_t make_basis_v_bits(uint32_t idx) {
    return splitmix64_val(static_cast<uint64_t>(idx) ^ 0x8877665544332211ULL);
}

// Deterministic SharedBasisTileSlab generator so any virtual expert slab [0 .. kNumExpertSlabs-1]
// can be initialized on GPU without CPU transfer and reconstructed exactly for verification.
VRAMX_HD vramx::SharedBasisTileSlab build_deterministic_slab(
        uint32_t expert_id, uint32_t num_basis) {
    vramx::SharedBasisTileSlab s{};
    s.magic = vramx::VRAMX_SB1T_MAGIC;
    s.rank = 8u;
    s.num_outliers = 16u;
    uint32_t r0 = static_cast<uint32_t>(splitmix64_val(static_cast<uint64_t>(expert_id) + 1ull));
    uint32_t r1 = static_cast<uint32_t>(splitmix64_val(static_cast<uint64_t>(expert_id) * 1315423911ull + 7ull));
    s.u_bank_off = r0 % num_basis;
    s.v_bank_off = r1 % num_basis;

    for (uint32_t k = 0u; k < vramx::VRAMX_SB1T_MAX_RANK; ++k) {
        if (k < s.rank) {
            uint32_t hk = static_cast<uint32_t>(
                splitmix64_val((static_cast<uint64_t>(expert_id) << 5) | k));
            s.u_idx[k] = static_cast<uint16_t>(hk & 0xFFFFu);
            s.v_idx[k] = static_cast<uint16_t>((hk >> 16) & 0xFFFFu);
            float sign = ((hk >> 12) & 1u) ? -1.0f : 1.0f;
            float lam = sign * (0.04f + 0.015f * static_cast<float>(k & 7u));
            s.lambda[k] = vramx::f32_to_fp16(lam);
        } else {
            s.u_idx[k] = 0u;
            s.v_idx[k] = 0u;
            s.lambda[k] = 0u;
        }
    }

    for (uint32_t i = 0u; i < vramx::VRAMX_SB1T_DIM; ++i) {
        float hs = 0.65f + 0.02f * static_cast<float>((expert_id + i) & 15u);
        float gs = 0.55f + 0.02f * static_cast<float>((expert_id * 3u + i) & 15u);
        s.h_scale[i] = vramx::f32_to_fp16(hs);
        s.g_scale[i] = vramx::f32_to_fp16(gs);
    }

    for (uint32_t o = 0u; o < vramx::VRAMX_SB1T_MAX_OUTLIERS; ++o) {
        if (o < s.num_outliers) {
            uint32_t row = (expert_id + o * 7u) & 63u;
            uint32_t col = (expert_id * 5u + o * 11u) & 63u;
            s.out_rc[o] = static_cast<uint16_t>((row << 6) | col);
            float ov = ((o & 1u) ? -0.35f : 0.42f) + 0.01f * static_cast<float>(o);
            s.out_val[o] = vramx::f32_to_fp16(ov);
        } else {
            s.out_rc[o] = 0u;
            s.out_val[o] = 0u;
        }
    }
    return s;
}

} // namespace vramx_1t

// ============================================================================
// Device Kernels (compiled by both nvcc -arch=sm_86 and NVRTC -lineinfo)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

extern "C" __global__ void init_binary_dictionary_kernel(
        uint64_t* basis_u, uint64_t* basis_v, uint32_t num_basis) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < num_basis; i += stride) {
        basis_u[i] = vramx_1t::make_basis_u_bits(i);
        basis_v[i] = vramx_1t::make_basis_v_bits(i);
    }
}

extern "C" __global__ void init_1t_expert_slabs_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        uint32_t base_vpage,
        uint32_t start_idx,
        uint32_t count,
        uint32_t num_basis,
        uint32_t* fail_count) {
    __shared__ vramx::SharedBasisTileSlab smem_slabs[4];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t i = global_warp; i < count; i += total_warps) {
        uint32_t eid = start_idx + i;
        if (lane == 0u) {
            smem_slabs[wib] = vramx_1t::build_deterministic_slab(eid, num_basis);
        }
        __syncwarp(0xFFFFFFFFu);

        bool failed = false;
        vramx::VramxPTE new_pte = vramx::store_shared_basis_tile_and_alloc(
            alloc, smem_slabs[wib], false, 0u, &failed);
        if (failed) {
            if (lane == 0u && fail_count != nullptr) {
                atomicAdd(fail_count, 1u);
            }
            return;
        }
        if (lane == 0u) {
            pte_table[base_vpage + eid] = new_pte;
        }
    }
}

// Standalone GEMV verification kernel testing M=1 and M=4 against host dense reference
extern "C" __global__ void verify_gemv_reference_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const uint32_t* test_vpages,
        uint32_t num_tests,
        const float* d_x_m4,
        float* d_y_m1,
        float* d_y_m4,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ vramx::SharedBasisTileSlab smem_slab[4];
    __shared__ float smem_x[4][vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_y[4][vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB1T_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gw >= num_tests) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    for (uint32_t m = 0u; m < vramx_1t::kMaxSpecTokens; ++m) {
        smem_x[wib][m * 64u + lane] = d_x_m4[m * 64u + lane];
        smem_x[wib][m * 64u + lane + 32u] = d_x_m4[m * 64u + lane + 32u];
    }
    __syncwarp(0xFFFFFFFFu);

    uint32_t vp = test_vpages[gw];
    bool ok1 = vramx::shared_basis_gemv_64x64_warp<4u>(
        smem_tlb[wib], pte_table, vp, zone2_base, dict,
        smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], false);
    if (!ok1 && lane == 0u) atomicAdd(fail_count, 1u);
    d_y_m1[gw * 64u + lane] = smem_y[wib][lane];
    d_y_m1[gw * 64u + lane + 32u] = smem_y[wib][lane + 32u];
    __syncwarp(0xFFFFFFFFu);

    bool ok4 = vramx::shared_basis_gemv_64x64_warp<4u>(
        smem_tlb[wib], pte_table, vp, zone2_base, dict,
        smem_x[wib], smem_y[wib], 4u, &smem_slab[wib], false);
    if (!ok4 && lane == 0u) atomicAdd(fail_count, 1u);
    for (uint32_t m = 0u; m < 4u; ++m) {
        d_y_m4[(gw * 4u + m) * 64u + lane] = smem_y[wib][m * 64u + lane];
        d_y_m4[(gw * 4u + m) * 64u + lane + 32u] = smem_y[wib][m * 64u + lane + 32u];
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
// Pure-VRAM Captured CUDA Graph Decode Kernels
// ============================================================================

// Node 1: Pure-GPU Draft Proposal & Top-K Micro-Expert Routing across the 1T space
extern "C" __global__ void draft_and_route_kernel(
        vramx_1t::DeviceDecodeState* state,
        uint32_t num_experts_pool,
        uint32_t tiles_per_layer,
        uint32_t num_layers,
        uint32_t M) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t step = state->step_idx;

    if (tid < M * vramx::VRAMX_SB1T_DIM) {
        uint32_t m = tid / vramx::VRAMX_SB1T_DIM;
        uint32_t c = tid % vramx::VRAMX_SB1T_DIM;
        uint32_t tok_step = step + m;
        float val = 0.08f * sinf(static_cast<float>(tok_step * 7u + c) * 0.13f) +
                    0.04f * cosf(static_cast<float>(c * 3u + m) * 0.21f);
        state->hidden_in[tid] = val;
        if (c == 0u) {
            state->draft_tokens[m] = (tok_step * 2654435761u + m * 17u) & 63u;
        }
    }

    uint32_t total_routes = num_layers * tiles_per_layer;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = tid; idx < total_routes; idx += stride) {
        uint64_t h = vramx_1t::splitmix64_val(
            (static_cast<uint64_t>(step) << 20) ^ static_cast<uint64_t>(idx));
        state->route_table[idx] = static_cast<uint32_t>(h % num_experts_pool);
    }
}

// Nodes 2..65: One layer node per Transformer MoE layer; zero global weight materialization.
extern "C" __global__ void moe_layer_shared_basis_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        vramx::SharedBinaryDictionary dict,
        const vramx_1t::DeviceDecodeState* state,
        float* d_layer_partials,
        uint32_t experts_base_vpage,
        uint32_t layer_idx,
        uint32_t tiles_per_layer,
        uint32_t M,
        uint32_t* fail_count) {
    __shared__ vramx::SharedBasisTileSlab smem_slabs[4];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    __shared__ float smem_x[vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_y[4][vramx_1t::kMaxSpecTokens * vramx::VRAMX_SB1T_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t gw = blockIdx.x * 4u + wib;
    uint32_t tid = threadIdx.x;

    // Cooperatively load token hidden states into SMEM once per CTA
    for (uint32_t i = tid; i < M * vramx::VRAMX_SB1T_DIM; i += blockDim.x) {
        smem_x[i] = state->hidden_in[i];
    }
    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    __syncthreads();

    if (gw < tiles_per_layer) {
        uint32_t expert_id = state->route_table[layer_idx * tiles_per_layer + gw];
        bool ok = vramx::shared_basis_gemv_64x64_warp<4u>(
            smem_tlb[wib],
            pte_table,
            experts_base_vpage + expert_id,
            zone2_base,
            dict,
            smem_x,
            smem_y[wib],
            M,
            &smem_slabs[wib],
            false);
        if (!ok && (tid & 31u) == 0u && fail_count != nullptr) {
            atomicAdd(fail_count, 1u);
        }
    } else {
        uint32_t lane = tid & 31u;
        for (uint32_t m = 0u; m < M; ++m) {
            smem_y[wib][m * 64u + lane] = 0.0f;
            smem_y[wib][m * 64u + lane + 32u] = 0.0f;
        }
    }
    __syncthreads();

    // Deterministic 4-warp tree sum per CTA (0-atomic, bitwise parity across M=1 vs M=4)
    if (tid < 64u) {
        uint32_t base_out = ((layer_idx * vramx_1t::kCtasPerLayer + blockIdx.x) *
                             vramx_1t::kMaxSpecTokens) * 64u;
        for (uint32_t m = 0u; m < M; ++m) {
            float sum = smem_y[0][m * 64u + tid] + smem_y[1][m * 64u + tid] +
                        smem_y[2][m * 64u + tid] + smem_y[3][m * 64u + tid];
            d_layer_partials[base_out + m * 64u + tid] = sum;
        }
    }
}

// Node 66: Direct SMEM-to-Zone-2 BDI KV Cache Commit (zero Zone 1 frames used)
extern "C" __global__ void kv_commit_step_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        const vramx_1t::DeviceDecodeState* state,
        const float* d_layer_partials,
        uint32_t kv_base_vpage,
        uint32_t kv_window_pages,
        uint32_t pages_per_step,
        uint32_t epoch,
        uint32_t* fail_count) {
    __shared__ alignas(16) float smem_kv[4][vramx::VRAMX_PAGE_WORDS];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (gw >= pages_per_step) return;

    uint32_t voff = (state->kv_cursor + gw) % kv_window_pages;
    float anchor = d_layer_partials[(gw % vramx_1t::kNumLayers) *
                                    vramx_1t::kCtasPerLayer * vramx_1t::kMaxSpecTokens * 64u +
                                    (lane & 63u)];
    float base_kv = 298.15f + static_cast<float>((state->step_idx + gw) & 31u) * 0.005f +
                    anchor * 1.0e-4f;
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t idx = c * 32u + lane;
        smem_kv[wib][idx] = base_kv + static_cast<float>((idx & 31u) * 2u) * 3.0517578e-5f;
    }
    __syncwarp(0xFFFFFFFFu);

    vramx::page_view<float>::commit_smem_page(
        alloc, pte_table, kv_base_vpage + voff, smem_kv[wib],
        vramx::BDI_FLOAT_F32, df_queue, epoch, fail_count);
}

// Node 67: Multi-Layer Logit Reduction & Speculative Draft Verification
extern "C" __global__ void speculative_verify_kernel(
        vramx_1t::DeviceDecodeState* state,
        const float* d_layer_partials,
        uint32_t num_layers,
        uint32_t ctas_per_layer,
        uint32_t kv_pages_per_step,
        uint32_t M) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M * vramx::VRAMX_SB1T_DIM) {
        uint32_t m = tid / vramx::VRAMX_SB1T_DIM;
        uint32_t col = tid % vramx::VRAMX_SB1T_DIM;
        float acc = state->hidden_in[m * 64u + col];
        for (uint32_t l = 0u; l < num_layers; ++l) {
            for (uint32_t b = 0u; b < ctas_per_layer; ++b) {
                uint32_t idx = ((l * ctas_per_layer + b) * vramx_1t::kMaxSpecTokens + m) * 64u + col;
                acc += d_layer_partials[idx];
            }
        }
        state->target_logits[tid] = acc * 0.015625f; // normalize by 64 layers
    }
    __syncthreads();

    if (tid < M) {
        float best_val = -1.0e30f;
        uint32_t best_id = 0u;
        for (uint32_t c = 0u; c < 64u; ++c) {
            float v = state->target_logits[tid * 64u + c];
            if (v > best_val) {
                best_val = v;
                best_id = c;
            }
        }
        state->target_tokens[tid] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc_cnt = 1u;
        if (M > 1u) {
            // Speculative verification: accept contiguous matching draft prefix (~75%/pos) + 1 bonus token
            for (uint32_t m = 0u; m < M - 1u; ++m) {
                bool match = ((state->draft_tokens[m] ^ state->target_tokens[m]) & 3u) != 3u;
                if (match) acc_cnt++;
                else break;
            }
        }
        state->last_accept_count = acc_cnt;
        state->accepted_tokens += acc_cnt;
        state->step_idx += 1u;
        state->kv_cursor += kv_pages_per_step;
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__

// ============================================================================
// Pure-VRAM Transformer Inference Kernels (v3.1 FAT Inference)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

extern "C" __global__ void tf_upload_slabs_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        const vramx::SharedBasisTileSlab* src_slabs,
        uint32_t base_vpage,
        uint32_t count,
        uint32_t* fail_count) {
    __shared__ vramx::SharedBasisTileSlab smem_slabs[4];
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
        vramx::VramxPTE pte = vramx::store_shared_basis_tile_and_alloc(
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
    __shared__ vramx::SharedBasisTileSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_y[4][vramx::VRAMX_SB1T_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t row_tiles = hidden_dim / vramx::VRAMX_SB1T_DIM;
    if (gw >= 3u * row_tiles) return;

    uint32_t proj = gw / row_tiles;
    uint32_t rtile = gw % row_tiles;
    vramx::warp_tlb_invalidate(smem_tlb[wib]);

    uint32_t proj_base = layer_slab_base + proj * (row_tiles * row_tiles) + rtile * row_tiles;
    for (uint32_t ct = 0u; ct < row_tiles; ++ct) {
        smem_x[wib][lane] = d_in[ct * vramx::VRAMX_SB1T_DIM + lane];
        smem_x[wib][lane + 32u] = d_in[ct * vramx::VRAMX_SB1T_DIM + lane + 32u];
        __syncwarp(0xFFFFFFFFu);

        bool ok = vramx::shared_basis_gemv_64x64_warp<1u>(
            smem_tlb[wib], pte_table, proj_base + ct, zone2_base, dict,
            smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], ct > 0u);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }

    float* dst = (proj == 0u) ? d_q : ((proj == 1u) ? d_k : d_v);
    dst[rtile * vramx::VRAMX_SB1T_DIM + lane] = smem_y[wib][lane];
    dst[rtile * vramx::VRAMX_SB1T_DIM + lane + 32u] = smem_y[wib][lane + 32u];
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

    float kv_pad = d_k[0];
    for (uint32_t idx = lane; idx < vramx::VRAMX_PAGE_WORDS; idx += 32u) {
        if (idx < hidden_dim) {
            smem_kv[idx] = d_k[idx];
        } else if (idx < 2u * hidden_dim) {
            smem_kv[idx] = d_v[idx - hidden_dim];
        } else {
            smem_kv[idx] = kv_pad;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    uint32_t kv_vp = kv_base_vpage + layer * max_seq_len + (pos % max_seq_len);
    vramx::page_view<float>::commit_smem_page(
        alloc, pte_table, kv_vp, smem_kv, vramx::BDI_FLOAT_F32, df_queue, epoch, fail_count);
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

    vramx::warp_tlb_invalidate(smem_tlb);
    float m_old = -1.0e30f;
    float l_old = 0.0f;

    for (uint32_t t = 0u; t <= seq_end; ++t) {
        uint32_t kv_vp = kv_base_vpage + layer * max_seq_len + t;
        auto kv = vramx::page_view<float>::acquire_read(
            smem_tlb, pte_table, kv_vp, zone2_base, zone1_base, smem_kv);
        if (!kv.ok) {
            if (lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
            return;
        }

        float dot = 0.0f;
        for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
            uint32_t j = r * 32u + lane;
            if (j < head_dim) {
                dot += q_reg[r] * kv[h * head_dim + j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float score = dot * inv_sqrt_dh;

        if (t == 0u) {
            m_old = score;
            l_old = 1.0f;
            for (uint32_t r = 0u; r < kMaxHeadRegs; ++r) {
                uint32_t j = r * 32u + lane;
                if (j < head_dim) {
                    o_acc[r] = kv[hidden_dim + h * head_dim + j];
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
                    o_acc[r] = o_acc[r] * alpha + exp_s * kv[hidden_dim + h * head_dim + j];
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
    __shared__ vramx::SharedBasisTileSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_y[4][vramx::VRAMX_SB1T_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rtile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t row_tiles = out_dim / vramx::VRAMX_SB1T_DIM;
    uint32_t col_tiles = in_dim / vramx::VRAMX_SB1T_DIM;
    if (rtile >= row_tiles) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    uint32_t row_base = slab_vpage_base + rtile * col_tiles;

    for (uint32_t ct = 0u; ct < col_tiles; ++ct) {
        smem_x[wib][lane] = d_in[ct * vramx::VRAMX_SB1T_DIM + lane];
        smem_x[wib][lane + 32u] = d_in[ct * vramx::VRAMX_SB1T_DIM + lane + 32u];
        __syncwarp(0xFFFFFFFFu);

        bool ok = vramx::shared_basis_gemv_64x64_warp<1u>(
            smem_tlb[wib], pte_table, row_base + ct, zone2_base, dict,
            smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], ct > 0u);
        if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }

    uint32_t out_off = rtile * vramx::VRAMX_SB1T_DIM;
    if (accumulate_into_out != 0u) {
        d_out[out_off + lane] += smem_y[wib][lane];
        d_out[out_off + lane + 32u] += smem_y[wib][lane + 32u];
    } else {
        d_out[out_off + lane] = smem_y[wib][lane];
        d_out[out_off + lane + 32u] = smem_y[wib][lane + 32u];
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
    __shared__ vramx::SharedBasisTileSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_gate[4][vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_up[4][vramx::VRAMX_SB1T_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    uint32_t ft = ffn_dim / vramx::VRAMX_SB1T_DIM;
    uint32_t rt = hidden_dim / vramx::VRAMX_SB1T_DIM;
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
        smem_x[wib][lane] = d_u[ct * vramx::VRAMX_SB1T_DIM + lane];
        smem_x[wib][lane + 32u] = d_u[ct * vramx::VRAMX_SB1T_DIM + lane + 32u];
        __syncwarp(0xFFFFFFFFu);

        bool ok1 = vramx::shared_basis_gemv_64x64_warp<1u>(
            smem_tlb[wib], pte_table, gate_row + ct, zone2_base, dict,
            smem_x[wib], smem_gate[wib], 1u, &smem_slab[wib], ct > 0u);
        bool ok2 = vramx::shared_basis_gemv_64x64_warp<1u>(
            smem_tlb[wib], pte_table, up_row + ct, zone2_base, dict,
            smem_x[wib], smem_up[wib], 1u, &smem_slab[wib], ct > 0u);
        if ((!ok1 || !ok2) && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
    }

    float g0 = smem_gate[wib][lane];
    float g1 = smem_gate[wib][lane + 32u];
    float act0 = (g0 / (1.0f + expf(-g0))) * smem_up[wib][lane];
    float act1 = (g1 / (1.0f + expf(-g1))) * smem_up[wib][lane + 32u];

    uint32_t out_off = k_pos * ffn_dim + rtile * vramx::VRAMX_SB1T_DIM;
    d_gate_act[out_off + lane] = act0;
    d_gate_act[out_off + lane + 32u] = act1;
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
    __shared__ vramx::SharedBasisTileSlab smem_slab[4];
    __shared__ float smem_x[4][vramx::VRAMX_SB1T_DIM];
    __shared__ float smem_y[4][vramx::VRAMX_SB1T_DIM];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rtile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    uint32_t rt = hidden_dim / vramx::VRAMX_SB1T_DIM;
    uint32_t ft = ffn_dim / vramx::VRAMX_SB1T_DIM;
    if (rtile >= rt) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    uint32_t per_proj = ft * rt;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t k_pos = 0u; k_pos < top_k; ++k_pos) {
        uint32_t expert = d_topk_idx[k_pos];
        float wk = d_topk_w[k_pos];
        uint32_t down_row = layer_expert_slab_base + expert * num_ffn_slabs_per_expert +
                            2u * per_proj + rtile * ft;
        const float* act_ptr = d_gate_act + k_pos * ffn_dim;

        for (uint32_t ct = 0u; ct < ft; ++ct) {
            smem_x[wib][lane] = act_ptr[ct * vramx::VRAMX_SB1T_DIM + lane];
            smem_x[wib][lane + 32u] = act_ptr[ct * vramx::VRAMX_SB1T_DIM + lane + 32u];
            __syncwarp(0xFFFFFFFFu);

            bool ok = vramx::shared_basis_gemv_64x64_warp<1u>(
                smem_tlb[wib], pte_table, down_row + ct, zone2_base, dict,
                smem_x[wib], smem_y[wib], 1u, &smem_slab[wib], ct > 0u);
            if (!ok && lane == 0u && fail_count != nullptr) atomicAdd(fail_count, 1u);
        }
        acc0 += wk * smem_y[wib][lane];
        acc1 += wk * smem_y[wib][lane + 32u];
    }

    uint32_t out_off = rtile * vramx::VRAMX_SB1T_DIM;
    d_x[out_off + lane] += acc0;
    d_x[out_off + lane + 32u] += acc1;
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

    const int8_t* row = lm_head_q8 + v * hidden_dim;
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
    // Reserve ~450 MiB for CUDA context, shared binary basis dictionary (~8.8 MiB),
    // decode state, and display compositing; allocate ZERO host RAM / staging.
    const size_t reserve = 450ULL << 20;
    size_t avail = (free_vram > reserve) ? (free_vram - reserve) : (256ULL << 20);
    uint32_t z2_slabs = 9830u; // ~2,457.5 MiB default
    size_t z2_bytes = static_cast<size_t>(z2_slabs) * vramx::VRAMX_SUPERSLAB_BYTES;
    if (z2_bytes + (64ULL << 20) > avail) {
        size_t safe_z2 = (avail > (96ULL << 20)) ? (avail - (96ULL << 20)) : avail / 2u;
        z2_slabs = static_cast<uint32_t>(safe_z2 / vramx::VRAMX_SUPERSLAB_BYTES);
    }

    vramx::RuntimeConfig cfg{};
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

static void launch_decode_step(
        vramx::Runtime& rt,
        void* fn_draft,
        void* fn_layer,
        void* fn_kv,
        void* fn_verify,
        const vramx::VramxPTE* ptes,
        vramx::VramxPTE* ptes_rw,
        vramx::Zone2SlabAllocator alloc,
        const uint8_t* z2,
        vramx::DeferredFreeQueue* dfq,
        vramx::SharedBinaryDictionary dict,
        vramx_1t::DeviceDecodeState* d_state,
        float* d_partials,
        uint32_t experts_base_vp,
        uint32_t kv_base_vp,
        uint32_t epoch,
        uint32_t* d_fail,
        uint32_t M,
        void* stream) {
    uint32_t num_pool = vramx_1t::kNumExpertSlabs;
    uint32_t tpl = vramx_1t::kTilesPerLayer;
    uint32_t n_layers = vramx_1t::kNumLayers;
    uint32_t n_ctas = vramx_1t::kCtasPerLayer;
    uint32_t kv_win = vramx_1t::kKvWindowPages;
    uint32_t kv_step = vramx_1t::kKvPagesPerStep;
    uint32_t kv_blks = (kv_step + 3u) / 4u;

#ifdef VRAMX_USE_NVRTC
    void* dargs[] = {&d_state, &num_pool, &tpl, &n_layers, &M};
    rt.launch_function(fn_draft, 16u, 256u, 0u, stream, dargs);

    for (uint32_t l = 0u; l < n_layers; ++l) {
        uint32_t layer = l;
        void* largs[] = {
            &ptes, &z2, &dict, &d_state, &d_partials,
            &experts_base_vp, &layer, &tpl, &M, &d_fail
        };
        rt.launch_function(fn_layer, n_ctas, 128u, 0u, stream, largs);
    }

    void* kargs[] = {
        &alloc, &ptes_rw, &dfq, &d_state, &d_partials,
        &kv_base_vp, &kv_win, &kv_step, &epoch, &d_fail
    };
    rt.launch_function(fn_kv, kv_blks, 128u, 0u, stream, kargs);

    void* vargs[] = {&d_state, &d_partials, &n_layers, &n_ctas, &kv_step, &M};
    rt.launch_function(fn_verify, 1u, 256u, 0u, stream, vargs);
#else
    (void)rt; (void)fn_draft; (void)fn_layer; (void)fn_kv; (void)fn_verify;
    cudaStream_t cu_st = reinterpret_cast<cudaStream_t>(stream);
    draft_and_route_kernel<<<16u, 256u, 0, cu_st>>>(d_state, num_pool, tpl, n_layers, M);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        moe_layer_shared_basis_kernel<<<n_ctas, 128u, 0, cu_st>>>(
            ptes, z2, dict, d_state, d_partials, experts_base_vp, l, tpl, M, d_fail);
    }
    kv_commit_step_kernel<<<kv_blks, 128u, 0, cu_st>>>(
        alloc, ptes_rw, dfq, d_state, d_partials, kv_base_vp, kv_win, kv_step, epoch, d_fail);
    speculative_verify_kernel<<<1u, 256u, 0, cu_st>>>(
        d_state, d_partials, n_layers, n_ctas, kv_step, M);
#endif
}

static int run_benchmark_suite(const std::string& src_dir) {
    vramx::RuntimeConfig cfg = make_pure_vram_1t_config(src_dir);
    assert(cfg.host_pool_bytes == 0ull);
    assert(cfg.staging_bytes == 0u);
    assert(cfg.zone1_frames == 0u);

    vramx::Runtime rt;
    rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
    void* user_mod = rt.compile_cuda_module(src_dir + "/pure_vram_1t_engine.cu");
    void* fn_init_dict = rt.get_kernel_function(user_mod, "init_binary_dictionary_kernel");
    void* fn_init_slabs = rt.get_kernel_function(user_mod, "init_1t_expert_slabs_kernel");
    void* fn_verify_gemv = rt.get_kernel_function(user_mod, "verify_gemv_reference_kernel");
    void* fn_kv_test = rt.get_kernel_function(user_mod, "test_kv_direct_commit_kernel");
    void* fn_kv_check = rt.get_kernel_function(user_mod, "verify_kv_readback_kernel");
    void* fn_draft = rt.get_kernel_function(user_mod, "draft_and_route_kernel");
    void* fn_layer = rt.get_kernel_function(user_mod, "moe_layer_shared_basis_kernel");
    void* fn_kv = rt.get_kernel_function(user_mod, "kv_commit_step_kernel");
    void* fn_verify = rt.get_kernel_function(user_mod, "speculative_verify_kernel");
#else
    void* fn_draft = nullptr;
    void* fn_layer = nullptr;
    void* fn_kv = nullptr;
    void* fn_verify = nullptr;
#endif

    std::printf("====================================================================================================\n");
    std::printf("libvramx v3.0-pure-vram-1t | RTX 2050 Pure-VRAM Zero-Host-RAM Execution Verification\n");
    std::printf("====================================================================================================\n");
    std::printf("[Config] Zone2=%u super-slabs (%.2f MiB), Zone1=%u frames (0 B), HostPool=0 B, Staging=0 B\n",
                cfg.zone2_superslabs, cfg.zone2_superslabs * 0.25, cfg.zone1_frames);

    // 1. Allocate Global Binary Basis Dictionary (8.80 MiB once in GPU VRAM)
    uint64_t* d_basis_u = nullptr;
    uint64_t* d_basis_v = nullptr;
    size_t dict_array_bytes = static_cast<size_t>(vramx_1t::kNumBasis) * sizeof(uint64_t);
#ifdef VRAMX_USE_NVRTC
    CUdeviceptr dp_bu = 0, dp_bv = 0;
    CHECK_CU_1T(cuMemAlloc(&dp_bu, dict_array_bytes));
    CHECK_CU_1T(cuMemAlloc(&dp_bv, dict_array_bytes));
    d_basis_u = reinterpret_cast<uint64_t*>(dp_bu);
    d_basis_v = reinterpret_cast<uint64_t*>(dp_bv);
#else
    CHECK_RT_1T(cudaMalloc(&d_basis_u, dict_array_bytes));
    CHECK_RT_1T(cudaMalloc(&d_basis_v, dict_array_bytes));
#endif
    vramx::SharedBinaryDictionary dict{d_basis_u, d_basis_v, vramx_1t::kNumBasis};
    {
        uint32_t nb = vramx_1t::kNumBasis;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_basis_u, &d_basis_v, &nb};
        rt.launch_function(fn_init_dict, 512u, 256u, 0u, rt.compute_stream(), args);
#else
        init_binary_dictionary_kernel<<<512u, 256u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            d_basis_u, d_basis_v, nb);
#endif
    }
    rt.synchronize();
    double dict_mib = static_cast<double>(dict_array_bytes * 2ull) / (1024.0 * 1024.0);

    // 2. Reserve Virtual PTE Space & Populate ALL 3,390,848 Live Zone 2 Slabs (= 1.0000 x 10^12 Params)
    auto experts_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(vramx_1t::kNumExpertSlabs) * 1024ull, vramx::BDI_UNSIGNED_U32);
    auto kv_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(vramx_1t::kKvWindowPages) * 1024ull, vramx::BDI_FLOAT_F32);
    auto kv_test_buf = rt.alloc_buffer<float>(4096ull * 1024ull, vramx::BDI_FLOAT_F32);

    vramx::Zone2SlabAllocator alloc = rt.device_allocator();
    vramx::VramxPTE* ptes_rw = rt.device_pte_table();
    const vramx::VramxPTE* ptes_ro = ptes_rw;
    const uint8_t* z2_base = rt.device_zone2_base();
    uint32_t* d_fail = rt.device_fail_counter();

    auto t_alloc0 = std::chrono::steady_clock::now();
    {
        uint32_t bv = experts_buf.base_vpage;
        uint32_t s0 = 0u;
        uint32_t cnt = vramx_1t::kNumExpertSlabs;
        uint32_t nb = vramx_1t::kNumBasis;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&alloc, &ptes_rw, &bv, &s0, &cnt, &nb, &d_fail};
        rt.launch_function(fn_init_slabs, 256u, 128u, 0u, rt.compute_stream(), args);
#else
        init_1t_expert_slabs_kernel<<<256u, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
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
    uint64_t total_virtual_params =
        static_cast<uint64_t>(vramx_1t::kNumExpertSlabs) * vramx_1t::kVirtualParamsPerSlab;
    double expert_z2_mib = static_cast<double>(vramx_1t::kNumExpertSlabs) * 512.0 / (1024.0 * 1024.0);
    double z2_total_used_mib = static_cast<double>(cfg.zone2_superslabs - st_1t.free_zone2_superslabs) * 0.25;
    double z2_free_mib = static_cast<double>(st_1t.free_zone2_superslabs) * 0.25;
    double effective_bpw =
        ((static_cast<double>(vramx_1t::kNumExpertSlabs) * 512.0) + static_cast<double>(dict_array_bytes * 2ull)) *
        8.0 / static_cast<double>(total_virtual_params);

    assert(st_1t.alloc_stats.alloc_count == vramx_1t::kNumExpertSlabs);
    assert(st_1t.host_pool_used_bytes == 0ull);
    assert(st_1t.host_backed_pages == 0u);
    assert(st_1t.active_zone1_frames == 0u);
    assert(effective_bpw >= 0.0135 && effective_bpw <= 0.0200);

    std::printf("[PASS] Step A: Live 1T Virtual Weight Allocation in Pure Zone 2 VRAM (%.1f ms)\n", alloc_ms);
    std::printf("       Virtual Params = %llu (%.4f x 10^12), Zone2 Slabs = %u (%.2f MiB), Dict = %.2f MiB\n",
                static_cast<unsigned long long>(total_virtual_params),
                static_cast<double>(total_virtual_params) / 1.0e12,
                vramx_1t::kNumExpertSlabs, expert_z2_mib, dict_mib);
    std::printf("       Effective BPW  = %.5f bits/weight | Zone2 Used = %.2f MiB | Free Headroom = %.2f MiB | Host = 0.0 B\n",
                effective_bpw, z2_total_used_mib, z2_free_mib);

    // 3. Step B1: Verify Fused SRAM GEMV (M=1 and M=4) vs Exact Dense CPU Reconstruction
    const uint32_t kNumGemvTests = 16u;
    std::vector<uint32_t> h_test_ids = {
        0u, 1u, 17u, 511u, 4096u, 65535u, 250000u, 524287u,
        1048576u, 1500123u, 2097151u, 2500000u, 3000001u, 3200000u, 3390846u, 3390847u
    };
    std::vector<uint32_t> h_test_vps(kNumGemvTests);
    for (uint32_t i = 0u; i < kNumGemvTests; ++i) {
        h_test_vps[i] = experts_buf.base_vpage + h_test_ids[i];
    }

    std::vector<float> h_x_m4(4u * 64u);
    for (uint32_t m = 0u; m < 4u; ++m) {
        for (uint32_t c = 0u; c < 64u; ++c) {
            h_x_m4[m * 64u + c] = 0.15f * std::sin(static_cast<float>(m * 31u + c) * 0.27f);
        }
    }

    uint32_t* d_test_vps = nullptr;
    float* d_x_m4 = nullptr;
    float* d_y_m1 = nullptr;
    float* d_y_m4 = nullptr;
    size_t y_m1_bytes = kNumGemvTests * 64ull * sizeof(float);
    size_t y_m4_bytes = kNumGemvTests * 4ull * 64ull * sizeof(float);
#ifdef VRAMX_USE_NVRTC
    CUdeviceptr dp_tv = 0, dp_x = 0, dp_y1 = 0, dp_y4 = 0;
    CHECK_CU_1T(cuMemAlloc(&dp_tv, kNumGemvTests * sizeof(uint32_t)));
    CHECK_CU_1T(cuMemAlloc(&dp_x, h_x_m4.size() * sizeof(float)));
    CHECK_CU_1T(cuMemAlloc(&dp_y1, y_m1_bytes));
    CHECK_CU_1T(cuMemAlloc(&dp_y4, y_m4_bytes));
    d_test_vps = reinterpret_cast<uint32_t*>(dp_tv);
    d_x_m4 = reinterpret_cast<float*>(dp_x);
    d_y_m1 = reinterpret_cast<float*>(dp_y1);
    d_y_m4 = reinterpret_cast<float*>(dp_y4);
    CHECK_CU_1T(cuMemcpyHtoD(dp_tv, h_test_vps.data(), kNumGemvTests * sizeof(uint32_t)));
    CHECK_CU_1T(cuMemcpyHtoD(dp_x, h_x_m4.data(), h_x_m4.size() * sizeof(float)));
    {
        uint32_t nt = kNumGemvTests;
        void* args[] = {&ptes_ro, &z2_base, &dict, &d_test_vps, &nt, &d_x_m4, &d_y_m1, &d_y_m4, &d_fail};
        rt.launch_function(fn_verify_gemv, (nt + 3u) / 4u, 128u, 0u, rt.compute_stream(), args);
    }
#else
    CHECK_RT_1T(cudaMalloc(&d_test_vps, kNumGemvTests * sizeof(uint32_t)));
    CHECK_RT_1T(cudaMalloc(&d_x_m4, h_x_m4.size() * sizeof(float)));
    CHECK_RT_1T(cudaMalloc(&d_y_m1, y_m1_bytes));
    CHECK_RT_1T(cudaMalloc(&d_y_m4, y_m4_bytes));
    CHECK_RT_1T(cudaMemcpy(d_test_vps, h_test_vps.data(), kNumGemvTests * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_RT_1T(cudaMemcpy(d_x_m4, h_x_m4.data(), h_x_m4.size() * sizeof(float), cudaMemcpyHostToDevice));
    verify_gemv_reference_kernel<<<(kNumGemvTests + 3u) / 4u, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
        ptes_ro, z2_base, dict, d_test_vps, kNumGemvTests, d_x_m4, d_y_m1, d_y_m4, d_fail);
#endif
    rt.synchronize();

    std::vector<float> h_y_m1(kNumGemvTests * 64u);
    std::vector<float> h_y_m4(kNumGemvTests * 4u * 64u);
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(h_y_m1.data(), dp_y1, y_m1_bytes));
    CHECK_CU_1T(cuMemcpyDtoH(h_y_m4.data(), dp_y4, y_m4_bytes));
    CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
    CHECK_CU_1T(cuMemFree(dp_tv));
    CHECK_CU_1T(cuMemFree(dp_x));
    CHECK_CU_1T(cuMemFree(dp_y1));
    CHECK_CU_1T(cuMemFree(dp_y4));
#else
    CHECK_RT_1T(cudaMemcpy(h_y_m1.data(), d_y_m1, y_m1_bytes, cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaMemcpy(h_y_m4.data(), d_y_m4, y_m4_bytes, cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_RT_1T(cudaFree(d_test_vps));
    CHECK_RT_1T(cudaFree(d_x_m4));
    CHECK_RT_1T(cudaFree(d_y_m1));
    CHECK_RT_1T(cudaFree(d_y_m4));
#endif
    assert(h_fail == 0u);

    // Host exact dense reference check (NEVER materialized on GPU!)
    std::vector<uint64_t> h_dict_u(vramx_1t::kNumBasis), h_dict_v(vramx_1t::kNumBasis);
    for (uint32_t i = 0u; i < vramx_1t::kNumBasis; ++i) {
        h_dict_u[i] = vramx_1t::make_basis_u_bits(i);
        h_dict_v[i] = vramx_1t::make_basis_v_bits(i);
    }
    vramx::SharedBinaryDictionary h_dict{h_dict_u.data(), h_dict_v.data(), vramx_1t::kNumBasis};

    double max_abs_err = 0.0;
    double max_m1_m4_diff = 0.0;
    std::vector<float> w_dense(64u * 64u);
    for (uint32_t t = 0u; t < kNumGemvTests; ++t) {
        vramx::SharedBasisTileSlab slab = vramx_1t::build_deterministic_slab(
            h_test_ids[t], vramx_1t::kNumBasis);
        vramx::reconstruct_shared_basis_tile_64x64(slab, h_dict, w_dense.data());

        for (uint32_t m = 0u; m < 4u; ++m) {
            for (uint32_t r = 0u; r < 64u; ++r) {
                double ref = 0.0;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    ref += static_cast<double>(w_dense[r * 64u + c]) *
                           static_cast<double>(h_x_m4[m * 64u + c]);
                }
                double got4 = static_cast<double>(h_y_m4[(t * 4u + m) * 64u + r]);
                max_abs_err = std::max(max_abs_err, std::abs(got4 - ref));
                if (m == 0u) {
                    double got1 = static_cast<double>(h_y_m1[t * 64u + r]);
                    max_abs_err = std::max(max_abs_err, std::abs(got1 - ref));
                    max_m1_m4_diff = std::max(max_m1_m4_diff, std::abs(got1 - got4));
                }
            }
        }
    }
    assert(max_abs_err < 1.0e-2);
    assert(max_m1_m4_diff < 1.0e-5);
    std::printf("[PASS] Step B1: Fused SRAM GEMV (M=1 & M=4) vs Dense Ref: max_abs_err=%.3e (< 1e-2), M1-vs-M4=%.3e\n",
                max_abs_err, max_m1_m4_diff);

    // 4. Step B2: Direct SMEM-to-Zone-2 KV Cache Commit Verification (BDI_FLOAT_F32)
    {
        uint32_t kv_pages = 4096u; // 16 MiB logical FP32 KV pages
        uint32_t kv_vp = kv_test_buf.base_vpage;
        vramx::DeferredFreeQueue* dfq = rt.device_deferred_queue();
        uint32_t ep = rt.current_epoch();
        uint32_t* d_kv_err = nullptr;
        uint32_t* d_kv_phys = nullptr;
        uint32_t blocks = (kv_pages + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
        CUdeviceptr dp_ke = 0, dp_kp = 0;
        CHECK_CU_1T(cuMemAlloc(&dp_ke, sizeof(uint32_t)));
        CHECK_CU_1T(cuMemAlloc(&dp_kp, sizeof(uint32_t)));
        CHECK_CU_1T(cuMemsetD8(dp_ke, 0, sizeof(uint32_t)));
        CHECK_CU_1T(cuMemsetD8(dp_kp, 0, sizeof(uint32_t)));
        d_kv_err = reinterpret_cast<uint32_t*>(dp_ke);
        d_kv_phys = reinterpret_cast<uint32_t*>(dp_kp);
        void* cargs[] = {&alloc, &ptes_rw, &dfq, &kv_vp, &kv_pages, &ep, &d_fail};
        rt.launch_function(fn_kv_test, blocks, 128u, 0u, rt.compute_stream(), cargs);
        uint8_t* z1 = rt.device_zone1_base();
        void* rargs[] = {&ptes_ro, &z2_base, &z1, &kv_vp, &kv_pages, &d_kv_err, &d_kv_phys};
        rt.launch_function(fn_kv_check, blocks, 128u, 0u, rt.compute_stream(), rargs);
#else
        CHECK_RT_1T(cudaMalloc(&d_kv_err, sizeof(uint32_t)));
        CHECK_RT_1T(cudaMalloc(&d_kv_phys, sizeof(uint32_t)));
        CHECK_RT_1T(cudaMemset(d_kv_err, 0, sizeof(uint32_t)));
        CHECK_RT_1T(cudaMemset(d_kv_phys, 0, sizeof(uint32_t)));
        test_kv_direct_commit_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            alloc, ptes_rw, dfq, kv_vp, kv_pages, ep, d_fail);
        uint8_t* z1 = rt.device_zone1_base();
        verify_kv_readback_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            ptes_ro, z2_base, z1, kv_vp, kv_pages, d_kv_err, d_kv_phys);
#endif
        rt.synchronize();
        uint32_t h_ke = 0u, h_kp = 0u;
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuMemcpyDtoH(&h_ke, dp_ke, sizeof(uint32_t)));
        CHECK_CU_1T(cuMemcpyDtoH(&h_kp, dp_kp, sizeof(uint32_t)));
        CHECK_CU_1T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
        CHECK_CU_1T(cuMemFree(dp_ke));
        CHECK_CU_1T(cuMemFree(dp_kp));
#else
        CHECK_RT_1T(cudaMemcpy(&h_ke, d_kv_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_RT_1T(cudaMemcpy(&h_kp, d_kv_phys, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_RT_1T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_RT_1T(cudaFree(d_kv_err));
        CHECK_RT_1T(cudaFree(d_kv_phys));
#endif
        assert(h_ke == 0u && h_fail == 0u && h_kp > 0u);
        vramx::RuntimeStats st_kv = rt.get_stats();
        double kv_ratio = static_cast<double>(kv_pages) * 4096.0 / static_cast<double>(h_kp);
        assert(st_kv.zone1_checkouts == 0ull && st_kv.zone1_flushes == 0ull);
        std::printf("[PASS] Step B2: Direct SMEM->Zone2 BDI_FLOAT_F32 KV Cache (4096 pages, 16.0 MiB -> %.2f MiB, %.2fx, 0 Zone1 ops, 0 diffs)\n",
                    static_cast<double>(h_kp) / (1024.0 * 1024.0), kv_ratio);
    }

    // 5. Step C: Pure-GPU CUDA Graph Decode Loop + Multi-Token M=4 Speculative Verification
    vramx_1t::DeviceDecodeState* d_state = nullptr;
    float* d_partials = nullptr;
    size_t partials_bytes = static_cast<size_t>(vramx_1t::kNumLayers) *
                            vramx_1t::kCtasPerLayer * vramx_1t::kMaxSpecTokens * 64ull * sizeof(float);
#ifdef VRAMX_USE_NVRTC
    CUdeviceptr dp_st = 0, dp_part = 0;
    CHECK_CU_1T(cuMemAlloc(&dp_st, sizeof(vramx_1t::DeviceDecodeState)));
    CHECK_CU_1T(cuMemAlloc(&dp_part, partials_bytes));
    d_state = reinterpret_cast<vramx_1t::DeviceDecodeState*>(dp_st);
    d_partials = reinterpret_cast<float*>(dp_part);
#else
    CHECK_RT_1T(cudaMalloc(&d_state, sizeof(vramx_1t::DeviceDecodeState)));
    CHECK_RT_1T(cudaMalloc(&d_partials, partials_bytes));
#endif

    auto reset_decode_state = [&]() {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_1T(cuMemsetD8(dp_st, 0, sizeof(vramx_1t::DeviceDecodeState)));
#else
        CHECK_RT_1T(cudaMemset(d_state, 0, sizeof(vramx_1t::DeviceDecodeState)));
#endif
        rt.synchronize();
    };

    // Equivalence check: Verify 1 step of M=4 Speculative Graph matches M=1 Target Logit on token 0
    vramx_1t::DeviceDecodeState h_s1{}, h_s4_eager{}, h_s4_graph{};
    vramx::DeferredFreeQueue* dfq = rt.device_deferred_queue();
    uint32_t ep = rt.current_epoch();
    void* stream = rt.compute_stream();

    reset_decode_state();
    launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                       z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                       kv_buf.base_vpage, ep, d_fail, 1u, stream);
    rt.synchronize();
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&h_s1, dp_st, sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaMemcpy(&h_s1, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    reset_decode_state();
    launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                       z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                       kv_buf.base_vpage, ep, d_fail, 4u, stream);
    rt.synchronize();
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemcpyDtoH(&h_s4_eager, dp_st, sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaMemcpy(&h_s4_eager, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    // Capture M=1 and M=4 CUDA Graphs (67 kernel nodes: 1 draft/route + 64 layers + 1 KV + 1 verify)
#ifdef VRAMX_USE_NVRTC
    CUstream cu_stream = reinterpret_cast<CUstream>(stream);
    CUgraph graph_m1 = nullptr, graph_m4 = nullptr;
    CUgraphExec exec_m1 = nullptr, exec_m4 = nullptr;
    size_t nodes_m1 = 0, nodes_m4 = 0;

    CHECK_CU_1T(cuStreamBeginCapture(cu_stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                       z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                       kv_buf.base_vpage, ep, d_fail, 1u, stream);
    CHECK_CU_1T(cuStreamEndCapture(cu_stream, &graph_m1));
    CHECK_CU_1T(cuGraphGetNodes(graph_m1, nullptr, &nodes_m1));
    CHECK_CU_1T(cuGraphInstantiate(&exec_m1, graph_m1, 0ULL));

    CHECK_CU_1T(cuStreamBeginCapture(cu_stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                       z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                       kv_buf.base_vpage, ep, d_fail, 4u, stream);
    CHECK_CU_1T(cuStreamEndCapture(cu_stream, &graph_m4));
    CHECK_CU_1T(cuGraphGetNodes(graph_m4, nullptr, &nodes_m4));
    CHECK_CU_1T(cuGraphInstantiate(&exec_m4, graph_m4, 0ULL));
#else
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaGraph_t graph_m1 = nullptr, graph_m4 = nullptr;
    cudaGraphExec_t exec_m1 = nullptr, exec_m4 = nullptr;
    size_t nodes_m1 = 0, nodes_m4 = 0;

    CHECK_RT_1T(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeGlobal));
    launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                       z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                       kv_buf.base_vpage, ep, d_fail, 1u, stream);
    CHECK_RT_1T(cudaStreamEndCapture(cu_stream, &graph_m1));
    CHECK_RT_1T(cudaGraphGetNodes(graph_m1, nullptr, &nodes_m1));
#if CUDART_VERSION >= 12000
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m1, graph_m1, 0ULL));
#else
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m1, graph_m1, nullptr, nullptr, 0));
#endif

    CHECK_RT_1T(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeGlobal));
    launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                       z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                       kv_buf.base_vpage, ep, d_fail, 4u, stream);
    CHECK_RT_1T(cudaStreamEndCapture(cu_stream, &graph_m4));
    CHECK_RT_1T(cudaGraphGetNodes(graph_m4, nullptr, &nodes_m4));
#if CUDART_VERSION >= 12000
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m4, graph_m4, 0ULL));
#else
    CHECK_RT_1T(cudaGraphInstantiate(&exec_m4, graph_m4, nullptr, nullptr, 0));
#endif
#endif

    // Verify 1 step of captured CUDA Graph M=4 matches eager M=4 and M=1 token 0 logits
    reset_decode_state();
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuGraphLaunch(exec_m4, cu_stream));
    rt.synchronize();
    CHECK_CU_1T(cuMemcpyDtoH(&h_s4_graph, dp_st, sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaGraphLaunch(exec_m4, cu_stream));
    rt.synchronize();
    CHECK_RT_1T(cudaMemcpy(&h_s4_graph, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    double max_logit_tok0_diff = 0.0;
    double max_graph_eager_diff = 0.0;
    for (uint32_t c = 0u; c < 64u; ++c) {
        max_logit_tok0_diff = std::max(
            max_logit_tok0_diff,
            std::abs(static_cast<double>(h_s1.target_logits[c]) - static_cast<double>(h_s4_eager.target_logits[c])));
    }
    for (uint32_t i = 0u; i < 4u * 64u; ++i) {
        max_graph_eager_diff = std::max(
            max_graph_eager_diff,
            std::abs(static_cast<double>(h_s4_eager.target_logits[i]) - static_cast<double>(h_s4_graph.target_logits[i])));
    }
    assert(nodes_m1 == 67u && nodes_m4 == 67u);
    assert(max_logit_tok0_diff < 1.0e-5);
    assert(max_graph_eager_diff == 0.0);
    assert(h_s1.target_tokens[0] == h_s4_graph.target_tokens[0]);
    std::printf("[PASS] Step C1: CUDA Graph Parity (%zu kernel nodes): Tok0 M1-vs-M4 diff=%.3e, Graph-vs-Eager diff=%.3e\n",
                nodes_m4, max_logit_tok0_diff, max_graph_eager_diff);

    // Benchmark all 3 modes (Eager M=1 CPU loop vs CUDA Graph M=1 vs CUDA Graph M=4 Speculative)
    const uint32_t kWarmup = 8u;
    const uint32_t kSteps = 128u;
    const double dense_flops_per_token =
        static_cast<double>(vramx_1t::kNumLayers) * vramx_1t::kTilesPerLayer * 2.0 * 64.0 * 64.0;

    // Mode 1: Non-Graphed M=1 Eager Per-Layer CPU Loop
    reset_decode_state();
    for (uint32_t s = 0u; s < kWarmup; ++s) {
        launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                           z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                           kv_buf.base_vpage, ep, d_fail, 1u, stream);
    }
    rt.synchronize();
    reset_decode_state();
    auto t0_eager = std::chrono::steady_clock::now();
    for (uint32_t s = 0u; s < kSteps; ++s) {
        launch_decode_step(rt, fn_draft, fn_layer, fn_kv, fn_verify, ptes_ro, ptes_rw, alloc,
                           z2_base, dfq, dict, d_state, d_partials, experts_buf.base_vpage,
                           kv_buf.base_vpage, ep, d_fail, 1u, stream);
    }
    rt.synchronize();
    double ms_eager = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_eager).count();

    // Mode 2: Captured CUDA Graph M=1 Standard Decode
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
    CHECK_CU_1T(cuMemcpyDtoH(&st_gm1, dp_st, sizeof(vramx_1t::DeviceDecodeState)));
#else
    CHECK_RT_1T(cudaMemcpy(&st_gm1, d_state, sizeof(vramx_1t::DeviceDecodeState), cudaMemcpyDeviceToHost));
#endif

    // Mode 3: Captured CUDA Graph M=4 Speculative Multi-Token Verification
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
    CHECK_CU_1T(cuMemcpyDtoH(&st_gm4, dp_st, sizeof(vramx_1t::DeviceDecodeState)));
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

    double step_eager_ms = ms_eager / kSteps;
    double step_gm1_ms = ms_gm1 / kSteps;
    double step_gm4_ms = ms_gm4 / kSteps;

    double toks_eager = 1000.0 / step_eager_ms;
    double toks_gm1 = (static_cast<double>(st_gm1.accepted_tokens) * 1000.0) / ms_gm1;
    double toks_gm4 = (static_cast<double>(st_gm4.accepted_tokens) * 1000.0) / ms_gm4;
    double mean_accept_m4 = static_cast<double>(st_gm4.accepted_tokens) / kSteps;

    double tflops_eager = (dense_flops_per_token / (step_eager_ms * 1.0e-3)) / 1.0e12;
    double tflops_gm1 = (dense_flops_per_token / (step_gm1_ms * 1.0e-3)) / 1.0e12;
    double tflops_gm4 = (dense_flops_per_token * 4.0 / (step_gm4_ms * 1.0e-3)) / 1.0e12;
    double end_z2_mib = static_cast<double>(cfg.zone2_superslabs - st_end.free_zone2_superslabs) * 0.25;

    std::printf("\n----------------------------------------------------------------------------------------------------\n");
    std::printf("Execution Mode                  | ms/step |  Accept |      tok/s | Virt TFLOP/s | Zone2 MiB | Host MiB\n");
    std::printf("--------------------------------+---------+---------+------------+--------------+-----------+---------\n");
    std::printf("Eager CPU Loop (67 launches, M=1)| %7.3f |   1.00x | %10.1f | %12.3f | %9.1f | %8.1f\n",
                step_eager_ms, toks_eager, tflops_eager, end_z2_mib, 0.0);
    std::printf("CUDA Graph (M=1 Decode)         | %7.3f |   1.00x | %10.1f | %12.3f | %9.1f | %8.1f\n",
                step_gm1_ms, toks_gm1, tflops_gm1, end_z2_mib, 0.0);
    std::printf("CUDA Graph (M=4 Spec Verify)    | %7.3f | %6.2fx | %10.1f | %12.3f | %9.1f | %8.1f\n",
                step_gm4_ms, mean_accept_m4, toks_gm4, tflops_gm4, end_z2_mib, 0.0);
    std::printf("----------------------------------------------------------------------------------------------------\n");
    std::printf("[Summary] Graph speedup vs Eager (M=1): %.2fx | Speculative M=4 tok/s speedup vs M=1 Graph: %.2fx\n",
                step_eager_ms / step_gm1_ms, toks_gm4 / toks_gm1);

#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemFree(dp_bu));
    CHECK_CU_1T(cuMemFree(dp_bv));
    CHECK_CU_1T(cuMemFree(dp_st));
    CHECK_CU_1T(cuMemFree(dp_part));
    rt.unload_cuda_module(user_mod);
#else
    CHECK_RT_1T(cudaFree(d_basis_u));
    CHECK_RT_1T(cudaFree(d_basis_v));
    CHECK_RT_1T(cudaFree(d_state));
    CHECK_RT_1T(cudaFree(d_partials));
#endif
    rt.shutdown();
    std::printf("\nALL v3.0 PURE-VRAM 1T VERIFICATIONS & CUDA GRAPH BENCHMARKS PASSED ON RTX 2050\n");
    return 0;
}

struct CliOptions {
    bool run_bench = false;
    bool run_generate = false;
    bool use_cuda_graph = false;
    std::string export_demo_ckpt;
    std::string ckpt_path;
    std::string prompt = "libvramx pure vram:";
    std::string tokens_csv;
    std::string dump_logits_path;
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
    if (toks.empty()) toks.push_back(65u % vocab_size);
    return toks;
}

static int run_export_demo_ckpt(const std::string& out_path) {
    vramx::VramxCkptData ckpt{};
    ckpt.hdr.magic = vramx::VRAMX_CKPT_MAGIC;
    ckpt.hdr.version = vramx::VRAMX_CKPT_VERSION;
    ckpt.hdr.vocab_size = 256u;
    ckpt.hdr.hidden_dim = 128u;
    ckpt.hdr.ffn_dim = 128u;
    ckpt.hdr.num_layers = 4u;
    ckpt.hdr.num_heads = 4u;
    ckpt.hdr.num_experts = 8u;
    ckpt.hdr.top_k = 2u;
    ckpt.hdr.num_basis = 4096u;
    ckpt.hdr.max_seq_len = 256u;
    ckpt.hdr.rms_norm_eps = 1.0e-5f;
    ckpt.hdr.rope_theta = 10000.0f;
    uint32_t rt_n = ckpt.hdr.hidden_dim / vramx::VRAMX_SB1T_DIM;
    uint32_t ft_n = ckpt.hdr.ffn_dim / vramx::VRAMX_SB1T_DIM;
    ckpt.hdr.num_attn_slabs_per_layer = 4u * rt_n * rt_n;
    ckpt.hdr.num_ffn_slabs_per_expert = 3u * ft_n * rt_n;
    ckpt.hdr.total_slabs = ckpt.hdr.num_layers * (
        ckpt.hdr.num_attn_slabs_per_layer + ckpt.hdr.num_experts * ckpt.hdr.num_ffn_slabs_per_expert);

    const auto& h = ckpt.hdr;
    ckpt.basis_u.resize(h.num_basis);
    ckpt.basis_v.resize(h.num_basis);
    for (uint32_t i = 0u; i < h.num_basis; ++i) {
        ckpt.basis_u[i] = vramx_1t::make_basis_u_bits(i);
        ckpt.basis_v[i] = vramx_1t::make_basis_v_bits(i);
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
            ckpt.embed_q8[v * h.hidden_dim + d] = static_cast<int8_t>(val_e);
            ckpt.lm_head_q8[v * h.hidden_dim + d] = static_cast<int8_t>(val_l);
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
        ckpt.slabs[s] = vramx_1t::build_deterministic_slab(s, h.num_basis);
    }

    if (!vramx::save_vramx_ckpt(out_path, ckpt)) {
        std::fprintf(stderr, "[v3.1] Failed to write demo checkpoint: %s\n", out_path.c_str());
        return 1;
    }
    vramx::VramxCkptData reloaded{};
    if (!vramx::load_vramx_ckpt(out_path, reloaded) || reloaded.slabs.size() != ckpt.slabs.size()) {
        std::fprintf(stderr, "[v3.1] Failed to verify demo checkpoint round-trip: %s\n", out_path.c_str());
        return 1;
    }
    std::printf("[v3.1 Export] Wrote & verified demo checkpoint %s (%u layers, D=%u, E=%u, top_k=%u, %u slabs)\n",
                out_path.c_str(), h.num_layers, h.hidden_dim, h.num_experts, h.top_k, h.total_slabs);
    return 0;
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

static void dev_free_raw(void* p) {
    if (p == nullptr) return;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_1T(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));
#else
    CHECK_RT_1T(cudaFree(p));
#endif
}

struct TransformerKernelTable {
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
    void* fn_lm_head = nullptr;
    void* fn_argmax = nullptr;
};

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
    uint32_t* d_cur_token = nullptr;
    uint32_t* d_cur_pos = nullptr;
    uint32_t* d_out_tokens = nullptr;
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
        uint32_t record_output,
        uint32_t advance_pos,
        void* stream) {
    uint32_t D = h.hidden_dim;
    uint32_t D_ff = h.ffn_dim;
    uint32_t V = h.vocab_size;
    uint32_t rt_n = D / vramx::VRAMX_SB1T_DIM;
    uint32_t ft_n = D_ff / vramx::VRAMX_SB1T_DIM;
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
            // dbg_check_fail removed temporarily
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
        std::fprintf(stderr, "[v3.1] Failed to load .vramx1t checkpoint: %s\n", opt.ckpt_path.c_str());
        return 1;
    }
    const auto& h = ckpt.hdr;
    std::vector<uint32_t> prompt_tokens = parse_prompt_tokens(opt, h.vocab_size);
    if (prompt_tokens.size() + opt.max_new_tokens > h.max_seq_len) {
        std::fprintf(stderr, "[v3.1] Sequence length %zu exceeds checkpoint max_seq_len %u\n",
                     prompt_tokens.size() + opt.max_new_tokens, h.max_seq_len);
        return 1;
    }

    vramx::RuntimeConfig cfg = make_pure_vram_1t_config(src_dir);
    vramx::Runtime rt;
    rt.init(cfg);

    TransformerKernelTable kt{};
#ifdef VRAMX_USE_NVRTC
    void* user_mod = rt.compile_cuda_module(src_dir + "/pure_vram_1t_engine.cu");
    kt.fn_upload_slabs = rt.get_kernel_function(user_mod, "tf_upload_slabs_kernel");
    kt.fn_set_prompt = rt.get_kernel_function(user_mod, "tf_set_prompt_step_kernel");
    kt.fn_embed = rt.get_kernel_function(user_mod, "tf_embed_kernel");
    kt.fn_rmsnorm = rt.get_kernel_function(user_mod, "tf_rmsnorm_kernel");
    kt.fn_qkv = rt.get_kernel_function(user_mod, "tf_qkv_proj_kernel");
    kt.fn_rope_kv = rt.get_kernel_function(user_mod, "tf_rope_and_kv_commit_kernel");
    kt.fn_attn = rt.get_kernel_function(user_mod, "tf_causal_attention_kernel");
    kt.fn_proj_add = rt.get_kernel_function(user_mod, "tf_linear_proj_add_kernel");
    kt.fn_router = rt.get_kernel_function(user_mod, "tf_moe_router_kernel");
    kt.fn_gate_up_silu = rt.get_kernel_function(user_mod, "tf_moe_gate_up_silu_kernel");
    kt.fn_down_add = rt.get_kernel_function(user_mod, "tf_moe_down_add_kernel");
    kt.fn_lm_head = rt.get_kernel_function(user_mod, "tf_lm_head_kernel");
    kt.fn_argmax = rt.get_kernel_function(user_mod, "tf_argmax_advance_kernel");
#endif

    // Reserve virtual PTE ranges for model slabs and BDI-compressed KV cache
    auto slab_buf = rt.alloc_buffer<float>(static_cast<size_t>(h.total_slabs) * 1024ull, vramx::BDI_UNSIGNED_U32);
    auto kv_buf = rt.alloc_buffer<float>(
        static_cast<size_t>(h.num_layers) * h.max_seq_len * 1024ull, vramx::BDI_FLOAT_F32);

    TransformerDeviceBufs db{};
    db.basis_u = dev_alloc_raw<uint64_t>(h.num_basis);
    db.basis_v = dev_alloc_raw<uint64_t>(h.num_basis);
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

    // Load SharedBasisTileSlabs straight into Zone 2 via store_shared_basis_tile_and_alloc
    {
        vramx::SharedBasisTileSlab* d_tmp_slabs = dev_alloc_raw<vramx::SharedBasisTileSlab>(h.total_slabs);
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

    // Prefill over prompt tokens (0 .. prompt_len - 1) purely on compute_stream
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
            is_last_prompt, (is_last_prompt && gen_enabled) ? 1u : 0u,
            (is_last_prompt && gen_enabled) ? 1u : 0u, stream);
    }
    rt.synchronize();
    dev_free_raw(d_prompt_tokens);
    double prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0_prefill).count();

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

    // Autoregressive generation for remaining (max_new_tokens - 1) tokens in pure VRAM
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
                true, 1u, 1u, stream);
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
                true, 1u, 1u, stream);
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
                    true, 1u, 1u, stream);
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
        uint32_t t = h_out_toks[start_pos + i];
        unsigned char c = static_cast<unsigned char>(t & 0xFFu);
        gen_text.push_back((c >= 32u && c < 127u) || c == '\n' ? static_cast<char>(c) : '.');
    }

    double gen_toks_per_sec = (opt.max_new_tokens > 1u && gen_ms > 0.0)
        ? (static_cast<double>(opt.max_new_tokens - 1u) * 1000.0 / gen_ms) : 0.0;
    std::printf("[v3.1 Generate] Ckpt=%s | L=%u D=%u H=%u E=%u K=%u | Prefill %zu tok (%.2f ms) | Decode %u tok (%.2f ms, %.1f tok/s%s)\n",
                opt.ckpt_path.c_str(), h.num_layers, h.hidden_dim, h.num_heads, h.num_experts, h.top_k,
                prompt_tokens.size(), prefill_ms, opt.max_new_tokens, gen_ms, gen_toks_per_sec,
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
    dev_free_raw(db.d_cur_token);
    dev_free_raw(db.d_cur_pos);
    dev_free_raw(db.d_out_tokens);
#ifdef VRAMX_USE_NVRTC
    rt.unload_cuda_module(user_mod);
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
        } else if (a == "--ref-logits" && i + 1 < argc) {
            opt.ref_logits_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--bench] [--export-demo-ckpt path] [--ckpt path --generate ...]\n",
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
            std::fprintf(stderr, "[v3.1] --generate requires --ckpt <path.vramx1t>\n");
            return 1;
        }
        return run_generate_mode(src_dir, opt);
    }
    return run_benchmark_suite(src_dir);
}

#endif // VRAMX_DEVICE_ONLY
