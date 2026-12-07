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
#include <sstream>
#include <string>
#include <vector>

#include "runtime.hpp"
#endif

#include "bdi_codec.cuh"
#include "page_view.cuh"
#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

// ============================================================================
// Device Kernels (Shared for Native, UM, and libvramx under nvcc & NVRTC)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

__device__ __forceinline__ float gen_stencil_f32(uint32_t page_id, uint32_t elem) {
    // 298.15 K thermal grid with smooth sub-tile deltas (~2.67x-3x BDI_FLOAT_F32)
    float base_t = 298.15f + static_cast<float>(page_id & 31u) * 0.01f;
    uint32_t step = (elem & 31u) * 4u;
    return base_t + static_cast<float>(step) * 3.0517578e-5f;
}

__device__ __forceinline__ uint32_t gen_radix_key(uint32_t page_id, uint32_t elem) {
    // Bijection of 1,024 slots/page -> 4 keys per bucket 0..255 with clustered high bits
    uint32_t perm = (elem * 313u + page_id * 17u) & 1023u;
    uint32_t bucket = perm & 255u;
    uint32_t hi_base = 0x1000u + (page_id & 15u);
    return (hi_base << 8) | bucket;
}

__device__ __forceinline__ float gen_graph_prop(uint32_t page_id, uint32_t elem) {
    float base_t = 298.15f + static_cast<float>(page_id & 63u) * 0.005f;
    return base_t + static_cast<float>((elem & 31u) * 2u) * 3.0517578e-5f;
}

__device__ __forceinline__ uint32_t gen_incomp_u32(uint32_t page_id, uint32_t elem) {
    uint32_t x = (page_id * 747796405u) ^ (elem * 2891336453u) ^ 0xA5A55A5Au;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return x;
}

// ----------------------------------------------------------------------------
// Baseline (Native / UM) Kernels
// ----------------------------------------------------------------------------
extern "C" __global__ void baseline_init_stencil_kernel(
        float* grid, uint32_t start_page, uint32_t page_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = page_count * vramx::VRAMX_PAGE_WORDS;
    if (tid >= total) return;
    uint32_t rel_page = start_page + (tid >> 10);
    uint32_t elem = tid & 1023u;
    grid[tid] = gen_stencil_f32(rel_page, elem);
}

extern "C" __global__ void baseline_stencil_7pt_kernel(
        const float* grid_in,
        float* grid_out,
        uint32_t nz,
        uint32_t z_start,
        uint32_t z_count) {
    // 1 warp per (tx, ty, z) 32x32x1 tile (64 tiles per Z-slice)
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t total_tiles = z_count * 64u;
    if (global_warp >= total_tiles) return;

    uint32_t rel_z = global_warp >> 6;
    uint32_t tile_xy = global_warp & 63u;
    uint32_t tx = tile_xy & 7u;
    uint32_t ty = tile_xy >> 3;
    uint32_t z = z_start + rel_z;

    uint32_t zm = (z > 0u) ? (z - 1u) : 0u;
    uint32_t zp = (z + 1u < nz) ? (z + 1u) : (nz - 1u);
    uint32_t txm = (tx > 0u) ? (tx - 1u) : 0u;
    uint32_t txp = (tx < 7u) ? (tx + 1u) : 7u;
    uint32_t tym = (ty > 0u) ? (ty - 1u) : 0u;
    uint32_t typ = (ty < 7u) ? (ty + 1u) : 7u;

    const float* p_c  = grid_in + (static_cast<uint64_t>(z * 64u + ty * 8u + tx) << 10);
    const float* p_zm = grid_in + (static_cast<uint64_t>(zm * 64u + ty * 8u + tx) << 10);
    const float* p_zp = grid_in + (static_cast<uint64_t>(zp * 64u + ty * 8u + tx) << 10);
    const float* p_xm = grid_in + (static_cast<uint64_t>(z * 64u + ty * 8u + txm) << 10);
    const float* p_xp = grid_in + (static_cast<uint64_t>(z * 64u + ty * 8u + txp) << 10);
    const float* p_ym = grid_in + (static_cast<uint64_t>(z * 64u + tym * 8u + tx) << 10);
    const float* p_yp = grid_in + (static_cast<uint64_t>(z * 64u + typ * 8u + tx) << 10);
    float* p_out      = grid_out + (static_cast<uint64_t>(rel_z * 64u + ty * 8u + tx) << 10);

    for (uint32_t y = 0u; y < 32u; ++y) {
        uint32_t idx = y * 32u + lane;
        float c = p_c[idx];
        float v_xm = (lane > 0u) ? p_c[idx - 1u] : ((tx > 0u) ? p_xm[y * 32u + 31u] : c);
        float v_xp = (lane < 31u) ? p_c[idx + 1u] : ((tx < 7u) ? p_xp[y * 32u + 0u] : c);
        float v_ym = (y > 0u) ? p_c[(y - 1u) * 32u + lane] : ((ty > 0u) ? p_ym[31u * 32u + lane] : c);
        float v_yp = (y < 31u) ? p_c[(y + 1u) * 32u + lane] : ((ty < 7u) ? p_yp[0u * 32u + lane] : c);
        float v_zm = p_zm[idx];
        float v_zp = p_zp[idx];
        p_out[idx] = (2.0f * c + v_xm + v_xp + v_ym + v_yp + v_zm + v_zp) * 0.125f;
    }
}

extern "C" __global__ void baseline_init_radix_kernel(
        uint32_t* keys, uint32_t start_page, uint32_t page_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = page_count * vramx::VRAMX_PAGE_WORDS;
    if (tid >= total) return;
    keys[tid] = gen_radix_key(start_page + (tid >> 10), tid & 1023u);
}

// Step 1 (Baseline): 1 CTA per 256-page super-tile -> per-super-tile 256-bin histogram
extern "C" __global__ void baseline_radix_hist_kernel(
        const uint32_t* keys_in,
        uint32_t* st_hist,
        uint32_t start_supertile,
        uint32_t num_supertiles) {
    __shared__ uint32_t smem_hist[256];
    uint32_t st = blockIdx.x;
    if (st >= num_supertiles) return;
    for (uint32_t b = threadIdx.x; b < 256u; b += blockDim.x) {
        smem_hist[b] = 0u;
    }
    __syncthreads();

    uint64_t base = static_cast<uint64_t>(st) << 18; // 256 pages * 1024 words = 2^18
    for (uint32_t i = threadIdx.x; i < 262144u; i += blockDim.x) {
        uint32_t b = keys_in[base + i] & 0xFFu;
        atomicAdd(&smem_hist[b], 1u);
    }
    __syncthreads();

    for (uint32_t b = threadIdx.x; b < 256u; b += blockDim.x) {
        st_hist[(start_supertile + st) * 256u + b] = smem_hist[b];
    }
}

// Step 3 (Baseline): 4-warp deterministic parallel bucket scatter matching libvramx bit-for-bit
extern "C" __global__ void baseline_radix_scatter_kernel(
        const uint32_t* keys_in,
        uint32_t* keys_out,
        const uint32_t* st_bucket_page_offsets,
        uint32_t start_supertile,
        uint32_t num_supertiles) {
    __shared__ uint32_t smem_warp_off[4][256];
    uint32_t st = blockIdx.x;
    if (st >= num_supertiles) return;

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t b = lane; b < 256u; b += 32u) {
        smem_warp_off[wib][b] = 0u;
    }
    __syncwarp(0xFFFFFFFFu);

    uint64_t in_base = static_cast<uint64_t>(st) << 18;
    const uint32_t* st_offs = st_bucket_page_offsets + (start_supertile + st) * 256u;
    uint32_t p_begin = wib * 64u;
    uint32_t p_end = p_begin + 64u;

    // Pass 1: Per-warp 256-bin sub-counts across 64 disjoint pages per warp
    for (uint32_t p = p_begin; p < p_end; ++p) {
        const uint32_t* pg = keys_in + in_base + (static_cast<uint64_t>(p) << 10);
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t k = pg[c * 32u + lane];
            atomicAdd(&smem_warp_off[wib][k & 0xFFu], 1u);
        }
    }
    __syncthreads();

    // Exclusive prefix sum across the 4 warps for each bucket in Shared Memory
    for (uint32_t b = threadIdx.x; b < 256u; b += blockDim.x) {
        uint32_t c0 = smem_warp_off[0][b];
        uint32_t c1 = smem_warp_off[1][b];
        uint32_t c2 = smem_warp_off[2][b];
        smem_warp_off[0][b] = 0u;
        smem_warp_off[1][b] = c0;
        smem_warp_off[2][b] = c0 + c1;
        smem_warp_off[3][b] = c0 + c1 + c2;
    }
    __syncthreads();

    // Pass 2: All 4 warps scatter concurrently into disjoint per-warp bucket cursor slices
    for (uint32_t p = p_begin; p < p_end; ++p) {
        const uint32_t* pg = keys_in + in_base + (static_cast<uint64_t>(p) << 10);
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t k = pg[c * 32u + lane];
            uint32_t b = k & 0xFFu;
            uint32_t peers = __match_any_sync(0xFFFFFFFFu, b);
            uint32_t rank = static_cast<uint32_t>(__popc(peers & ((1u << lane) - 1u)));
            uint32_t cnt = static_cast<uint32_t>(__popc(peers));
            uint32_t leader = static_cast<uint32_t>(__ffs(peers) - 1);
            uint32_t base_cur = smem_warp_off[wib][b];
            uint32_t out_slot = base_cur + rank;
            uint64_t dst_page = static_cast<uint64_t>(st_offs[b]);
            keys_out[(dst_page << 10) + out_slot] = k;
            __syncwarp(0xFFFFFFFFu);
            if (lane == leader) {
                smem_warp_off[wib][b] = base_cur + cnt;
            }
            __syncwarp(0xFFFFFFFFu);
        }
    }
}

extern "C" __global__ void baseline_init_graph_props_kernel(
        float* props, uint32_t start_page, uint32_t page_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = page_count * vramx::VRAMX_PAGE_WORDS;
    if (tid >= total) return;
    props[tid] = gen_graph_prop(start_page + (tid >> 10), tid & 1023u);
}

extern "C" __global__ void baseline_graph_gather_kernel(
        const float* props,
        const uint32_t* targets,
        float* out_vals,
        uint32_t num_edges) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_edges) return;
    uint32_t dst_vtx = targets[tid];
    out_vals[tid] = props[dst_vtx] * 0.5f + 1.0f;
}

extern "C" __global__ void baseline_init_incomp_kernel(
        uint32_t* buf, uint32_t start_page, uint32_t page_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = page_count * vramx::VRAMX_PAGE_WORDS;
    if (tid >= total) return;
    buf[tid] = gen_incomp_u32(start_page + (tid >> 10), tid & 1023u);
}

extern "C" __global__ void baseline_incomp_transform_kernel(
        const uint32_t* in_buf, uint32_t* out_buf, uint32_t page_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = page_count * vramx::VRAMX_PAGE_WORDS;
    if (tid >= total) return;
    out_buf[tid] = in_buf[tid] ^ 0x5555AAAAu;
}

extern "C" __global__ void baseline_hash_u32_kernel(
        const uint32_t* buf, uint32_t start_elem, uint32_t count, uint64_t* out_hash) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t acc = 0ull;
    for (uint32_t i = tid; i < count; i += gridDim.x * blockDim.x) {
        uint64_t idx = static_cast<uint64_t>(start_elem) + i;
        uint64_t v = static_cast<uint64_t>(buf[i]);
        acc += (v ^ (idx * 11400714819323198485ull)) * 1315423911ull;
    }
    if (acc != 0ull) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_hash),
                  static_cast<unsigned long long>(acc));
    }
}

// ----------------------------------------------------------------------------
// libvramx Kernels
// ----------------------------------------------------------------------------
extern "C" __global__ void vramx_init_stencil_kernel(
        const vramx::VramxPTE* pte_table, uint8_t* zone1_base,
        uint32_t base_vpage, uint32_t vp_off, uint32_t page_count,
        float* native_ptr) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= page_count) return;
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    uint32_t rel_p = vp_off + gw;
    float* ptr = vramx::page_view<float>::acquire_write(
        smem_tlb[wib], pte_table, base_vpage + rel_p, zone1_base,
        nullptr, nullptr, native_ptr, rel_p);
    if (ptr == nullptr) return;
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t elem = c * 32u + lane;
        ptr[elem] = gen_stencil_f32(rel_p, elem);
    }
}

// Workload 1: 3D 7-Point Jacobi Stencil using page_view<float>::acquire_read + direct SMEM-to-Zone2 commit
extern "C" __global__ void vramx_stencil_7pt_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        const uint8_t* zone1_base,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t epoch,
        uint32_t* fail_count,
        uint32_t in_base_vpage,
        uint32_t out_base_vpage,
        uint32_t nz,
        uint32_t z_start,
        uint32_t z_count,
        const float* in_native_ptr,
        float* out_native_ptr) {
    // 2 warps/CTA -> 2 * (2*4 KB + 256 B) = 16.5 KB SMEM (3x higher SM occupancy on sm_86)
    __shared__ alignas(16) float smem_a[2][vramx::VRAMX_PAGE_WORDS];
    __shared__ alignas(16) float smem_b[2][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[2][vramx::VRAMX_WARP_TLB_ENTRIES];

    const uint8_t* zone2_base = alloc.zone2_base;
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 2u + wib;
    uint32_t total_tiles = z_count * 64u;
    if (gw >= total_tiles) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[wib];
    if (in_native_ptr == nullptr || out_native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(my_tlb);
    }

    uint32_t rel_z = gw >> 6;
    uint32_t tile_xy = gw & 63u;
    uint32_t tx = tile_xy & 7u;
    uint32_t ty = tile_xy >> 3;
    uint32_t z = z_start + rel_z;

    uint32_t zm = (z > 0u) ? (z - 1u) : 0u;
    uint32_t zp = (z + 1u < nz) ? (z + 1u) : (nz - 1u);
    uint32_t txm = (tx > 0u) ? (tx - 1u) : 0u;
    uint32_t txp = (tx < 7u) ? (tx + 1u) : 7u;
    uint32_t tym = (ty > 0u) ? (ty - 1u) : 0u;
    uint32_t typ = (ty < 7u) ? (ty + 1u) : 7u;

    uint32_t pg_c   = z  * 64u + ty  * 8u + tx;
    uint32_t pg_zm  = zm * 64u + ty  * 8u + tx;
    uint32_t pg_zp  = zp * 64u + ty  * 8u + tx;
    uint32_t pg_xm  = z  * 64u + ty  * 8u + txm;
    uint32_t pg_xp  = z  * 64u + ty  * 8u + txp;
    uint32_t pg_ym  = z  * 64u + tym * 8u + tx;
    uint32_t pg_yp  = z  * 64u + typ * 8u + tx;
    uint32_t pg_out = z  * 64u + ty  * 8u + tx;

    uint32_t vp_c   = in_base_vpage  + pg_c;
    uint32_t vp_zm  = in_base_vpage  + pg_zm;
    uint32_t vp_zp  = in_base_vpage  + pg_zp;
    uint32_t vp_xm  = in_base_vpage  + pg_xm;
    uint32_t vp_xp  = in_base_vpage  + pg_xp;
    uint32_t vp_ym  = in_base_vpage  + pg_ym;
    uint32_t vp_yp  = in_base_vpage  + pg_yp;
    uint32_t vp_out = out_base_vpage + pg_out;

    auto v_c = vramx::page_view<float>::acquire_read(
        my_tlb, pte_table, vp_c, zone2_base, zone1_base, smem_a[wib], nullptr, nullptr, in_native_ptr, pg_c);
    if (!v_c.ok) return;

    // Fetch XY halo boundary columns/rows into registers using smem_b[wib]
    float halo_xm = 0.0f, halo_xp = 0.0f, halo_ym = 0.0f, halo_yp = 0.0f;
    if (tx > 0u) {
        auto v_xm = vramx::page_view<float>::acquire_read(
            my_tlb, pte_table, vp_xm, zone2_base, zone1_base, smem_b[wib], nullptr, nullptr, in_native_ptr, pg_xm);
        halo_xm = v_xm[lane * 32u + 31u];
    }
    if (tx < 7u) {
        auto v_xp = vramx::page_view<float>::acquire_read(
            my_tlb, pte_table, vp_xp, zone2_base, zone1_base, smem_b[wib], nullptr, nullptr, in_native_ptr, pg_xp);
        halo_xp = v_xp[lane * 32u + 0u];
    }
    if (ty > 0u) {
        auto v_ym = vramx::page_view<float>::acquire_read(
            my_tlb, pte_table, vp_ym, zone2_base, zone1_base, smem_b[wib], nullptr, nullptr, in_native_ptr, pg_ym);
        halo_ym = v_ym[31u * 32u + lane];
    }
    if (ty < 7u) {
        auto v_yp = vramx::page_view<float>::acquire_read(
            my_tlb, pte_table, vp_yp, zone2_base, zone1_base, smem_b[wib], nullptr, nullptr, in_native_ptr, pg_yp);
        halo_yp = v_yp[0u * 32u + lane];
    }
    __syncwarp(0xFFFFFFFFu);

    // Compute XY sum into smem_b[wib] (now acting as smem_out), freeing smem_a[wib] for Z neighbors
    float* smem_out = smem_b[wib];
    for (uint32_t y = 0u; y < 32u; ++y) {
        uint32_t idx = y * 32u + lane;
        float c = v_c[idx];
        float xm_edge = __shfl_sync(0xFFFFFFFFu, halo_xm, static_cast<int>(y));
        float xp_edge = __shfl_sync(0xFFFFFFFFu, halo_xp, static_cast<int>(y));
        float x_m = (lane > 0u) ? v_c[idx - 1u] : ((tx > 0u) ? xm_edge : c);
        float x_p = (lane < 31u) ? v_c[idx + 1u] : ((tx < 7u) ? xp_edge : c);
        float y_m = (y > 0u) ? v_c[(y - 1u) * 32u + lane] : ((ty > 0u) ? halo_ym : c);
        float y_p = (y < 31u) ? v_c[(y + 1u) * 32u + lane] : ((ty < 7u) ? halo_yp : c);
        smem_out[idx] = 2.0f * c + x_m + x_p + y_m + y_p;
    }
    __syncwarp(0xFFFFFFFFu);

    auto v_zm = vramx::page_view<float>::acquire_read(
        my_tlb, pte_table, vp_zm, zone2_base, zone1_base, smem_a[wib], nullptr, nullptr, in_native_ptr, pg_zm);
    if (!v_zm.ok) return;
    for (uint32_t y = 0u; y < 32u; ++y) {
        uint32_t idx = y * 32u + lane;
        smem_out[idx] += v_zm[idx];
    }
    __syncwarp(0xFFFFFFFFu);

    auto v_zp = vramx::page_view<float>::acquire_read(
        my_tlb, pte_table, vp_zp, zone2_base, zone1_base, smem_a[wib], nullptr, nullptr, in_native_ptr, pg_zp);
    if (!v_zp.ok) return;
    for (uint32_t y = 0u; y < 32u; ++y) {
        uint32_t idx = y * 32u + lane;
        smem_out[idx] = (smem_out[idx] + v_zp[idx]) * 0.125f;
    }
    __syncwarp(0xFFFFFFFFu);

    vramx::page_view<float>::commit_smem_page(
        alloc, pte_table, vp_out, smem_out, vramx::BDI_FLOAT_F32, df_queue, epoch, fail_count,
        vramx::CompressionHint::AUTO, out_native_ptr, pg_out);
}

extern "C" __global__ void vramx_init_radix_kernel(
        const vramx::VramxPTE* pte_table, uint8_t* zone1_base,
        uint32_t base_vpage, uint32_t vp_off, uint32_t page_count,
        uint32_t* native_ptr) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= page_count) return;
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    uint32_t rel_p = vp_off + gw;
    uint32_t* ptr = vramx::page_view<uint32_t>::acquire_write(
        smem_tlb[wib], pte_table, base_vpage + rel_p, zone1_base,
        nullptr, nullptr, native_ptr, rel_p);
    if (ptr == nullptr) return;
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t elem = c * 32u + lane;
        ptr[elem] = gen_radix_key(rel_p, elem);
    }
}

// Workload 2 Step 1: Histogram over page_view<uint32_t> (1 CTA = 1 super-tile of 256 pages)
extern "C" __global__ void vramx_radix_hist_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t in_base_vpage,
        uint32_t start_supertile,
        uint32_t num_supertiles,
        uint32_t* st_hist,
        const uint32_t* in_native_ptr) {
    __shared__ uint32_t smem_hist[256];
    __shared__ alignas(16) uint32_t smem_pg[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t st = blockIdx.x;
    if (st >= num_supertiles) return;
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    for (uint32_t b = threadIdx.x; b < 256u; b += blockDim.x) {
        smem_hist[b] = 0u;
    }
    if (in_native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    __syncthreads();

    uint32_t st_rel_base = (start_supertile + st) * 256u;
    uint32_t st_base_page = in_base_vpage + st_rel_base;
    for (uint32_t p = wib; p < 256u; p += 4u) {
        auto view = vramx::page_view<uint32_t>::acquire_read(
            smem_tlb[wib], pte_table, st_base_page + p, zone2_base, zone1_base, smem_pg[wib],
            nullptr, nullptr, in_native_ptr, st_rel_base + p);
        if (view.ok) {
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t b = view[c * 32u + lane] & 0xFFu;
                atomicAdd(&smem_hist[b], 1u);
            }
        }
    }
    __syncthreads();

    for (uint32_t b = threadIdx.x; b < 256u; b += blockDim.x) {
        st_hist[(start_supertile + st) * 256u + b] = smem_hist[b];
    }
}

// Workload 2 Step 3: 4-warp parallel scatter into 256 disjoint Zone 1 bucket pages
extern "C" __global__ void vramx_radix_scatter_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        uint8_t* zone1_base,
        uint32_t in_base_vpage,
        uint32_t out_base_vpage,
        const uint32_t* st_bucket_page_offsets,
        uint32_t start_supertile,
        uint32_t num_supertiles,
        const uint32_t* in_native_ptr,
        uint32_t* out_native_ptr) {
    __shared__ uint32_t smem_warp_off[4][256];
    __shared__ uint32_t* smem_out_ptrs[256];
    __shared__ alignas(16) uint32_t smem_pg[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t st = blockIdx.x;
    if (st >= num_supertiles) return;

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    if (in_native_ptr == nullptr || out_native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    for (uint32_t b = lane; b < 256u; b += 32u) {
        smem_warp_off[wib][b] = 0u;
    }

    const uint32_t* st_offs = st_bucket_page_offsets + (start_supertile + st) * 256u;
    // Resolve all 256 disjoint destination Zone 1 / native page pointers concurrently across the 4 warps
    for (uint32_t b = wib * 64u; b < (wib + 1u) * 64u; ++b) {
        uint32_t out_rel_p = st_offs[b];
        uint32_t dst_vp = out_base_vpage + out_rel_p;
        uint32_t* dst_p = vramx::page_view<uint32_t>::acquire_write(
            smem_tlb[wib], pte_table, dst_vp, zone1_base,
            nullptr, nullptr, out_native_ptr, out_rel_p);
        if (lane == 0u) {
            smem_out_ptrs[b] = dst_p;
        }
    }

    uint32_t st_rel_base = (start_supertile + st) * 256u;
    uint32_t st_base_page = in_base_vpage + st_rel_base;
    uint32_t p_begin = wib * 64u;
    uint32_t p_end = p_begin + 64u;

    // Pass 1: Per-warp 256-bin sub-counts across 64 disjoint input pages per warp
    for (uint32_t p = p_begin; p < p_end; ++p) {
        auto view = vramx::page_view<uint32_t>::acquire_read(
            smem_tlb[wib], pte_table, st_base_page + p, zone2_base, zone1_base, smem_pg[wib],
            nullptr, nullptr, in_native_ptr, st_rel_base + p);
        if (!view.ok) continue;
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t k = view[c * 32u + lane];
            atomicAdd(&smem_warp_off[wib][k & 0xFFu], 1u);
        }
    }
    __syncthreads();

    // Exclusive prefix sum across the 4 warps for each bucket in Shared Memory
    for (uint32_t b = threadIdx.x; b < 256u; b += blockDim.x) {
        uint32_t c0 = smem_warp_off[0][b];
        uint32_t c1 = smem_warp_off[1][b];
        uint32_t c2 = smem_warp_off[2][b];
        smem_warp_off[0][b] = 0u;
        smem_warp_off[1][b] = c0;
        smem_warp_off[2][b] = c0 + c1;
        smem_warp_off[3][b] = c0 + c1 + c2;
    }
    __syncthreads();

    // Pass 2: All 4 warps scatter concurrently into disjoint Zone 1 bucket slices
    for (uint32_t p = p_begin; p < p_end; ++p) {
        auto view = vramx::page_view<uint32_t>::acquire_read(
            smem_tlb[wib], pte_table, st_base_page + p, zone2_base, zone1_base, smem_pg[wib],
            nullptr, nullptr, in_native_ptr, st_rel_base + p);
        if (!view.ok) continue;

        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t k = view[c * 32u + lane];
            uint32_t b = k & 0xFFu;
            uint32_t peers = __match_any_sync(0xFFFFFFFFu, b);
            uint32_t rank = static_cast<uint32_t>(__popc(peers & ((1u << lane) - 1u)));
            uint32_t cnt = static_cast<uint32_t>(__popc(peers));
            uint32_t leader = static_cast<uint32_t>(__ffs(peers) - 1);
            uint32_t base_cur = smem_warp_off[wib][b];
            uint32_t* dst = smem_out_ptrs[b];
            if (dst != nullptr) {
                dst[base_cur + rank] = k;
            }
            __syncwarp(0xFFFFFFFFu);
            if (lane == leader) {
                smem_warp_off[wib][b] = base_cur + cnt;
            }
            __syncwarp(0xFFFFFFFFu);
        }
    }
}

extern "C" __global__ void vramx_init_graph_props_kernel(
        const vramx::VramxPTE* pte_table, uint8_t* zone1_base,
        uint32_t base_vpage, uint32_t vp_off, uint32_t page_count,
        float* native_ptr) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= page_count) return;
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    uint32_t rel_p = vp_off + gw;
    float* ptr = vramx::page_view<float>::acquire_write(
        smem_tlb[wib], pte_table, base_vpage + rel_p, zone1_base,
        nullptr, nullptr, native_ptr, rel_p);
    if (ptr == nullptr) return;
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t elem = c * 32u + lane;
        ptr[elem] = gen_graph_prop(rel_p, elem);
    }
}

// Workload 3 Phase 2: Bucketed cooperative gather over page_view<float>::acquire_read
// Each warp processes one props page bucket, decompresses it ONCE into SMEM, and
// serves all queued edge gathers targeting that page locally.
extern "C" __global__ void vramx_graph_bucketed_gather_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t props_base_vpage,
        uint32_t start_props_page,
        uint32_t num_props_pages,
        const uint32_t* page_offsets,   // CSR offsets of bucketed edges per props page
        const uint32_t* bucketed_targets,
        const uint32_t* bucketed_edge_ids,
        float* out_vals_device,         // Direct output or Zone 1 page-aligned scratch
        uint32_t* tlb_hits,
        uint32_t* tlb_misses) {
    __shared__ alignas(16) float smem_props[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= num_props_pages) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[wib];
    vramx::warp_tlb_invalidate(my_tlb);

    uint32_t props_page = start_props_page + gw;
    uint32_t begin_e = page_offsets[props_page];
    uint32_t end_e = page_offsets[props_page + 1u];
    if (begin_e >= end_e) return;

    auto view = vramx::page_view<float>::acquire_read(
        my_tlb, pte_table, props_base_vpage + props_page,
        zone2_base, zone1_base, smem_props[wib], tlb_hits, tlb_misses);
    if (!view.ok) return;

    for (uint32_t e = begin_e + lane; e < end_e; e += 32u) {
        uint32_t dst_vtx = bucketed_targets[e];
        uint32_t eid = bucketed_edge_ids[e];
        out_vals_device[eid] = view[dst_vtx & 1023u] * 0.5f + 1.0f;
    }
}

extern "C" __global__ void vramx_init_incomp_kernel(
        const vramx::VramxPTE* pte_table, uint8_t* zone1_base,
        uint32_t base_vpage, uint32_t vp_off, uint32_t page_count,
        uint32_t* native_ptr) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= page_count) return;
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    uint32_t rel_p = vp_off + gw;
    uint32_t* ptr = vramx::page_view<uint32_t>::acquire_write(
        smem_tlb[wib], pte_table, base_vpage + rel_p, zone1_base,
        nullptr, nullptr, native_ptr, rel_p);
    if (ptr == nullptr) return;
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t elem = c * 32u + lane;
        ptr[elem] = gen_incomp_u32(rel_p, elem);
    }
}

extern "C" __global__ void vramx_incomp_transform_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        uint8_t* zone1_base,
        uint32_t in_base_vpage,
        uint32_t out_base_vpage,
        uint32_t vp_off,
        uint32_t page_count,
        const uint32_t* in_native_ptr,
        uint32_t* out_native_ptr) {
    __shared__ alignas(16) uint32_t smem_in[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= page_count) return;

    if (in_native_ptr == nullptr || out_native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    uint32_t rel_p = vp_off + gw;
    auto v_in = vramx::page_view<uint32_t>::acquire_read(
        smem_tlb[wib], pte_table, in_base_vpage + rel_p, zone2_base, zone1_base, smem_in[wib],
        nullptr, nullptr, in_native_ptr, rel_p);
    uint32_t* out_ptr = vramx::page_view<uint32_t>::acquire_write(
        smem_tlb[wib], pte_table, out_base_vpage + rel_p, zone1_base,
        nullptr, nullptr, out_native_ptr, rel_p);
    if (!v_in.ok || out_ptr == nullptr) return;

    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t elem = c * 32u + lane;
        out_ptr[elem] = v_in[elem] ^ 0x5555AAAAu;
    }
}

extern "C" __global__ void vramx_hash_u32_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vp_off,
        uint32_t page_count,
        const uint32_t* native_ptr,
        uint64_t* out_hash) {
    __shared__ alignas(16) uint32_t smem_in[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    if (gw >= page_count) return;

    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(smem_tlb[wib]);
    }
    uint32_t rel_p = vp_off + gw;
    auto view = vramx::page_view<uint32_t>::acquire_read(
        smem_tlb[wib], pte_table, base_vpage + rel_p, zone2_base, zone1_base, smem_in[wib],
        nullptr, nullptr, native_ptr, rel_p);
    if (!view.ok) return;

    uint64_t acc = 0ull;
    uint64_t page_elem_base = static_cast<uint64_t>(rel_p) << 10;
    for (uint32_t c = 0u; c < 32u; ++c) {
        uint32_t elem = c * 32u + lane;
        uint64_t idx = page_elem_base + elem;
        uint64_t v = static_cast<uint64_t>(view[elem]);
        acc += (v ^ (idx * 11400714819323198485ull)) * 1315423911ull;
    }
    if (acc != 0ull) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_hash),
                  static_cast<unsigned long long>(acc));
    }
}

// Analytical bit-exact verifier for 20.0 GiB 3D Jacobi Stencil output without 20 GiB baseline RAM
extern "C" __global__ void vramx_verify_stencil_analytic_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t out_base_vpage,
        uint32_t nz,
        uint32_t z_start,
        uint32_t z_count,
        uint32_t* fail_count) {
    __shared__ alignas(16) float smem_out[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gw = blockIdx.x * 4u + wib;
    uint32_t total_tiles = z_count * 64u;
    if (gw >= total_tiles) return;

    vramx::warp_tlb_invalidate(smem_tlb[wib]);
    uint32_t z = z_start + (gw >> 6);
    uint32_t tile_xy = gw & 63u;
    uint32_t tx = tile_xy & 7u;
    uint32_t ty = tile_xy >> 3;
    uint32_t pg_c = z * 64u + ty * 8u + tx;

    auto view = vramx::page_view<float>::acquire_read(
        smem_tlb[wib], pte_table, out_base_vpage + pg_c, zone2_base, zone1_base, smem_out[wib]);
    if (!view.ok) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    uint32_t zm = (z > 0u) ? (z - 1u) : 0u;
    uint32_t zp = (z + 1u < nz) ? (z + 1u) : (nz - 1u);
    uint32_t txm = (tx > 0u) ? (tx - 1u) : 0u;
    uint32_t txp = (tx < 7u) ? (tx + 1u) : 7u;
    uint32_t tym = (ty > 0u) ? (ty - 1u) : 0u;
    uint32_t typ = (ty < 7u) ? (ty + 1u) : 7u;

    uint32_t pg_zm = zm * 64u + ty * 8u + tx;
    uint32_t pg_zp = zp * 64u + ty * 8u + tx;
    uint32_t pg_xm = z  * 64u + ty * 8u + txm;
    uint32_t pg_xp = z  * 64u + ty * 8u + txp;
    uint32_t pg_ym = z  * 64u + tym * 8u + tx;
    uint32_t pg_yp = z  * 64u + typ * 8u + tx;

    for (uint32_t y = 0u; y < 32u; ++y) {
        uint32_t idx = y * 32u + lane;
        float c   = gen_stencil_f32(pg_c, idx);
        float x_m = (lane > 0u) ? gen_stencil_f32(pg_c, idx - 1u) : ((tx > 0u) ? gen_stencil_f32(pg_xm, y * 32u + 31u) : c);
        float x_p = (lane < 31u) ? gen_stencil_f32(pg_c, idx + 1u) : ((tx < 7u) ? gen_stencil_f32(pg_xp, y * 32u + 0u) : c);
        float y_m = (y > 0u) ? gen_stencil_f32(pg_c, (y - 1u) * 32u + lane) : ((ty > 0u) ? gen_stencil_f32(pg_ym, 31u * 32u + lane) : c);
        float y_p = (y < 31u) ? gen_stencil_f32(pg_c, (y + 1u) * 32u + lane) : ((ty < 7u) ? gen_stencil_f32(pg_yp, 0u * 32u + lane) : c);
        float v_zm = gen_stencil_f32(pg_zm, idx);
        float v_zp = gen_stencil_f32(pg_zp, idx);
        float xy = 2.0f * c + x_m + x_p + y_m + y_p;
        float exp_val = ((xy + v_zm) + v_zp) * 0.125f;
        uint32_t got_bits = __float_as_uint(view[idx]);
        uint32_t exp_bits = __float_as_uint(exp_val);
        if (got_bits != exp_bits) {
            atomicAdd(fail_count, 1u);
        }
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__

// ============================================================================
// Host Benchmark Orchestrator (Native / UM-Default / UM-Prefetch / libvramx)
// ============================================================================
#ifndef VRAMX_DEVICE_ONLY

#ifdef VRAMX_USE_NVRTC
#include <cuda.h>
#include <dlfcn.h>
#include <nvrtc.h>

#define CHECK_CU_B(call)                                                               \
    do {                                                                               \
        CUresult _e = (call);                                                          \
        if (_e != CUDA_SUCCESS) {                                                      \
            const char* _s = nullptr;                                                  \
            cuGetErrorString(_e, &_s);                                                 \
            std::fprintf(stderr, "CUDA Driver error %d (%s) at %s:%d\n",              \
                         static_cast<int>(_e), _s ? _s : "?", __FILE__, __LINE__);     \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define CHECK_NVRTC_B(call)                                                            \
    do {                                                                               \
        nvrtcResult _r = (call);                                                       \
        if (_r != NVRTC_SUCCESS) {                                                     \
            std::fprintf(stderr, "NVRTC error %d (%s) at %s:%d\n",                     \
                         static_cast<int>(_r), nvrtcGetErrorString(_r),                \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#else
#include <cuda_runtime.h>
#define CHECK_RT_B(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d\n",              \
                         static_cast<int>(_e), cudaGetErrorString(_e),                 \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#endif

static bool file_exists_b(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return static_cast<bool>(ifs);
}

static std::string resolve_source_dir_b(const char* argv0) {
    if (file_exists_b("./bdi_codec.cuh")) return ".";
    if (argv0 != nullptr) {
        std::string exe_path(argv0);
        size_t pos = exe_path.find_last_of('/');
        if (pos != std::string::npos) {
            std::string dir = exe_path.substr(0, pos);
            if (file_exists_b(dir + "/bdi_codec.cuh")) return dir;
        }
    }
#ifdef VRAMX_SRC_DIR
    if (file_exists_b(std::string(VRAMX_SRC_DIR) + "/bdi_codec.cuh")) return VRAMX_SRC_DIR;
#endif
    return ".";
}

static std::string read_file_b(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Standalone Baseline Runner (owns its own clean CUDA context so it never shares VRAM with libvramx)
struct BaselineEnv {
#ifdef VRAMX_USE_NVRTC
    CUdevice dev{};
    CUcontext ctx{};
    CUmodule mod{};
    CUstream compute_stream{};
    CUstream copy_stream{};
#else
    cudaStream_t compute_stream{};
    cudaStream_t copy_stream{};
#endif
    size_t free_vram = 0;
    size_t total_vram = 0;

    void init(const std::string& src_dir) {
#ifdef VRAMX_USE_NVRTC
        dlopen("/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0",
               RTLD_NOW | RTLD_GLOBAL);
        CHECK_CU_B(cuInit(0));
        CHECK_CU_B(cuDeviceGet(&dev, 0));
        CHECK_CU_B(cuCtxCreate(&ctx, nullptr, 0, dev));
        CHECK_CU_B(cuMemGetInfo(&free_vram, &total_vram));
        CHECK_CU_B(cuStreamCreate(&compute_stream, CU_STREAM_NON_BLOCKING));
        CHECK_CU_B(cuStreamCreate(&copy_stream, CU_STREAM_NON_BLOCKING));

        std::string pte_src = read_file_b(src_dir + "/vramx_pte.cuh");
        std::string slab_src = read_file_b(src_dir + "/slab_alloc.cuh");
        std::string bdi_src = read_file_b(src_dir + "/bdi_codec.cuh");
        std::string pv_src = read_file_b(src_dir + "/page_view.cuh");
        std::string bench_src = read_file_b(src_dir + "/bench_suite.cu");

        const char* hdr_names[4] = {"vramx_pte.cuh", "slab_alloc.cuh", "bdi_codec.cuh", "page_view.cuh"};
        const char* hdr_srcs[4] = {pte_src.c_str(), slab_src.c_str(), bdi_src.c_str(), pv_src.c_str()};
        nvrtcProgram prog{};
        CHECK_NVRTC_B(nvrtcCreateProgram(&prog, bench_src.c_str(), "bench_suite.cu", 4, hdr_srcs, hdr_names));
        int cc_maj = 8, cc_min = 6;
        cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        std::string arch_opt = "--gpu-architecture=sm_" + std::to_string(cc_maj * 10 + cc_min);
        const char* opts[] = {arch_opt.c_str(), "--std=c++17", "-lineinfo", "-DVRAMX_DEVICE_ONLY"};
        nvrtcResult rc = nvrtcCompileProgram(prog, 4, opts);
        if (rc != NVRTC_SUCCESS) {
            size_t lsz = 0;
            nvrtcGetProgramLogSize(prog, &lsz);
            std::string log(lsz, '\0');
            nvrtcGetProgramLog(prog, &log[0]);
            std::fprintf(stderr, "Baseline NVRTC error:\n%s\n", log.c_str());
            std::exit(1);
        }
        size_t csz = 0;
        CHECK_NVRTC_B(nvrtcGetCUBINSize(prog, &csz));
        std::vector<char> cubin(csz);
        CHECK_NVRTC_B(nvrtcGetCUBIN(prog, cubin.data()));
        nvrtcDestroyProgram(&prog);
        CHECK_CU_B(cuModuleLoadData(&mod, cubin.data()));
#else
        (void)src_dir;
        CHECK_RT_B(cudaMemGetInfo(&free_vram, &total_vram));
        CHECK_RT_B(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        CHECK_RT_B(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
#endif
    }

    void shutdown() {
#ifdef VRAMX_USE_NVRTC
        if (compute_stream) cuStreamDestroy(compute_stream);
        if (copy_stream) cuStreamDestroy(copy_stream);
        if (mod) cuModuleUnload(mod);
        if (ctx) cuCtxDestroy(ctx);
#else
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
#endif
    }

    void* alloc_device(size_t bytes) {
#ifdef VRAMX_USE_NVRTC
        CUdeviceptr p = 0;
        CHECK_CU_B(cuMemAlloc(&p, bytes));
        return reinterpret_cast<void*>(p);
#else
        void* p = nullptr;
        CHECK_RT_B(cudaMalloc(&p, bytes));
        return p;
#endif
    }

    void* alloc_managed(size_t bytes, bool advised) {
#ifdef VRAMX_USE_NVRTC
        CUdeviceptr p = 0;
        CHECK_CU_B(cuMemAllocManaged(&p, bytes, CU_MEM_ATTACH_GLOBAL));
        if (advised) {
            CUmemLocation loc{CU_MEM_LOCATION_TYPE_DEVICE, static_cast<int>(dev)};
            CHECK_CU_B(cuMemAdvise(p, bytes, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, loc));
        }
        return reinterpret_cast<void*>(p);
#else
        void* p = nullptr;
        CHECK_RT_B(cudaMallocManaged(&p, bytes));
        if (advised) {
#if CUDART_VERSION >= 13000
            cudaMemLocation loc{};
            loc.type = cudaMemLocationTypeDevice;
            loc.id = 0;
            CHECK_RT_B(cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, loc));
#else
            CHECK_RT_B(cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, 0));
#endif
        }
        return p;
#endif
    }

    void free_ptr(void* p) {
        if (!p) return;
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));
#else
        CHECK_RT_B(cudaFree(p));
#endif
    }

    void prefetch_to_device(void* p, size_t bytes, bool use_copy_stream) {
#ifdef VRAMX_USE_NVRTC
        CUmemLocation loc{CU_MEM_LOCATION_TYPE_DEVICE, static_cast<int>(dev)};
        CUstream s = use_copy_stream ? copy_stream : compute_stream;
        CHECK_CU_B(cuMemPrefetchAsync(reinterpret_cast<CUdeviceptr>(p), bytes, loc, 0u, s));
#else
        cudaStream_t s = use_copy_stream ? copy_stream : compute_stream;
#if CUDART_VERSION >= 13000
        cudaMemLocation loc{};
        loc.type = cudaMemLocationTypeDevice;
        loc.id = 0;
        CHECK_RT_B(cudaMemPrefetchAsync(p, bytes, loc, 0u, s));
#else
        CHECK_RT_B(cudaMemPrefetchAsync(p, bytes, 0, s));
#endif
#endif
    }

    void sync_all() {
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuStreamSynchronize(copy_stream));
        CHECK_CU_B(cuStreamSynchronize(compute_stream));
#else
        CHECK_RT_B(cudaStreamSynchronize(copy_stream));
        CHECK_RT_B(cudaStreamSynchronize(compute_stream));
#endif
    }

    void sync_copy_wait_compute() {
#ifdef VRAMX_USE_NVRTC
        CUevent ev{};
        CHECK_CU_B(cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING));
        CHECK_CU_B(cuEventRecord(ev, copy_stream));
        CHECK_CU_B(cuStreamWaitEvent(compute_stream, ev, 0u));
        cuEventDestroy(ev);
#else
        cudaEvent_t ev{};
        CHECK_RT_B(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        CHECK_RT_B(cudaEventRecord(ev, copy_stream));
        CHECK_RT_B(cudaStreamWaitEvent(compute_stream, ev, 0u));
        cudaEventDestroy(ev);
#endif
    }

    void launch(const char* name, uint32_t gx, uint32_t bx, void** args, bool use_copy = false) {
#ifdef VRAMX_USE_NVRTC
        CUfunction fn{};
        CHECK_CU_B(cuModuleGetFunction(&fn, mod, name));
        CUstream s = use_copy ? copy_stream : compute_stream;
        CHECK_CU_B(cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, s, args, nullptr));
#else
        (void)name; (void)gx; (void)bx; (void)args; (void)use_copy;
#endif
    }

    uint64_t hash_u32_buffer(const uint32_t* d_buf, size_t total_elems) {
        uint64_t* d_hash = reinterpret_cast<uint64_t*>(alloc_device(sizeof(uint64_t)));
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_hash), 0, sizeof(uint64_t)));
#else
        CHECK_RT_B(cudaMemset(d_hash, 0, sizeof(uint64_t)));
#endif
        const size_t chunk_elems = 64ULL << 20; // 256 MiB chunks (keeps UM hash safe)
        for (size_t off = 0; off < total_elems; off += chunk_elems) {
            uint32_t cnt = static_cast<uint32_t>(std::min(chunk_elems, total_elems - off));
            uint32_t start_el = static_cast<uint32_t>(off);
            const uint32_t* sub_ptr = d_buf + off;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&sub_ptr, &start_el, &cnt, &d_hash};
            launch("baseline_hash_u32_kernel", 256u, 256u, args);
#else
            baseline_hash_u32_kernel<<<256u, 256u, 0, compute_stream>>>(sub_ptr, start_el, cnt, d_hash);
#endif
            sync_all();
        }
        uint64_t h_hash = 0ull;
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemcpyDtoH(&h_hash, reinterpret_cast<CUdeviceptr>(d_hash), sizeof(uint64_t)));
#else
        CHECK_RT_B(cudaMemcpy(&h_hash, d_hash, sizeof(uint64_t), cudaMemcpyDeviceToHost));
#endif
        free_ptr(d_hash);
        return h_hash;
    }
};

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static vramx::RuntimeConfig make_safe_rtx2050_config(const std::string& src_dir) {
    vramx::DeviceCapabilities caps = vramx::Runtime::query_device_capabilities(0);
    vramx::RuntimeConfig cfg;
    cfg.max_virtual_pages = 8388608u; // 32 GiB virtual space -> 64 MiB PTE table
    cfg.zone1_frames = vramx::RuntimeConfig::kAutoZone1Frames;
    cfg.zone2_superslabs = 0u;
    cfg.host_pool_bytes = 6ULL << 30; // Capped at 6 GiB pinned host RAM (14 GB system safe)
    cfg.staging_bytes = 8u * 1024u * 1024u;
    cfg.evict_staging_bytes = 8u * 1024u * 1024u;
    cfg.max_staging_pages = 2048u;
    cfg.deferred_queue_capacity = 262144u;
    cfg.source_dir = src_dir;
    return vramx::Runtime::compute_auto_config(cfg, caps);
}

static uint64_t hash_vramx_buffer(
        vramx::Runtime& rt,
        void* user_mod,
        uint32_t buf_id,
        uint32_t base_vpage,
        uint32_t num_pages) {
#ifdef VRAMX_USE_NVRTC
    CUdeviceptr dp = 0;
    CHECK_CU_B(cuMemAlloc(&dp, sizeof(uint64_t)));
    CHECK_CU_B(cuMemsetD8(dp, 0, sizeof(uint64_t)));
    uint64_t* d_hash = reinterpret_cast<uint64_t*>(dp);
#else
    (void)user_mod;
    uint64_t* d_hash = nullptr;
    CHECK_RT_B(cudaMalloc(&d_hash, sizeof(uint64_t)));
    CHECK_RT_B(cudaMemset(d_hash, 0, sizeof(uint64_t)));
#endif

    std::vector<vramx::TileTask> tasks;
    const uint32_t step = 2048u;
    for (uint32_t off = 0u; off < num_pages; off += step) {
        uint32_t cnt = std::min(step, num_pages - off);
        tasks.push_back(vramx::TileTask{
            buf_id, off, cnt, vramx::ACCESS_READ_ONLY,
            [=](vramx::Runtime& r, uint32_t, void* stream) {
                const vramx::VramxPTE* ptes = r.device_pte_table();
                const uint8_t* z2 = r.device_zone2_base();
                const uint8_t* z1 = r.device_zone1_base();
                uint32_t bv = base_vpage;
                uint32_t vo = off;
                uint32_t pc = cnt;
                const uint32_t* nat = reinterpret_cast<const uint32_t*>(r.device_native_ptr(buf_id));
                uint64_t* dh = d_hash;
                uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                void* args[] = {&ptes, &z2, &z1, &bv, &vo, &pc, &nat, &dh};
                r.launch_kernel(user_mod, "vramx_hash_u32_kernel", blocks, 128u, 0u, stream, args);
#else
                vramx_hash_u32_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                    ptes, z2, z1, bv, vo, pc, nat, dh);
#endif
            }
        });
    }
    rt.submit(tasks);
    rt.synchronize();

    uint64_t h_hash = 0ull;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_B(cuMemcpyDtoH(&h_hash, reinterpret_cast<CUdeviceptr>(d_hash), sizeof(uint64_t)));
    CHECK_CU_B(cuMemFree(reinterpret_cast<CUdeviceptr>(d_hash)));
#else
    CHECK_RT_B(cudaMemcpy(&h_hash, d_hash, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_RT_B(cudaFree(d_hash));
#endif
    return h_hash;
}

struct BenchRow {
    std::string workload;
    double virtual_gib = 0.0;
    double ratio = 0.0;
    bool used_native = false;
    double native_mib = 0.0;
    double peak_z2_mib = 0.0;
    double host_spill_mib = 0.0;
    double native_ms = -1.0;
    double um_default_ms = -1.0;
    double um_prefetch_ms = -1.0;
    double vramx_ms = -1.0;
    uint32_t async_engines = 0u;
    uint64_t pcie_h2d_bytes = 0ull;
    uint64_t pcie_d2h_bytes = 0ull;
    uint64_t pcie_h2d_ops = 0ull;
    uint64_t pcie_d2h_ops = 0ull;
    uint64_t clockpro_promotions = 0ull;
    uint64_t eviction_refaults = 0ull;
};

static double calc_zone2_used_mib(const vramx::RuntimeStats& st) {
    if (!st.virtualized_active) return 0.0;
    uint32_t used_ss = (st.zone2_total_superslabs > st.free_zone2_superslabs)
                           ? (st.zone2_total_superslabs - st.free_zone2_superslabs)
                           : 0u;
    return static_cast<double>(used_ss) * 0.25; // 256 KiB per super-slab = 0.25 MiB
}

static void record_vramx_row_stats(
        BenchRow& row,
        const vramx::RuntimeStats& st,
        double logical_mib) {
    row.used_native = !st.virtualized_active;
    row.native_mib = static_cast<double>(st.native_direct_bytes) / (1024.0 * 1024.0);
    row.peak_z2_mib = calc_zone2_used_mib(st);
    row.host_spill_mib = static_cast<double>(st.host_pool_used_bytes) / (1024.0 * 1024.0);
    double total_phys_mib = row.native_mib + row.peak_z2_mib + row.host_spill_mib;
    row.ratio = (total_phys_mib > 0.0) ? (logical_mib / total_phys_mib) : 1.0;
    row.async_engines = st.async_engine_count;
    row.pcie_h2d_bytes = st.pcie_h2d_bytes;
    row.pcie_d2h_bytes = st.pcie_d2h_bytes;
    row.pcie_h2d_ops = st.pcie_h2d_ops;
    row.pcie_d2h_ops = st.pcie_d2h_ops;
    row.clockpro_promotions = st.clockpro_hot_promotions;
    row.eviction_refaults = st.eviction_re_faults;
}

// ============================================================================
// Workload 1: 3D 7-Point Jacobi Stencil
// ============================================================================
static BenchRow run_stencil_bench(const std::string& src_dir, double virtual_gib) {
    BenchRow row{};
    row.workload = "3D Jacobi Stencil";
    row.virtual_gib = virtual_gib;

    // 2 ping-pong grids -> each grid is virtual_gib / 2
    uint32_t nz = static_cast<uint32_t>(std::llround(virtual_gib * 2048.0)); // 1 GiB = 4096 slices (256 KB/slice)
    uint32_t grid_pages = nz * 64u;
    size_t grid_elems = static_cast<size_t>(grid_pages) * vramx::VRAMX_PAGE_WORDS;
    size_t grid_bytes = grid_elems * sizeof(float);
    uint64_t expected_hash = 0ull;

    // Modes: 0 = Native, 1 = UM-Default, 2 = UM-Prefetch
    for (int mode = 0; mode < 3; ++mode) {
        BaselineEnv env;
        env.init(src_dir);
        if (mode == 0 && (grid_bytes * 2ull) > (env.free_vram - (256ULL << 20))) {
            env.shutdown();
            continue;
        }
        float* d_in = reinterpret_cast<float*>(
            mode == 0 ? env.alloc_device(grid_bytes) : env.alloc_managed(grid_bytes, mode == 2));
        float* d_out = reinterpret_cast<float*>(
            mode == 0 ? env.alloc_device(grid_bytes) : env.alloc_managed(grid_bytes, mode == 2));

        // Init input grid out of timing window
        const uint32_t chunk_pages = 32768u;
        for (uint32_t off = 0u; off < grid_pages; off += chunk_pages) {
            uint32_t cnt = std::min(chunk_pages, grid_pages - off);
            float* ptr = d_in + (static_cast<size_t>(off) << 10);
            uint32_t blks = (cnt * 1024u + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&ptr, &off, &cnt};
            env.launch("baseline_init_stencil_kernel", blks, 256u, args);
#else
            baseline_init_stencil_kernel<<<blks, 256u, 0, env.compute_stream>>>(ptr, off, cnt);
#endif
        }
        env.sync_all();

        auto t0 = std::chrono::steady_clock::now();
        const uint32_t tile_z = 256u; // 16,384 pages (64 MiB) per UM prefetch chunk
        for (uint32_t z0 = 0u; z0 < nz; z0 += tile_z) {
            uint32_t zc = std::min(tile_z, nz - z0);
            if (mode == 2) {
                uint32_t iz0 = (z0 > 0u) ? (z0 - 1u) : 0u;
                uint32_t iz1 = std::min(nz, z0 + zc + 1u);
                env.prefetch_to_device(
                    d_in + (static_cast<size_t>(iz0) * 64u * 1024u),
                    static_cast<size_t>(iz1 - iz0) * 64u * 4096ull,
                    true);
                env.prefetch_to_device(
                    d_out + (static_cast<size_t>(z0) * 64u * 1024u),
                    static_cast<size_t>(zc) * 64u * 4096ull,
                    true);
                env.sync_copy_wait_compute();
            }
            float* out_slice = d_out + (static_cast<size_t>(z0) * 64u * 1024u);
            uint32_t blks = (zc * 64u + 3u) / 4u; // 4 warps = 128 threads
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&d_in, &out_slice, &nz, &z0, &zc};
            env.launch("baseline_stencil_7pt_kernel", blks, 128u, args);
#else
            baseline_stencil_7pt_kernel<<<blks, 128u, 0, env.compute_stream>>>(
                d_in, out_slice, nz, z0, zc);
#endif
        }
        env.sync_all();
        double ms = elapsed_ms(t0);

        uint64_t h = env.hash_u32_buffer(reinterpret_cast<const uint32_t*>(d_out), grid_elems);
        if (expected_hash == 0ull) expected_hash = h;
        assert(h == expected_hash);

        if (mode == 0) row.native_ms = ms;
        else if (mode == 1) row.um_default_ms = ms;
        else row.um_prefetch_ms = ms;

        env.free_ptr(d_in);
        env.free_ptr(d_out);
        env.shutdown();
    }

    // Mode 3: libvramx
    {
        vramx::RuntimeConfig cfg = make_safe_rtx2050_config(src_dir);
        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/bench_suite.cu");
#else
        void* user_mod = nullptr;
#endif
        auto g_in = rt.alloc_buffer<float>(grid_elems, vramx::BDI_FLOAT_F32);
        auto g_out = rt.alloc_buffer<float>(grid_elems, vramx::BDI_FLOAT_F32);

        // Init g_in outside timing window
        std::vector<vramx::TileTask> init_tasks;
        const uint32_t init_step = 2048u;
        for (uint32_t off = 0u; off < grid_pages; off += init_step) {
            uint32_t cnt = std::min(init_step, grid_pages - off);
            init_tasks.push_back(vramx::TileTask{
                g_in.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t bv = g_in.base_vpage, vo = off, pc = cnt;
                    float* nat = r.buffer_native_ptr(g_in);
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &bv, &vo, &pc, &nat};
                    r.launch_kernel(user_mod, "vramx_init_stencil_kernel", blks, 128u, 0u, stream, args);
#else
                    vramx_init_stencil_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, bv, vo, pc, nat);
#endif
                }
            });
        }
        rt.submit(init_tasks);
        rt.flush_zone1();

        // Timed Jacobi pass
        const bool use_native_stencil =
            rt.is_buffer_native_direct(g_in.buffer_id) &&
            rt.is_buffer_native_direct(g_out.buffer_id);
        auto t0 = std::chrono::steady_clock::now();
        std::vector<vramx::TileTask> stencil_tasks;
        if (use_native_stencil) {
            const uint32_t native_tile_z = 256u;
            for (uint32_t z0 = 0u; z0 < nz; z0 += native_tile_z) {
                uint32_t zc = std::min(native_tile_z, nz - z0);
                stencil_tasks.push_back(vramx::TileTask{
                    g_out.buffer_id, z0 * 64u, zc * 64u, vramx::ACCESS_WRITE_DISCARD,
                    [=](vramx::Runtime& r, uint32_t, void* stream) {
                        const float* in_ptr = r.buffer_native_ptr(g_in);
                        float* out_slice = r.buffer_native_ptr(g_out) + (static_cast<size_t>(z0) * 64u * 1024u);
                        uint32_t n_z = nz, zs = z0, zcnt = zc;
                        uint32_t blks = (zc * 64u + 3u) / 4u; // 4 warps = 128 threads
#ifdef VRAMX_USE_NVRTC
                        void* args[] = {&in_ptr, &out_slice, &n_z, &zs, &zcnt};
                        r.launch_kernel(user_mod, "baseline_stencil_7pt_kernel", blks, 128u, 0u, stream, args);
#else
                        baseline_stencil_7pt_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                            in_ptr, out_slice, n_z, zs, zcnt);
#endif
                    },
                    {vramx::TileSpan{g_in.buffer_id, 0u, grid_pages, vramx::ACCESS_READ_ONLY}}
                });
            }
        } else {
            const uint32_t tile_z = 16u; // 1,024 out pages + <= 1,152 in pages <= 4,096 pages
            for (uint32_t z0 = 0u; z0 < nz; z0 += tile_z) {
                uint32_t zc = std::min(tile_z, nz - z0);
                uint32_t iz0 = (z0 > 0u) ? (z0 - 1u) : 0u;
                uint32_t iz1 = std::min(nz, z0 + zc + 1u);
                vramx::TileTask t{
                    g_out.buffer_id, z0 * 64u, zc * 64u, vramx::ACCESS_WRITE_ZONE2_DIRECT,
                    [=](vramx::Runtime& r, uint32_t, void* stream) {
                        vramx::Zone2SlabAllocator alloc = r.device_allocator();
                        vramx::VramxPTE* ptes = r.device_pte_table();
                        const uint8_t* z1 = r.device_zone1_base();
                        vramx::DeferredFreeQueue* dfq = r.device_deferred_queue();
                        uint32_t ep = r.current_epoch();
                        uint32_t* fc = r.device_fail_counter();
                        uint32_t in_bv = g_in.base_vpage, out_bv = g_out.base_vpage;
                        uint32_t n_z = nz, zs = z0, zcnt = zc;
                        const float* in_nat = r.buffer_native_ptr(g_in);
                        float* out_nat = r.buffer_native_ptr(g_out);
                        uint32_t blks = (zc * 64u + 1u) / 2u; // 2 warps = 64 threads
#ifdef VRAMX_USE_NVRTC
                        void* args[] = {&alloc, &ptes, &z1, &dfq, &ep, &fc, &in_bv, &out_bv, &n_z, &zs, &zcnt, &in_nat, &out_nat};
                        r.launch_kernel(user_mod, "vramx_stencil_7pt_kernel", blks, 64u, 0u, stream, args);
#else
                        vramx_stencil_7pt_kernel<<<blks, 64u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                            alloc, ptes, z1, dfq, ep, fc, in_bv, out_bv, n_z, zs, zcnt, in_nat, out_nat);
#endif
                    },
                    {vramx::TileSpan{g_in.buffer_id, iz0 * 64u, (iz1 - iz0) * 64u, vramx::ACCESS_READ_ONLY}}
                };
                stencil_tasks.push_back(std::move(t));
            }
        }
        rt.submit(stencil_tasks);
        rt.synchronize();
        row.vramx_ms = elapsed_ms(t0);

        vramx::RuntimeStats st = rt.get_stats();
        assert(st.runtime_errors == 0u);
        record_vramx_row_stats(row, st, virtual_gib * 1024.0);

        uint64_t vx_hash = hash_vramx_buffer(rt, user_mod, g_out.buffer_id, g_out.base_vpage, g_out.num_pages);
        assert(vx_hash == expected_hash);

#ifdef VRAMX_USE_NVRTC
        rt.unload_cuda_module(user_mod);
#endif
        rt.shutdown();
    }
    return row;
}

// ============================================================================
// Workload 2: 3-Step Out-of-Core Partitioned Radix Sort
// ============================================================================
static BenchRow run_radix_bench(const std::string& src_dir, double virtual_gib) {
    BenchRow row{};
    row.workload = "Partitioned Radix Sort";
    row.virtual_gib = virtual_gib;

    // 2 buffers (keys_in + keys_out), each virtual_gib / 2
    uint32_t total_pages = static_cast<uint32_t>(std::llround(virtual_gib * 131072.0)); // 1 GiB = 262,144 pages
    uint32_t num_supertiles = total_pages / 256u;
    size_t total_elems = static_cast<size_t>(total_pages) * vramx::VRAMX_PAGE_WORDS;
    size_t buf_bytes = total_elems * sizeof(uint32_t);
    uint64_t expected_hash = 0ull;

    for (int mode = 0; mode < 3; ++mode) {
        BaselineEnv env;
        env.init(src_dir);
        if (mode == 0 && (buf_bytes * 2ull) > (env.free_vram - (256ULL << 20))) {
            env.shutdown();
            continue;
        }
        uint32_t* d_in = reinterpret_cast<uint32_t*>(
            mode == 0 ? env.alloc_device(buf_bytes) : env.alloc_managed(buf_bytes, mode == 2));
        uint32_t* d_out = reinterpret_cast<uint32_t*>(
            mode == 0 ? env.alloc_device(buf_bytes) : env.alloc_managed(buf_bytes, mode == 2));
        uint32_t* d_hist = reinterpret_cast<uint32_t*>(
            env.alloc_device(static_cast<size_t>(num_supertiles) * 256u * sizeof(uint32_t)));
        uint32_t* d_offs = reinterpret_cast<uint32_t*>(
            env.alloc_device(static_cast<size_t>(num_supertiles) * 256u * sizeof(uint32_t)));

        const uint32_t chunk_pages = 32768u;
        for (uint32_t off = 0u; off < total_pages; off += chunk_pages) {
            uint32_t cnt = std::min(chunk_pages, total_pages - off);
            uint32_t* ptr = d_in + (static_cast<size_t>(off) << 10);
            uint32_t blks = (cnt * 1024u + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&ptr, &off, &cnt};
            env.launch("baseline_init_radix_kernel", blks, 256u, args);
#else
            baseline_init_radix_kernel<<<blks, 256u, 0, env.compute_stream>>>(ptr, off, cnt);
#endif
        }
        env.sync_all();

        auto t0 = std::chrono::steady_clock::now();
        // Step 1: Histogram
        const uint32_t st_chunk = 256u; // 64 MiB super-tile chunks
        for (uint32_t st0 = 0u; st0 < num_supertiles; st0 += st_chunk) {
            uint32_t stc = std::min(st_chunk, num_supertiles - st0);
            const uint32_t* in_slice = d_in + (static_cast<size_t>(st0) << 18);
            if (mode == 2) {
                env.prefetch_to_device(const_cast<uint32_t*>(in_slice), static_cast<size_t>(stc) << 20, true);
                env.sync_copy_wait_compute();
            }
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&in_slice, &d_hist, &st0, &stc};
            env.launch("baseline_radix_hist_kernel", stc, 256u, args);
#else
            baseline_radix_hist_kernel<<<stc, 256u, 0, env.compute_stream>>>(in_slice, d_hist, st0, stc);
#endif
        }
        env.sync_all();

        // Step 2: Page-aligned exclusive prefix sum
        std::vector<uint32_t> h_hist(static_cast<size_t>(num_supertiles) * 256u);
        std::vector<uint32_t> h_offs(static_cast<size_t>(num_supertiles) * 256u);
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemcpyDtoH(h_hist.data(), reinterpret_cast<CUdeviceptr>(d_hist), h_hist.size() * 4ull));
#else
        CHECK_RT_B(cudaMemcpy(h_hist.data(), d_hist, h_hist.size() * 4ull, cudaMemcpyDeviceToHost));
#endif
        uint32_t running_page = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            for (uint32_t st = 0u; st < num_supertiles; ++st) {
                h_offs[st * 256u + b] = running_page;
                uint32_t cnt = h_hist[st * 256u + b];
                assert((cnt & 1023u) == 0u);
                running_page += (cnt >> 10);
            }
        }
        assert(running_page == total_pages);
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_offs), h_offs.data(), h_offs.size() * 4ull));
#else
        CHECK_RT_B(cudaMemcpy(d_offs, h_offs.data(), h_offs.size() * 4ull, cudaMemcpyHostToDevice));
#endif

        // Step 3: Partitioned scatter
        for (uint32_t st0 = 0u; st0 < num_supertiles; st0 += st_chunk) {
            uint32_t stc = std::min(st_chunk, num_supertiles - st0);
            const uint32_t* in_slice = d_in + (static_cast<size_t>(st0) << 18);
            if (mode == 2) {
                env.prefetch_to_device(const_cast<uint32_t*>(in_slice), static_cast<size_t>(stc) << 20, true);
                env.sync_copy_wait_compute();
            }
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&in_slice, &d_out, &d_offs, &st0, &stc};
            env.launch("baseline_radix_scatter_kernel", stc, 128u, args);
#else
            baseline_radix_scatter_kernel<<<stc, 128u, 0, env.compute_stream>>>(
                in_slice, d_out, d_offs, st0, stc);
#endif
        }
        env.sync_all();
        double ms = elapsed_ms(t0);

        uint64_t h = env.hash_u32_buffer(d_out, total_elems);
        if (expected_hash == 0ull) expected_hash = h;
        assert(h == expected_hash);

        if (mode == 0) row.native_ms = ms;
        else if (mode == 1) row.um_default_ms = ms;
        else row.um_prefetch_ms = ms;

        env.free_ptr(d_hist);
        env.free_ptr(d_offs);
        env.free_ptr(d_in);
        env.free_ptr(d_out);
        env.shutdown();
    }

    // Mode 3: libvramx
    {
        vramx::RuntimeConfig cfg = make_safe_rtx2050_config(src_dir);
        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/bench_suite.cu");
#else
        void* user_mod = nullptr;
#endif
        auto k_in = rt.alloc_buffer<uint32_t>(total_elems, vramx::BDI_UNSIGNED_U32);
        auto k_out = rt.alloc_buffer<uint32_t>(total_elems, vramx::BDI_UNSIGNED_U32);

#ifdef VRAMX_USE_NVRTC
        CUdeviceptr dp_hist = 0, dp_offs = 0;
        CHECK_CU_B(cuMemAlloc(&dp_hist, static_cast<size_t>(num_supertiles) * 256u * 4ull));
        CHECK_CU_B(cuMemAlloc(&dp_offs, static_cast<size_t>(num_supertiles) * 256u * 4ull));
        uint32_t* d_hist = reinterpret_cast<uint32_t*>(dp_hist);
        uint32_t* d_offs = reinterpret_cast<uint32_t*>(dp_offs);
#else
        uint32_t *d_hist = nullptr, *d_offs = nullptr;
        CHECK_RT_B(cudaMalloc(&d_hist, static_cast<size_t>(num_supertiles) * 256u * 4ull));
        CHECK_RT_B(cudaMalloc(&d_offs, static_cast<size_t>(num_supertiles) * 256u * 4ull));
#endif

        // Init k_in
        std::vector<vramx::TileTask> init_tasks;
        const uint32_t init_step = 2048u;
        for (uint32_t off = 0u; off < total_pages; off += init_step) {
            uint32_t cnt = std::min(init_step, total_pages - off);
            init_tasks.push_back(vramx::TileTask{
                k_in.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t bv = k_in.base_vpage, vo = off, pc = cnt;
                    uint32_t* nat = r.buffer_native_ptr(k_in);
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &bv, &vo, &pc, &nat};
                    r.launch_kernel(user_mod, "vramx_init_radix_kernel", blks, 128u, 0u, stream, args);
#else
                    vramx_init_radix_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, bv, vo, pc, nat);
#endif
                }
            });
        }
        rt.submit(init_tasks);
        rt.flush_zone1();

        auto t0 = std::chrono::steady_clock::now();
        // Step 1: Histogram tasks (8 super-tiles = 2,048 pages <= 4,096 pages)
        std::vector<vramx::TileTask> hist_tasks;
        const uint32_t st_per_task = 8u;
        for (uint32_t st0 = 0u; st0 < num_supertiles; st0 += st_per_task) {
            uint32_t stc = std::min(st_per_task, num_supertiles - st0);
            hist_tasks.push_back(vramx::TileTask{
                k_in.buffer_id, st0 * 256u, stc * 256u, vramx::ACCESS_READ_ONLY,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    const uint8_t* z2 = r.device_zone2_base();
                    const uint8_t* z1 = r.device_zone1_base();
                    uint32_t ib = k_in.base_vpage, s0 = st0, sc = stc;
                    uint32_t* dh = d_hist;
                    const uint32_t* in_nat = r.buffer_native_ptr(k_in);
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z2, &z1, &ib, &s0, &sc, &dh, &in_nat};
                    r.launch_kernel(user_mod, "vramx_radix_hist_kernel", sc, 128u, 0u, stream, args);
#else
                    vramx_radix_hist_kernel<<<sc, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z2, z1, ib, s0, sc, dh, in_nat);
#endif
                }
            });
        }
        rt.submit(hist_tasks);

        // Step 2: Prefix sum
        std::vector<uint32_t> h_hist(static_cast<size_t>(num_supertiles) * 256u);
        std::vector<uint32_t> h_offs(static_cast<size_t>(num_supertiles) * 256u);
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemcpyDtoH(h_hist.data(), dp_hist, h_hist.size() * 4ull));
#else
        CHECK_RT_B(cudaMemcpy(h_hist.data(), d_hist, h_hist.size() * 4ull, cudaMemcpyDeviceToHost));
#endif
        uint32_t running_page = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            for (uint32_t st = 0u; st < num_supertiles; ++st) {
                h_offs[st * 256u + b] = running_page;
                running_page += (h_hist[st * 256u + b] >> 10);
            }
        }
#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemcpyHtoD(dp_offs, h_offs.data(), h_offs.size() * 4ull));
#else
        CHECK_RT_B(cudaMemcpy(d_offs, h_offs.data(), h_offs.size() * 4ull, cudaMemcpyHostToDevice));
#endif

        // Step 3: Disjoint scatter tasks (8 super-tiles = 2,048 in + 2,048 disjoint out = 4,096 pages)
        std::vector<vramx::TileTask> scatter_tasks;
        const uint32_t st_per_scatter = 8u;
        scatter_tasks.reserve((num_supertiles + st_per_scatter - 1u) / st_per_scatter);
        for (uint32_t st0 = 0u; st0 < num_supertiles; st0 += st_per_scatter) {
            uint32_t stc = std::min(st_per_scatter, num_supertiles - st0);
            std::vector<vramx::TileSpan> out_spans;
            out_spans.reserve(256);
            for (uint32_t b = 0u; b < 256u; ++b) {
                uint32_t start_pg = h_offs[st0 * 256u + b];
                uint32_t total_pg_b = 0u;
                for (uint32_t k = 0u; k < stc; ++k) {
                    total_pg_b += (h_hist[(st0 + k) * 256u + b] >> 10);
                }
                out_spans.push_back(vramx::TileSpan{
                    k_out.buffer_id, start_pg, total_pg_b, vramx::ACCESS_WRITE_DISCARD
                });
            }
            scatter_tasks.push_back(vramx::TileTask{
                k_in.buffer_id, st0 * 256u, stc * 256u, vramx::ACCESS_READ_ONLY,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    const uint8_t* z2 = r.device_zone2_base();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t ib = k_in.base_vpage, ob = k_out.base_vpage, s0 = st0, sc = stc;
                    const uint32_t* doffs = d_offs;
                    const uint32_t* in_nat = r.buffer_native_ptr(k_in);
                    uint32_t* out_nat = r.buffer_native_ptr(k_out);
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z2, &z1, &ib, &ob, &doffs, &s0, &sc, &in_nat, &out_nat};
                    r.launch_kernel(user_mod, "vramx_radix_scatter_kernel", sc, 128u, 0u, stream, args);
#else
                    vramx_radix_scatter_kernel<<<sc, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z2, z1, ib, ob, doffs, s0, sc, in_nat, out_nat);
#endif
                },
                std::move(out_spans)
            });
        }
        rt.submit(scatter_tasks);
        rt.flush_zone1();
        row.vramx_ms = elapsed_ms(t0);

        vramx::RuntimeStats st = rt.get_stats();
        record_vramx_row_stats(row, st, virtual_gib * 1024.0);

        uint64_t vx_hash = hash_vramx_buffer(rt, user_mod, k_out.buffer_id, k_out.base_vpage, k_out.num_pages);
        assert(vx_hash == expected_hash);

#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemFree(dp_hist));
        CHECK_CU_B(cuMemFree(dp_offs));
        rt.unload_cuda_module(user_mod);
#else
        CHECK_RT_B(cudaFree(d_hist));
        CHECK_RT_B(cudaFree(d_offs));
#endif
        rt.shutdown();
    }
    return row;
}

// ============================================================================
// Workload 3: Two-Phase Frontier-Bucketed Graph Traversal
// ============================================================================
static BenchRow run_graph_bench(const std::string& src_dir, double virtual_gib) {
    BenchRow row{};
    row.workload = "Graph Traversal (2-Ph)";
    row.virtual_gib = virtual_gib;

    // Allocate props (0.5 * W) + CSR/frontier storage (0.5 * W) = virtual_gib
    uint32_t props_pages = static_cast<uint32_t>(std::llround(virtual_gib * 131072.0));
    size_t props_elems = static_cast<size_t>(props_pages) * vramx::VRAMX_PAGE_WORDS;
    size_t props_bytes = props_elems * sizeof(float);

    // Active frontier gathers: 4 edges per props page (scattered randomly across ALL props pages)
    uint32_t num_edges = props_pages * 4u;
    std::vector<uint32_t> h_targets(num_edges);
    uint32_t rng = 0xDEADBEEFu;
    for (uint32_t e = 0u; e < num_edges; ++e) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        uint32_t pg = rng % props_pages;
        uint32_t off = (rng >> 10) & 1023u;
        h_targets[e] = (pg << 10) | off;
    }

    uint64_t expected_hash = 0ull;
    for (int mode = 0; mode < 3; ++mode) {
        BaselineEnv env;
        env.init(src_dir);
        size_t total_native = props_bytes + static_cast<size_t>(num_edges) * 8ull;
        if (mode == 0 && total_native > (env.free_vram - (256ULL << 20))) {
            env.shutdown();
            continue;
        }
        float* d_props = reinterpret_cast<float*>(
            mode == 0 ? env.alloc_device(props_bytes) : env.alloc_managed(props_bytes, mode == 2));
        uint32_t* d_targets = reinterpret_cast<uint32_t*>(
            env.alloc_device(static_cast<size_t>(num_edges) * sizeof(uint32_t)));
        float* d_out = reinterpret_cast<float*>(
            env.alloc_device(static_cast<size_t>(num_edges) * sizeof(float)));

#ifdef VRAMX_USE_NVRTC
        CHECK_CU_B(cuMemcpyHtoD(
            reinterpret_cast<CUdeviceptr>(d_targets), h_targets.data(), h_targets.size() * 4ull));
#else
        CHECK_RT_B(cudaMemcpy(d_targets, h_targets.data(), h_targets.size() * 4ull, cudaMemcpyHostToDevice));
#endif

        const uint32_t chunk_pages = 32768u;
        for (uint32_t off = 0u; off < props_pages; off += chunk_pages) {
            uint32_t cnt = std::min(chunk_pages, props_pages - off);
            float* ptr = d_props + (static_cast<size_t>(off) << 10);
            uint32_t blks = (cnt * 1024u + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&ptr, &off, &cnt};
            env.launch("baseline_init_graph_props_kernel", blks, 256u, args);
#else
            baseline_init_graph_props_kernel<<<blks, 256u, 0, env.compute_stream>>>(ptr, off, cnt);
#endif
        }
        env.sync_all();

        auto t0 = std::chrono::steady_clock::now();
        if (mode == 2) {
            // Prefetch props in 256 MiB waves
            const size_t pf_chunk = 256ULL << 20;
            for (size_t off_b = 0; off_b < props_bytes; off_b += pf_chunk) {
                env.prefetch_to_device(
                    reinterpret_cast<uint8_t*>(d_props) + off_b,
                    std::min(pf_chunk, props_bytes - off_b), true);
            }
            env.sync_copy_wait_compute();
        }
        uint32_t blks = (num_edges + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_props, &d_targets, &d_out, &num_edges};
        env.launch("baseline_graph_gather_kernel", blks, 256u, args);
#else
        baseline_graph_gather_kernel<<<blks, 256u, 0, env.compute_stream>>>(
            d_props, d_targets, d_out, num_edges);
#endif
        env.sync_all();
        double ms = elapsed_ms(t0);

        uint64_t h = env.hash_u32_buffer(reinterpret_cast<const uint32_t*>(d_out), num_edges);
        if (expected_hash == 0ull) expected_hash = h;
        assert(h == expected_hash);

        if (mode == 0) row.native_ms = ms;
        else if (mode == 1) row.um_default_ms = ms;
        else row.um_prefetch_ms = ms;

        env.free_ptr(d_props);
        env.free_ptr(d_targets);
        env.free_ptr(d_out);
        env.shutdown();
    }

    // Mode 3: libvramx (Two-Phase Frontier Bucketing + Bucketed page_view<float>::acquire_read)
    {
        vramx::RuntimeConfig cfg = make_safe_rtx2050_config(src_dir);
        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/bench_suite.cu");
#else
        void* user_mod = nullptr;
#endif
        auto props = rt.alloc_buffer<float>(
            props_elems, vramx::BDI_FLOAT_F32,
            vramx::CompressionHint::AUTO, vramx::ExtentHint::PAGE_4KB);

        std::vector<vramx::TileTask> init_tasks;
        const uint32_t init_step = 2048u;
        for (uint32_t off = 0u; off < props_pages; off += init_step) {
            uint32_t cnt = std::min(init_step, props_pages - off);
            init_tasks.push_back(vramx::TileTask{
                props.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t bv = props.base_vpage, vo = off, pc = cnt;
                    float* nat = r.buffer_native_ptr(props);
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &bv, &vo, &pc, &nat};
                    r.launch_kernel(user_mod, "vramx_init_graph_props_kernel", blks, 128u, 0u, stream, args);
#else
                    vramx_init_graph_props_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, bv, vo, pc, nat);
#endif
                }
            });
        }
        rt.submit(init_tasks);
        rt.flush_zone1();

        const bool use_native_gather = rt.is_buffer_native_direct(props.buffer_id);
#ifdef VRAMX_USE_NVRTC
        CUdeviceptr dp_off = 0, dp_tgt = 0, dp_eid = 0, dp_out = 0, dp_hits = 0, dp_miss = 0;
        CHECK_CU_B(cuMemAlloc(&dp_tgt, static_cast<size_t>(num_edges) * 4ull));
        CHECK_CU_B(cuMemAlloc(&dp_out, static_cast<size_t>(num_edges) * 4ull));
        if (!use_native_gather) {
            CHECK_CU_B(cuMemAlloc(&dp_off, (props_pages + 1ull) * 4ull));
            CHECK_CU_B(cuMemAlloc(&dp_eid, static_cast<size_t>(num_edges) * 4ull));
            CHECK_CU_B(cuMemAlloc(&dp_hits, 4ull));
            CHECK_CU_B(cuMemAlloc(&dp_miss, 4ull));
            CHECK_CU_B(cuMemsetD8(dp_hits, 0, 4ull));
            CHECK_CU_B(cuMemsetD8(dp_miss, 0, 4ull));
        }
        uint32_t* d_off = reinterpret_cast<uint32_t*>(dp_off);
        uint32_t* d_tgt = reinterpret_cast<uint32_t*>(dp_tgt);
        uint32_t* d_eid = reinterpret_cast<uint32_t*>(dp_eid);
        float* d_out = reinterpret_cast<float*>(dp_out);
        uint32_t* d_hits = reinterpret_cast<uint32_t*>(dp_hits);
        uint32_t* d_miss = reinterpret_cast<uint32_t*>(dp_miss);
#else
        uint32_t *d_off = nullptr, *d_tgt = nullptr, *d_eid = nullptr, *d_hits = nullptr, *d_miss = nullptr;
        float* d_out = nullptr;
        CHECK_RT_B(cudaMalloc(&d_tgt, static_cast<size_t>(num_edges) * 4ull));
        CHECK_RT_B(cudaMalloc(&d_out, static_cast<size_t>(num_edges) * 4ull));
        if (!use_native_gather) {
            CHECK_RT_B(cudaMalloc(&d_off, (props_pages + 1ull) * 4ull));
            CHECK_RT_B(cudaMalloc(&d_eid, static_cast<size_t>(num_edges) * 4ull));
            CHECK_RT_B(cudaMalloc(&d_hits, 4ull));
            CHECK_RT_B(cudaMalloc(&d_miss, 4ull));
            CHECK_RT_B(cudaMemset(d_hits, 0, 4ull));
            CHECK_RT_B(cudaMemset(d_miss, 0, 4ull));
        }
#endif

        if (use_native_gather) {
#ifdef VRAMX_USE_NVRTC
            CHECK_CU_B(cuMemcpyHtoD(dp_tgt, h_targets.data(), h_targets.size() * 4ull));
#else
            CHECK_RT_B(cudaMemcpy(d_tgt, h_targets.data(), h_targets.size() * 4ull, cudaMemcpyHostToDevice));
#endif
        }

        auto t0 = std::chrono::steady_clock::now();
        if (use_native_gather) {
            std::vector<vramx::TileTask> native_tasks;
            native_tasks.push_back(vramx::TileTask{
                props.buffer_id, 0u, props_pages, vramx::ACCESS_READ_ONLY,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const float* p_nat = r.buffer_native_ptr(props);
                    const uint32_t* dt = d_tgt;
                    float* do_ptr = d_out;
                    uint32_t ne = num_edges;
                    uint32_t blks = (ne + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&p_nat, &dt, &do_ptr, &ne};
                    r.launch_kernel(user_mod, "baseline_graph_gather_kernel", blks, 256u, 0u, stream, args);
#else
                    baseline_graph_gather_kernel<<<blks, 256u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        p_nat, dt, do_ptr, ne);
#endif
                }
            });
            rt.submit(native_tasks);
            rt.synchronize();
        } else {
            // Timed Two-Phase Execution: Phase 1 frontier bucketing by (target >> 10) + Phase 2 gather
            std::vector<uint32_t> page_offs(props_pages + 1u, 0u);
            for (uint32_t e = 0u; e < num_edges; ++e) {
                page_offs[(h_targets[e] >> 10) + 1u]++;
            }
            for (uint32_t p = 1u; p <= props_pages; ++p) {
                page_offs[p] += page_offs[p - 1u];
            }
            std::vector<uint32_t> write_pos = page_offs;
            std::vector<uint32_t> b_targets(num_edges);
            std::vector<uint32_t> b_eids(num_edges);
            for (uint32_t e = 0u; e < num_edges; ++e) {
                uint32_t pg = h_targets[e] >> 10;
                uint32_t pos = write_pos[pg]++;
                b_targets[pos] = h_targets[e];
                b_eids[pos] = e;
            }
#ifdef VRAMX_USE_NVRTC
            CHECK_CU_B(cuMemcpyHtoD(dp_off, page_offs.data(), page_offs.size() * 4ull));
            CHECK_CU_B(cuMemcpyHtoD(dp_tgt, b_targets.data(), b_targets.size() * 4ull));
            CHECK_CU_B(cuMemcpyHtoD(dp_eid, b_eids.data(), b_eids.size() * 4ull));
#else
            CHECK_RT_B(cudaMemcpy(d_off, page_offs.data(), page_offs.size() * 4ull, cudaMemcpyHostToDevice));
            CHECK_RT_B(cudaMemcpy(d_tgt, b_targets.data(), b_targets.size() * 4ull, cudaMemcpyHostToDevice));
            CHECK_RT_B(cudaMemcpy(d_eid, b_eids.data(), b_eids.size() * 4ull, cudaMemcpyHostToDevice));
#endif

            // Phase 2: TileTask per 2,048 props pages (decompressed once per touched 4 KB page into SMEM)
            std::vector<vramx::TileTask> graph_tasks;
            const uint32_t pg_step = 2048u;
            for (uint32_t p0 = 0u; p0 < props_pages; p0 += pg_step) {
                uint32_t pc = std::min(pg_step, props_pages - p0);
                graph_tasks.push_back(vramx::TileTask{
                    props.buffer_id, p0, pc, vramx::ACCESS_READ_ONLY,
                    [=](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        const uint8_t* z2 = r.device_zone2_base();
                        const uint8_t* z1 = r.device_zone1_base();
                        uint32_t pb = props.base_vpage, sp = p0, np = pc;
                        const uint32_t *po = d_off, *bt = d_tgt, *be = d_eid;
                        float* do_ptr = d_out;
                        uint32_t *dh = d_hits, *dm = d_miss;
                        uint32_t blks = (np + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                        void* args[] = {&ptes, &z2, &z1, &pb, &sp, &np, &po, &bt, &be, &do_ptr, &dh, &dm};
                        r.launch_kernel(user_mod, "vramx_graph_bucketed_gather_kernel", blks, 128u, 0u, stream, args);
#else
                        vramx_graph_bucketed_gather_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                            ptes, z2, z1, pb, sp, np, po, bt, be, do_ptr, dh, dm);
#endif
                    }
                });
            }
            rt.submit(graph_tasks);
            rt.synchronize();
        }
        row.vramx_ms = elapsed_ms(t0);

        vramx::RuntimeStats st = rt.get_stats();
        record_vramx_row_stats(row, st, static_cast<double>(props_bytes) / (1024.0 * 1024.0));

        // Hash check on out_vals
#ifdef VRAMX_USE_NVRTC
        CUdeviceptr dp_h = 0;
        CHECK_CU_B(cuMemAlloc(&dp_h, 8ull));
        CHECK_CU_B(cuMemsetD8(dp_h, 0, 8ull));
        uint64_t* dh_out = reinterpret_cast<uint64_t*>(dp_h);
        uint32_t z0 = 0u, ne = num_edges;
        void* hargs[] = {&d_out, &z0, &ne, &dh_out};
        rt.launch_kernel(user_mod, "baseline_hash_u32_kernel", 256u, 256u, 0u, rt.compute_stream(), hargs);
        rt.synchronize();
        uint64_t vx_hash = 0ull;
        CHECK_CU_B(cuMemcpyDtoH(&vx_hash, dp_h, 8ull));
        CHECK_CU_B(cuMemFree(dp_h));
        if (dp_off) CHECK_CU_B(cuMemFree(dp_off));
        CHECK_CU_B(cuMemFree(dp_tgt));
        if (dp_eid) CHECK_CU_B(cuMemFree(dp_eid));
        CHECK_CU_B(cuMemFree(dp_out));
        if (dp_hits) CHECK_CU_B(cuMemFree(dp_hits));
        if (dp_miss) CHECK_CU_B(cuMemFree(dp_miss));
        rt.unload_cuda_module(user_mod);
#else
        uint64_t* dh_out = nullptr;
        CHECK_RT_B(cudaMalloc(&dh_out, 8ull));
        CHECK_RT_B(cudaMemset(dh_out, 0, 8ull));
        baseline_hash_u32_kernel<<<256u, 256u, 0, reinterpret_cast<cudaStream_t>(rt.compute_stream())>>>(
            reinterpret_cast<const uint32_t*>(d_out), 0u, num_edges, dh_out);
        rt.synchronize();
        uint64_t vx_hash = 0ull;
        CHECK_RT_B(cudaMemcpy(&vx_hash, dh_out, 8ull, cudaMemcpyDeviceToHost));
        CHECK_RT_B(cudaFree(dh_out));
        CHECK_RT_B(cudaFree(d_off));
        CHECK_RT_B(cudaFree(d_tgt));
        CHECK_RT_B(cudaFree(d_eid));
        CHECK_RT_B(cudaFree(d_out));
        CHECK_RT_B(cudaFree(d_hits));
        CHECK_RT_B(cudaFree(d_miss));
#endif
        assert(vx_hash == expected_hash);
        rt.shutdown();
    }
    return row;
}

// ============================================================================
// Workload 4: Incompressible Crossover Check (2.0 GiB & 3.0 GiB Random)
// ============================================================================
static BenchRow run_incomp_crossover_bench(
        const std::string& src_dir,
        double virtual_gib,
        bool force_virtualized = false) {
    BenchRow row{};
    row.workload = force_virtualized ? "Incomp. Forced-Virt" : "Incomp. Random Cross";
    row.virtual_gib = virtual_gib;

    uint32_t pages_per_buf = static_cast<uint32_t>(std::llround(virtual_gib * 131072.0));
    size_t elems_per_buf = static_cast<size_t>(pages_per_buf) * vramx::VRAMX_PAGE_WORDS;
    size_t buf_bytes = elems_per_buf * sizeof(uint32_t);
    uint64_t expected_hash = 0ull;

    for (int mode = 0; mode < 3; ++mode) {
        BaselineEnv env;
        env.init(src_dir);
        if (mode == 0 && (buf_bytes * 2ull) > (env.free_vram - (256ULL << 20))) {
            env.shutdown();
            continue;
        }
        uint32_t* d_in = reinterpret_cast<uint32_t*>(
            mode == 0 ? env.alloc_device(buf_bytes) : env.alloc_managed(buf_bytes, mode == 2));
        uint32_t* d_out = reinterpret_cast<uint32_t*>(
            mode == 0 ? env.alloc_device(buf_bytes) : env.alloc_managed(buf_bytes, mode == 2));

        const uint32_t chunk_pages = 32768u;
        for (uint32_t off = 0u; off < pages_per_buf; off += chunk_pages) {
            uint32_t cnt = std::min(chunk_pages, pages_per_buf - off);
            uint32_t* ptr = d_in + (static_cast<size_t>(off) << 10);
            uint32_t blks = (cnt * 1024u + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&ptr, &off, &cnt};
            env.launch("baseline_init_incomp_kernel", blks, 256u, args);
#else
            baseline_init_incomp_kernel<<<blks, 256u, 0, env.compute_stream>>>(ptr, off, cnt);
#endif
        }
        env.sync_all();

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t off = 0u; off < pages_per_buf; off += chunk_pages) {
            uint32_t cnt = std::min(chunk_pages, pages_per_buf - off);
            uint32_t* pin = d_in + (static_cast<size_t>(off) << 10);
            uint32_t* pout = d_out + (static_cast<size_t>(off) << 10);
            if (mode == 2) {
                env.prefetch_to_device(pin, static_cast<size_t>(cnt) << 12, true);
                env.prefetch_to_device(pout, static_cast<size_t>(cnt) << 12, true);
                env.sync_copy_wait_compute();
            }
            uint32_t blks = (cnt * 1024u + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&pin, &pout, &cnt};
            env.launch("baseline_incomp_transform_kernel", blks, 256u, args);
#else
            baseline_incomp_transform_kernel<<<blks, 256u, 0, env.compute_stream>>>(pin, pout, cnt);
#endif
        }
        env.sync_all();
        double ms = elapsed_ms(t0);

        uint64_t h = env.hash_u32_buffer(d_out, elems_per_buf);
        if (expected_hash == 0ull) expected_hash = h;
        assert(h == expected_hash);

        if (mode == 0) row.native_ms = ms;
        else if (mode == 1) row.um_default_ms = ms;
        else row.um_prefetch_ms = ms;

        env.free_ptr(d_in);
        env.free_ptr(d_out);
        env.shutdown();
    }

    // Mode 3: libvramx (RES_NATIVE_DIRECT fast path when fitting in VRAM; forced-virt tests early-abort + auto-bypass)
    {
        vramx::RuntimeConfig cfg = make_safe_rtx2050_config(src_dir);
        cfg.enable_native_fast_path = !force_virtualized;
        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/bench_suite.cu");
#else
        void* user_mod = nullptr;
#endif
        auto b_in = rt.alloc_buffer<uint32_t>(elems_per_buf, vramx::BDI_UNSIGNED_U32);
        auto b_out = rt.alloc_buffer<uint32_t>(elems_per_buf, vramx::BDI_UNSIGNED_U32);

        std::vector<vramx::TileTask> init_tasks;
        const uint32_t step = 2048u;
        for (uint32_t off = 0u; off < pages_per_buf; off += step) {
            uint32_t cnt = std::min(step, pages_per_buf - off);
            init_tasks.push_back(vramx::TileTask{
                b_in.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t bv = b_in.base_vpage, vo = off, pc = cnt;
                    uint32_t* nat = r.buffer_native_ptr(b_in);
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &bv, &vo, &pc, &nat};
                    r.launch_kernel(user_mod, "vramx_init_incomp_kernel", blks, 128u, 0u, stream, args);
#else
                    vramx_init_incomp_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, bv, vo, pc, nat);
#endif
                }
            });
        }
        rt.submit(init_tasks);
        rt.flush_zone1();

        auto t0 = std::chrono::steady_clock::now();
        std::vector<vramx::TileTask> xform_tasks;
        for (uint32_t off = 0u; off < pages_per_buf; off += step) {
            uint32_t cnt = std::min(step, pages_per_buf - off);
            xform_tasks.push_back(vramx::TileTask{
                b_out.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    const uint8_t* z2 = r.device_zone2_base();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t ib = b_in.base_vpage, ob = b_out.base_vpage, vo = off, pc = cnt;
                    const uint32_t* in_nat = r.buffer_native_ptr(b_in);
                    uint32_t* out_nat = r.buffer_native_ptr(b_out);
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z2, &z1, &ib, &ob, &vo, &pc, &in_nat, &out_nat};
                    r.launch_kernel(user_mod, "vramx_incomp_transform_kernel", blks, 128u, 0u, stream, args);
#else
                    vramx_incomp_transform_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z2, z1, ib, ob, vo, pc, in_nat, out_nat);
#endif
                },
                {vramx::TileSpan{b_in.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY}}
            });
        }
        rt.submit(xform_tasks);
        rt.flush_zone1();
        row.vramx_ms = elapsed_ms(t0);

        vramx::RuntimeStats st = rt.get_stats();
        record_vramx_row_stats(row, st, virtual_gib * 1024.0);

        uint64_t vx_hash = hash_vramx_buffer(rt, user_mod, b_out.buffer_id, b_out.base_vpage, b_out.num_pages);
        assert(vx_hash == expected_hash);

#ifdef VRAMX_USE_NVRTC
        rt.unload_cuda_module(user_mod);
#endif
        rt.shutdown();
    }
    return row;
}

static void print_table(const std::vector<BenchRow>& rows) {
    std::printf("\n=================================================================================================================================================\n");
    std::printf("%-22s | %4s | %7s | %6s | %11s | %11s | %10s | %11s | %11s | %10s | %10s\n",
                "Workload", "Path", "VirtGiB", "Ratio", "Nat/Z2 MiB", "Host MiB",
                "Native ms", "UM-Def ms", "UM-Pref ms", "libvramx", "vs UM-Pref");
    std::printf("-----------------------+------+---------+--------+-------------+-------------+------------+-------------+-------------+------------+-----------\n");
    for (const BenchRow& r : rows) {
        char nat_buf[24], um_d_buf[24], um_p_buf[24], spd_buf[24];
        if (r.native_ms >= 0.0) std::snprintf(nat_buf, sizeof(nat_buf), "%10.1f", r.native_ms);
        else std::snprintf(nat_buf, sizeof(nat_buf), "   OOM/N/A");
        std::snprintf(um_d_buf, sizeof(um_d_buf), "%11.1f", r.um_default_ms);
        std::snprintf(um_p_buf, sizeof(um_p_buf), "%11.1f", r.um_prefetch_ms);
        double spd = r.um_prefetch_ms / r.vramx_ms;
        std::snprintf(spd_buf, sizeof(spd_buf), "%8.2fx", spd);
        const char* path_str = r.used_native ? "NAT" : "VIRT";
        double vram_used_mib = r.used_native ? r.native_mib : r.peak_z2_mib;

        std::printf("%-22s | %-4s | %7.1f | %5.2fx | %11.1f | %11.1f | %10s | %11s | %11s | %10.1f | %10s\n",
                    r.workload.c_str(), path_str, r.virtual_gib, r.ratio, vram_used_mib, r.host_spill_mib,
                    nat_buf, um_d_buf, um_p_buf, r.vramx_ms, spd_buf);
    }
    std::printf("=================================================================================================================================================\n");
    uint32_t engines = 0u;
    bool has_pcie_or_cp = false;
    for (const BenchRow& r : rows) {
        if (r.async_engines > engines) engines = r.async_engines;
        if (r.pcie_h2d_ops > 0ull || r.pcie_d2h_ops > 0ull || r.clockpro_promotions > 0ull) {
            has_pcie_or_cp = true;
        }
    }
    if (has_pcie_or_cp || engines > 0u) {
        std::printf("\n[Phase 2 Telemetry | Async Copy Engines=%u]\n", engines);
        for (const BenchRow& r : rows) {
            if (r.used_native && r.pcie_h2d_ops == 0ull && r.pcie_d2h_ops == 0ull) continue;
            double h2d_mib = static_cast<double>(r.pcie_h2d_bytes) / (1024.0 * 1024.0);
            double d2h_mib = static_cast<double>(r.pcie_d2h_bytes) / (1024.0 * 1024.0);
            double avg_h2d_kb = (r.pcie_h2d_ops > 0ull)
                ? (static_cast<double>(r.pcie_h2d_bytes) / 1024.0 / static_cast<double>(r.pcie_h2d_ops))
                : 0.0;
            double avg_d2h_kb = (r.pcie_d2h_ops > 0ull)
                ? (static_cast<double>(r.pcie_d2h_bytes) / 1024.0 / static_cast<double>(r.pcie_d2h_ops))
                : 0.0;
            double sec = r.vramx_ms / 1000.0;
            double agg_gbs = (sec > 0.0)
                ? ((static_cast<double>(r.pcie_h2d_bytes + r.pcie_d2h_bytes) / (1024.0 * 1024.0 * 1024.0)) / sec)
                : 0.0;
            std::printf("  %-22s %5.1f GiB | H2D=%7.1f MiB/%4lu ops (avg %6.1f KB/op) | D2H=%7.1f MiB/%4lu ops (avg %6.1f KB/op) | AvgPCIe=%.2f GB/s | ClockPro: prom=%lu, refaults=%lu\n",
                        r.workload.c_str(), r.virtual_gib,
                        h2d_mib, static_cast<unsigned long>(r.pcie_h2d_ops), avg_h2d_kb,
                        d2h_mib, static_cast<unsigned long>(r.pcie_d2h_ops), avg_d2h_kb,
                        agg_gbs,
                        static_cast<unsigned long>(r.clockpro_promotions),
                        static_cast<unsigned long>(r.eviction_refaults));
        }
    }
}

static void run_nvme_20g_bench(const std::string& src_dir) {
    const double virtual_gib = 20.0;
    uint32_t nz = static_cast<uint32_t>(std::llround(virtual_gib * 2048.0)); // 40,960 slices = 10 GiB in + 10 GiB out
    uint32_t grid_pages = nz * 64u;
    size_t grid_elems = static_cast<size_t>(grid_pages) * vramx::VRAMX_PAGE_WORDS;

    vramx::RuntimeConfig cfg = make_safe_rtx2050_config(src_dir);
    cfg.enable_native_fast_path = false;
    cfg.max_virtual_pages = 8388608u;              // 32 GiB virtual space
    cfg.host_pool_bytes = 4ULL << 30;              // 4.0 GiB pinned Host RAM
    cfg.disk_pool_bytes = 16ULL << 30;             // 16.0 GiB Tier-4 NVMe swap
    cfg.disk_pool_path = "/tmp/vramx_nvme_20g_bench.bin";

    vramx::Runtime rt;
    rt.init(cfg);
    vramx::RuntimeConfig rc = rt.resolved_config();
    std::printf("\n=================================================================================================\n");
    std::printf("libvramx Tier-4 NVMe Out-of-Core Benchmark: %.1f GiB 3D Jacobi Stencil (RTX 2050 4 GB VRAM)\n", virtual_gib);
    std::printf("[Config] Zone2=%u slabs (%.1f MiB), Zone1=%.1f MiB, Host=%.1f GiB, NVMe=%.1f GiB\n",
                rc.zone2_superslabs, rc.zone2_superslabs * 0.25,
                rc.zone1_frames * 4096.0 / (1024.0 * 1024.0),
                static_cast<double>(rc.host_pool_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(rc.disk_pool_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

#ifdef VRAMX_USE_NVRTC
    void* user_mod = rt.compile_cuda_module(src_dir + "/bench_suite.cu");
    CUdeviceptr dp_fail = 0;
    CHECK_CU_B(cuMemAlloc(&dp_fail, sizeof(uint32_t)));
    CHECK_CU_B(cuMemsetD8(dp_fail, 0, sizeof(uint32_t)));
    uint32_t* d_fail = reinterpret_cast<uint32_t*>(dp_fail);
#else
    void* user_mod = nullptr;
    uint32_t* d_fail = nullptr;
    CHECK_RT_B(cudaMalloc(&d_fail, sizeof(uint32_t)));
    CHECK_RT_B(cudaMemset(d_fail, 0, sizeof(uint32_t)));
#endif

    auto g_in = rt.alloc_buffer<float>(grid_elems, vramx::BDI_FLOAT_F32);
    auto g_out = rt.alloc_buffer<float>(grid_elems, vramx::BDI_FLOAT_F32);

    std::vector<vramx::TileTask> init_tasks;
    const uint32_t init_step = 2048u;
    for (uint32_t off = 0u; off < grid_pages; off += init_step) {
        uint32_t cnt = std::min(init_step, grid_pages - off);
        init_tasks.push_back(vramx::TileTask{
            g_in.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
            [=](vramx::Runtime& r, uint32_t, void* stream) {
                const vramx::VramxPTE* ptes = r.device_pte_table();
                uint8_t* z1 = r.device_zone1_base();
                uint32_t bv = g_in.base_vpage, vo = off, pc = cnt;
                float* nat = r.buffer_native_ptr(g_in);
                uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                void* args[] = {&ptes, &z1, &bv, &vo, &pc, &nat};
                r.launch_kernel(user_mod, "vramx_init_stencil_kernel", blks, 128u, 0u, stream, args);
#else
                vramx_init_stencil_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                    ptes, z1, bv, vo, pc, nat);
#endif
            }
        });
    }
    rt.submit(init_tasks);
    rt.flush_zone1();

    auto t0 = std::chrono::steady_clock::now();
    std::vector<vramx::TileTask> stencil_tasks;
    const uint32_t tile_z = 16u;
    for (uint32_t z0 = 0u; z0 < nz; z0 += tile_z) {
        uint32_t zc = std::min(tile_z, nz - z0);
        uint32_t iz0 = (z0 > 0u) ? (z0 - 1u) : 0u;
        uint32_t iz1 = std::min(nz, z0 + zc + 1u);
        stencil_tasks.push_back(vramx::TileTask{
            g_out.buffer_id, z0 * 64u, zc * 64u, vramx::ACCESS_WRITE_ZONE2_DIRECT,
            [=](vramx::Runtime& r, uint32_t, void* stream) {
                vramx::Zone2SlabAllocator alloc = r.device_allocator();
                vramx::VramxPTE* ptes = r.device_pte_table();
                const uint8_t* z1 = r.device_zone1_base();
                vramx::DeferredFreeQueue* dfq = r.device_deferred_queue();
                uint32_t ep = r.current_epoch();
                uint32_t* fc = r.device_fail_counter();
                uint32_t in_bv = g_in.base_vpage, out_bv = g_out.base_vpage;
                uint32_t n_z = nz, zs = z0, zcnt = zc;
                const float* in_nat = r.buffer_native_ptr(g_in);
                float* out_nat = r.buffer_native_ptr(g_out);
                uint32_t blks = (zc * 64u + 1u) / 2u;
#ifdef VRAMX_USE_NVRTC
                void* args[] = {&alloc, &ptes, &z1, &dfq, &ep, &fc, &in_bv, &out_bv, &n_z, &zs, &zcnt, &in_nat, &out_nat};
                r.launch_kernel(user_mod, "vramx_stencil_7pt_kernel", blks, 64u, 0u, stream, args);
#else
                vramx_stencil_7pt_kernel<<<blks, 64u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                    alloc, ptes, z1, dfq, ep, fc, in_bv, out_bv, n_z, zs, zcnt, in_nat, out_nat);
#endif
            },
            {vramx::TileSpan{g_in.buffer_id, iz0 * 64u, (iz1 - iz0) * 64u, vramx::ACCESS_READ_ONLY}}
        });
    }
    rt.submit(stencil_tasks);
    rt.synchronize();
    double jacobi_ms = elapsed_ms(t0);
    vramx::RuntimeStats st_mid = rt.get_stats();

    // Verify all 10.0 GiB output grid (20.0 GiB total working set) bit-for-bit across Zone2+Host+NVMe
    std::vector<vramx::TileTask> ver_tasks;
    for (uint32_t z0 = 0u; z0 < nz; z0 += 32u) {
        uint32_t zc = std::min(32u, nz - z0);
        ver_tasks.push_back(vramx::TileTask{
            g_out.buffer_id, z0 * 64u, zc * 64u, vramx::ACCESS_READ_ONLY,
            [=](vramx::Runtime& r, uint32_t, void* stream) {
                const vramx::VramxPTE* ptes = r.device_pte_table();
                const uint8_t* z2 = r.device_zone2_base();
                const uint8_t* z1 = r.device_zone1_base();
                uint32_t out_bv = g_out.base_vpage, n_z = nz, zs = z0, zcnt = zc;
                uint32_t* df = d_fail;
                uint32_t blks = (zc * 64u + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                void* args[] = {&ptes, &z2, &z1, &out_bv, &n_z, &zs, &zcnt, &df};
                r.launch_kernel(user_mod, "vramx_verify_stencil_analytic_kernel", blks, 128u, 0u, stream, args);
#else
                vramx_verify_stencil_analytic_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                    ptes, z2, z1, out_bv, n_z, zs, zcnt, df);
#endif
            }
        });
    }
    rt.submit(ver_tasks);
    rt.synchronize();

    uint32_t h_fail = 0u;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_B(cuMemcpyDtoH(&h_fail, dp_fail, sizeof(uint32_t)));
    CHECK_CU_B(cuMemFree(dp_fail));
#else
    CHECK_RT_B(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_RT_B(cudaFree(d_fail));
#endif
    vramx::RuntimeStats st_end = rt.get_stats();
    assert(h_fail == 0u);
    assert(st_end.runtime_errors == 0u);
    assert(st_end.disk_write_bytes > 0ull);
    assert(st_end.disk_read_bytes > 0ull);

    double logical_gb = virtual_gib * 1.073741824;
    double jacobi_sec = jacobi_ms / 1000.0;
    double eff_gbps = (logical_gb / 2.0) / jacobi_sec; // 10 GiB read + 10 GiB write = 20 GiB total
    double io_gbps = (logical_gb) / jacobi_sec;
    std::printf("Elapsed=%.1f ms | Virtual Throughput=%.2f GB/s (%.2f GB/s R+W) | io_uring=%d\n",
                jacobi_ms, eff_gbps, io_gbps, st_end.io_uring_active ? 1 : 0);
    std::printf("Zone2=%.1f MiB | HostMid=%.1f MiB | DiskBackedMid=%u pages | PeakDisk=%.1f MiB\n",
                calc_zone2_used_mib(st_mid),
                static_cast<double>(st_mid.host_pool_used_bytes) / (1024.0 * 1024.0),
                st_mid.disk_backed_pages,
                static_cast<double>(st_end.peak_disk_used_bytes) / (1024.0 * 1024.0));
    std::printf("NVMe Write=%.1f MiB (%lu ops) | NVMe Read=%.1f MiB (%lu ops) | BitDiffs=%u\n",
                static_cast<double>(st_end.disk_write_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long>(st_end.disk_write_ops),
                static_cast<double>(st_end.disk_read_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long>(st_end.disk_read_ops),
                h_fail);
    std::printf("=================================================================================================\n");
    std::printf("\n20.0 GiB TIER-4 NVME OUT-OF-CORE BENCHMARK PASSED ON RTX 2050 (0 bit diffs)\n");

#ifdef VRAMX_USE_NVRTC
    rt.unload_cuda_module(user_mod);
#endif
    rt.shutdown();
}

int main(int argc, char** argv) {
    std::string src_dir = resolve_source_dir_b(argc > 0 ? argv[0] : nullptr);
    bool incomp_virt_only = false;
    bool nvme_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--incomp-virt-only") == 0) {
            incomp_virt_only = true;
        } else if (std::strcmp(argv[i], "--nvme-bench") == 0) {
            nvme_bench = true;
        }
    }
    if (nvme_bench) {
        run_nvme_20g_bench(src_dir);
        return 0;
    }
    vramx::DeviceCapabilities caps = vramx::Runtime::query_device_capabilities(0);
    std::printf("[DeviceCapabilities] GPU=\"%s\" sm_%d%d | VRAM=%.1f/%.1f MiB | SMs=%d Warp=%d Engines=%d | SMEM=%d/%d KB | PeakVRAM=%.1f GB/s\n",
                caps.device_name.c_str(), caps.sm_major, caps.sm_minor,
                static_cast<double>(caps.free_vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(caps.total_vram_bytes) / (1024.0 * 1024.0),
                caps.multiprocessor_count, caps.warp_size, caps.async_engine_count,
                caps.max_smem_per_block / 1024, caps.max_smem_per_block_optin / 1024,
                caps.peak_vram_gbps);
    vramx::RuntimeConfig probe_cfg = make_safe_rtx2050_config(src_dir);
    std::printf("[Phase 4 Config] NativeFastPath=%s, Zone2=%u slabs (%.1f MiB), Zone1=%u frames (%.1f MiB), PTE=%u pages (%.1f MiB), HostCap=%.1f GiB\n",
                incomp_virt_only ? "DISABLED (forced virtualized check)" : "ENABLED",
                probe_cfg.zone2_superslabs, probe_cfg.zone2_superslabs * 0.25,
                probe_cfg.zone1_frames, probe_cfg.zone1_frames * 4096.0 / (1024.0 * 1024.0),
                probe_cfg.max_virtual_pages, probe_cfg.max_virtual_pages * 8.0 / (1024.0 * 1024.0),
                static_cast<double>(probe_cfg.host_pool_bytes) / (1024.0 * 1024.0 * 1024.0));

    std::vector<BenchRow> rows;
    if (incomp_virt_only) {
        for (double wg : {2.0, 3.0}) {
            std::printf("Running Forced-Virtualized Incompressible Random @ %.1f GiB...\n", wg);
            std::fflush(stdout);
            rows.push_back(run_incomp_crossover_bench(src_dir, wg, true));
        }
        print_table(rows);
        std::printf("\nFORCED-VIRTUALIZED INCOMPRESSIBLE BYPASS BENCHMARK PASSED ON RTX 2050\n");
        return 0;
    }
    const double sweep[4] = {2.0, 3.0, 6.0, 12.0};

    // 1. Incompressible Crossover Window (2.0 GiB & 3.0 GiB)
    for (double wg : {2.0, 3.0}) {
        std::printf("Running Incompressible Random Crossover @ %.1f GiB...\n", wg);
        std::fflush(stdout);
        rows.push_back(run_incomp_crossover_bench(src_dir, wg));
    }

    // 2. 3D Jacobi Stencil Sweep
    for (double wg : sweep) {
        std::printf("Running 3D 7-Point Jacobi Stencil @ %.1f GiB...\n", wg);
        std::fflush(stdout);
        rows.push_back(run_stencil_bench(src_dir, wg));
    }

    // 3. 3-Step Out-of-Core Partitioned Radix Sort Sweep
    for (double wg : sweep) {
        std::printf("Running 3-Step Partitioned Radix Sort @ %.1f GiB...\n", wg);
        std::fflush(stdout);
        rows.push_back(run_radix_bench(src_dir, wg));
    }

    // 4. Two-Phase Frontier-Bucketed Graph Traversal Sweep
    for (double wg : sweep) {
        std::printf("Running Two-Phase Frontier Graph Traversal @ %.1f GiB...\n", wg);
        std::fflush(stdout);
        rows.push_back(run_graph_bench(src_dir, wg));
    }

    print_table(rows);
    std::printf("\nALL PHASE 4 BENCHMARKS & BIT-EXACT PARITY VERIFICATIONS PASSED ON RTX 2050\n");
    return 0;
}

#endif // VRAMX_DEVICE_ONLY
