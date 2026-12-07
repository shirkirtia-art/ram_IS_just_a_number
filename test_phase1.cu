#ifndef VRAMX_DEVICE_ONLY
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include "shared_basis_1t.cuh"
#endif

#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

// ============================================================================
// Device Kernels (compiled identically by nvcc -arch=sm_86 and NVRTC sm_86)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

extern "C" __global__ void init_allocator_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t num_superslabs) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_superslabs) {
        vramx::SuperSlabDesc& ss = alloc.slabs[tid];
        ss.meta = vramx::pack_slab_meta(
            vramx::SLAB_UNBOUND, vramx::VRAMX_UNBOUND_CLASS, 0u, 0u, 0u);
        ss.summary_mask = 0u;
        ss.reserved = 0u;
        for (uint32_t i = 0u; i < vramx::VRAMX_LEAF_WORDS_PER_SLAB; ++i) {
            ss.leaf_words[i] = 0ULL;
        }
        vramx::global_bitmap_set(alloc.unbound, tid);
    }
    if (tid < vramx::VRAMX_GLOBAL_LEAF_WORDS) {
        for (uint32_t c = 0u; c < vramx::VRAMX_NUM_SIZE_CLASSES; ++c) {
            alloc.class_avail[c].leaf[tid] = 0ULL;
        }
    }
    if (tid < vramx::VRAMX_GLOBAL_ROOT_WORDS) {
        for (uint32_t c = 0u; c < vramx::VRAMX_NUM_SIZE_CLASSES; ++c) {
            alloc.class_avail[c].root[tid] = 0ULL;
        }
    }
    if (tid < vramx::VRAMX_NUM_SIZE_CLASSES * vramx::VRAMX_BIND_LOCK_STRIPES &&
        alloc.class_bind_lock != nullptr) {
        alloc.class_bind_lock[tid] = 0u;
    }
    if (tid == 0u && alloc.stats != nullptr) {
        alloc.stats->alloc_count = 0u;
        alloc.stats->free_count = 0u;
        alloc.stats->recycle_count = 0u;
        alloc.stats->bind_count = 0u;
        alloc.stats->double_free_errors = 0u;
        alloc.stats->invalid_state_errors = 0u;
    }
}

// Test 1 (Device): Bit-exact VramxPTE union packing, quantization & base-relative offset
extern "C" __global__ void test_pte_packing_kernel(
        uint8_t* zone2_base,
        uint8_t* zone1_base,
        uint32_t* fail_count) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    auto check = [&](bool cond) {
        if (!cond) atomicAdd(fail_count, 1u);
    };

    // 1. Verify quantize_bursts for 0..130
    for (uint32_t b = 0u; b <= 130u; ++b) {
        uint32_t q = vramx::quantize_bursts(b);
        if (b == 0u) {
            check(q == 0u);
            check(vramx::burst_to_size_class(b) == -1);
        } else {
            int cls = vramx::burst_to_size_class(b);
            check(cls >= 0 && cls < static_cast<int>(vramx::VRAMX_NUM_SIZE_CLASSES));
            check(q == vramx::VRAMX_CLASS_BURSTS[cls]);
            check(q >= (b <= 128u ? b : 128u));
        }
    }

    // 2. Verify RES_VRAM_COMPRESSED max 27-bit index & base-relative Zone 2 pointer
    uint32_t max_slab_idx = 0x07FFFFFFu; // 4 GiB - 32 B
    vramx::VramxPTE p_vram = vramx::VramxPTE::make_vram_compressed(
        max_slab_idx, 19u, vramx::CODEC_BDI_PACKED, true, 0x123456u);
    check(p_vram.residency() == vramx::RES_VRAM_COMPRESSED);
    check(p_vram.codec() == vramx::CODEC_BDI_PACKED);
    check(p_vram.dirty() == true);
    check(p_vram.vram_slab_32B() == max_slab_idx);
    check(p_vram.bursts() == 24u); // 19 quantized up to 24 bursts (768 B)
    check(p_vram.slot_or_epoch() == 0x123456u);
    check(p_vram.vram_offset_bytes() == (static_cast<uint64_t>(max_slab_idx) << 5));
    check(p_vram.zone2_ptr(zone2_base) == zone2_base + p_vram.vram_offset_bytes());

    // 3. Verify RES_HOST_BACKED 51-bit host slab index (64 PiB range)
    uint64_t max_host_idx = 0x0007FFFFFFFFFFFFull; // 51 bits all 1s
    vramx::VramxPTE p_host = vramx::VramxPTE::make_host_backed(
        max_host_idx, 33u, vramx::CODEC_DELTA_XOR, false);
    check(p_host.residency() == vramx::RES_HOST_BACKED);
    check(p_host.codec() == vramx::CODEC_DELTA_XOR);
    check(p_host.dirty() == false);
    check(p_host.bursts() == 48u); // 33 quantized up to 48 bursts (1,536 B)
    check(p_host.host_slab_idx_32B() == max_host_idx);
    check(p_host.host_offset_bytes() == (max_host_idx << 5));

    // Arbitrary 51-bit mixed pattern
    uint64_t pattern_idx = 0x0005A3C19E7B214Full;
    vramx::VramxPTE p_host2 = vramx::VramxPTE::make_host_backed(
        pattern_idx, 1u, vramx::CODEC_BDI_PACKED, true);
    check(p_host2.host_slab_idx_32B() == pattern_idx);
    check(p_host2.bursts() == 4u);
    check(p_host2.dirty() == true);

    // 4. Verify RES_ZONE1_ACTIVE and RES_ZERO_ELIDED
    vramx::VramxPTE p_z1 = vramx::VramxPTE::make_zone1_active(
        131071u, true, 777u, 11u, vramx::CODEC_RAW_4KB);
    check(p_z1.residency() == vramx::RES_ZONE1_ACTIVE);
    check(p_z1.slot_or_epoch() == 131071u);
    check(p_z1.zone1_ptr(zone1_base) == zone1_base + (131071ull << 12));
    check(p_z1.vram_slab_32B() == 777u);
    check(p_z1.bursts() == 12u);

    vramx::VramxPTE p_zero = vramx::VramxPTE::make_zero_elided(42u);
    check(p_zero.residency() == vramx::RES_ZERO_ELIDED);
    check(p_zero.bursts() == 0u);
    check(p_zero.slot_or_epoch() == 42u);

    // 5. Round-trip 64-bit representation
    vramx::VramxPTE rt = vramx::VramxPTE::from_u64(p_host2.as_u64());
    check(rt.word0 == p_host2.word0 && rt.word1 == p_host2.word1);
}

// Test 2 (Device): ITS-safe warp-private 16-entry SMEM TLB (uniform, divergent, masked)
extern "C" __global__ void test_warp_tlb_kernel(
        const vramx::VramxPTE* global_pte_table,
        uint32_t num_pages,
        uint32_t* hit_counter,
        uint32_t* miss_counter,
        uint32_t* fail_count) {
    // 8 warps x 16 entries x 16 B = 2,048 B shared memory
    __shared__ vramx::WarpTlbEntry smem_tlb[8][vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= 8u) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_id];
    vramx::warp_tlb_invalidate(my_tlb);

    // Phase A: Uniform warp lookups (repeated hits after cold miss)
    for (uint32_t rep = 0u; rep < 4u; ++rep) {
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t vpage = (blockIdx.x * 8u + p) % num_pages;
            vramx::VramxPTE got = vramx::warp_tlb_lookup(
                my_tlb, global_pte_table, vpage, hit_counter, miss_counter);
            vramx::VramxPTE exp = global_pte_table[vpage];
            if (got.as_u64() != exp.as_u64()) {
                atomicAdd(fail_count, 1u);
            }
        }
    }

    // Phase B: Divergent warp lookups with deliberate 16-entry slot aliasing
    // Lanes query vpage and vpage + 16 + 32 (colliding on slot = vpage & 15)
    for (uint32_t round = 0u; round < 6u; ++round) {
        uint32_t vpage = (lane + round * 16u + warp_id * 3u) % num_pages;
        vramx::VramxPTE got = vramx::warp_tlb_lookup(
            my_tlb, global_pte_table, vpage, hit_counter, miss_counter);
        vramx::VramxPTE exp = global_pte_table[vpage];
        if (got.as_u64() != exp.as_u64()) {
            atomicAdd(fail_count, 1u);
        }
    }

    // Phase C: Masked warp execution (Lane 0 inactive!)
    if (lane >= 13u && (lane & 1u) != 0u) {
        uint32_t vpage = (lane * 7u + warp_id) % num_pages;
        vramx::VramxPTE got = vramx::warp_tlb_lookup(
            my_tlb, global_pte_table, vpage, hit_counter, miss_counter);
        vramx::VramxPTE exp = global_pte_table[vpage];
        if (got.as_u64() != exp.as_u64()) {
            atomicAdd(fail_count, 1u);
        }
    }
    __syncwarp();

    // Phase D: Re-query uniform page after slot overwrite to confirm tag checks
    vramx::warp_tlb_invalidate(my_tlb);
    uint32_t final_page = (blockIdx.x * 16u + warp_id) % num_pages;
    vramx::VramxPTE g1 = vramx::warp_tlb_lookup(
        my_tlb, global_pte_table, final_page, hit_counter, miss_counter);
    vramx::VramxPTE g2 = vramx::warp_tlb_lookup(
        my_tlb, global_pte_table, final_page, hit_counter, miss_counter);
    vramx::VramxPTE e = global_pte_table[final_page];
    if (g1.as_u64() != e.as_u64() || g2.as_u64() != e.as_u64()) {
        atomicAdd(fail_count, 1u);
    }
}

// Test 3A (Device): 131,072+ simultaneous live allocations across all 12 size classes
// Uses atomicCAS ownership stamping across every allocated 32 B burst to prove ZERO overlaps.
extern "C" __global__ void test_concurrent_alloc_stamp_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t total_threads,
        uint32_t* burst_owners,      // 1 uint32_t per 32 B burst in Zone 2 pool
        uint32_t* out_slabs,
        uint32_t* out_quantized_bursts,
        uint32_t* fail_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_threads) return;

    // Distribute uniformly across all 12 size classes with non-quantized raw bursts
    uint32_t cls_pick = (tid * 7u + (tid >> 5)) % vramx::VRAMX_NUM_SIZE_CLASSES;
    uint32_t class_b = vramx::VRAMX_CLASS_BURSTS[cls_pick];
    uint32_t prev_b = (cls_pick == 0u) ? 0u : vramx::VRAMX_CLASS_BURSTS[cls_pick - 1u];
    uint32_t raw_b = prev_b + 1u + (tid % (class_b - prev_b));
    uint32_t q_b = vramx::quantize_bursts(raw_b);
    if (q_b != class_b) {
        atomicAdd(fail_count, 1u);
    }

    uint32_t slab_idx = alloc.alloc_slab(raw_b);
    out_slabs[tid] = slab_idx;
    out_quantized_bursts[tid] = q_b;
    if (slab_idx == vramx::VRAMX_ALLOC_FAIL) {
        uint32_t idx = atomicAdd(fail_count, 1u);
        if (idx < 8u) printf("  [diag 3A alloc] tid=%u cls=%u ALLOC_FAIL\n", tid, cls_pick);
        return;
    }

    // Verify alignment and bounds using VramxPTE relative offset math
    vramx::VramxPTE pte = vramx::VramxPTE::make_vram_compressed(
        slab_idx, raw_b, vramx::CODEC_BDI_PACKED);
    if (pte.bursts() != q_b || pte.vram_slab_32B() != slab_idx) {
        atomicAdd(fail_count, 1u);
    }
    if ((slab_idx & vramx::VRAMX_SUPERSLAB_MASK) % q_b != 0u) {
        atomicAdd(fail_count, 1u);
    }

    // Atomically stamp ownership across all `q_b` bursts in the allocated slot + canary in VRAM
    uint32_t owner_tag = tid + 1u;
    for (uint32_t k = 0u; k < q_b; ++k) {
        uint32_t prev_owner = atomicCAS(&burst_owners[slab_idx + k], 0u, owner_tag);
        if (prev_owner != 0u) {
            uint32_t idx = atomicAdd(fail_count, 1u); // Overlap detected!
            if (idx < 8u) printf("  [diag 3A overlap] tid=%u slab=%u k=%u prev=%u\n", tid, slab_idx, k, prev_owner);
        }
    }
    uint32_t* vram_slot_ptr = reinterpret_cast<uint32_t*>(pte.zone2_ptr(alloc.zone2_base));
    vram_slot_ptr[0] = owner_tag;
    vram_slot_ptr[(q_b * vramx::VRAMX_BURST_BYTES) / 4u - 1u] = ~owner_tag;
}

extern "C" __global__ void test_concurrent_verify_and_free_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t total_threads,
        uint32_t* burst_owners,
        const uint32_t* in_slabs,
        const uint32_t* in_quantized_bursts,
        uint32_t* fail_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_threads) return;

    uint32_t slab_idx = in_slabs[tid];
    uint32_t q_b = in_quantized_bursts[tid];
    if (slab_idx == vramx::VRAMX_ALLOC_FAIL) {
        atomicAdd(fail_count, 1u);
        return;
    }

    uint32_t owner_tag = tid + 1u;
    vramx::VramxPTE pte = vramx::VramxPTE::make_vram_compressed(
        slab_idx, q_b, vramx::CODEC_BDI_PACKED);
    const uint32_t* vram_slot_ptr = reinterpret_cast<const uint32_t*>(pte.zone2_ptr(alloc.zone2_base));
    if (vram_slot_ptr[0] != owner_tag ||
        vram_slot_ptr[(q_b * vramx::VRAMX_BURST_BYTES) / 4u - 1u] != ~owner_tag) {
        atomicAdd(fail_count, 1u);
    }

    for (uint32_t k = 0u; k < q_b; ++k) {
        uint32_t prev = atomicExch(&burst_owners[slab_idx + k], 0u);
        if (prev != owner_tag) {
            atomicAdd(fail_count, 1u);
        }
    }

    alloc.free_slab(slab_idx, q_b);
}

// Test 3B (Device): Tight-pool cross-class super-slab recycling stress
// Each round shifts active size classes so super-slabs drain and rebind under contention.
extern "C" __global__ void test_cross_class_recycle_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t total_threads,
        uint32_t round_idx,
        uint32_t* fail_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_threads) return;

    // Shift dominant classes each round to force super-slab drain & rebind across classes
    uint32_t cls = ((round_idx * 3u) + (tid & 3u)) % vramx::VRAMX_NUM_SIZE_CLASSES;
    uint32_t raw_b = vramx::VRAMX_CLASS_BURSTS[cls];

    uint32_t slab_idx = alloc.alloc_slab(raw_b);
    if (slab_idx == vramx::VRAMX_ALLOC_FAIL) {
        // Under deliberate tight-pool saturation some threads may observe temporary full pool
        return;
    }
    // Brief computational work to interleave concurrent frees & allocations across warps
    uint32_t q_b = vramx::quantize_bursts(raw_b);
    vramx::VramxPTE pte = vramx::VramxPTE::make_vram_compressed(
        slab_idx, raw_b, vramx::CODEC_BDI_PACKED);
    if (pte.bursts() != q_b) {
        atomicAdd(fail_count, 1u);
    }
    __threadfence();
    alloc.free_slab(slab_idx, q_b);
}

// Test 4 (Device): Epoch-based deferred reclamation via atomicExch PTE swaps
extern "C" __global__ void test_pte_populate_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        uint32_t num_pages,
        uint32_t* fail_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_pages) return;

    uint32_t raw_b = vramx::VRAMX_CLASS_BURSTS[tid % vramx::VRAMX_NUM_SIZE_CLASSES];
    uint32_t slab_idx = alloc.alloc_slab(raw_b);
    if (slab_idx == vramx::VRAMX_ALLOC_FAIL) {
        atomicAdd(fail_count, 1u);
        return;
    }
    pte_table[tid] = vramx::VramxPTE::make_vram_compressed(
        slab_idx, raw_b, vramx::CODEC_BDI_PACKED, false, 0u);
}

extern "C" __global__ void test_pte_swap_epoch_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t count,
        uint32_t stride,
        uint32_t new_epoch,
        uint32_t* fail_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    uint32_t vpage = tid * stride;

    // Allocate a new slab in a DIFFERENT size class before swapping PTE
    uint32_t raw_b = vramx::VRAMX_CLASS_BURSTS[(vpage + new_epoch * 5u) % vramx::VRAMX_NUM_SIZE_CLASSES];
    uint32_t new_slab = alloc.alloc_slab(raw_b);
    if (new_slab == vramx::VRAMX_ALLOC_FAIL) {
        atomicAdd(fail_count, 1u);
        return;
    }

    vramx::VramxPTE new_pte = vramx::VramxPTE::make_vram_compressed(
        new_slab, raw_b, vramx::CODEC_BDI_PACKED, true, new_epoch);
    vramx::VramxPTE old_pte = vramx::atomic_swap_pte(&pte_table[vpage], new_pte);
    if (!df_queue->push_if_vram_compressed(old_pte, new_epoch)) {
        atomicAdd(fail_count, 1u);
    }
}

extern "C" __global__ void reclaim_epoch_kernel(
        vramx::Zone2SlabAllocator alloc,
        const vramx::DeferredFreeQueue* src_queue,
        vramx::DeferredFreeQueue* dst_queue,
        uint32_t reclaim_up_to_epoch,
        uint32_t* reclaimed_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n = src_queue->count;
    if (tid < n) {
        src_queue->process_entry(tid, alloc, *dst_queue, reclaim_up_to_epoch, reclaimed_count);
    }
}

extern "C" __global__ void free_all_live_ptes_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        uint32_t num_pages) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_pages) return;
    vramx::VramxPTE old_pte = vramx::atomic_swap_pte(
        &pte_table[tid], vramx::VramxPTE::make_zero_elided());
    if (old_pte.residency() == vramx::RES_VRAM_COMPRESSED) {
        alloc.free_slab(old_pte.vram_slab_32B(), old_pte.bursts());
    }
}

// Verify every super-slab returned cleanly to SLAB_UNBOUND with used=0 and in_flight=0
extern "C" __global__ void verify_all_unbound_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t* fail_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= alloc.num_superslabs) return;

    const vramx::SuperSlabDesc& ss = alloc.slabs[tid];
    uint32_t st = vramx::meta_state(ss.meta);
    uint32_t used = vramx::meta_used(ss.meta);
    uint32_t inf = vramx::meta_inflight(ss.meta);
    if (st != vramx::SLAB_UNBOUND || used != 0u || inf != 0u || ss.summary_mask != 0u) {
        uint32_t idx = atomicAdd(fail_count, 1u);
        if (idx < 8u) {
            printf("  [diag slab %u] state=%u cls=%u used=%u inf=%u sum=0x%x\n",
                   tid, st, vramx::meta_class(ss.meta), used, inf, ss.summary_mask);
        }
    }

    uint32_t leaf_idx = tid >> 6;
    uint32_t leaf_bit = tid & 63u;
    if ((alloc.unbound->leaf[leaf_idx] & (1ULL << leaf_bit)) == 0ULL) {
        uint32_t idx = atomicAdd(fail_count, 1u);
        if (idx < 8u) printf("  [diag slab %u] missing unbound bit!\n", tid);
    }
    for (uint32_t c = 0u; c < vramx::VRAMX_NUM_SIZE_CLASSES; ++c) {
        if ((alloc.class_avail[c].leaf[leaf_idx] & (1ULL << leaf_bit)) != 0ULL) {
            uint32_t idx = atomicAdd(fail_count, 1u);
            if (idx < 8u) printf("  [diag slab %u] stale class_avail[%u] bit! state=%u used=%u inf=%u\n",
                                 tid, c, st, used, inf);
        }
    }
}

// Test 5 (Device): Verify 9,830 super-slab (~2.4 GiB) allocator boundary offsets fit in 27 bits
extern "C" __global__ void test_2400mb_boundary_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t* fail_count) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    // Allocate a slot from a high super-slab by forcing class binding or testing direct offset math
    uint32_t max_possible_burst = (alloc.num_superslabs - 1u) * vramx::VRAMX_SUPERSLAB_BURSTS +
                                  (vramx::VRAMX_SUPERSLAB_BURSTS - 128u);
    vramx::VramxPTE pte = vramx::VramxPTE::make_vram_compressed(
        max_possible_burst, 128u, vramx::CODEC_RAW_4KB);
    if (pte.vram_slab_32B() != max_possible_burst) {
        atomicAdd(fail_count, 1u);
    }
    if (pte.vram_offset_bytes() != static_cast<uint64_t>(max_possible_burst) * 32ull) {
        atomicAdd(fail_count, 1u);
    }
    // Also exercise live alloc + free on the 9,830-slab pool metadata
    uint32_t s_idx = alloc.alloc_slab(64u);
    if (s_idx == vramx::VRAMX_ALLOC_FAIL) {
        atomicAdd(fail_count, 1u);
        return;
    }
    alloc.free_slab(s_idx, 64u);
}

#endif // __CUDACC__ || __CUDACC_RTC__

// ============================================================================
// Host Test Runner (supports both native nvcc and NVRTC + CUDA Driver API)
// ============================================================================
#ifndef VRAMX_DEVICE_ONLY

#ifdef VRAMX_USE_NVRTC
#include <cuda.h>
#include <dlfcn.h>
#include <nvrtc.h>

#define CHECK_CU(call)                                                                 \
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

#define CHECK_NVRTC(call)                                                              \
    do {                                                                               \
        nvrtcResult _r = (call);                                                       \
        if (_r != NVRTC_SUCCESS) {                                                     \
            std::fprintf(stderr, "NVRTC error %d (%s) at %s:%d\n",                     \
                         static_cast<int>(_r), nvrtcGetErrorString(_r),                \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static bool file_exists(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return static_cast<bool>(ifs);
}

static std::string resolve_source_dir(const char* argv0) {
    if (file_exists("./vramx_pte.cuh")) return ".";
    if (argv0 != nullptr) {
        std::string exe_path(argv0);
        size_t pos = exe_path.find_last_of('/');
        if (pos != std::string::npos) {
            std::string dir = exe_path.substr(0, pos);
            if (file_exists(dir + "/vramx_pte.cuh")) return dir;
        }
    }
#ifdef VRAMX_SRC_DIR
    if (file_exists(std::string(VRAMX_SRC_DIR) + "/vramx_pte.cuh")) return VRAMX_SRC_DIR;
#endif
    return ".";
}

static std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open source file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct DeviceRuntime {
    CUdevice dev{};
    CUcontext ctx{};
    CUmodule mod{};

    void init(const std::string& base_dir) {
        // Preload nvrtc builtins so binary runs without external LD_LIBRARY_PATH
        dlopen("/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0",
               RTLD_NOW | RTLD_GLOBAL);

        CHECK_CU(cuInit(0));
        CHECK_CU(cuDeviceGet(&dev, 0));
        char name[128] = {};
        int cc_maj = 0, cc_min = 0;
        CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));
        CHECK_CU(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
        CHECK_CU(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
        std::printf("[GPU] %s (sm_%d%d)\n", name, cc_maj, cc_min);

        CHECK_CU(cuCtxCreate(&ctx, nullptr, 0, dev));

        std::string pte_src = read_text_file(base_dir + "/vramx_pte.cuh");
        std::string slab_src = read_text_file(base_dir + "/slab_alloc.cuh");
        std::string test_src = read_text_file(base_dir + "/test_phase1.cu");

        const char* hdr_names[2] = {"vramx_pte.cuh", "slab_alloc.cuh"};
        const char* hdr_srcs[2] = {pte_src.c_str(), slab_src.c_str()};

        nvrtcProgram prog{};
        CHECK_NVRTC(nvrtcCreateProgram(
            &prog, test_src.c_str(), "test_phase1.cu", 2, hdr_srcs, hdr_names));
        std::string arch_opt = "--gpu-architecture=sm_" + std::to_string(cc_maj * 10 + cc_min);
        const char* opts[] = {
            arch_opt.c_str(),
            "--std=c++17",
            "-DVRAMX_DEVICE_ONLY"
        };
        nvrtcResult comp = nvrtcCompileProgram(prog, 3, opts);
        size_t log_sz = 0;
        CHECK_NVRTC(nvrtcGetProgramLogSize(prog, &log_sz));
        if (log_sz > 1) {
            std::string log(log_sz, '\0');
            CHECK_NVRTC(nvrtcGetProgramLog(prog, &log[0]));
            std::printf("[NVRTC Build Log]\n%s\n", log.c_str());
        }
        if (comp != NVRTC_SUCCESS) {
            std::fprintf(stderr, "NVRTC compilation failed!\n");
            std::exit(1);
        }
        size_t cubin_sz = 0;
        CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubin_sz));
        std::vector<char> cubin(cubin_sz);
        CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));
        CHECK_NVRTC(nvrtcDestroyProgram(&prog));

        CHECK_CU(cuModuleLoadData(&mod, cubin.data()));
        std::printf("[NVRTC] Compiled test_phase1.cu -> sm_86 CUBIN (%zu bytes)\n", cubin_sz);
    }

    template <typename T>
    T* alloc(size_t count) {
        CUdeviceptr p = 0;
        CHECK_CU(cuMemAlloc(&p, count * sizeof(T)));
        return reinterpret_cast<T*>(p);
    }

    void memset_zero(void* d_ptr, size_t bytes) {
        CHECK_CU(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_ptr), 0, bytes));
    }

    void h2d(void* d_dst, const void* h_src, size_t bytes) {
        CHECK_CU(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_dst), h_src, bytes));
    }

    void d2h(void* h_dst, const void* d_src, size_t bytes) {
        CHECK_CU(cuMemcpyDtoH(h_dst, reinterpret_cast<CUdeviceptr>(d_src), bytes));
    }

    void free(void* d_ptr) {
        if (d_ptr != nullptr) CHECK_CU(cuMemFree(reinterpret_cast<CUdeviceptr>(d_ptr)));
    }

    void launch(const char* kernel_name, uint32_t grid_x, uint32_t block_x, void** args) {
        CUfunction fn{};
        CHECK_CU(cuModuleGetFunction(&fn, mod, kernel_name));
        CHECK_CU(cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, args, nullptr));
    }

    void sync() { CHECK_CU(cuCtxSynchronize()); }

    void shutdown() {
        if (mod) cuModuleUnload(mod);
        if (ctx) cuCtxDestroy(ctx);
    }
};

#else // Native nvcc build path
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d\n",              \
                         static_cast<int>(_e), cudaGetErrorString(_e),                 \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct DeviceRuntime {
    void init(const std::string&) {
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
        std::printf("[GPU] %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    }

    template <typename T>
    T* alloc(size_t count) {
        T* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, count * sizeof(T)));
        return p;
    }

    void memset_zero(void* d_ptr, size_t bytes) {
        CHECK_CUDA(cudaMemset(d_ptr, 0, bytes));
    }

    void h2d(void* d_dst, const void* h_src, size_t bytes) {
        CHECK_CUDA(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice));
    }

    void d2h(void* h_dst, const void* d_src, size_t bytes) {
        CHECK_CUDA(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost));
    }

    void free(void* d_ptr) {
        if (d_ptr != nullptr) CHECK_CUDA(cudaFree(d_ptr));
    }

    void sync() { CHECK_CUDA(cudaDeviceSynchronize()); }
    void shutdown() {}
};
#endif // VRAMX_USE_NVRTC

static vramx::Zone2SlabAllocator create_allocator(
        DeviceRuntime& rt, uint32_t num_superslabs, bool alloc_vram_backing) {
    vramx::Zone2SlabAllocator alloc{};
    alloc.num_superslabs = num_superslabs;
    if (alloc_vram_backing) {
        alloc.zone2_base = rt.alloc<uint8_t>(
            static_cast<size_t>(num_superslabs) * vramx::VRAMX_SUPERSLAB_BYTES);
    } else {
        alloc.zone2_base = reinterpret_cast<uint8_t*>(0x10000000ull);
    }
    alloc.slabs = rt.alloc<vramx::SuperSlabDesc>(num_superslabs);
    alloc.class_avail = rt.alloc<vramx::GlobalSlabBitmap>(vramx::VRAMX_NUM_SIZE_CLASSES);
    alloc.unbound = rt.alloc<vramx::GlobalSlabBitmap>(1);
    alloc.class_bind_lock = rt.alloc<uint32_t>(
        vramx::VRAMX_NUM_SIZE_CLASSES * vramx::VRAMX_BIND_LOCK_STRIPES);
    alloc.stats = rt.alloc<vramx::AllocStats>(1);

    rt.memset_zero(alloc.unbound, sizeof(vramx::GlobalSlabBitmap));
    rt.memset_zero(
        alloc.class_bind_lock,
        vramx::VRAMX_NUM_SIZE_CLASSES * vramx::VRAMX_BIND_LOCK_STRIPES * sizeof(uint32_t));
    uint32_t blocks = (num_superslabs + 255u) / 256u;
    if (blocks == 0u) blocks = 1u;

#ifdef VRAMX_USE_NVRTC
    void* args[] = {&alloc, &num_superslabs};
    rt.launch("init_allocator_kernel", blocks, 256u, args);
#else
    init_allocator_kernel<<<blocks, 256u>>>(alloc, num_superslabs);
#endif
    rt.sync();
    return alloc;
}

static void destroy_allocator(
        DeviceRuntime& rt, vramx::Zone2SlabAllocator& alloc, bool free_vram_backing) {
    if (free_vram_backing) rt.free(alloc.zone2_base);
    rt.free(alloc.slabs);
    rt.free(alloc.class_avail);
    rt.free(alloc.unbound);
    rt.free(alloc.class_bind_lock);
    rt.free(alloc.stats);
}

static void verify_all_unbound(
        DeviceRuntime& rt, const vramx::Zone2SlabAllocator& alloc, const char* label) {
    uint32_t* d_fail = rt.alloc<uint32_t>(1);
    rt.memset_zero(d_fail, sizeof(uint32_t));
    uint32_t blocks = (alloc.num_superslabs + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
    vramx::Zone2SlabAllocator a_copy = alloc;
    void* args[] = {&a_copy, &d_fail};
    rt.launch("verify_all_unbound_kernel", blocks, 256u, args);
#else
    verify_all_unbound_kernel<<<blocks, 256u>>>(alloc, d_fail);
#endif
    rt.sync();
    uint32_t h_fail = 0u;
    rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
    rt.free(d_fail);
    if (h_fail != 0u) {
        std::fprintf(stderr, "[FAIL] %s: %u super-slabs failed SLAB_UNBOUND check!\n",
                     label, h_fail);
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    std::string base_dir = resolve_source_dir(argc > 0 ? argv[0] : nullptr);

    DeviceRuntime rt;
    rt.init(base_dir);

    // ------------------------------------------------------------------------
    // Test 1: Host + Device VramxPTE Union Packing, Quantization & Offset Math
    // ------------------------------------------------------------------------
    {
        for (uint32_t b = 1u; b <= 128u; ++b) {
            uint32_t q = vramx::quantize_bursts(b);
            int cls = vramx::burst_to_size_class(b);
            assert(cls >= 0 && cls < 12);
            assert(q == vramx::VRAMX_CLASS_BURSTS[cls]);
            assert(q >= b);
        }
        assert(vramx::quantize_bursts(0u) == 0u);

        uint8_t* fake_z2 = reinterpret_cast<uint8_t*>(0x200000000ull);
        uint8_t* fake_z1 = reinterpret_cast<uint8_t*>(0x300000000ull);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.memset_zero(d_fail, sizeof(uint32_t));
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&fake_z2, &fake_z1, &d_fail};
        rt.launch("test_pte_packing_kernel", 1u, 1u, args);
#else
        test_pte_packing_kernel<<<1u, 1u>>>(fake_z2, fake_z1, d_fail);
#endif
        rt.sync();
        uint32_t h_fail = 0u;
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        rt.free(d_fail);
        assert(h_fail == 0u);
        std::printf("[PASS] Test 1: Bit-exact VramxPTE union packing, quantization & 64 PiB host offset\n");
    }

    // ------------------------------------------------------------------------
    // Test 2: ITS-Safe Warp-Private 16-Byte SMEM TLB
    // ------------------------------------------------------------------------
    {
        const uint32_t num_pages = 256u;
        std::vector<vramx::VramxPTE> h_ptes(num_pages);
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if ((i % 5u) == 0u) {
                h_ptes[i] = vramx::VramxPTE::make_zero_elided(i);
            } else if ((i % 5u) == 1u) {
                h_ptes[i] = vramx::VramxPTE::make_host_backed(
                    (1ULL << 40) + i * 17ULL, 19u, vramx::CODEC_DELTA_XOR, false);
            } else {
                h_ptes[i] = vramx::VramxPTE::make_vram_compressed(
                    i * 64u, (i % 120u) + 1u, vramx::CODEC_BDI_PACKED, (i & 1u) != 0u, i);
            }
        }
        vramx::VramxPTE* d_ptes = rt.alloc<vramx::VramxPTE>(num_pages);
        uint32_t* d_hits = rt.alloc<uint32_t>(1);
        uint32_t* d_misses = rt.alloc<uint32_t>(1);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.h2d(d_ptes, h_ptes.data(), num_pages * sizeof(vramx::VramxPTE));
        rt.memset_zero(d_hits, sizeof(uint32_t));
        rt.memset_zero(d_misses, sizeof(uint32_t));
        rt.memset_zero(d_fail, sizeof(uint32_t));

        uint32_t np = num_pages;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_ptes, &np, &d_hits, &d_misses, &d_fail};
        rt.launch("test_warp_tlb_kernel", 16u, 256u, args);
#else
        test_warp_tlb_kernel<<<16u, 256u>>>(d_ptes, np, d_hits, d_misses, d_fail);
#endif
        rt.sync();

        uint32_t h_hits = 0u, h_misses = 0u, h_fail = 0u;
        rt.d2h(&h_hits, d_hits, sizeof(uint32_t));
        rt.d2h(&h_misses, d_misses, sizeof(uint32_t));
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        rt.free(d_ptes);
        rt.free(d_hits);
        rt.free(d_misses);
        rt.free(d_fail);
        assert(h_fail == 0u);
        assert(h_hits > 0u && h_misses > 0u);
        std::printf("[PASS] Test 2: ITS-safe warp-private SMEM TLB (hits=%u, misses=%u, fails=%u)\n",
                    h_hits, h_misses, h_fail);
    }

    // ------------------------------------------------------------------------
    // Test 3A: 131,072 Simultaneous Live Warp Allocations/Frees Across All 12 Size Classes
    // ------------------------------------------------------------------------
    {
        const uint32_t num_superslabs = 1536u; // 384 MiB real Zone 2 VRAM pool
        const uint32_t total_threads = 131072u;
        const uint32_t total_bursts = num_superslabs * vramx::VRAMX_SUPERSLAB_BURSTS;

        vramx::Zone2SlabAllocator alloc = create_allocator(rt, num_superslabs, true);
        uint32_t* d_owners = rt.alloc<uint32_t>(total_bursts);
        uint32_t* d_slabs = rt.alloc<uint32_t>(total_threads);
        uint32_t* d_qbursts = rt.alloc<uint32_t>(total_threads);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.memset_zero(d_owners, total_bursts * sizeof(uint32_t));
        rt.memset_zero(d_fail, sizeof(uint32_t));

        uint32_t t_cnt = total_threads;
        uint32_t blocks = (total_threads + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
        void* args1[] = {&alloc, &t_cnt, &d_owners, &d_slabs, &d_qbursts, &d_fail};
        rt.launch("test_concurrent_alloc_stamp_kernel", blocks, 256u, args1);
#else
        test_concurrent_alloc_stamp_kernel<<<blocks, 256u>>>(
            alloc, t_cnt, d_owners, d_slabs, d_qbursts, d_fail);
#endif
        rt.sync();

#ifdef VRAMX_USE_NVRTC
        void* args2[] = {&alloc, &t_cnt, &d_owners, &d_slabs, &d_qbursts, &d_fail};
        rt.launch("test_concurrent_verify_and_free_kernel", blocks, 256u, args2);
#else
        test_concurrent_verify_and_free_kernel<<<blocks, 256u>>>(
            alloc, t_cnt, d_owners, d_slabs, d_qbursts, d_fail);
#endif
        rt.sync();

        uint32_t h_fail = 0u;
        vramx::AllocStats h_stats{};
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        rt.d2h(&h_stats, alloc.stats, sizeof(vramx::AllocStats));
        verify_all_unbound(rt, alloc, "Test 3A");

        rt.free(d_owners);
        rt.free(d_slabs);
        rt.free(d_qbursts);
        rt.free(d_fail);
        destroy_allocator(rt, alloc, true);

        if (h_fail != 0u) {
            std::printf("  [diag 3A summary] h_fail=%u alloc=%u free=%u bind=%u recycle=%u df_err=%u inv_err=%u\n",
                        h_fail, h_stats.alloc_count, h_stats.free_count, h_stats.bind_count,
                        h_stats.recycle_count, h_stats.double_free_errors, h_stats.invalid_state_errors);
        }
        assert(h_fail == 0u);
        assert(h_stats.alloc_count == total_threads);
        assert(h_stats.free_count == total_threads);
        assert(h_stats.double_free_errors == 0u);
        assert(h_stats.invalid_state_errors == 0u);
        std::printf("[PASS] Test 3A: %u simultaneous alloc/free ops across 12 classes (binds=%u, recycles=%u, fails=0)\n",
                    h_stats.alloc_count, h_stats.bind_count, h_stats.recycle_count);
    }

    // ------------------------------------------------------------------------
    // Test 3B: High-Contention Cross-Class Super-Slab Recycling (64 Super-Slabs x 8 Rounds)
    // ------------------------------------------------------------------------
    {
        const uint32_t num_superslabs = 64u; // 16 MiB tight pool
        const uint32_t total_threads = 16384u;
        const uint32_t rounds = 8u;

        vramx::Zone2SlabAllocator alloc = create_allocator(rt, num_superslabs, true);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.memset_zero(d_fail, sizeof(uint32_t));

        uint32_t t_cnt = total_threads;
        uint32_t blocks = (total_threads + 255u) / 256u;
        for (uint32_t r = 0u; r < rounds; ++r) {
            uint32_t r_arg = r;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {&alloc, &t_cnt, &r_arg, &d_fail};
            rt.launch("test_cross_class_recycle_kernel", blocks, 256u, args);
#else
            test_cross_class_recycle_kernel<<<blocks, 256u>>>(alloc, t_cnt, r_arg, d_fail);
#endif
            rt.sync();
        }

        uint32_t h_fail = 0u;
        vramx::AllocStats h_stats{};
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        rt.d2h(&h_stats, alloc.stats, sizeof(vramx::AllocStats));
        verify_all_unbound(rt, alloc, "Test 3B");

        rt.free(d_fail);
        destroy_allocator(rt, alloc, true);

        if (h_fail != 0u) {
            std::printf("  [diag 3B summary] h_fail=%u alloc=%u free=%u bind=%u recycle=%u df_err=%u inv_err=%u\n",
                        h_fail, h_stats.alloc_count, h_stats.free_count, h_stats.bind_count,
                        h_stats.recycle_count, h_stats.double_free_errors, h_stats.invalid_state_errors);
        }
        assert(h_fail == 0u);
        assert(h_stats.alloc_count > 100000u);
        assert(h_stats.alloc_count == h_stats.free_count);
        assert(h_stats.recycle_count > 0u);
        assert(h_stats.bind_count > num_superslabs);
        assert(h_stats.double_free_errors == 0u);
        assert(h_stats.invalid_state_errors == 0u);
        std::printf("[PASS] Test 3B: Cross-class super-slab recycling (%u alloc/free cycles, %u binds, %u recycles across %u slabs)\n",
                    h_stats.alloc_count, h_stats.bind_count, h_stats.recycle_count, num_superslabs);
    }

    // ------------------------------------------------------------------------
    // Test 4: Epoch-Based Deferred Slab Reclamation via atomicExch PTE Swaps
    // ------------------------------------------------------------------------
    {
        const uint32_t num_superslabs = 512u; // 128 MiB
        const uint32_t num_pages = 16384u;
        const uint32_t queue_cap = 32768u;

        vramx::Zone2SlabAllocator alloc = create_allocator(rt, num_superslabs, true);
        vramx::VramxPTE* d_ptes = rt.alloc<vramx::VramxPTE>(num_pages);
        vramx::DeferredFreeEntry* d_entries0 = rt.alloc<vramx::DeferredFreeEntry>(queue_cap);
        vramx::DeferredFreeEntry* d_entries1 = rt.alloc<vramx::DeferredFreeEntry>(queue_cap);
        vramx::DeferredFreeQueue* d_q0 = rt.alloc<vramx::DeferredFreeQueue>(1);
        vramx::DeferredFreeQueue* d_q1 = rt.alloc<vramx::DeferredFreeQueue>(1);
        uint32_t* d_reclaimed = rt.alloc<uint32_t>(1);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.memset_zero(d_fail, sizeof(uint32_t));

        vramx::DeferredFreeQueue h_q0{d_entries0, queue_cap, 0u, 0u};
        vramx::DeferredFreeQueue h_q1{d_entries1, queue_cap, 0u, 0u};
        rt.h2d(d_q0, &h_q0, sizeof(h_q0));
        rt.h2d(d_q1, &h_q1, sizeof(h_q1));

        uint32_t np = num_pages;
        uint32_t blocks_all = (num_pages + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
        void* args_pop[] = {&alloc, &d_ptes, &np, &d_fail};
        rt.launch("test_pte_populate_kernel", blocks_all, 256u, args_pop);
#else
        test_pte_populate_kernel<<<blocks_all, 256u>>>(alloc, d_ptes, np, d_fail);
#endif
        rt.sync();

        // Epoch 1: swap all 16,384 PTEs
        uint32_t c1 = num_pages, s1 = 1u, e1 = 1u;
#ifdef VRAMX_USE_NVRTC
        void* args_e1[] = {&alloc, &d_ptes, &d_q0, &c1, &s1, &e1, &d_fail};
        rt.launch("test_pte_swap_epoch_kernel", blocks_all, 256u, args_e1);
#else
        test_pte_swap_epoch_kernel<<<blocks_all, 256u>>>(alloc, d_ptes, d_q0, c1, s1, e1, d_fail);
#endif
        rt.sync();

        // Epoch 2: swap 8,192 even PTEs into same queue
        uint32_t c2 = num_pages / 2u, s2 = 2u, e2 = 2u;
        uint32_t blocks_half = (c2 + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
        void* args_e2[] = {&alloc, &d_ptes, &d_q0, &c2, &s2, &e2, &d_fail};
        rt.launch("test_pte_swap_epoch_kernel", blocks_half, 256u, args_e2);
#else
        test_pte_swap_epoch_kernel<<<blocks_half, 256u>>>(alloc, d_ptes, d_q0, c2, s2, e2, d_fail);
#endif
        rt.sync();

        // Reclaim up to Epoch 1 (must free 16,384 entries, retain 8,192 Epoch-2 entries in d_q1)
        rt.memset_zero(d_reclaimed, sizeof(uint32_t));
        uint32_t blocks_q = (queue_cap + 255u) / 256u;
        uint32_t target_e1 = 1u;
#ifdef VRAMX_USE_NVRTC
        void* args_r1[] = {&alloc, &d_q0, &d_q1, &target_e1, &d_reclaimed};
        rt.launch("reclaim_epoch_kernel", blocks_q, 256u, args_r1);
#else
        reclaim_epoch_kernel<<<blocks_q, 256u>>>(alloc, d_q0, d_q1, target_e1, d_reclaimed);
#endif
        rt.sync();

        uint32_t rec1 = 0u;
        rt.d2h(&rec1, d_reclaimed, sizeof(uint32_t));
        rt.d2h(&h_q1, d_q1, sizeof(h_q1));
        assert(rec1 == num_pages);
        assert(h_q1.count == num_pages / 2u);
        assert(h_q1.overflow_errors == 0u);

        // Reclaim remaining Epoch 2 entries (reset d_q0 as sink)
        h_q0.count = 0u;
        rt.h2d(d_q0, &h_q0, sizeof(h_q0));
        rt.memset_zero(d_reclaimed, sizeof(uint32_t));
        uint32_t target_e2 = 2u;
#ifdef VRAMX_USE_NVRTC
        void* args_r2[] = {&alloc, &d_q1, &d_q0, &target_e2, &d_reclaimed};
        rt.launch("reclaim_epoch_kernel", blocks_q, 256u, args_r2);
#else
        reclaim_epoch_kernel<<<blocks_q, 256u>>>(alloc, d_q1, d_q0, target_e2, d_reclaimed);
#endif
        rt.sync();

        uint32_t rec2 = 0u;
        rt.d2h(&rec2, d_reclaimed, sizeof(uint32_t));
        rt.d2h(&h_q0, d_q0, sizeof(h_q0));
        assert(rec2 == num_pages / 2u);
        assert(h_q0.count == 0u);

        // Free remaining live PTEs and verify all super-slabs return cleanly to SLAB_UNBOUND
#ifdef VRAMX_USE_NVRTC
        void* args_free_all[] = {&alloc, &d_ptes, &np};
        rt.launch("free_all_live_ptes_kernel", blocks_all, 256u, args_free_all);
#else
        free_all_live_ptes_kernel<<<blocks_all, 256u>>>(alloc, d_ptes, np);
#endif
        rt.sync();

        uint32_t h_fail = 0u;
        vramx::AllocStats h_stats{};
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        rt.d2h(&h_stats, alloc.stats, sizeof(vramx::AllocStats));
        verify_all_unbound(rt, alloc, "Test 4");

        rt.free(d_ptes);
        rt.free(d_entries0);
        rt.free(d_entries1);
        rt.free(d_q0);
        rt.free(d_q1);
        rt.free(d_reclaimed);
        rt.free(d_fail);
        destroy_allocator(rt, alloc, true);

        if (h_fail != 0u) {
            std::printf("  [diag 4 summary] h_fail=%u alloc=%u free=%u bind=%u recycle=%u df_err=%u inv_err=%u\n",
                        h_fail, h_stats.alloc_count, h_stats.free_count, h_stats.bind_count,
                        h_stats.recycle_count, h_stats.double_free_errors, h_stats.invalid_state_errors);
        }
        assert(h_fail == 0u);
        assert(h_stats.alloc_count == num_pages + num_pages + num_pages / 2u);
        assert(h_stats.free_count == h_stats.alloc_count);
        assert(h_stats.double_free_errors == 0u);
        assert(h_stats.invalid_state_errors == 0u);
        std::printf("[PASS] Test 4: Epoch deferred reclamation (epoch1=%u freed, epoch2=%u freed, total=%u)\n",
                    rec1, rec2, h_stats.free_count);
    }

    // ------------------------------------------------------------------------
    // Test 5: 9,830 Super-Slab (~2.4 GiB) Metadata & 27-Bit Relative Offset Check
    // ------------------------------------------------------------------------
    {
        const uint32_t full_superslabs = 9830u; // ~2.4 GiB Zone 2 geometry
        vramx::Zone2SlabAllocator alloc = create_allocator(rt, full_superslabs, false);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.memset_zero(d_fail, sizeof(uint32_t));
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&alloc, &d_fail};
        rt.launch("test_2400mb_boundary_kernel", 1u, 1u, args);
#else
        test_2400mb_boundary_kernel<<<1u, 1u>>>(alloc, d_fail);
#endif
        rt.sync();
        uint32_t h_fail = 0u;
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        verify_all_unbound(rt, alloc, "Test 5");
        rt.free(d_fail);
        destroy_allocator(rt, alloc, false);
        assert(h_fail == 0u);
        std::printf("[PASS] Test 5: 9,830 super-slab (~2.4 GiB) Zone 2 geometry & 27-bit offset bounds verified\n");
    }

    // ------------------------------------------------------------------------
    // Test 6: Host FP16 & FP8 (E4M3) Conversion Round-Trip & Boundary Verification
    // ------------------------------------------------------------------------
    {
        // 6A. Exhaustive round-trip over all 65,536 IEEE-754 FP16 bit patterns
        for (uint32_t raw = 0u; raw <= 0xFFFFu; ++raw) {
            uint16_t h = static_cast<uint16_t>(raw);
            float f = vramx::fp16_to_f32(h);
            uint16_t rt_h = vramx::f32_to_fp16(f);
            if ((h & 0x7FFFu) > 0x7C00u) {
                assert(std::isnan(f));
                assert((rt_h & 0x7FFFu) > 0x7C00u && (rt_h & 0x8000u) == (h & 0x8000u));
            } else {
                assert(rt_h == h);
            }
        }
        // Explicit FP16 +-0, subnormal, normal, rounding tie-to-even, +-inf, NaN boundaries
        assert(vramx::f32_to_fp16(0.0f) == 0x0000u && !std::signbit(vramx::fp16_to_f32(0x0000u)));
        assert(vramx::f32_to_fp16(-0.0f) == 0x8000u && std::signbit(vramx::fp16_to_f32(0x8000u)));
        assert(vramx::f32_to_fp16(std::numeric_limits<float>::infinity()) == 0x7C00u);
        assert(vramx::f32_to_fp16(-std::numeric_limits<float>::infinity()) == 0xFC00u);
        assert(std::isinf(vramx::fp16_to_f32(0x7C00u)) && !std::signbit(vramx::fp16_to_f32(0x7C00u)));
        assert(std::isinf(vramx::fp16_to_f32(0xFC00u)) && std::signbit(vramx::fp16_to_f32(0xFC00u)));
        assert(vramx::f32_to_fp16(65504.0f) == 0x7BFFu);
        assert(vramx::f32_to_fp16(65520.0f) == 0x7C00u); // overflow at half-ULP -> +inf
        assert(vramx::f32_to_fp16(-65520.0f) == 0xFC00u);
        assert(vramx::f32_to_fp16(std::ldexp(1.0f, -24)) == 0x0001u);  // min positive subnormal
        assert(vramx::f32_to_fp16(-std::ldexp(1.0f, -24)) == 0x8001u); // min negative subnormal
        assert(vramx::f32_to_fp16(std::ldexp(1.0f, -25)) == 0x0000u);  // tie to even (0)
        assert(vramx::f32_to_fp16(std::ldexp(1.5f, -25)) == 0x0001u);  // > half-way -> 0x0001
        assert(vramx::f32_to_fp16(std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25)) == 0x0400u); // subnormal->normal carry
        assert(vramx::f32_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00u); // tie-to-even -> 1.0
        assert(vramx::f32_to_fp16(1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11)) == 0x3C02u); // tie-to-even -> 1 + 2^-9
        assert(std::isnan(vramx::fp16_to_f32(vramx::f32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));

        // 6B. Exhaustive round-trip over all 256 OCP FP8 E4M3FN bit patterns
        for (uint32_t raw = 0u; raw <= 0xFFu; ++raw) {
            uint8_t b = static_cast<uint8_t>(raw);
            float f = vramx::fp8_e4m3_to_f32(b);
            uint8_t rt_b = vramx::f32_to_fp8_e4m3(f);
            if ((b & 0x7Fu) == 0x7Fu) {
                assert(std::isnan(f));
                assert((rt_b & 0x7Fu) == 0x7Fu);
            } else {
                assert(rt_b == b);
            }
        }
        // Explicit FP8 E4M3 +-0, subnormals, normals, rounding boundaries, saturation (+-inf/overflow), NaN
        assert(vramx::f32_to_fp8_e4m3(0.0f) == 0x00u && !std::signbit(vramx::fp8_e4m3_to_f32(0x00u)));
        assert(vramx::f32_to_fp8_e4m3(-0.0f) == 0x80u && std::signbit(vramx::fp8_e4m3_to_f32(0x80u)));
        assert(vramx::f32_to_fp8_e4m3(1.0f) == 0x38u && vramx::fp8_e4m3_to_f32(0x38u) == 1.0f);
        assert(vramx::f32_to_fp8_e4m3(-1.0f) == 0xB8u && vramx::fp8_e4m3_to_f32(0xB8u) == -1.0f);
        assert(vramx::f32_to_fp8_e4m3(448.0f) == 0x7Eu && vramx::fp8_e4m3_to_f32(0x7Eu) == 448.0f);
        assert(vramx::f32_to_fp8_e4m3(-448.0f) == 0xFEu && vramx::fp8_e4m3_to_f32(0xFEu) == -448.0f);
        assert(vramx::f32_to_fp8_e4m3(std::ldexp(1.0f, -9)) == 0x01u);  // min +subnormal
        assert(vramx::f32_to_fp8_e4m3(-std::ldexp(1.0f, -9)) == 0x81u); // min -subnormal
        assert(vramx::f32_to_fp8_e4m3(std::ldexp(1.0f, -10)) == 0x00u); // tie-to-even -> 0
        assert(vramx::f32_to_fp8_e4m3(std::ldexp(1.5f, -10)) == 0x01u); // > half-way -> 0x01
        assert(vramx::f32_to_fp8_e4m3(std::ldexp(1.0f, -6)) == 0x08u);  // min normal
        assert(vramx::f32_to_fp8_e4m3(std::ldexp(1.0f, -6) - std::ldexp(1.0f, -10)) == 0x08u); // subnormal->normal carry
        assert(vramx::f32_to_fp8_e4m3(1.0625f) == 0x38u); // tie-to-even (1.0)
        assert(vramx::f32_to_fp8_e4m3(1.1875f) == 0x3Au); // tie-to-even (1.25)
        assert(vramx::f32_to_fp8_e4m3(432.0f) == 0x7Eu);  // 1.6875 * 256 -> rounds up to 448.0
        assert(vramx::f32_to_fp8_e4m3(512.0f) == 0x7Eu);  // overflow satfinite -> +448.0
        assert(vramx::f32_to_fp8_e4m3(-512.0f) == 0xFEu);
        assert(vramx::f32_to_fp8_e4m3(std::numeric_limits<float>::infinity()) == 0x7Eu);
        assert(vramx::f32_to_fp8_e4m3(-std::numeric_limits<float>::infinity()) == 0xFEu);
        assert(std::isnan(vramx::fp8_e4m3_to_f32(vramx::f32_to_fp8_e4m3(std::numeric_limits<float>::quiet_NaN()))));

        std::printf("[PASS] Test 6: Exhaustive FP16 (65,536) & FP8 E4M3 (256) round-trip, subnormal, tie-even & inf/NaN checks\n");
    }

    rt.shutdown();
    std::printf("\nALL PHASE 1 TESTS PASSED ON RTX 2050 (-arch=sm_86)\n");
    return 0;
}

#endif // VRAMX_DEVICE_ONLY
