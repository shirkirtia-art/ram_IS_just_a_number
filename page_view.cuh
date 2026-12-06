#pragma once

#include "bdi_codec.cuh"
#include "vramx_pte.cuh"

namespace vramx {

// Explicit tile-aware device accessor for a 4 KB virtual page.
// Returns either a direct global pointer (RES_ZONE1_ACTIVE / CODEC_RAW_4KB)
// with zero SMEM copy, or a cooperatively zeroed/decompressed 4 KB SMEM buffer.
template <typename T>
struct page_view {
    static_assert((VRAMX_PAGE_BYTES % sizeof(T)) == 0u,
                  "page_view<T> requires sizeof(T) to divide 4,096 bytes");
    static constexpr uint32_t kElementsPerPage = VRAMX_PAGE_BYTES / sizeof(T);

    const T* ptr;
    VramxPTE pte;
    bool is_direct_global;
    bool ok;

    VRAMX_D const T* data() const { return ptr; }
    VRAMX_D operator const T*() const { return ptr; }
    VRAMX_D const T& operator[](uint32_t idx) const { return ptr[idx]; }

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
    // Spec 5: Must be invoked uniformly by all 32 lanes of a warp.
    // `smem_4kb_scratch` must point to a 4,096-byte Shared Memory buffer (16-byte aligned).
    VRAMX_D static page_view<T> acquire_read(
            WarpTlbEntry* my_tlb,
            const VramxPTE* pte_table,
            uint32_t vpage_id,
            const uint8_t* zone2_base,
            const uint8_t* zone1_base,
            T* smem_4kb_scratch,
            uint32_t* tlb_hits = nullptr,
            uint32_t* tlb_misses = nullptr) {
        page_view<T> view{};
        view.pte = warp_tlb_lookup(my_tlb, pte_table, vpage_id, tlb_hits, tlb_misses);
        uint32_t res = view.pte.residency();

        if (res == RES_ZONE1_ACTIVE) {
            view.ptr = reinterpret_cast<const T*>(view.pte.zone1_ptr(zone1_base));
            view.is_direct_global = true;
            view.ok = true;
            return view;
        }

        if (res == RES_ZERO_ELIDED) {
            warp_zero_4kb_smem(reinterpret_cast<uint32_t*>(smem_4kb_scratch));
            view.ptr = smem_4kb_scratch;
            view.is_direct_global = false;
            view.ok = true;
            return view;
        }

        if (res == RES_VRAM_COMPRESSED) {
            uint32_t c = view.pte.codec();
            if (c == CODEC_RAW_4KB) {
                view.ptr = reinterpret_cast<const T*>(view.pte.zone2_ptr(zone2_base));
                view.is_direct_global = true;
                view.ok = true;
                return view;
            }
            if (c == CODEC_BDI_PACKED) {
                const uint32_t* src_slab =
                    reinterpret_cast<const uint32_t*>(view.pte.zone2_ptr(zone2_base));
                bool dec_ok = decompress_bdi_page(
                    reinterpret_cast<uint32_t*>(smem_4kb_scratch), src_slab);
                view.ptr = dec_ok ? smem_4kb_scratch : nullptr;
                view.is_direct_global = false;
                view.ok = dec_ok;
                return view;
            }
        }

        // RES_HOST_BACKED (must be prefetched prior to compute batch) or unsupported codec
        view.ptr = nullptr;
        view.is_direct_global = false;
        view.ok = false;
        return view;
    }

    // Acquire a writable global pointer for a page already checked out to Zone 1.
    VRAMX_D static T* acquire_zone1_write(
            WarpTlbEntry* my_tlb,
            const VramxPTE* pte_table,
            uint32_t vpage_id,
            uint8_t* zone1_base,
            uint32_t* tlb_hits = nullptr,
            uint32_t* tlb_misses = nullptr) {
        VramxPTE pte = warp_tlb_lookup(my_tlb, pte_table, vpage_id, tlb_hits, tlb_misses);
        if (pte.residency() != RES_ZONE1_ACTIVE) {
            return nullptr;
        }
        return reinterpret_cast<T*>(pte.zone1_ptr(zone1_base));
    }

    // Compress a 4 KB Shared Memory buffer directly into Zone 2 without Zone 1 staging,
    // atomically swap the PTE, and enqueue any replaced Zone 2 slab in `df_queue`.
    // Must be invoked uniformly by all 32 lanes of a warp; `smem_4kb_src` must be 16-byte aligned.
    VRAMX_D static bool commit_smem_page(
            Zone2SlabAllocator& alloc,
            VramxPTE* pte_table,
            uint32_t vpage_id,
            const T* smem_4kb_src,
            BdiDomain domain,
            DeferredFreeQueue* df_queue,
            uint32_t epoch,
            uint32_t* fail_count = nullptr) {
        uint32_t lane = threadIdx.x & 31u;
        bool alloc_failed = false;
        VramxPTE new_pte = compress_page_and_alloc(
            alloc,
            reinterpret_cast<const uint32_t*>(smem_4kb_src),
            domain,
            false,
            epoch,
            &alloc_failed);
        if (alloc_failed) {
            if (lane == 0u && fail_count != nullptr) {
                atomicAdd(fail_count, 1u);
            }
            __syncwarp(0xFFFFFFFFu);
            return false;
        }
        if (lane == 0u) {
            __threadfence();
            VramxPTE old_pte = atomic_swap_pte(&pte_table[vpage_id], new_pte);
            if (df_queue != nullptr) {
                df_queue->push_if_vram_compressed(old_pte, epoch);
            }
        }
        __syncwarp(0xFFFFFFFFu);
        return true;
    }
#endif // __CUDACC__ || __CUDACC_RTC__
};

} // namespace vramx
