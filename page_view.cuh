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
    // Acquire read view; when native_ptr != nullptr, bypass TLB/PTE/SMEM via single warp-uniform branch.
    VRAMX_D static page_view<T> acquire_read(
            WarpTlbEntry* my_tlb,
            const VramxPTE* pte_table,
            uint32_t vpage_id,
            const uint8_t* zone2_base,
            const uint8_t* zone1_base,
            T* smem_4kb_scratch,
            uint32_t* tlb_hits = nullptr,
            uint32_t* tlb_misses = nullptr,
            const T* native_ptr = nullptr,
            uint32_t page_idx = 0u) {
        page_view<T> view{};
        if (native_ptr != nullptr) {
            view.ptr = native_ptr + static_cast<size_t>(page_idx) * kElementsPerPage;
            view.pte = VramxPTE::make_zero_elided(0u);
            view.is_direct_global = true;
            view.ok = true;
            return view;
        }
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

    // Acquire writable pointer (bypasses TLB/PTE/Zone1 when native_ptr != nullptr).
    VRAMX_D static T* acquire_write(
            WarpTlbEntry* my_tlb,
            const VramxPTE* pte_table,
            uint32_t vpage_id,
            uint8_t* zone1_base,
            uint32_t* tlb_hits = nullptr,
            uint32_t* tlb_misses = nullptr,
            T* native_ptr = nullptr,
            uint32_t page_idx = 0u) {
        if (native_ptr != nullptr) {
            return native_ptr + static_cast<size_t>(page_idx) * kElementsPerPage;
        }
        VramxPTE pte = warp_tlb_lookup(my_tlb, pte_table, vpage_id, tlb_hits, tlb_misses);
        if (pte.residency() != RES_ZONE1_ACTIVE) {
            return nullptr;
        }
        return reinterpret_cast<T*>(pte.zone1_ptr(zone1_base));
    }

    // Backwards-compatible alias for acquire_write
    VRAMX_D static T* acquire_zone1_write(
            WarpTlbEntry* my_tlb,
            const VramxPTE* pte_table,
            uint32_t vpage_id,
            uint8_t* zone1_base,
            uint32_t* tlb_hits = nullptr,
            uint32_t* tlb_misses = nullptr,
            T* native_ptr = nullptr,
            uint32_t page_idx = 0u) {
        return acquire_write(
            my_tlb, pte_table, vpage_id, zone1_base, tlb_hits, tlb_misses, native_ptr, page_idx);
    }

    // Compress a 4 KB Shared Memory buffer directly into Zone 2 without Zone 1 staging,
    // or copy directly into native_ptr when RES_NATIVE_DIRECT is active.
    // Must be invoked uniformly by all 32 lanes of a warp; `smem_4kb_src` must be 16-byte aligned.
    VRAMX_D static bool commit_smem_page(
            Zone2SlabAllocator& alloc,
            VramxPTE* pte_table,
            uint32_t vpage_id,
            const T* smem_4kb_src,
            BdiDomain domain,
            DeferredFreeQueue* df_queue,
            uint32_t epoch,
            uint32_t* fail_count = nullptr,
            CompressionHint hint = CompressionHint::AUTO,
            T* native_ptr = nullptr,
            uint32_t page_idx = 0u) {
        if (native_ptr != nullptr) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(
                native_ptr + static_cast<size_t>(page_idx) * kElementsPerPage);
            warp_copy_4kb_u4(dst, reinterpret_cast<const uint8_t*>(smem_4kb_src));
            __syncwarp(0xFFFFFFFFu);
            return true;
        }
        uint32_t lane = threadIdx.x & 31u;
        bool alloc_failed = false;
        VramxPTE new_pte = compress_page_and_alloc(
            alloc,
            reinterpret_cast<const uint32_t*>(smem_4kb_src),
            domain,
            false,
            epoch,
            &alloc_failed,
            hint);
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
