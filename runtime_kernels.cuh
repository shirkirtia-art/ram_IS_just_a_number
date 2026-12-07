#pragma once

#include "bdi_codec.cuh"
#include "page_view.cuh"
#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

namespace vramx {

enum CheckoutMode : uint32_t {
    CHECKOUT_DISCARD    = 0u, // Full-page overwrite: bind Zone 1 frame without decompressing old data
    CHECKOUT_ZERO       = 1u, // Zero-fill Zone 1 frame (old page was RES_ZERO_ELIDED)
    CHECKOUT_DECOMPRESS = 2u  // Decompress/copy old Zone 2 slab into Zone 1 frame
};

struct PageExtent {
    uint32_t start_vpage;
    uint32_t count;
};

struct CheckoutOp {
    uint32_t vpage_id;
    uint32_t zone1_frame;
    uint32_t mode; // CheckoutMode
    uint32_t epoch;
};

struct CheckoutExtentOp {
    PageExtent extent;
    uint32_t start_zone1_frame;
    uint32_t mode; // CheckoutMode
    uint32_t epoch;
};

struct FlushOp {
    uint32_t vpage_id;
    uint32_t zone1_frame;
    uint32_t domain; // BdiDomain
    uint32_t epoch;
    uint32_t hint;   // CompressionHint
};

struct FlushExtentOp {
    PageExtent extent;
    uint32_t start_zone1_frame;
    uint32_t domain; // BdiDomain
    uint32_t epoch;
    uint32_t hint;   // CompressionHint
    uint32_t result_offset;
};

struct FlushResult {
    uint32_t residency;
    uint32_t codec;
    uint32_t bursts;
    uint32_t alloc_failed;
};

struct PrefetchMeta {
    uint32_t vpage_id;
    uint32_t staging_byte_offset;
    uint32_t quantized_bursts;
    uint32_t codec; // VramxCodec
};

struct EvictMeta {
    uint32_t vpage_id;
    uint32_t staging_byte_offset;
    uint32_t quantized_bursts;
    uint32_t codec; // VramxCodec (valid if quantized_bursts > 0)
};

struct EvictCommitOp {
    uint32_t vpage_id;
    VramxPTE new_host_pte;
};

struct PteRestoreOp {
    uint32_t vpage_id;
    VramxPTE prior_pte;
};

} // namespace vramx

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

namespace vramx {

VRAMX_D void warp_copy_aligned_bytes(uint8_t* dst_ptr, const uint8_t* src_ptr, uint32_t bytes) {
    uint32_t lane = threadIdx.x & 31u;
    if (((reinterpret_cast<uint64_t>(src_ptr) | reinterpret_cast<uint64_t>(dst_ptr)) & 15ull) == 0ull &&
        (bytes & 15u) == 0u) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src_ptr);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_ptr);
        uint32_t num_u4 = bytes >> 4;
        for (uint32_t i = lane; i < num_u4; i += 32u) {
            dst4[i] = src4[i];
        }
    } else {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src_ptr);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_ptr);
        uint32_t num_u32 = bytes >> 2;
        for (uint32_t i = lane; i < num_u32; i += 32u) {
            dst32[i] = src32[i];
        }
    }
    __syncwarp(0xFFFFFFFFu);
}

} // namespace vramx

extern "C" __global__ void vramx_init_runtime_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        uint32_t num_virtual_pages,
        uint32_t num_superslabs) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t p = tid; p < num_virtual_pages; p += stride) {
        pte_table[p] = vramx::VramxPTE::make_zero_elided(0u);
    }
    for (uint32_t s = tid; s < num_superslabs; s += stride) {
        vramx::SuperSlabDesc& ss = alloc.slabs[s];
        ss.meta = vramx::pack_slab_meta(
            vramx::SLAB_UNBOUND, vramx::VRAMX_UNBOUND_CLASS, 0u, 0u, 0u);
        ss.summary_mask = 0u;
        ss.reserved = 0u;
        for (uint32_t i = 0u; i < vramx::VRAMX_LEAF_WORDS_PER_SLAB; ++i) {
            ss.leaf_words[i] = 0ULL;
        }
        vramx::global_bitmap_set(alloc.unbound, s);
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

namespace vramx {

VRAMX_D void checkout_one_page(
        uint32_t vpage_id,
        uint32_t zone1_frame,
        uint32_t mode,
        uint32_t epoch,
        VramxPTE* pte_table,
        const uint8_t* zone2_base,
        uint8_t* zone1_base,
        DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    uint32_t lane = threadIdx.x & 31u;
    uint8_t* z1_ptr = zone1_base + (static_cast<uint64_t>(zone1_frame) << VRAMX_PAGE_SHIFT);
    uint4* z1_u4 = reinterpret_cast<uint4*>(z1_ptr);

    if (mode == CHECKOUT_ZERO) {
        uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            z1_u4[i * 32u + lane] = zero4;
        }
    } else if (mode == CHECKOUT_DECOMPRESS) {
        VramxPTE cur_pte = pte_table[vpage_id];
        uint32_t res = cur_pte.residency();
        if (res == RES_ZERO_ELIDED) {
            uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                z1_u4[i * 32u + lane] = zero4;
            }
        } else if (res == RES_VRAM_COMPRESSED) {
            if (cur_pte.codec() == CODEC_RAW_4KB) {
                warp_copy_4kb_u4(z1_ptr, cur_pte.zone2_ptr(zone2_base));
            } else if (cur_pte.codec() == CODEC_BDI_PACKED) {
                bool ok = decompress_bdi_page(
                    reinterpret_cast<uint32_t*>(z1_ptr),
                    reinterpret_cast<const uint32_t*>(cur_pte.zone2_ptr(zone2_base)));
                if (!ok && lane == 0u) atomicAdd(fail_count, 1u);
            } else {
                if (lane == 0u) atomicAdd(fail_count, 1u);
            }
        } else if (res != RES_ZONE1_ACTIVE) {
            if (lane == 0u) atomicAdd(fail_count, 1u);
        }
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0u) {
        VramxPTE new_pte = VramxPTE::make_zone1_active(
            zone1_frame, true, 0u, 0u, CODEC_RAW_4KB);
        VramxPTE old_pte = atomic_swap_pte(&pte_table[vpage_id], new_pte);
        if (df_queue != nullptr) {
            df_queue->push_if_vram_compressed(old_pte, epoch);
        }
    }
}

VRAMX_D void flush_one_page(
        uint32_t vpage_id,
        uint32_t zone1_frame,
        BdiDomain dom,
        CompressionHint hint,
        uint32_t epoch,
        Zone2SlabAllocator& alloc,
        VramxPTE* pte_table,
        const uint8_t* zone1_base,
        FlushResult* out_result,
        DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    uint32_t lane = threadIdx.x & 31u;
    const uint32_t* z1_words = reinterpret_cast<const uint32_t*>(
        zone1_base + (static_cast<uint64_t>(zone1_frame) << VRAMX_PAGE_SHIFT));

    bool alloc_failed = false;
    VramxPTE new_pte = compress_page_and_alloc(
        alloc, z1_words, dom, false, epoch, &alloc_failed, hint);

    if (alloc_failed) {
        if (lane == 0u) {
            *out_result = FlushResult{RES_ZONE1_ACTIVE, CODEC_RAW_4KB, 0u, 1u};
            atomicAdd(fail_count, 1u);
        }
        return;
    }

    if (lane == 0u) {
        VramxPTE old_pte = atomic_swap_pte(&pte_table[vpage_id], new_pte);
        if (df_queue != nullptr) {
            df_queue->push_if_vram_compressed(old_pte, epoch);
        }
        *out_result = FlushResult{
            new_pte.residency(), new_pte.codec(), new_pte.bursts(), 0u
        };
    }
}

} // namespace vramx

// 1 warp per CheckoutOp: checks out compressed/zero/discarded pages into 4 KB Zone 1 frames.
extern "C" __global__ void vramx_checkout_to_zone1_kernel(
        const vramx::CheckoutOp* ops,
        uint32_t num_ops,
        vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        uint8_t* zone1_base,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (global_warp >= num_ops) return;

    vramx::CheckoutOp op = ops[global_warp];
    vramx::checkout_one_page(
        op.vpage_id, op.zone1_frame, op.mode, op.epoch,
        pte_table, zone2_base, zone1_base, df_queue, fail_count);
}

// 1 CTA (8 warps = 256 threads) per contiguous PageExtent: checks out up to 256 KB contiguous runs.
extern "C" __global__ void vramx_checkout_extents_to_zone1_kernel(
        const vramx::CheckoutExtentOp* ops,
        uint32_t num_ops,
        vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        uint8_t* zone1_base,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    uint32_t op_idx = blockIdx.x;
    if (op_idx >= num_ops) return;
    vramx::CheckoutExtentOp op = ops[op_idx];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t warps_per_blk = blockDim.x >> 5;
    for (uint32_t p = wib; p < op.extent.count; p += warps_per_blk) {
        vramx::checkout_one_page(
            op.extent.start_vpage + p, op.start_zone1_frame + p, op.mode, op.epoch,
            pte_table, zone2_base, zone1_base, df_queue, fail_count);
    }
}

// 1 warp per FlushOp: compresses 4 KB-aligned Zone 1 frame straight to Zone 2 via compress_page_and_alloc.
extern "C" __global__ void vramx_flush_zone1_to_zone2_kernel(
        vramx::Zone2SlabAllocator alloc,
        const vramx::FlushOp* ops,
        uint32_t num_ops,
        vramx::VramxPTE* pte_table,
        const uint8_t* zone1_base,
        vramx::FlushResult* results,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (global_warp >= num_ops) return;

    vramx::FlushOp op = ops[global_warp];
    vramx::flush_one_page(
        op.vpage_id, op.zone1_frame,
        static_cast<vramx::BdiDomain>(op.domain),
        static_cast<vramx::CompressionHint>(op.hint & 0xFFu),
        op.epoch,
        alloc, pte_table, zone1_base, &results[global_warp], df_queue, fail_count);
}

// 1 CTA (8 warps = 256 threads) per contiguous FlushExtentOp: compresses up to 256 KB runs into Zone 2.
extern "C" __global__ void vramx_flush_extents_to_zone2_kernel(
        vramx::Zone2SlabAllocator alloc,
        const vramx::FlushExtentOp* ops,
        uint32_t num_ops,
        vramx::VramxPTE* pte_table,
        const uint8_t* zone1_base,
        vramx::FlushResult* results,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    uint32_t op_idx = blockIdx.x;
    if (op_idx >= num_ops) return;
    vramx::FlushExtentOp op = ops[op_idx];
    uint32_t wib = threadIdx.x >> 5;
    uint32_t warps_per_blk = blockDim.x >> 5;
    vramx::BdiDomain dom = static_cast<vramx::BdiDomain>(op.domain);
    vramx::CompressionHint hint = static_cast<vramx::CompressionHint>(op.hint & 0xFFu);
    for (uint32_t p = wib; p < op.extent.count; p += warps_per_blk) {
        vramx::flush_one_page(
            op.extent.start_vpage + p, op.start_zone1_frame + p, dom, hint, op.epoch,
            alloc, pte_table, zone1_base, &results[op.result_offset + p], df_queue, fail_count);
    }
}

// 1 warp per prefetched page: allocates Zone 2 slab, scatter-copies from d_staging, and commits PTE.
extern "C" __global__ void vramx_commit_prefetched_pages_kernel(
        vramx::Zone2SlabAllocator alloc,
        const vramx::PrefetchMeta* metas,
        uint32_t num_pages,
        const uint8_t* d_staging,
        vramx::VramxPTE* pte_table,
        uint32_t epoch,
        uint32_t* fail_count) {
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (global_warp >= num_pages) return;

    vramx::PrefetchMeta m = metas[global_warp];
    uint32_t slab_idx = 0u;
    if (lane == 0u) {
        slab_idx = alloc.alloc_slab(m.quantized_bursts);
    }
    slab_idx = __shfl_sync(0xFFFFFFFFu, slab_idx, 0);
    if (slab_idx == vramx::VRAMX_ALLOC_FAIL) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    const uint8_t* src_ptr = d_staging + m.staging_byte_offset;
    uint8_t* dst_ptr = alloc.zone2_base + (static_cast<uint64_t>(slab_idx) << vramx::VRAMX_BURST_SHIFT);
    uint32_t total_bytes = m.quantized_bursts * vramx::VRAMX_BURST_BYTES;
    vramx::warp_copy_aligned_bytes(dst_ptr, src_ptr, total_bytes);

    if (lane == 0u) {
        vramx::VramxPTE new_pte = vramx::VramxPTE::make_vram_compressed(
            slab_idx,
            m.quantized_bursts,
            static_cast<vramx::VramxCodec>(m.codec),
            false,
            epoch);
        vramx::atomic_swap_pte(&pte_table[m.vpage_id], new_pte);
    }
}

// 1 warp per candidate page: packs compressed Zone 2 slabs into contiguous d_staging for bulk D2H DMA.
extern "C" __global__ void vramx_evict_measure_and_pack_kernel(
        const uint32_t* cand_vpages,
        uint32_t num_cands,
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        uint8_t* d_staging,
        uint32_t staging_capacity_bytes,
        uint32_t* d_staging_used_bytes,
        vramx::EvictMeta* out_metas) {
    uint32_t global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (global_warp >= num_cands) return;

    uint32_t vpage = cand_vpages[global_warp];
    vramx::VramxPTE pte = pte_table[vpage];

    if (pte.residency() != vramx::RES_VRAM_COMPRESSED || pte.bursts() == 0u) {
        if (lane == 0u) {
            // 0xFFFFFFFEu distinguishes non-VRAM pages (e.g., RES_ZERO_ELIDED) from staging overflow (0xFFFFFFFFu)
            out_metas[global_warp] = vramx::EvictMeta{vpage, 0xFFFFFFFEu, 0u, 0u};
        }
        return;
    }

    uint32_t q_bursts = vramx::quantize_bursts(pte.bursts());
    uint32_t bytes = q_bursts * vramx::VRAMX_BURST_BYTES;
    uint32_t byte_off = 0xFFFFFFFFu;

    if (lane == 0u) {
        uint32_t prev = atomicAdd(d_staging_used_bytes, bytes);
        if (prev + bytes <= staging_capacity_bytes) {
            byte_off = prev;
        }
    }
    byte_off = __shfl_sync(0xFFFFFFFFu, byte_off, 0);

    if (byte_off == 0xFFFFFFFFu) {
        if (lane == 0u) {
            out_metas[global_warp] = vramx::EvictMeta{vpage, 0u, 0u, 0u};
        }
        return;
    }

    const uint8_t* src_ptr = pte.zone2_ptr(zone2_base);
    uint8_t* dst_ptr = d_staging + byte_off;
    vramx::warp_copy_aligned_bytes(dst_ptr, src_ptr, bytes);

    if (lane == 0u) {
        out_metas[global_warp] = vramx::EvictMeta{vpage, byte_off, q_bursts, pte.codec()};
    }
}

extern "C" __global__ void vramx_commit_evicted_ptes_kernel(
        const vramx::EvictCommitOp* ops,
        uint32_t num_ops,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t epoch) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_ops) return;
    vramx::EvictCommitOp op = ops[tid];
    vramx::VramxPTE old_pte = vramx::atomic_swap_pte(&pte_table[op.vpage_id], op.new_host_pte);
    if (df_queue != nullptr) {
        df_queue->push_if_vram_compressed(old_pte, epoch);
    }
}

// Transactional rollback kernel: restores prior_pte and enqueues any uncommitted Zone 2 slab.
extern "C" __global__ void vramx_restore_ptes_kernel(
        const vramx::PteRestoreOp* ops,
        uint32_t num_ops,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t epoch) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_ops) return;
    vramx::PteRestoreOp op = ops[tid];
    vramx::VramxPTE swapped = vramx::atomic_swap_pte(&pte_table[op.vpage_id], op.prior_pte);
    if (df_queue != nullptr) {
        df_queue->push_if_vram_compressed(swapped, epoch);
    }
}

extern "C" __global__ void vramx_reclaim_epoch_kernel(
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

extern "C" __global__ void vramx_count_unbound_kernel(
        const vramx::GlobalSlabBitmap* unbound,
        uint32_t num_superslabs,
        uint32_t* out_unbound_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t max_leaf = (num_superslabs + 63u) >> 6;
    uint32_t local_cnt = 0u;
    for (uint32_t i = tid; i < max_leaf; i += gridDim.x * blockDim.x) {
        local_cnt += static_cast<uint32_t>(__popcll(static_cast<long long int>(unbound->leaf[i])));
    }
    if (local_cnt > 0u) {
        atomicAdd(out_unbound_count, local_cnt);
    }
}

// 1 warp per page (4 warps / block = 16 KB SMEM): compress contiguous CUDA linear slice into Zone 2
extern "C" __global__ void vramx_compress_linear_pages_kernel(
        uint32_t base_vpage,
        uint32_t page_count,
        const uint8_t* linear_src,
        uint64_t total_valid_bytes,
        uint32_t domain,
        uint32_t hint,
        uint32_t epoch,
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        vramx::FlushResult* out_results,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t* fail_count) {
    __shared__ uint32_t smem_pages[4][1024];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t p = blockIdx.x * 4u + warp_in_blk;
    if (p >= page_count) return;

    uint64_t page_byte_off = static_cast<uint64_t>(p) << vramx::VRAMX_PAGE_SHIFT;
    uint64_t rem = (total_valid_bytes > page_byte_off) ? (total_valid_bytes - page_byte_off) : 0ull;
    uint32_t copy_bytes = (rem >= vramx::VRAMX_PAGE_BYTES)
        ? vramx::VRAMX_PAGE_BYTES
        : static_cast<uint32_t>(rem);

    const uint8_t* src_pg = linear_src + page_byte_off;
    uint32_t* dst_words = smem_pages[warp_in_blk];

    if (copy_bytes == vramx::VRAMX_PAGE_BYTES &&
        (reinterpret_cast<uint64_t>(src_pg) & 15ull) == 0ull) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src_pg);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_words);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            dst4[i * 32u + lane] = src4[i * 32u + lane];
        }
    } else if (copy_bytes == vramx::VRAMX_PAGE_BYTES &&
               (reinterpret_cast<uint64_t>(src_pg) & 3ull) == 0ull) {
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src_pg);
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            dst_words[i * 32u + lane] = src32[i * 32u + lane];
        }
    } else {
        for (uint32_t w = lane; w < 1024u; w += 32u) {
            uint32_t byte_base = w * 4u;
            uint32_t val = 0u;
            if (byte_base + 4u <= copy_bytes &&
                (reinterpret_cast<uint64_t>(src_pg) & 3ull) == 0ull) {
                val = reinterpret_cast<const uint32_t*>(src_pg)[w];
            } else if (byte_base < copy_bytes) {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (byte_base + b < copy_bytes) {
                        val |= static_cast<uint32_t>(src_pg[byte_base + b]) << (b * 8u);
                    }
                }
            }
            dst_words[w] = val;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    bool alloc_failed = false;
    vramx::VramxPTE new_pte = vramx::compress_page_and_alloc(
        alloc, dst_words, static_cast<vramx::BdiDomain>(domain), false, epoch,
        &alloc_failed, static_cast<vramx::CompressionHint>(hint));

    if (alloc_failed) {
        if (lane == 0u) {
            out_results[p] = vramx::FlushResult{
                vramx::RES_ZERO_ELIDED, vramx::CODEC_RAW_4KB, 0u, 1u
            };
            atomicAdd(fail_count, 1u);
        }
        return;
    }

    if (lane == 0u) {
        uint32_t vp = base_vpage + p;
        vramx::VramxPTE old_pte = vramx::atomic_swap_pte(&pte_table[vp], new_pte);
        if (df_queue != nullptr) {
            df_queue->push_if_vram_compressed(old_pte, epoch);
        }
        out_results[p] = vramx::FlushResult{
            new_pte.residency(), new_pte.codec(), new_pte.bursts(), 0u
        };
    }
}

// 1 warp per page (4 warps / block = 16 KB SMEM): decompress Zone 2/1/Zero pages to linear GPU buffer
extern "C" __global__ void vramx_materialize_linear_pages_kernel(
        uint32_t base_vpage,
        uint32_t page_count,
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint8_t* linear_dst,
        uint64_t total_valid_bytes,
        uint32_t* fail_count) {
    __shared__ uint32_t smem_pages[4][1024];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t p = blockIdx.x * 4u + warp_in_blk;
    if (p >= page_count) return;

    uint32_t vp = base_vpage + p;
    vramx::VramxPTE pte = pte_table[vp];
    uint32_t res = pte.residency();

    const uint32_t* src_words = nullptr;
    bool zero_fill = false;
    if (res == vramx::RES_ZERO_ELIDED) {
        zero_fill = true;
    } else if (res == vramx::RES_ZONE1_ACTIVE) {
        src_words = reinterpret_cast<const uint32_t*>(pte.zone1_ptr(zone1_base));
    } else if (res == vramx::RES_VRAM_COMPRESSED) {
        if (pte.codec() == vramx::CODEC_RAW_4KB) {
            src_words = reinterpret_cast<const uint32_t*>(pte.zone2_ptr(zone2_base));
        } else if (pte.codec() == vramx::CODEC_BDI_PACKED) {
            bool dec_ok = vramx::decompress_bdi_page(
                smem_pages[warp_in_blk],
                reinterpret_cast<const uint32_t*>(pte.zone2_ptr(zone2_base)));
            if (!dec_ok) {
                if (lane == 0u) atomicAdd(fail_count, 1u);
                return;
            }
            src_words = smem_pages[warp_in_blk];
        } else {
            if (lane == 0u) atomicAdd(fail_count, 1u);
            return;
        }
    } else {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    uint64_t page_byte_off = static_cast<uint64_t>(p) << vramx::VRAMX_PAGE_SHIFT;
    uint64_t rem = (total_valid_bytes > page_byte_off) ? (total_valid_bytes - page_byte_off) : 0ull;
    uint32_t copy_bytes = (rem >= vramx::VRAMX_PAGE_BYTES)
        ? vramx::VRAMX_PAGE_BYTES
        : static_cast<uint32_t>(rem);
    uint8_t* dst_pg = linear_dst + page_byte_off;

    if (copy_bytes == vramx::VRAMX_PAGE_BYTES &&
        (reinterpret_cast<uint64_t>(dst_pg) & 15ull) == 0ull) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_pg);
        if (zero_fill) {
            uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                dst4[i * 32u + lane] = z4;
            }
        } else if ((reinterpret_cast<uint64_t>(src_words) & 15ull) == 0ull) {
            const uint4* src4 = reinterpret_cast<const uint4*>(src_words);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                dst4[i * 32u + lane] = src4[i * 32u + lane];
            }
        } else {
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_pg);
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                dst32[i * 32u + lane] = src_words[i * 32u + lane];
            }
        }
    } else if (copy_bytes == vramx::VRAMX_PAGE_BYTES &&
               (reinterpret_cast<uint64_t>(dst_pg) & 3ull) == 0ull) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_pg);
        if (zero_fill) {
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                dst32[i * 32u + lane] = 0u;
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                dst32[i * 32u + lane] = src_words[i * 32u + lane];
            }
        }
    } else {
        for (uint32_t w = lane; w < 1024u; w += 32u) {
            uint32_t byte_base = w * 4u;
            if (byte_base >= copy_bytes) break;
            uint32_t val = zero_fill ? 0u : src_words[w];
            if (byte_base + 4u <= copy_bytes &&
                (reinterpret_cast<uint64_t>(dst_pg) & 3ull) == 0ull) {
                reinterpret_cast<uint32_t*>(dst_pg)[w] = val;
            } else {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    if (byte_base + b < copy_bytes) {
                        dst_pg[byte_base + b] = static_cast<uint8_t>((val >> (b * 8u)) & 0xFFu);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void vramx_reset_buffer_ptes_kernel(
        uint32_t base_vpage,
        uint32_t page_count,
        vramx::VramxPTE* pte_table,
        vramx::DeferredFreeQueue* df_queue,
        uint32_t epoch) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= page_count) return;
    vramx::VramxPTE zero_pte = vramx::VramxPTE::make_zero_elided(epoch);
    vramx::VramxPTE old_pte = vramx::atomic_swap_pte(&pte_table[base_vpage + tid], zero_pte);
    if (df_queue != nullptr) {
        df_queue->push_if_vram_compressed(old_pte, epoch);
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__
