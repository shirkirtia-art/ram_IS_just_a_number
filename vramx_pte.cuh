#pragma once

// Portable fixed-width types across nvcc, clang-cuda, and NVRTC
#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef signed short int16_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed int int32_t;
typedef signed long long int64_t;
#else
#include <cstddef>
#include <cstdint>
#endif

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define VRAMX_HD __host__ __device__ __forceinline__
#define VRAMX_D __device__ __forceinline__
#define VRAMX_ALIGN(N) __align__(N)
#else
#define VRAMX_HD inline
#define VRAMX_D inline
#define VRAMX_ALIGN(N) alignas(N)
#endif

namespace vramx {

// 4 KB virtual page geometry (matches GDDR6 row-buffer size and 32 B column burst)
constexpr uint32_t VRAMX_PAGE_SHIFT = 12u;
constexpr uint32_t VRAMX_PAGE_BYTES = 4096u;
constexpr uint32_t VRAMX_BURST_SHIFT = 5u;
constexpr uint32_t VRAMX_BURST_BYTES = 32u;
constexpr uint32_t VRAMX_MAX_PAGE_BURSTS = 128u; // 128 * 32 B = 4,096 B

// 12 coarse size classes in Zone 2 (in 32-byte bursts: 128 B .. 4,096 B)
constexpr uint32_t VRAMX_NUM_SIZE_CLASSES = 12u;
constexpr uint32_t VRAMX_CLASS_BURSTS[VRAMX_NUM_SIZE_CLASSES] = {
    4u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 80u, 96u, 112u, 128u
};

// Warp-private 16-entry SMEM TLB (16 * 16 B = 256 B per warp, 2 KB for 8 warps)
constexpr uint32_t VRAMX_WARP_TLB_ENTRIES = 16u;
constexpr uint32_t VRAMX_WARP_TLB_MASK = VRAMX_WARP_TLB_ENTRIES - 1u;
constexpr uint32_t VRAMX_WARP_TLB_TAG_SHIFT = 4u;

enum VramxResidency : uint32_t {
    RES_ZERO_ELIDED     = 0u, // All-zero 4 KB page (0 bytes allocated in VRAM/Host)
    RES_VRAM_COMPRESSED = 1u, // Resident in Zone 2 compressed super-slabs
    RES_ZONE1_ACTIVE    = 2u, // Checked out uncompressed in Zone 1 for STG / atomics
    RES_HOST_BACKED     = 3u, // Evicted to compressed pinned System RAM pool
    RES_NATIVE_DIRECT   = 4u, // Host-tracked native GPU buffer (bypasses PTE/Zone1/Zone2)
    RES_DISK_BACKED     = 5u  // Evicted to Tier-4 NVMe DiskSlabPool (bit0 of word1 when raw_res==3)
};

enum class CompressionHint : uint8_t {
    AUTO             = 0u, // Warp entropy pre-check + 1.40x gain gate + auto-bypass streak
    UNCOMPRESSED     = 1u, // Skip BDI scanning completely and emit CODEC_RAW_4KB
    FORCE_COMPRESSED = 2u  // Opt out of RES_NATIVE_DIRECT & auto-bypass; always attempt full BDI
};

enum VramxCodec : uint32_t {
    CODEC_RAW_4KB      = 0u, // Incompressible fallback (128 x 32 B bursts = 4,096 B)
    CODEC_BDI_PACKED   = 1u, // Unsigned min-subtracted Warp BDI bit-packing
    CODEC_DELTA_XOR    = 2u, // Sequential delta + XOR zero-run packing
    CODEC_LOWRANK_1BIT = 3u  // Shared-Basis 1-bit low-rank dictionary + sparse FP16 outliers
};

// Invariant 2: Single shared helper mapping raw burst count (1..128) to size class [0..11]
VRAMX_HD int burst_to_size_class(uint32_t raw_bursts) {
    if (raw_bursts == 0u) return -1;
    if (raw_bursts <= 4u)  return 0;
    if (raw_bursts <= 8u)  return 1;
    if (raw_bursts <= 12u) return 2;
    if (raw_bursts <= 16u) return 3;
    if (raw_bursts <= 24u) return 4;
    if (raw_bursts <= 32u) return 5;
    if (raw_bursts <= 48u) return 6;
    if (raw_bursts <= 64u) return 7;
    if (raw_bursts <= 80u) return 8;
    if (raw_bursts <= 96u) return 9;
    if (raw_bursts <= 112u) return 10;
    return 11;
}

// Quantize a raw compressed burst count (1..128) up to one of the 12 size-class burst counts
VRAMX_HD uint32_t quantize_bursts(uint32_t raw_bursts) {
    int cls = burst_to_size_class(raw_bursts);
    if (cls < 0) return 0u;
    return VRAMX_CLASS_BURSTS[cls];
}

VRAMX_HD uint32_t size_class_bursts(int cls) {
    if (cls < 0) return 0u;
    if (cls >= static_cast<int>(VRAMX_NUM_SIZE_CLASSES)) {
        return VRAMX_CLASS_BURSTS[VRAMX_NUM_SIZE_CLASSES - 1u];
    }
    return VRAMX_CLASS_BURSTS[cls];
}

// Union 8-byte Page Table Entry (128 MiB metadata for 64 GiB virtual address space).
// Fixed bit positions across ALL residency states:
//   word0[26:0]  : vram_slab_32B (Zone 2) or host/disk slab_lo (RES_HOST_BACKED / RES_DISK_BACKED)
//   word0[28:27] : raw residency (0..3; raw==3 & word1[0]==1 => RES_DISK_BACKED)
//   word0[30:29] : codec (VramxCodec)
//   word0[31]    : dirty flag
//   word1[7:0]   : burst_count_32B (quantized multiples of 4: 0..128; bit0 distinguishes Disk vs Host when raw_res==3)
//   word1[31:8]  : zone1_slot_or_epoch or host/disk slab_hi (RES_HOST_BACKED / RES_DISK_BACKED)
struct VRAMX_ALIGN(8) VramxPTE {
    uint32_t word0;
    uint32_t word1;

    static constexpr uint32_t kSlabLoMask = 0x07FFFFFFu; // 27 bits
    static constexpr uint32_t kSlotHiMask = 0x00FFFFFFu; // 24 bits

    VRAMX_HD uint32_t residency() const {
        uint32_t raw = (word0 >> 27) & 0x3u;
        if (raw == RES_HOST_BACKED && (word1 & 0x1u) != 0u) {
            return RES_DISK_BACKED;
        }
        return raw;
    }
    VRAMX_HD uint32_t codec() const { return (word0 >> 29) & 0x3u; }
    VRAMX_HD bool dirty() const { return ((word0 >> 31) & 0x1u) != 0u; }
    VRAMX_HD uint32_t bursts() const {
        uint32_t raw = (word0 >> 27) & 0x3u;
        return (raw == RES_HOST_BACKED) ? (word1 & 0xFEu) : (word1 & 0xFFu);
    }
    VRAMX_HD uint32_t vram_slab_32B() const { return word0 & kSlabLoMask; }
    VRAMX_HD uint32_t slot_or_epoch() const { return word1 >> 8; }

    // Invariant 1: Strictly base-relative byte offset within Zone 2 (up to 4 GiB pool)
    VRAMX_HD uint64_t vram_offset_bytes() const {
        return static_cast<uint64_t>(vram_slab_32B()) << VRAMX_BURST_SHIFT;
    }

    // 51-bit 32-byte-aligned compressed host/disk slab index (up to 64 PiB)
    VRAMX_HD uint64_t host_slab_idx_32B() const {
        uint64_t lo = static_cast<uint64_t>(word0 & kSlabLoMask);
        uint64_t hi = static_cast<uint64_t>(word1 >> 8);
        return (hi << 27) | lo;
    }

    VRAMX_HD uint64_t host_offset_bytes() const {
        return host_slab_idx_32B() << VRAMX_BURST_SHIFT;
    }

    VRAMX_HD uint64_t disk_slab_idx_32B() const {
        return host_slab_idx_32B();
    }

    VRAMX_HD uint64_t disk_offset_bytes() const {
        return disk_slab_idx_32B() << VRAMX_BURST_SHIFT;
    }

    VRAMX_D uint8_t* zone2_ptr(uint8_t* zone2_base_ptr) const {
        return zone2_base_ptr + vram_offset_bytes();
    }

    VRAMX_D const uint8_t* zone2_ptr(const uint8_t* zone2_base_ptr) const {
        return zone2_base_ptr + vram_offset_bytes();
    }

    VRAMX_D uint8_t* zone1_ptr(uint8_t* zone1_base_ptr) const {
        return zone1_base_ptr + (static_cast<uint64_t>(slot_or_epoch()) << VRAMX_PAGE_SHIFT);
    }

    VRAMX_D const uint8_t* zone1_ptr(const uint8_t* zone1_base_ptr) const {
        return zone1_base_ptr + (static_cast<uint64_t>(slot_or_epoch()) << VRAMX_PAGE_SHIFT);
    }

    VRAMX_HD uint64_t as_u64() const {
        return (static_cast<uint64_t>(word1) << 32) | static_cast<uint64_t>(word0);
    }

    VRAMX_HD static VramxPTE from_u64(uint64_t raw) {
        VramxPTE pte;
        pte.word0 = static_cast<uint32_t>(raw & 0xFFFFFFFFull);
        pte.word1 = static_cast<uint32_t>(raw >> 32);
        return pte;
    }

    VRAMX_HD static VramxPTE make_zero_elided(uint32_t epoch = 0u) {
        VramxPTE pte;
        pte.word0 = (static_cast<uint32_t>(RES_ZERO_ELIDED) << 27) |
                    (static_cast<uint32_t>(CODEC_RAW_4KB) << 29);
        pte.word1 = (epoch & kSlotHiMask) << 8;
        return pte;
    }

    // Invariant 2 enforced at construction: raw_bursts is quantized to exact class bursts
    VRAMX_HD static VramxPTE make_vram_compressed(
            uint32_t slab_idx_32B,
            uint32_t raw_bursts,
            VramxCodec codec_type,
            bool is_dirty = false,
            uint32_t epoch = 0u) {
        uint32_t q_bursts = quantize_bursts(raw_bursts);
        VramxPTE pte;
        pte.word0 = (slab_idx_32B & kSlabLoMask) |
                    ((static_cast<uint32_t>(RES_VRAM_COMPRESSED) & 0x3u) << 27) |
                    ((static_cast<uint32_t>(codec_type) & 0x3u) << 29) |
                    ((is_dirty ? 1u : 0u) << 31);
        pte.word1 = (q_bursts & 0xFFu) | ((epoch & kSlotHiMask) << 8);
        return pte;
    }

    VRAMX_HD static VramxPTE make_zone1_active(
            uint32_t zone1_slot,
            bool is_dirty = true,
            uint32_t backing_vram_slab_32B = 0u,
            uint32_t backing_raw_bursts = 0u,
            VramxCodec codec_type = CODEC_RAW_4KB) {
        uint32_t q_bursts = quantize_bursts(backing_raw_bursts);
        VramxPTE pte;
        pte.word0 = (backing_vram_slab_32B & kSlabLoMask) |
                    ((static_cast<uint32_t>(RES_ZONE1_ACTIVE) & 0x3u) << 27) |
                    ((static_cast<uint32_t>(codec_type) & 0x3u) << 29) |
                    ((is_dirty ? 1u : 0u) << 31);
        pte.word1 = (q_bursts & 0xFFu) | ((zone1_slot & kSlotHiMask) << 8);
        return pte;
    }

    VRAMX_HD static VramxPTE make_host_backed(
            uint64_t host_slab_idx_32B,
            uint32_t raw_bursts,
            VramxCodec codec_type,
            bool is_dirty = false) {
        uint32_t q_bursts = quantize_bursts(raw_bursts);
        uint32_t lo = static_cast<uint32_t>(host_slab_idx_32B & kSlabLoMask);
        uint32_t hi = static_cast<uint32_t>((host_slab_idx_32B >> 27) & kSlotHiMask);
        VramxPTE pte;
        pte.word0 = lo |
                    ((static_cast<uint32_t>(RES_HOST_BACKED) & 0x3u) << 27) |
                    ((static_cast<uint32_t>(codec_type) & 0x3u) << 29) |
                    ((is_dirty ? 1u : 0u) << 31);
        pte.word1 = (q_bursts & 0xFEu) | (hi << 8);
        return pte;
    }

    VRAMX_HD static VramxPTE make_disk_backed(
            uint64_t disk_slab_idx_32B,
            uint32_t raw_bursts,
            VramxCodec codec_type,
            bool is_dirty = false) {
        uint32_t q_bursts = quantize_bursts(raw_bursts);
        uint32_t lo = static_cast<uint32_t>(disk_slab_idx_32B & kSlabLoMask);
        uint32_t hi = static_cast<uint32_t>((disk_slab_idx_32B >> 27) & kSlotHiMask);
        VramxPTE pte;
        pte.word0 = lo |
                    ((static_cast<uint32_t>(RES_HOST_BACKED) & 0x3u) << 27) |
                    ((static_cast<uint32_t>(codec_type) & 0x3u) << 29) |
                    ((is_dirty ? 1u : 0u) << 31);
        pte.word1 = (q_bursts & 0xFEu) | 0x1u | (hi << 8);
        return pte;
    }
};

static_assert(sizeof(VramxPTE) == 8, "VramxPTE must be exactly 8 bytes");
static_assert(alignof(VramxPTE) == 8, "VramxPTE must be 8-byte aligned");

// 16-byte aligned warp-private SMEM TLB entry (zero cross-warp races)
struct VRAMX_ALIGN(16) WarpTlbEntry {
    uint32_t tag_and_valid; // Bit 31 = valid, Bits [30:0] = (vpage_id >> 4)
    uint32_t pte_w0;
    uint32_t pte_w1;
    uint32_t reserved;
};

static_assert(sizeof(WarpTlbEntry) == 16, "WarpTlbEntry must be 16 bytes");
static_assert(alignof(WarpTlbEntry) == 16, "WarpTlbEntry must be 16-byte aligned");

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

VRAMX_D VramxPTE atomic_swap_pte(VramxPTE* pte_slot, VramxPTE new_pte) {
    unsigned long long old_raw = atomicExch(
        reinterpret_cast<unsigned long long*>(pte_slot),
        static_cast<unsigned long long>(new_pte.as_u64()));
    return VramxPTE::from_u64(static_cast<uint64_t>(old_raw));
}

// Cooperatively invalidate a warp's 16-entry SMEM TLB
VRAMX_D void warp_tlb_invalidate(WarpTlbEntry* warp_tlb) {
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    if (lane < VRAMX_WARP_TLB_ENTRIES) {
        uint4 zero_entry = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&warp_tlb[lane]) = zero_entry;
    }
    __syncwarp(active);
}

VRAMX_D void tlb_fetch_slot_leader(
        WarpTlbEntry* warp_tlb,
        const VramxPTE* global_pte_table,
        uint32_t target_vpage,
        uint32_t* hit_counter,
        uint32_t* miss_counter,
        uint32_t& w0,
        uint32_t& w1) {
    uint32_t slot = target_vpage & VRAMX_WARP_TLB_MASK;
    uint32_t expected_tag = 0x80000000u | (target_vpage >> VRAMX_WARP_TLB_TAG_SHIFT);
    uint4 entry = *reinterpret_cast<const uint4*>(&warp_tlb[slot]);
    if (entry.x == expected_tag) {
        w0 = entry.y;
        w1 = entry.z;
        if (hit_counter != nullptr) atomicAdd(hit_counter, 1u);
        return;
    }
    VramxPTE fetched = global_pte_table[target_vpage];
    w0 = fetched.word0;
    w1 = fetched.word1;
    uint4 new_entry = make_uint4(expected_tag, w0, w1, 0u);
    *reinterpret_cast<uint4*>(&warp_tlb[slot]) = new_entry;
    if (miss_counter != nullptr) atomicAdd(miss_counter, 1u);
}

// Invariant 4: ITS-safe warp-private 16-entry TLB lookup.
// Uses __match_any_sync to detect uniform vs divergent page IDs, processes each
// unique page group with a single leader uint4 load/store, and fences with __syncwarp.
VRAMX_D VramxPTE warp_tlb_lookup(
        WarpTlbEntry* warp_tlb,
        const VramxPTE* global_pte_table,
        uint32_t vpage_id,
        uint32_t* hit_counter = nullptr,
        uint32_t* miss_counter = nullptr) {
    uint32_t active = __activemask();
    uint32_t lane = threadIdx.x & 31u;
    uint32_t peer_mask = __match_any_sync(active, vpage_id);

    // Fast path: all active lanes in the warp access the same virtual page
    if (peer_mask == active) {
        uint32_t leader = static_cast<uint32_t>(__ffs(active) - 1);
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        if (lane == leader) {
            tlb_fetch_slot_leader(
                warp_tlb, global_pte_table, vpage_id, hit_counter, miss_counter, w0, w1);
        }
        __syncwarp(active);
        w0 = __shfl_sync(active, w0, static_cast<int>(leader));
        w1 = __shfl_sync(active, w1, static_cast<int>(leader));
        return VramxPTE{w0, w1};
    }

    // Divergent path: serialize unique vpage groups uniformly across active lanes
    VramxPTE result{0u, 0u};
    uint32_t pending = active;
    while (pending != 0u) {
        uint32_t leader = static_cast<uint32_t>(__ffs(pending) - 1);
        uint32_t target_vpage = __shfl_sync(active, vpage_id, static_cast<int>(leader));
        uint32_t done_mask = __shfl_sync(active, peer_mask, static_cast<int>(leader));

        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        if (lane == leader) {
            tlb_fetch_slot_leader(
                warp_tlb, global_pte_table, target_vpage, hit_counter, miss_counter, w0, w1);
        }
        __syncwarp(active);
        w0 = __shfl_sync(active, w0, static_cast<int>(leader));
        w1 = __shfl_sync(active, w1, static_cast<int>(leader));
        if (vpage_id == target_vpage) {
            result.word0 = w0;
            result.word1 = w1;
        }
        pending &= ~done_mask;
    }

    return result;
}

#endif // __CUDACC__ || __CUDACC_RTC__

} // namespace vramx
