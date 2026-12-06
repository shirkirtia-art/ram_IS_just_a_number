#pragma once

#include "vramx_pte.cuh"

namespace vramx {

// 256 KiB super-slab geometry (8,192 x 32 B bursts; 2,048 max 128 B slots -> 32 x uint64_t leaves)
constexpr uint32_t VRAMX_SUPERSLAB_BYTES = 256u * 1024u;
constexpr uint32_t VRAMX_SUPERSLAB_SHIFT = 13u; // 2^13 = 8,192 bursts of 32 B
constexpr uint32_t VRAMX_SUPERSLAB_BURSTS = 1u << VRAMX_SUPERSLAB_SHIFT;
constexpr uint32_t VRAMX_SUPERSLAB_MASK = VRAMX_SUPERSLAB_BURSTS - 1u;
constexpr uint32_t VRAMX_LEAF_WORDS_PER_SLAB = 32u; // 32 * 64 = 2,048 slot bits
constexpr uint32_t VRAMX_MAX_SUPERSLABS = 16384u;   // Up to 4 GiB Zone 2 pool
constexpr uint32_t VRAMX_GLOBAL_LEAF_WORDS = VRAMX_MAX_SUPERSLABS / 64u; // 256
constexpr uint32_t VRAMX_GLOBAL_ROOT_WORDS = VRAMX_GLOBAL_LEAF_WORDS / 64u; // 4
constexpr uint32_t VRAMX_ALLOC_FAIL = 0xFFFFFFFFu;
constexpr uint32_t VRAMX_UNBOUND_CLASS = 15u;

enum SlabLifecycleState : uint32_t {
    SLAB_UNBOUND  = 0u,
    SLAB_ACTIVE   = 1u,
    SLAB_DRAINING = 2u
};

// Packed 64-bit super-slab control descriptor:
//   [1:0]   (2b)  state (SLAB_UNBOUND, SLAB_ACTIVE, SLAB_DRAINING)
//   [5:2]   (4b)  size_class (0..11, or 15 when unbound)
//   [17:6]  (12b) used_slots (0..2048)
//   [35:18] (18b) in_flight_allocs (0..262143)
//   [63:36] (28b) monotonic generation counter (prevents ABA across bind/recycle)
struct VRAMX_ALIGN(8) SuperSlabDesc {
    unsigned long long meta;
    uint32_t summary_mask;
    uint32_t reserved;
    unsigned long long leaf_words[VRAMX_LEAF_WORDS_PER_SLAB];
};

struct GlobalSlabBitmap {
    unsigned long long root[VRAMX_GLOBAL_ROOT_WORDS];
    unsigned long long leaf[VRAMX_GLOBAL_LEAF_WORDS];
};

struct AllocStats {
    uint32_t alloc_count;
    uint32_t free_count;
    uint32_t recycle_count;
    uint32_t bind_count;
    uint32_t double_free_errors;
    uint32_t invalid_state_errors;
};

// Helper functions for 64-bit super-slab descriptor packing
VRAMX_HD unsigned long long pack_slab_meta(
        uint32_t state,
        uint32_t size_class,
        uint32_t used_slots,
        uint32_t in_flight,
        uint32_t gen) {
    uint64_t v =
        (static_cast<uint64_t>(state & 0x3u)) |
        (static_cast<uint64_t>(size_class & 0xFu) << 2) |
        (static_cast<uint64_t>(used_slots & 0xFFFu) << 6) |
        (static_cast<uint64_t>(in_flight & 0x3FFFFu) << 18) |
        (static_cast<uint64_t>(gen & 0x0FFFFFFFu) << 36);
    return static_cast<unsigned long long>(v);
}

VRAMX_HD uint32_t meta_state(unsigned long long m) {
    return static_cast<uint32_t>(m & 0x3ull);
}

VRAMX_HD uint32_t meta_class(unsigned long long m) {
    return static_cast<uint32_t>((m >> 2) & 0xFull);
}

VRAMX_HD uint32_t meta_used(unsigned long long m) {
    return static_cast<uint32_t>((m >> 6) & 0xFFFull);
}

VRAMX_HD uint32_t meta_inflight(unsigned long long m) {
    return static_cast<uint32_t>((m >> 18) & 0x3FFFFull);
}

VRAMX_HD uint32_t meta_gen(unsigned long long m) {
    return static_cast<uint32_t>((m >> 36) & 0x0FFFFFFFull);
}

VRAMX_HD uint32_t slots_in_superslab(int cls) {
    uint32_t cb = size_class_bursts(cls);
    return (cb > 0u) ? (VRAMX_SUPERSLAB_BURSTS / cb) : 0u;
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

VRAMX_D uint32_t rotate_right_32(uint32_t v, uint32_t r) {
    r &= 31u;
    if (r == 0u) return v;
    return (v >> r) | (v << (32u - r));
}

VRAMX_D unsigned long long rotate_right_64(unsigned long long v, uint32_t r) {
    r &= 63u;
    if (r == 0u) return v;
    return (v >> r) | (v << (64u - r));
}

// 2-level global bitmap operations with fence+recheck to avoid lost concurrent sets
VRAMX_D void global_bitmap_set(GlobalSlabBitmap* bm, uint32_t slab_id) {
    uint32_t leaf_idx = slab_id >> 6;
    uint32_t leaf_bit = slab_id & 63u;
    uint32_t root_idx = leaf_idx >> 6;
    uint32_t root_bit = leaf_idx & 63u;

    atomicOr(&bm->leaf[leaf_idx], 1ULL << leaf_bit);
    __threadfence();
    atomicOr(&bm->root[root_idx], 1ULL << root_bit);
}

VRAMX_D void global_bitmap_clear_and_verify(GlobalSlabBitmap* bm, uint32_t slab_id) {
    uint32_t leaf_idx = slab_id >> 6;
    uint32_t leaf_bit = slab_id & 63u;
    uint32_t root_idx = leaf_idx >> 6;
    uint32_t root_bit = leaf_idx & 63u;

    unsigned long long mask = 1ULL << leaf_bit;
    unsigned long long prev = atomicAnd(&bm->leaf[leaf_idx], ~mask);
    if ((prev & ~mask) == 0ULL) {
        atomicAnd(&bm->root[root_idx], ~(1ULL << root_bit));
        __threadfence();
        if (atomicOr(&bm->leaf[leaf_idx], 0ULL) != 0ULL) {
            atomicOr(&bm->root[root_idx], 1ULL << root_bit);
        }
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__

constexpr uint32_t VRAMX_BIND_LOCK_STRIPES = 4u;

struct Zone2SlabAllocator {
    uint8_t* zone2_base;
    uint32_t num_superslabs;
    SuperSlabDesc* slabs;
    GlobalSlabBitmap* class_avail; // Array of VRAMX_NUM_SIZE_CLASSES bitmaps
    GlobalSlabBitmap* unbound;     // Single bitmap of SLAB_UNBOUND super-slabs
    uint32_t* class_bind_lock;     // Per-class striped atomic gate (12 * 4 = 48 locks)
    AllocStats* stats;

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
    // Transition SLAB_DRAINING -> SLAB_UNBOUND after all used slots reach 0 and in_flight == 0
    VRAMX_D void finish_drain_and_unbind(uint32_t slab_id, int old_cls) {
        SuperSlabDesc& ss = slabs[slab_id];
        if (old_cls >= 0 && old_cls < static_cast<int>(VRAMX_NUM_SIZE_CLASSES)) {
            global_bitmap_clear_and_verify(&class_avail[old_cls], slab_id);
        }

        ss.summary_mask = 0u;
        #pragma unroll 4
        for (uint32_t i = 0u; i < VRAMX_LEAF_WORDS_PER_SLAB; ++i) {
            ss.leaf_words[i] = 0ULL;
        }
        __threadfence();

        unsigned long long m = atomicOr(&ss.meta, 0ULL);
        unsigned long long next_m = pack_slab_meta(
            SLAB_UNBOUND, VRAMX_UNBOUND_CLASS, 0u, 0u, meta_gen(m) + 1u);
        atomicCAS(&ss.meta, m, next_m);
        __threadfence();

        global_bitmap_set(unbound, slab_id);
        if (stats != nullptr) atomicAdd(&stats->recycle_count, 1u);
    }

    // Bind an unbound super-slab to size class `cls`, initialize its leaf bitmask,
    // immediately claim slot 0 for the caller, publish SLAB_ACTIVE, and return burst index.
    VRAMX_D uint32_t bind_unbound_and_claim_first(int cls, uint32_t thread_salt) {
        uint32_t total_slots = slots_in_superslab(cls);
        uint32_t class_b = size_class_bursts(cls);

        for (uint32_t r_off = 0u; r_off < VRAMX_GLOBAL_ROOT_WORDS; ++r_off) {
            uint32_t r_idx = (r_off + (thread_salt >> 6)) & (VRAMX_GLOBAL_ROOT_WORDS - 1u);
            unsigned long long root_w = atomicOr(&unbound->root[r_idx], 0ULL);
            while (root_w != 0ULL) {
                unsigned long long rot_r = rotate_right_64(root_w, thread_salt);
                uint32_t r_bit = (static_cast<uint32_t>(__ffsll(static_cast<long long int>(rot_r)) - 1) + (thread_salt & 63u)) & 63u;
                uint32_t leaf_idx = (r_idx << 6) + r_bit;
                unsigned long long leaf_w = atomicOr(&unbound->leaf[leaf_idx], 0ULL);

                while (leaf_w != 0ULL) {
                    unsigned long long rot_l = rotate_right_64(leaf_w, thread_salt >> 3);
                    uint32_t l_bit = (static_cast<uint32_t>(__ffsll(static_cast<long long int>(rot_l)) - 1) + ((thread_salt >> 3) & 63u)) & 63u;
                    uint32_t slab_id = (leaf_idx << 6) + l_bit;
                    if (slab_id >= num_superslabs) {
                        leaf_w &= ~(1ULL << l_bit);
                        continue;
                    }

                    SuperSlabDesc& ss = slabs[slab_id];
                    unsigned long long m = atomicOr(&ss.meta, 0ULL);
                    if (meta_state(m) == SLAB_UNBOUND && meta_used(m) == 0u && meta_inflight(m) == 0u) {
                        unsigned long long draining = pack_slab_meta(
                            SLAB_DRAINING, static_cast<uint32_t>(cls), 0u, 0u, meta_gen(m) + 1u);
                        if (atomicCAS(&ss.meta, m, draining) == m) {
                            global_bitmap_clear_and_verify(unbound, slab_id);

                            // Initialize leaf_words for slots [1 .. total_slots-1] (slot 0 claimed now)
                            uint32_t full_words = total_slots >> 6;
                            uint32_t rem_bits = total_slots & 63u;
                            uint32_t sum_mask = 0u;
                            for (uint32_t w = 0u; w < VRAMX_LEAF_WORDS_PER_SLAB; ++w) {
                                unsigned long long bits = 0ULL;
                                if (w < full_words) {
                                    bits = 0xFFFFFFFFFFFFFFFFULL;
                                } else if (w == full_words && rem_bits > 0u) {
                                    bits = (1ULL << rem_bits) - 1ULL;
                                }
                                if (w == 0u) {
                                    bits &= ~1ULL; // Claim slot 0 for caller
                                }
                                ss.leaf_words[w] = bits;
                                if (bits != 0ULL) {
                                    sum_mask |= (1u << w);
                                }
                            }
                            ss.summary_mask = sum_mask;
                            __threadfence();

                            unsigned long long active_m = pack_slab_meta(
                                SLAB_ACTIVE, static_cast<uint32_t>(cls), 1u, 1u, meta_gen(draining));
                            atomicCAS(&ss.meta, draining, active_m);
                            __threadfence();

                            if (sum_mask != 0u) {
                                global_bitmap_set(&class_avail[cls], slab_id);
                            }
                            release_pin_or_drain(slab_id, cls);
                            if (stats != nullptr) {
                                atomicAdd(&stats->bind_count, 1u);
                                atomicAdd(&stats->alloc_count, 1u);
                            }
                            return slab_id << VRAMX_SUPERSLAB_SHIFT;
                        }
                    }
                    leaf_w &= ~(1ULL << l_bit);
                }

                // Clear stale root bit if leaf is genuinely empty
                if (atomicOr(&unbound->leaf[leaf_idx], 0ULL) == 0ULL) {
                    atomicAnd(&unbound->root[r_idx], ~(1ULL << r_bit));
                    __threadfence();
                    if (atomicOr(&unbound->leaf[leaf_idx], 0ULL) != 0ULL) {
                        atomicOr(&unbound->root[r_idx], 1ULL << r_bit);
                    }
                }
                root_w &= ~(1ULL << r_bit);
            }
        }

        (void)class_b;
        return VRAMX_ALLOC_FAIL;
    }

    VRAMX_D void release_pin_or_drain(uint32_t slab_id, int cls) {
        SuperSlabDesc& ss = slabs[slab_id];
        bool need_drain = false;
        while (true) {
            unsigned long long m = atomicOr(&ss.meta, 0ULL);
            uint32_t u = meta_used(m);
            uint32_t inf = meta_inflight(m);
            if (u == 0u && inf == 1u && meta_state(m) == SLAB_ACTIVE) {
                unsigned long long draining = pack_slab_meta(
                    SLAB_DRAINING, static_cast<uint32_t>(cls), 0u, 0u, meta_gen(m) + 1u);
                if (atomicCAS(&ss.meta, m, draining) == m) {
                    need_drain = true;
                    break;
                }
            } else {
                unsigned long long next_m = pack_slab_meta(
                    SLAB_ACTIVE, static_cast<uint32_t>(cls), u, inf - 1u, meta_gen(m));
                if (atomicCAS(&ss.meta, m, next_m) == m) {
                    break;
                }
            }
        }
        if (need_drain) {
            finish_drain_and_unbind(slab_id, cls);
        }
    }

    // Attempt to allocate one slot from a pinned SLAB_ACTIVE super-slab of size class `cls`.
    VRAMX_D uint32_t alloc_from_superslab(uint32_t slab_id, int cls, uint32_t thread_salt) {
        SuperSlabDesc& ss = slabs[slab_id];
        uint32_t total_slots = slots_in_superslab(cls);
        uint32_t class_b = size_class_bursts(cls);

        // Step 1: Pin super-slab by incrementing in_flight while SLAB_ACTIVE and matching class
        while (true) {
            unsigned long long m = atomicOr(&ss.meta, 0ULL);
            if (meta_state(m) != SLAB_ACTIVE ||
                meta_class(m) != static_cast<uint32_t>(cls) ||
                meta_used(m) >= total_slots) {
                return VRAMX_ALLOC_FAIL;
            }
            unsigned long long next_m = pack_slab_meta(
                SLAB_ACTIVE, static_cast<uint32_t>(cls),
                meta_used(m), meta_inflight(m) + 1u, meta_gen(m));
            if (atomicCAS(&ss.meta, m, next_m) == m) {
                break;
            }
        }

        // Step 2: Claim a free slot bit in the 2-level super-slab bitmap (in_flight >= 1 protects state)
        uint32_t claimed_slot = VRAMX_ALLOC_FAIL;
        uint32_t sum = atomicOr(&ss.summary_mask, 0u);
        while (sum != 0u && claimed_slot == VRAMX_ALLOC_FAIL) {
            uint32_t rot_w = thread_salt & 31u;
            uint32_t rot_sum = rotate_right_32(sum, rot_w);
            uint32_t w = (static_cast<uint32_t>(__ffs(rot_sum) - 1) + rot_w) & 31u;

            unsigned long long leaf = atomicOr(&ss.leaf_words[w], 0ULL);
            while (leaf != 0ULL) {
                uint32_t rot_b = (thread_salt >> 5) & 63u;
                unsigned long long rot_leaf = rotate_right_64(leaf, rot_b);
                uint32_t b = (static_cast<uint32_t>(__ffsll(static_cast<long long int>(rot_leaf)) - 1) + rot_b) & 63u;
                unsigned long long bit_mask = 1ULL << b;

                unsigned long long prev = atomicAnd(&ss.leaf_words[w], ~bit_mask);
                if ((prev & bit_mask) != 0ULL) {
                    claimed_slot = (w << 6) + b;
                    // Invariant 3: Verify leaf-word emptiness after atomicAnd before clearing summary bit
                    if ((prev & ~bit_mask) == 0ULL) {
                        atomicAnd(&ss.summary_mask, ~(1u << w));
                        __threadfence();
                        if (atomicOr(&ss.leaf_words[w], 0ULL) != 0ULL) {
                            atomicOr(&ss.summary_mask, 1u << w);
                        }
                    }
                    break;
                }
                leaf = prev;
            }
            if (claimed_slot == VRAMX_ALLOC_FAIL) {
                sum = atomicOr(&ss.summary_mask, 0u);
            }
        }

        if (claimed_slot != VRAMX_ALLOC_FAIL) {
            // Commit used_slots + 1 while keeping pin if super-slab became full
            bool became_full = false;
            while (true) {
                unsigned long long m = atomicOr(&ss.meta, 0ULL);
                uint32_t new_used = meta_used(m) + 1u;
                became_full = (new_used >= total_slots);
                uint32_t next_inf = became_full ? meta_inflight(m) : (meta_inflight(m) - 1u);
                unsigned long long next_m = pack_slab_meta(
                    SLAB_ACTIVE, static_cast<uint32_t>(cls),
                    new_used, next_inf, meta_gen(m));
                if (atomicCAS(&ss.meta, m, next_m) == m) {
                    break;
                }
            }
            if (became_full) {
                global_bitmap_clear_and_verify(&class_avail[cls], slab_id);
                __threadfence();
                if (atomicOr(&ss.summary_mask, 0u) != 0u) {
                    global_bitmap_set(&class_avail[cls], slab_id);
                }
                release_pin_or_drain(slab_id, cls);
            }
            if (stats != nullptr) atomicAdd(&stats->alloc_count, 1u);
            return (slab_id << VRAMX_SUPERSLAB_SHIFT) + claimed_slot * class_b;
        }

        // No free slot found: clear global avail bit while still pinned, verify summary_mask, then unpin
        global_bitmap_clear_and_verify(&class_avail[cls], slab_id);
        __threadfence();
        if (atomicOr(&ss.summary_mask, 0u) != 0u) {
            global_bitmap_set(&class_avail[cls], slab_id);
        }
        release_pin_or_drain(slab_id, cls);
        return VRAMX_ALLOC_FAIL;
    }

    VRAMX_D bool has_unbound() const {
        for (uint32_t r = 0u; r < VRAMX_GLOBAL_ROOT_WORDS; ++r) {
            if (atomicOr(&unbound->root[r], 0ULL) != 0ULL) return true;
        }
        return false;
    }

    // Allocate a Zone 2 slab for `raw_bursts` (1..128), returning 32-byte burst index
    // relative to `zone2_base`, or `VRAMX_ALLOC_FAIL` if Zone 2 is exhausted.
    VRAMX_D uint32_t alloc_slab(uint32_t raw_bursts) {
        int cls = burst_to_size_class(raw_bursts);
        if (cls < 0) return VRAMX_ALLOC_FAIL;

        uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t warp_id = threadIdx.x >> 5;
        uint32_t salt = tid * 2654435761u;
        uint32_t lock_base = static_cast<uint32_t>(cls) * VRAMX_BIND_LOCK_STRIPES;
        uint32_t lock_idx = lock_base + ((blockIdx.x + warp_id) & (VRAMX_BIND_LOCK_STRIPES - 1u));

        for (int pass = 0; pass < 512; ++pass) {
            uint32_t p_salt = salt + static_cast<uint32_t>(pass) * 17u;
            GlobalSlabBitmap* avail = &class_avail[cls];

            for (uint32_t r_off = 0u; r_off < VRAMX_GLOBAL_ROOT_WORDS; ++r_off) {
                uint32_t r_idx = (r_off + (p_salt >> 6)) & (VRAMX_GLOBAL_ROOT_WORDS - 1u);
                unsigned long long root_w = atomicOr(&avail->root[r_idx], 0ULL);
                while (root_w != 0ULL) {
                    unsigned long long rot_r = rotate_right_64(root_w, p_salt);
                    uint32_t r_bit = (static_cast<uint32_t>(__ffsll(static_cast<long long int>(rot_r)) - 1) + (p_salt & 63u)) & 63u;
                    uint32_t leaf_idx = (r_idx << 6) + r_bit;
                    unsigned long long leaf_w = atomicOr(&avail->leaf[leaf_idx], 0ULL);

                    while (leaf_w != 0ULL) {
                        unsigned long long rot_l = rotate_right_64(leaf_w, p_salt >> 3);
                        uint32_t l_bit = (static_cast<uint32_t>(__ffsll(static_cast<long long int>(rot_l)) - 1) + ((p_salt >> 3) & 63u)) & 63u;
                        uint32_t slab_id = (leaf_idx << 6) + l_bit;
                        if (slab_id < num_superslabs) {
                            uint32_t res = alloc_from_superslab(slab_id, cls, p_salt);
                            if (res != VRAMX_ALLOC_FAIL) {
                                return res;
                            }
                        }
                        leaf_w &= ~(1ULL << l_bit);
                    }
                    root_w &= ~(1ULL << r_bit);
                }
            }

            // Coalesce super-slab binding per warp+class with striped atomic gates so
            // concurrent threads share freshly bound slabs without thundering-herd over-binding.
            uint32_t active = __activemask();
            uint32_t same_cls_mask = __match_any_sync(active, static_cast<uint32_t>(cls));
            uint32_t warp_binder = static_cast<uint32_t>(__ffs(same_cls_mask) - 1);
            bool did_bind = false;
            uint32_t bound_res = VRAMX_ALLOC_FAIL;

            if (lane == warp_binder) {
                if (class_bind_lock == nullptr ||
                    atomicCAS(&class_bind_lock[lock_idx], 0u, 1u) == 0u) {
                    bound_res = bind_unbound_and_claim_first(cls, p_salt);
                    did_bind = true;
                    if (class_bind_lock != nullptr) {
                        __threadfence();
                        atomicExch(&class_bind_lock[lock_idx], 0u);
                    }
                }
            }
            __syncwarp(active);

            if (did_bind && bound_res != VRAMX_ALLOC_FAIL) {
                return bound_res;
            }
            if (!has_unbound() && pass >= 4) {
                bool any_avail = false;
                for (uint32_t r = 0u; r < VRAMX_GLOBAL_ROOT_WORDS; ++r) {
                    if (atomicOr(&avail->root[r], 0ULL) != 0ULL) any_avail = true;
                }
                bool any_binding = false;
                if (class_bind_lock != nullptr) {
                    for (uint32_t s = 0u; s < VRAMX_BIND_LOCK_STRIPES; ++s) {
                        if (atomicOr(&class_bind_lock[lock_base + s], 0u) != 0u) any_binding = true;
                    }
                }
                if (!any_avail && !any_binding) {
                    break;
                }
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(512u);
#endif
        }

        return VRAMX_ALLOC_FAIL;
    }

    // Free a Zone 2 slab using its quantized burst count (Invariant 2: matches class directly)
    VRAMX_D void free_slab(uint32_t slab_idx_32B, uint32_t quantized_bursts) {
        int cls = burst_to_size_class(quantized_bursts);
        if (cls < 0) {
            if (stats != nullptr) atomicAdd(&stats->invalid_state_errors, 1u);
            return;
        }
        uint32_t slab_id = slab_idx_32B >> VRAMX_SUPERSLAB_SHIFT;
        if (slab_id >= num_superslabs) {
            if (stats != nullptr) atomicAdd(&stats->invalid_state_errors, 1u);
            return;
        }

        uint32_t class_b = size_class_bursts(cls);
        uint32_t intra_burst = slab_idx_32B & VRAMX_SUPERSLAB_MASK;
        uint32_t slot = intra_burst / class_b;
        uint32_t w = slot >> 6;
        uint32_t b = slot & 63u;

        SuperSlabDesc& ss = slabs[slab_id];
        unsigned long long pre_m = atomicOr(&ss.meta, 0ULL);
        if (meta_state(pre_m) != SLAB_ACTIVE ||
            meta_class(pre_m) != static_cast<uint32_t>(cls) ||
            (intra_burst % class_b) != 0u ||
            slot >= slots_in_superslab(cls)) {
            if (stats != nullptr) atomicAdd(&stats->invalid_state_errors, 1u);
            return;
        }

        unsigned long long bit_mask = 1ULL << b;
        unsigned long long prev = atomicOr(&ss.leaf_words[w], bit_mask);
        if ((prev & bit_mask) != 0ULL) {
            if (stats != nullptr) atomicAdd(&stats->double_free_errors, 1u);
            return;
        }
        __threadfence();
        atomicOr(&ss.summary_mask, 1u << w);
        __threadfence();

        bool need_drain = false;
        while (true) {
            unsigned long long m = atomicOr(&ss.meta, 0ULL);
            uint32_t u = meta_used(m);
            uint32_t inf = meta_inflight(m);
            uint32_t observed_gen = meta_gen(m);

            if (u == 0u || meta_state(m) != SLAB_ACTIVE || meta_class(m) != static_cast<uint32_t>(cls)) {
                if (stats != nullptr) atomicAdd(&stats->invalid_state_errors, 1u);
                return;
            }
            if (u == 1u && inf == 0u) {
                unsigned long long draining = pack_slab_meta(
                    SLAB_DRAINING, static_cast<uint32_t>(cls), 0u, 0u, observed_gen + 1u);
                if (atomicCAS(&ss.meta, m, draining) == m) {
                    need_drain = true;
                    break;
                }
            } else {
                // Pin in_flight + 1 so super-slab cannot drain while we update class_avail
                unsigned long long next_m = pack_slab_meta(
                    SLAB_ACTIVE, static_cast<uint32_t>(cls), u - 1u, inf + 1u, observed_gen);
                if (atomicCAS(&ss.meta, m, next_m) == m) {
                    break;
                }
            }
        }

        if (stats != nullptr) atomicAdd(&stats->free_count, 1u);

        if (need_drain) {
            finish_drain_and_unbind(slab_id, cls);
        } else {
            global_bitmap_set(&class_avail[cls], slab_id);
            __threadfence();
            release_pin_or_drain(slab_id, cls);
        }
    }
#endif // __CUDACC__ || __CUDACC_RTC__
};

// Epoch-based deferred reclamation queue for atomicExch PTE swaps
struct DeferredFreeEntry {
    uint32_t slab_idx_32B;
    uint32_t quantized_bursts;
    uint32_t epoch;
    uint32_t reserved;
};

struct DeferredFreeQueue {
    DeferredFreeEntry* entries;
    uint32_t capacity;
    uint32_t count;
    uint32_t overflow_errors;

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
    VRAMX_D bool push(uint32_t slab_idx_32B, uint32_t quantized_bursts, uint32_t epoch) {
        uint32_t idx = atomicAdd(&count, 1u);
        if (idx >= capacity) {
            atomicAdd(&overflow_errors, 1u);
            return false;
        }
        entries[idx] = DeferredFreeEntry{slab_idx_32B, quantized_bursts, epoch, 0u};
        return true;
    }

    VRAMX_D bool push_if_vram_compressed(const VramxPTE& old_pte, uint32_t epoch) {
        if (old_pte.residency() != RES_VRAM_COMPRESSED) {
            return true;
        }
        return push(old_pte.vram_slab_32B(), old_pte.bursts(), epoch);
    }

    VRAMX_D void process_entry(
            uint32_t idx,
            Zone2SlabAllocator& alloc,
            DeferredFreeQueue& next_epoch_queue,
            uint32_t reclaim_up_to_epoch,
            uint32_t* reclaimed_count = nullptr) const {
        if (idx >= count || idx >= capacity) return;
        DeferredFreeEntry e = entries[idx];
        if (e.epoch <= reclaim_up_to_epoch) {
            alloc.free_slab(e.slab_idx_32B, e.quantized_bursts);
            if (reclaimed_count != nullptr) atomicAdd(reclaimed_count, 1u);
        } else {
            next_epoch_queue.push(e.slab_idx_32B, e.quantized_bursts, e.epoch);
        }
    }
#endif // __CUDACC__ || __CUDACC_RTC__
};

} // namespace vramx
