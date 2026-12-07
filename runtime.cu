#include "runtime.hpp"
#include "runtime_kernels.cuh"
#include "disk_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#ifdef VRAMX_USE_NVRTC
#include <cuda.h>
#include <dlfcn.h>
#include <nvrtc.h>
#else
#include <cuda_runtime.h>
#endif

namespace vramx {

namespace {

#ifdef VRAMX_USE_NVRTC
#define VRAMX_CHECK_DRV(call)                                                          \
    do {                                                                               \
        CUresult _e = (call);                                                          \
        if (_e != CUDA_SUCCESS) {                                                      \
            const char* _s = nullptr;                                                  \
            cuGetErrorString(_e, &_s);                                                 \
            std::fprintf(stderr, "[vramx] CUDA Driver error %d (%s) at %s:%d\n",       \
                         static_cast<int>(_e), _s ? _s : "?", __FILE__, __LINE__);     \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

#define VRAMX_CHECK_NVRTC(call)                                                        \
    do {                                                                               \
        nvrtcResult _r = (call);                                                       \
        if (_r != NVRTC_SUCCESS) {                                                     \
            std::fprintf(stderr, "[vramx] NVRTC error %d (%s) at %s:%d\n",             \
                         static_cast<int>(_r), nvrtcGetErrorString(_r),                \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#else
#define VRAMX_CHECK_RT(call)                                                           \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "[vramx] CUDA Runtime error %d (%s) at %s:%d\n",      \
                         static_cast<int>(_e), cudaGetErrorString(_e),                 \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#endif

static std::string load_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[vramx] Failed to open file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Host-side pinned slab pool mirroring Zone 2's 12 quantized burst size classes
// with O(1) per-superslab tracking and full cross-class super-slab unbinding/recycling.
class HostSlabPool {
public:
    void init(uint8_t* pinned_base, uint64_t pool_bytes) {
        base_ = pinned_base;
        max_superslabs_ = pool_bytes / VRAMX_SUPERSLAB_BYTES;
        used_bytes_ = 0ull;
        ss_.assign(static_cast<size_t>(max_superslabs_), HostSuperSlab{});
        unbound_ss_.clear();
        unbound_ss_.reserve(static_cast<size_t>(max_superslabs_));
        for (uint64_t i = max_superslabs_; i > 0ull; --i) {
            unbound_ss_.push_back(static_cast<uint32_t>(i - 1ull));
        }
        for (uint32_t c = 0u; c < VRAMX_NUM_SIZE_CLASSES; ++c) {
            avail_ss_[c].clear();
        }
    }

    uint64_t alloc_host_slab(uint32_t raw_bursts) {
        int cls = burst_to_size_class(raw_bursts);
        if (cls < 0 || max_superslabs_ == 0ull) return UINT64_MAX;
        uint32_t cb = size_class_bursts(cls);

        if (avail_ss_[cls].empty()) {
            if (unbound_ss_.empty()) return UINT64_MAX;
            uint32_t ss_idx = unbound_ss_.back();
            unbound_ss_.pop_back();
            HostSuperSlab& hs = ss_[ss_idx];
            hs.cls = static_cast<int8_t>(cls);
            hs.active = 0u;
            uint32_t n_slots = slots_in_superslab(cls);
            hs.free_offsets.reserve(n_slots);
            hs.free_offsets.clear();
            for (uint32_t i = n_slots; i > 0u; --i) {
                hs.free_offsets.push_back((i - 1u) * cb);
            }
            hs.in_avail = true;
            hs.avail_pos = static_cast<uint32_t>(avail_ss_[cls].size());
            avail_ss_[cls].push_back(ss_idx);
        }

        uint32_t ss_idx = avail_ss_[cls].back();
        HostSuperSlab& hs = ss_[ss_idx];
        uint32_t off = hs.free_offsets.back();
        hs.free_offsets.pop_back();
        hs.active++;
        if (hs.free_offsets.empty()) {
            remove_from_avail(ss_idx, cls);
        }
        used_bytes_ += static_cast<uint64_t>(cb) * VRAMX_BURST_BYTES;
        return (static_cast<uint64_t>(ss_idx) << VRAMX_SUPERSLAB_SHIFT) | static_cast<uint64_t>(off);
    }

    void free_host_slab(uint64_t host_slab_idx_32B, uint32_t quantized_bursts) {
        int cls = burst_to_size_class(quantized_bursts);
        if (cls < 0) return;
        uint32_t ss_idx = static_cast<uint32_t>(host_slab_idx_32B >> VRAMX_SUPERSLAB_SHIFT);
        uint32_t off = static_cast<uint32_t>(host_slab_idx_32B & ((1ull << VRAMX_SUPERSLAB_SHIFT) - 1ull));
        if (ss_idx >= ss_.size()) return;

        HostSuperSlab& hs = ss_[ss_idx];
        uint32_t cb = size_class_bursts(cls);
        uint64_t bytes = static_cast<uint64_t>(cb) * VRAMX_BURST_BYTES;
        used_bytes_ = (used_bytes_ >= bytes) ? (used_bytes_ - bytes) : 0ull;

        hs.free_offsets.push_back(off);
        if (hs.active > 0u) hs.active--;

        if (hs.active == 0u) {
            if (hs.in_avail) {
                remove_from_avail(ss_idx, hs.cls);
            }
            hs.cls = -1;
            hs.free_offsets.clear();
            unbound_ss_.push_back(ss_idx);
        } else if (!hs.in_avail) {
            hs.in_avail = true;
            hs.avail_pos = static_cast<uint32_t>(avail_ss_[cls].size());
            avail_ss_[cls].push_back(ss_idx);
        }
    }

    uint8_t* ptr_from_idx(uint64_t host_slab_idx_32B) const {
        return base_ + (host_slab_idx_32B << VRAMX_BURST_SHIFT);
    }

    uint64_t used_bytes() const { return used_bytes_; }
    uint64_t capacity_bytes() const { return max_superslabs_ * VRAMX_SUPERSLAB_BYTES; }

private:
    struct HostSuperSlab {
        int8_t cls = -1;
        bool in_avail = false;
        uint16_t active = 0u;
        uint32_t avail_pos = 0u;
        std::vector<uint32_t> free_offsets;
    };

    void remove_from_avail(uint32_t ss_idx, int cls) {
        if (cls < 0 || !ss_[ss_idx].in_avail) return;
        std::vector<uint32_t>& vec = avail_ss_[cls];
        uint32_t pos = ss_[ss_idx].avail_pos;
        uint32_t back = vec.back();
        vec[pos] = back;
        ss_[back].avail_pos = pos;
        vec.pop_back();
        ss_[ss_idx].in_avail = false;
    }

    uint8_t* base_ = nullptr;
    uint64_t max_superslabs_ = 0ull;
    uint64_t used_bytes_ = 0ull;
    std::vector<HostSuperSlab> ss_;
    std::vector<uint32_t> unbound_ss_;
    std::vector<uint32_t> avail_ss_[VRAMX_NUM_SIZE_CLASSES];
};

static constexpr uint8_t kClockFlagRef      = 0x01u;
static constexpr uint8_t kClockFlagHot      = 0x02u;
static constexpr uint8_t kClockFlagInClock  = 0x04u;
static constexpr uint8_t kClockFlagInGhost  = 0x08u;
static constexpr uint8_t kClockFlagEvicting    = 0x10u;
static constexpr uint8_t kClockFlagInFlight    = 0x20u;
static constexpr uint8_t kClockFlagInHostQueue = 0x40u;

struct HostPageState {
    uint8_t residency = RES_ZERO_ELIDED;
    uint8_t codec = CODEC_RAW_4KB;
    uint8_t domain = BDI_UNSIGNED_U32;
    uint8_t access_freq = 0u;
    uint16_t quantized_bursts = 0u;
    uint8_t dirty_flushes = 0u;
    uint8_t clock_flags = 0u;
    uint32_t pinned_window = 0u;
    uint32_t zone1_frame = UINT32_MAX;
    uint32_t last_batch_id = 0u;
    uint32_t evict_epoch = 0u;
    uint32_t last_touch_seq = 0u;
    uint64_t host_slab_idx_32B = 0ull;
    uint64_t disk_slab_idx_32B = 0ull;
};

static constexpr uint32_t kPageChunkShift = 10u; // 1,024 pages per host directory chunk
static constexpr uint32_t kPageChunkSize = 1u << kPageChunkShift;
static constexpr uint32_t kPageChunkMask = kPageChunkSize - 1u;
static constexpr uint32_t kPipelineDepth = 3u;

struct HostPageChunk {
    HostPageState pages[kPageChunkSize];
};

struct Zone1FrameMeta {
    uint32_t vpage_id = UINT32_MAX;
    uint32_t pin_count = 0u;
    bool dirty = false;
    uint32_t last_touch_seq = 0u;
};

struct BufferDesc {
    uint32_t base_vpage = 0u;
    uint32_t num_pages = 0u;
    BdiDomain domain = BDI_UNSIGNED_U32;
    CompressionHint hint = CompressionHint::AUTO;
    ExtentHint extent_hint = ExtentHint::AUTO;
    void* native_ptr = nullptr;
    size_t native_bytes = 0ull;
    size_t byte_size = 0ull;
    bool freed = false;
    std::vector<void*> materialized_ptrs{};
    uint32_t flush_eval_count = 0u;
    uint32_t flush_raw_count = 0u;
    bool auto_uncompressed = false;
    bool probe_small_done = false;
    bool probe_done = false;
    uint64_t total_spans_submitted = 0ull;
    uint64_t small_spans_submitted = 0ull;
};

struct ExtentSpan {
    uint32_t start_vpage = 0u;
    uint32_t count = 0u;
    AccessMode mode = ACCESS_READ_ONLY;
    uint32_t buffer_id = 0u;
};

// Lightweight interval-union tracker avoiding per-4KB hash allocations on batch spans.
struct IntervalSet {
    std::vector<std::pair<uint32_t, uint32_t>> ranges; // sorted, disjoint [start, end)
    uint32_t total_count = 0u;

    void clear() {
        ranges.clear();
        total_count = 0u;
    }

    uint32_t count_new(uint32_t s, uint32_t e) const {
        if (s >= e) return 0u;
        if (ranges.empty() || s >= ranges.back().second) {
            return e - s;
        }
        uint32_t overlap = 0u;
        auto it = std::lower_bound(
            ranges.begin(), ranges.end(), std::make_pair(s, 0u),
            [](const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
                return a.second <= b.first;
            });
        while (it != ranges.end() && it->first < e) {
            uint32_t os = std::max(s, it->first);
            uint32_t oe = std::min(e, it->second);
            if (oe > os) overlap += (oe - os);
            ++it;
        }
        return (e - s) - overlap;
    }

    void add(uint32_t s, uint32_t e) {
        if (s >= e) return;
        if (ranges.empty() || s > ranges.back().second) {
            ranges.emplace_back(s, e);
            total_count += (e - s);
            return;
        }
        if (s == ranges.back().second) {
            total_count += (e - s);
            ranges.back().second = e;
            return;
        }
        if (s >= ranges.back().first && e <= ranges.back().second) {
            return;
        }
        auto it = std::lower_bound(
            ranges.begin(), ranges.end(), std::make_pair(s, 0u),
            [](const std::pair<uint32_t, uint32_t>& a, const std::pair<uint32_t, uint32_t>& b) {
                return a.second < b.first;
            });
        uint32_t ns = s, ne = e;
        uint32_t removed = 0u;
        auto erase_start = it;
        while (it != ranges.end() && it->first <= ne) {
            ns = std::min(ns, it->first);
            ne = std::max(ne, it->second);
            removed += (it->second - it->first);
            ++it;
        }
        total_count += (ne - ns) - removed;
        size_t pos = static_cast<size_t>(erase_start - ranges.begin());
        if (erase_start == it) {
            ranges.insert(erase_start, std::make_pair(ns, ne));
        } else {
            ranges.erase(erase_start, it);
            ranges.insert(ranges.begin() + static_cast<ptrdiff_t>(pos), std::make_pair(ns, ne));
        }
    }
};

struct PreparedBatch {
    std::vector<const TileTask*> tasks;
    std::vector<ExtentSpan> unique_extents;
};

struct PendingEvictBatch {
    bool active = false;
    uint32_t planned_bytes = 0u;
    uint32_t n_cands = 0u;
    uint32_t target_epoch = 0u;
    std::vector<uint32_t> cand_vpages;
    VramxStatus status = VramxStatus::OK;
};

struct StagedPrefetchEntry {
    uint32_t vp = 0u;
    uint64_t host_slab_idx_32B = 0ull;
    uint16_t bursts = 0u;
    uint8_t codec = 0u;
    uint8_t prior_clock_flags = 0u;
    uint32_t prior_last_batch_id = 0u;
    uint32_t prior_last_touch_seq = 0u;
    uint8_t prior_access_freq = 0u;
};

enum StreamKind {
    STREAM_COMPUTE = 0,
    STREAM_H2D     = 1,
    STREAM_D2H     = 2
};

} // namespace

struct Runtime::Impl {
    RuntimeConfig raw_cfg{};
    RuntimeConfig cfg{};
    DeviceCapabilities dev_caps{};
    int live_arch = 86;
    bool initialized = false;
    bool virtual_pools_initialized = false;
    bool owns_ctx = true;
    bool pushed_primary_ctx = false;
    size_t native_budget_bytes = 0ull;
    size_t total_native_bytes = 0ull;
    uint32_t effective_evict_staging_bytes = 0u;
    uint64_t pending_compute_df_est = 0ull;

#ifdef VRAMX_USE_NVRTC
    CUdevice dev{};
    CUcontext ctx{};
    CUmodule rt_mod{};
    CUstream compute_stream{};
    CUstream h2d_stream{};
    CUstream d2h_stream{};
    CUevent h2d_done[kPipelineDepth]{};
    CUevent d2h_done[kPipelineDepth]{};
    CUevent compute_done[kPipelineDepth]{};
    bool h2d_pending[kPipelineDepth] = {false, false, false};
    bool d2h_pending[kPipelineDepth] = {false, false, false};
    bool compute_pending[kPipelineDepth] = {false, false, false};
    uint32_t inflight_h2d_slabs[kPipelineDepth] = {0u, 0u, 0u};
    CUfunction fn_init{};
    CUfunction fn_checkout{};
    CUfunction fn_checkout_extent{};
    CUfunction fn_flush{};
    CUfunction fn_flush_extent{};
    CUfunction fn_commit_prefetch{};
    CUfunction fn_evict_pack{};
    CUfunction fn_commit_evict{};
    CUfunction fn_restore{};
    CUfunction fn_reclaim{};
    CUfunction fn_count_unbound{};
    CUfunction fn_compress_linear{};
    CUfunction fn_materialize_linear{};
    CUfunction fn_reset_ptes{};
#else
    cudaStream_t compute_stream{};
    cudaStream_t h2d_stream{};
    cudaStream_t d2h_stream{};
    cudaEvent_t h2d_done[kPipelineDepth]{};
    cudaEvent_t d2h_done[kPipelineDepth]{};
    cudaEvent_t compute_done[kPipelineDepth]{};
    bool h2d_pending[kPipelineDepth] = {false, false, false};
    bool d2h_pending[kPipelineDepth] = {false, false, false};
    bool compute_pending[kPipelineDepth] = {false, false, false};
    uint32_t inflight_h2d_slabs[kPipelineDepth] = {0u, 0u, 0u};
#endif

    // Device pools & metadata
    VramxPTE* d_pte_table = nullptr;
    Zone2SlabAllocator d_alloc{};
    uint8_t* d_zone1_base = nullptr;

    // Ping-pong DeferredFreeQueue for compute_stream & per-slot eviction queues on d2h_stream
    DeferredFreeEntry* d_df_entries[2] = {nullptr, nullptr};
    DeferredFreeQueue* d_df_queues[2] = {nullptr, nullptr};
    uint32_t active_df_idx = 0u;
    DeferredFreeEntry* d_evict_df_entries[kPipelineDepth] = {nullptr, nullptr, nullptr};
    DeferredFreeQueue* d_evict_df_queues[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* d_reclaimed_tmp = nullptr;
    uint32_t* d_evict_reclaimed_tmp[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* d_unbound_tmp = nullptr;
    uint32_t* d_fail_tmp = nullptr;
    int32_t* d_inject_alloc_countdown = nullptr;
    uint32_t* h_prefetch_fail[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* d_prefetch_fail[kPipelineDepth] = {nullptr, nullptr, nullptr};
    PteRestoreOp* h_restore_ops = nullptr;
    PteRestoreOp* d_restore_ops = nullptr;
    uint32_t restore_ops_cap = 0u;

    // Triple-buffered H2D prefetch & D2H eviction staging rings + pinned command buffers
    uint8_t* h_prefetch_staging[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint8_t* d_prefetch_staging[kPipelineDepth] = {nullptr, nullptr, nullptr};
    PrefetchMeta* h_prefetch_meta[kPipelineDepth] = {nullptr, nullptr, nullptr};
    PrefetchMeta* d_prefetch_meta[kPipelineDepth] = {nullptr, nullptr, nullptr};
    std::vector<StagedPrefetchEntry> staged_prefetch[kPipelineDepth];
    VramxStatus prefetch_slot_status[kPipelineDepth] = {VramxStatus::OK, VramxStatus::OK, VramxStatus::OK};

    // Deterministic fault-injection state (< 0 = disabled)
    int32_t inject_zone2_countdown = -1;
    int32_t inject_host_countdown = -1;
    int32_t inject_dma_countdown = -1;
    int32_t inject_disk_countdown = -1;

    CheckoutOp* h_checkout_ops[kPipelineDepth] = {nullptr, nullptr, nullptr};
    CheckoutOp* d_checkout_ops[kPipelineDepth] = {nullptr, nullptr, nullptr};
    CheckoutExtentOp* h_checkout_extents[kPipelineDepth] = {nullptr, nullptr, nullptr};
    CheckoutExtentOp* d_checkout_extents[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t checkout_ops_cap = 0u;

    FlushOp* h_flush_ops = nullptr;
    FlushOp* d_flush_ops = nullptr;
    FlushExtentOp* h_flush_extents = nullptr;
    FlushExtentOp* d_flush_extents = nullptr;
    FlushResult* h_flush_results = nullptr;
    FlushResult* d_flush_results = nullptr;
    uint32_t flush_ops_cap = 0u;

    uint8_t* h_evict_staging[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint8_t* d_evict_staging[kPipelineDepth] = {nullptr, nullptr, nullptr};
    EvictMeta* h_evict_meta[kPipelineDepth] = {nullptr, nullptr, nullptr};
    EvictMeta* d_evict_meta[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* h_cand_vpages[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* d_cand_vpages[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* h_evict_used_bytes[kPipelineDepth] = {nullptr, nullptr, nullptr};
    uint32_t* d_evict_used_bytes[kPipelineDepth] = {nullptr, nullptr, nullptr};
    EvictCommitOp* h_evict_commit_ops[kPipelineDepth] = {nullptr, nullptr, nullptr};
    EvictCommitOp* d_evict_commit_ops[kPipelineDepth] = {nullptr, nullptr, nullptr};
    PendingEvictBatch pending_evicts[kPipelineDepth]{};
    uint32_t next_evict_slot = 0u;

    // Host memory & Clock-Pro virtualization tables
    uint8_t* h_host_pool_raw = nullptr;
    HostSlabPool host_pool;
    DiskSlabPool disk_pool;
    std::vector<uint8_t> h_disk_write_staging;
    std::deque<uint32_t> host_evict_fifo;
    std::vector<BufferDesc> buffers;
    std::vector<std::pair<uint32_t, uint32_t>> free_vranges;
    uint32_t next_free_vpage = 0u;
    std::vector<std::unique_ptr<HostPageChunk>> page_dir;
    std::vector<Zone1FrameMeta> zone1_meta;
    std::vector<uint32_t> free_zone1_frames;
    std::deque<uint32_t> clock_ring;
    std::deque<std::pair<uint32_t, uint32_t>> ghost_ring;
    uint32_t target_hot_pages = 1024u;
    uint32_t max_hot_pages_cap = 16384u;
    uint32_t max_ghost_entries = 65536u;
    uint32_t hot_in_clock_count = 0u;
    uint32_t touch_seq = 1u;
    uint32_t cur_submit_batch_id = 1u;
    uint32_t current_epoch = 1u;
    uint32_t host_backed_count = 0u;
    uint32_t disk_backed_count = 0u;

    RuntimeStats stats{};

    bool should_fail_dma() {
        if (inject_dma_countdown < 0) return false;
        if (inject_dma_countdown == 0) return true;
        inject_dma_countdown--;
        return false;
    }

    bool should_fail_disk() {
        if (inject_disk_countdown < 0) return false;
        if (inject_disk_countdown == 0) return true;
        inject_disk_countdown--;
        return false;
    }

    void push_host_evict_queue(uint32_t vp, HostPageState& hs) {
        if (!(hs.clock_flags & kClockFlagInHostQueue)) {
            hs.clock_flags |= kClockFlagInHostQueue;
            host_evict_fifo.push_back(vp);
        }
    }

    uint64_t alloc_host_slab_checked(uint32_t bursts) {
        if (inject_host_countdown >= 0) {
            if (inject_host_countdown == 0) return UINT64_MAX;
            inject_host_countdown--;
        }
        return host_pool.alloc_host_slab(bursts);
    }

    void sync_zone2_fault_injection() {
        if (!virtual_pools_initialized || d_inject_alloc_countdown == nullptr) return;
        if (inject_zone2_countdown < 0) {
            d_alloc.inject_fail_countdown = nullptr;
        } else {
            h2d_sync(d_inject_alloc_countdown, &inject_zone2_countdown, sizeof(int32_t));
            d_alloc.inject_fail_countdown = d_inject_alloc_countdown;
        }
    }

    void launch_restore_ptes(const std::vector<PteRestoreOp>& ops, uint32_t epoch) {
        if (ops.empty() || d_restore_ops == nullptr || h_restore_ops == nullptr) return;
        uint32_t total = static_cast<uint32_t>(ops.size());
        uint32_t cap = std::max(1u, restore_ops_cap);
        for (uint32_t off = 0u; off < total; off += cap) {
            uint32_t chunk = std::min(cap, total - off);
            std::memcpy(h_restore_ops, ops.data() + off, chunk * sizeof(PteRestoreOp));
            h2d_async(d_restore_ops, h_restore_ops, chunk * sizeof(PteRestoreOp), STREAM_COMPUTE);
            uint32_t blocks = (chunk + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &d_restore_ops, &chunk, &d_pte_table, &d_df_queues[active_df_idx], &epoch
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_restore, blocks, 1, 1, 256, 1, 1, 0, compute_stream, args, nullptr));
#else
            vramx_restore_ptes_kernel<<<blocks, 256u, 0, compute_stream>>>(
                d_restore_ops, chunk, d_pte_table, d_df_queues[active_df_idx], epoch);
#endif
            sync_compute();
        }
        reclaim_deferred_epoch(epoch, -1);
    }

    // Generic device memory & stream helpers
    template <typename T>
    T* dev_alloc(size_t count) {
        if (count == 0u) return nullptr;
#ifdef VRAMX_USE_NVRTC
        CUdeviceptr p = 0;
        VRAMX_CHECK_DRV(cuMemAlloc(&p, count * sizeof(T)));
        return reinterpret_cast<T*>(p);
#else
        T* p = nullptr;
        VRAMX_CHECK_RT(cudaMalloc(&p, count * sizeof(T)));
        return p;
#endif
    }

    void dev_free(void* p) {
        if (p == nullptr) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemFree(reinterpret_cast<CUdeviceptr>(p)));
#else
        VRAMX_CHECK_RT(cudaFree(p));
#endif
    }

    void* host_pinned_alloc(size_t bytes) {
        if (bytes == 0u) return nullptr;
        void* p = nullptr;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemHostAlloc(&p, bytes, 0));
#else
        VRAMX_CHECK_RT(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
#endif
        return p;
    }

    void host_pinned_free(void* p) {
        if (p == nullptr) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemFreeHost(p));
#else
        VRAMX_CHECK_RT(cudaFreeHost(p));
#endif
    }

    void memset_zero(void* d_ptr, size_t bytes) {
        if (d_ptr == nullptr || bytes == 0u) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_ptr), 0, bytes));
        VRAMX_CHECK_DRV(cuStreamSynchronize(nullptr));
#else
        VRAMX_CHECK_RT(cudaMemset(d_ptr, 0, bytes));
        VRAMX_CHECK_RT(cudaStreamSynchronize(nullptr));
#endif
    }

#ifdef VRAMX_USE_NVRTC
    CUstream pick_stream(StreamKind sk) const {
        if (sk == STREAM_H2D) return h2d_stream;
        if (sk == STREAM_D2H) return d2h_stream;
        return compute_stream;
    }
#else
    cudaStream_t pick_stream(StreamKind sk) const {
        if (sk == STREAM_H2D) return h2d_stream;
        if (sk == STREAM_D2H) return d2h_stream;
        return compute_stream;
    }
#endif

    void memset_zero_async(void* d_ptr, size_t bytes, StreamKind sk) {
        if (d_ptr == nullptr || bytes == 0u) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_ptr), 0, bytes, pick_stream(sk)));
#else
        VRAMX_CHECK_RT(cudaMemsetAsync(d_ptr, 0, bytes, pick_stream(sk)));
#endif
    }

    void h2d_sync(void* d_dst, const void* h_src, size_t bytes) {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_dst), h_src, bytes));
        VRAMX_CHECK_DRV(cuStreamSynchronize(nullptr));
#else
        VRAMX_CHECK_RT(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice));
        VRAMX_CHECK_RT(cudaStreamSynchronize(nullptr));
#endif
    }

    void d2h_sync(void* h_dst, const void* d_src, size_t bytes) {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemcpyDtoH(h_dst, reinterpret_cast<CUdeviceptr>(d_src), bytes));
#else
        VRAMX_CHECK_RT(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost));
#endif
    }

    void d2d_sync(void* d_dst, const void* d_src, size_t bytes) {
        if (bytes == 0u) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemcpyDtoD(
            reinterpret_cast<CUdeviceptr>(d_dst),
            reinterpret_cast<CUdeviceptr>(d_src),
            bytes));
        VRAMX_CHECK_DRV(cuStreamSynchronize(nullptr));
#else
        VRAMX_CHECK_RT(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
#endif
    }

    void h2d_async(void* d_dst, const void* h_src, size_t bytes, StreamKind sk) {
        if (bytes == 0u) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_dst), h_src, bytes, pick_stream(sk)));
#else
        VRAMX_CHECK_RT(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, pick_stream(sk)));
#endif
    }

    void d2h_async(void* h_dst, const void* d_src, size_t bytes, StreamKind sk) {
        if (bytes == 0u) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemcpyDtoHAsync(h_dst, reinterpret_cast<CUdeviceptr>(d_src), bytes, pick_stream(sk)));
#else
        VRAMX_CHECK_RT(cudaMemcpyAsync(h_dst, d_src, bytes, cudaMemcpyDeviceToHost, pick_stream(sk)));
#endif
    }

    void sync_compute() {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamSynchronize(compute_stream));
#else
        VRAMX_CHECK_RT(cudaStreamSynchronize(compute_stream));
#endif
    }

    void sync_h2d() {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamSynchronize(h2d_stream));
#else
        VRAMX_CHECK_RT(cudaStreamSynchronize(h2d_stream));
#endif
        for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
            h2d_pending[s] = false;
            inflight_h2d_slabs[s] = 0u;
        }
    }

    void sync_d2h() {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamSynchronize(d2h_stream));
#else
        VRAMX_CHECK_RT(cudaStreamSynchronize(d2h_stream));
#endif
    }

    void wait_h2d_event(uint32_t slot) {
        if (!h2d_pending[slot]) {
            inflight_h2d_slabs[slot] = 0u;
            return;
        }
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventSynchronize(h2d_done[slot]));
#else
        VRAMX_CHECK_RT(cudaEventSynchronize(h2d_done[slot]));
#endif
        h2d_pending[slot] = false;
        inflight_h2d_slabs[slot] = 0u;
    }

    void wait_d2h_event(uint32_t slot) {
        if (!d2h_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventSynchronize(d2h_done[slot]));
#else
        VRAMX_CHECK_RT(cudaEventSynchronize(d2h_done[slot]));
#endif
        d2h_pending[slot] = false;
    }

    void wait_compute_event(uint32_t slot) {
        if (!compute_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventSynchronize(compute_done[slot]));
#else
        VRAMX_CHECK_RT(cudaEventSynchronize(compute_done[slot]));
#endif
        compute_pending[slot] = false;
    }

    void compute_wait_on_h2d_event(uint32_t slot) {
        if (!h2d_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamWaitEvent(compute_stream, h2d_done[slot], 0u));
#else
        VRAMX_CHECK_RT(cudaStreamWaitEvent(compute_stream, h2d_done[slot], 0u));
#endif
    }

    void h2d_wait_on_d2h_event(uint32_t slot) {
        if (!d2h_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamWaitEvent(h2d_stream, d2h_done[slot], 0u));
#else
        VRAMX_CHECK_RT(cudaStreamWaitEvent(h2d_stream, d2h_done[slot], 0u));
#endif
    }

    void d2h_wait_on_compute_event(uint32_t slot) {
        if (!compute_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamWaitEvent(d2h_stream, compute_done[slot], 0u));
#else
        VRAMX_CHECK_RT(cudaStreamWaitEvent(d2h_stream, compute_done[slot], 0u));
#endif
    }

    HostPageState& get_page_state(uint32_t vpage_id) {
        uint32_t dir_idx = vpage_id >> kPageChunkShift;
        assert(dir_idx < page_dir.size());
        if (!page_dir[dir_idx]) {
            page_dir[dir_idx] = std::make_unique<HostPageChunk>();
        }
        return page_dir[dir_idx]->pages[vpage_id & kPageChunkMask];
    }

    const HostPageState* find_page_state(uint32_t vpage_id) const {
        uint32_t dir_idx = vpage_id >> kPageChunkShift;
        if (dir_idx >= page_dir.size() || !page_dir[dir_idx]) return nullptr;
        return &page_dir[dir_idx]->pages[vpage_id & kPageChunkMask];
    }

    void touch_clockpro(uint32_t vpage_id, HostPageState& hs, uint32_t batch_id, bool is_dirty_write) {
        hs.last_touch_seq = ++touch_seq;
        hs.clock_flags |= kClockFlagRef;
        if (hs.last_batch_id != batch_id) {
            hs.last_batch_id = batch_id;
            if (hs.access_freq < 255u) hs.access_freq++;
        }
        if (is_dirty_write && hs.dirty_flushes < 255u) {
            hs.dirty_flushes++;
        }
        if (!(hs.clock_flags & kClockFlagInClock)) {
            hs.clock_flags |= kClockFlagInClock;
            hs.clock_flags &= ~(kClockFlagInGhost | kClockFlagEvicting);
            clock_ring.push_back(vpage_id);
            if (hs.clock_flags & kClockFlagHot) {
                hot_in_clock_count++;
            }
        }
    }

    void record_ghost_eviction(uint32_t vpage_id, HostPageState& hs) {
        hs.evict_epoch = current_epoch;
        hs.clock_flags &= ~(kClockFlagInClock | kClockFlagRef | kClockFlagHot | kClockFlagEvicting);
        hs.clock_flags |= kClockFlagInGhost;
        ghost_ring.emplace_back(vpage_id, current_epoch);
        while (ghost_ring.size() > max_ghost_entries) {
            auto old = ghost_ring.front();
            ghost_ring.pop_front();
            HostPageState* ohs = nullptr;
            uint32_t d_idx = old.first >> kPageChunkShift;
            if (d_idx < page_dir.size() && page_dir[d_idx]) {
                ohs = &page_dir[d_idx]->pages[old.first & kPageChunkMask];
            }
            if (ohs != nullptr && (ohs->clock_flags & kClockFlagInGhost) &&
                ohs->evict_epoch == old.second) {
                ohs->clock_flags &= ~kClockFlagInGhost;
            }
        }
    }

    void on_host_prefetch_refault(HostPageState& hs) {
        stats.eviction_re_faults++;
        if (hs.clock_flags & kClockFlagInGhost) {
            hs.clock_flags &= ~kClockFlagInGhost;
            if (!(hs.clock_flags & kClockFlagHot)) {
                hs.clock_flags |= kClockFlagHot;
                stats.clockpro_hot_promotions++;
                if (target_hot_pages < max_hot_pages_cap) {
                    target_hot_pages = std::min(max_hot_pages_cap, target_hot_pages + 32u);
                }
            }
        }
        hs.clock_flags |= kClockFlagRef;
    }

    ExtentHint effective_extent_hint_for_buffer(const BufferDesc& bd) const {
        if (bd.extent_hint != ExtentHint::AUTO) {
            return bd.extent_hint;
        }
        if (bd.total_spans_submitted >= 16ull &&
            bd.small_spans_submitted * 2ull > bd.total_spans_submitted) {
            return ExtentHint::PAGE_4KB;
        }
        if (bd.num_pages >= 65536u) {
            return ExtentHint::EXTENT_256KB;
        }
        if (bd.num_pages >= 16384u) {
            return ExtentHint::EXTENT_64KB;
        }
        return ExtentHint::PAGE_4KB;
    }

    uint32_t extent_pages_for_buffer(const BufferDesc& bd) const {
        ExtentHint eh = effective_extent_hint_for_buffer(bd);
        if (eh == ExtentHint::EXTENT_256KB) return 64u;
        if (eh == ExtentHint::EXTENT_64KB) return 16u;
        return 1u;
    }

    void query_vram_info(size_t& free_b, size_t& total_b) {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemGetInfo(&free_b, &total_b));
#else
        VRAMX_CHECK_RT(cudaMemGetInfo(&free_b, &total_b));
#endif
    }

    BufferDesc* find_buffer_for_vpage(uint32_t vp) {
        if (buffers.empty()) return nullptr;
        size_t lo = 0u;
        size_t hi = buffers.size();
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (buffers[mid].base_vpage <= vp) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo == 0u) return nullptr;
        BufferDesc& bd = buffers[lo - 1u];
        if (vp >= bd.base_vpage && vp < bd.base_vpage + bd.num_pages) {
            return &bd;
        }
        return nullptr;
    }

    BufferDesc* find_buffer_for_vpage_cached(uint32_t vp, BufferDesc*& cached) {
        if (cached != nullptr &&
            vp >= cached->base_vpage &&
            vp < cached->base_vpage + cached->num_pages) {
            return cached;
        }
        cached = find_buffer_for_vpage(vp);
        return cached;
    }

    CompressionHint effective_hint_for_buffer(const BufferDesc& bd) const {
        if (bd.hint == CompressionHint::FORCE_COMPRESSED) {
            return CompressionHint::FORCE_COMPRESSED;
        }
        if (bd.hint == CompressionHint::UNCOMPRESSED || bd.auto_uncompressed) {
            return CompressionHint::UNCOMPRESSED;
        }
        return CompressionHint::AUTO;
    }

    void record_flush_hint_feedback(uint32_t vp, const FlushResult& fr, BufferDesc*& cached) {
        if (fr.residency != RES_VRAM_COMPRESSED) return;
        BufferDesc* bd = find_buffer_for_vpage_cached(vp, cached);
        if (bd == nullptr || bd->probe_done ||
            bd->hint != CompressionHint::AUTO || bd->auto_uncompressed) {
            return;
        }
        bd->flush_eval_count++;
        if (fr.codec == CODEC_RAW_4KB) {
            bd->flush_raw_count++;
        }
        if (bd->flush_eval_count >= 256u) {
            if (bd->flush_raw_count * 10u >= bd->flush_eval_count * 9u) {
                bd->auto_uncompressed = true;
            }
            bd->probe_done = true;
        }
    }

    uint32_t query_free_superslabs_now() {
        if (!virtual_pools_initialized) return 0u;
        memset_zero_async(d_unbound_tmp, sizeof(uint32_t), STREAM_D2H);
        uint32_t max_leaf = (d_alloc.num_superslabs + 63u) >> 6;
        uint32_t blocks = std::max(1u, (max_leaf + 255u) / 256u);
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_alloc.unbound, &d_alloc.num_superslabs, &d_unbound_tmp};
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_count_unbound, blocks, 1, 1, 256, 1, 1, 0, d2h_stream, args, nullptr));
#else
        vramx_count_unbound_kernel<<<blocks, 256u, 0, d2h_stream>>>(
            d_alloc.unbound, d_alloc.num_superslabs, d_unbound_tmp);
#endif
        uint32_t h_cnt = 0u;
        d2h_async(&h_cnt, d_unbound_tmp, sizeof(uint32_t), STREAM_D2H);
        sync_d2h();
        return h_cnt;
    }

    void reclaim_queue_pair_on_stream(
            DeferredFreeQueue*& src_q,
            DeferredFreeEntry*& src_ent,
            DeferredFreeQueue*& dst_q,
            DeferredFreeEntry*& dst_ent,
            uint32_t* rec_tmp,
            uint32_t up_to_epoch,
            StreamKind sk,
            int wait_compute_slot) {
        if (src_q == nullptr || dst_q == nullptr || rec_tmp == nullptr) return;
        if (sk == STREAM_D2H) {
            sync_d2h();
        } else if (sk == STREAM_H2D) {
            sync_h2d();
        } else if (wait_compute_slot >= 0) {
            wait_compute_event(static_cast<uint32_t>(wait_compute_slot));
        } else {
            for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
                if (compute_pending[s]) wait_compute_event(s);
            }
            sync_compute();
        }

        DeferredFreeQueue h_src{};
        d2h_async(&h_src, src_q, sizeof(DeferredFreeQueue), sk);
        if (sk == STREAM_D2H) sync_d2h();
        else if (sk == STREAM_H2D) sync_h2d();
        else sync_compute();

        if (h_src.overflow_errors > 0u) {
            stats.deferred_overflow_errors += h_src.overflow_errors;
        }
        if (h_src.count == 0u) return;

        DeferredFreeQueue h_dst{dst_ent, cfg.deferred_queue_capacity, 0u, 0u};
        h2d_async(dst_q, &h_dst, sizeof(DeferredFreeQueue), sk);
        memset_zero_async(rec_tmp, sizeof(uint32_t), sk);

        uint32_t blocks = (h_src.count + 255u) / 256u;
        if (blocks == 0u) blocks = 1u;
#ifdef VRAMX_USE_NVRTC
        CUstream target_stream = pick_stream(sk);
        void* args[] = {&d_alloc, &src_q, &dst_q, &up_to_epoch, &rec_tmp};
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_reclaim, blocks, 1, 1, 256, 1, 1, 0, target_stream, args, nullptr));
#else
        cudaStream_t target_stream = pick_stream(sk);
        vramx_reclaim_epoch_kernel<<<blocks, 256u, 0, target_stream>>>(
            d_alloc, src_q, dst_q, up_to_epoch, rec_tmp);
#endif
        uint32_t h_rec = 0u;
        d2h_async(&h_rec, rec_tmp, sizeof(uint32_t), sk);
        h_src.count = 0u;
        h_src.overflow_errors = 0u;
        h2d_async(src_q, &h_src, sizeof(DeferredFreeQueue), sk);
        if (sk == STREAM_D2H) sync_d2h();
        else if (sk == STREAM_H2D) sync_h2d();
        else sync_compute();

        stats.reclaimed_slabs += h_rec;
        std::swap(src_q, dst_q);
        std::swap(src_ent, dst_ent);
    }

    void reclaim_deferred_epoch(uint32_t up_to_epoch, int wait_compute_slot = -1) {
        uint32_t dst = active_df_idx ^ 1u;
        reclaim_queue_pair_on_stream(
            d_df_queues[active_df_idx], d_df_entries[active_df_idx],
            d_df_queues[dst], d_df_entries[dst],
            d_reclaimed_tmp, up_to_epoch, STREAM_COMPUTE, wait_compute_slot);
        if (up_to_epoch >= current_epoch) {
            pending_compute_df_est = 0ull;
        } else if (pending_compute_df_est > 0ull) {
            pending_compute_df_est /= 2ull;
        }
    }

    DeferredFreeQueue* d_evict_spill_queue = nullptr;
    DeferredFreeEntry* d_evict_spill_entries = nullptr;

    void reclaim_evict_slot_on_d2h(uint32_t slot, uint32_t up_to_epoch) {
        if (d_evict_df_queues[slot] == nullptr || d_evict_spill_queue == nullptr) return;
        reclaim_queue_pair_on_stream(
            d_evict_df_queues[slot], d_evict_df_entries[slot],
            d_evict_spill_queue, d_evict_spill_entries,
            d_evict_reclaimed_tmp[slot], up_to_epoch, STREAM_D2H, -1);
    }

    void reclaim_all_evict_deferred(uint32_t up_to_epoch) {
        for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
            reclaim_evict_slot_on_d2h(s, up_to_epoch);
        }
    }

    // Cost-weighted Clock-Pro candidate collector: preserves hot promoted pages & active window pins
    // while prioritizing evicting clean, cold, low-frequency, well-compressed pages/extents.
    void select_clockpro_eviction_candidates(
            uint32_t max_cands,
            uint32_t max_bytes,
            std::vector<uint32_t>& out_cands,
            uint32_t& out_planned_bytes) {
        out_cands.clear();
        out_planned_bytes = 0u;
        if (clock_ring.empty() || max_cands == 0u || max_bytes == 0u) return;

        struct ColdCand {
            uint64_t score;
            uint32_t vp;
            uint16_t bursts;
        };

        std::vector<ColdCand> pool;
        std::vector<uint32_t> deferred_keep;
        uint32_t desired_pool = std::min<uint32_t>(
            static_cast<uint32_t>(clock_ring.size()),
            max_cands * 2u + 512u);

        for (int pass = 0; pass < 3 && pool.size() < max_cands && !clock_ring.empty(); ++pass) {
            size_t scan_limit = clock_ring.size();
            for (size_t s = 0; s < scan_limit; ++s) {
                uint32_t vp = clock_ring.front();
                clock_ring.pop_front();
                HostPageState& hs = get_page_state(vp);
                if (hs.residency != RES_VRAM_COMPRESSED || (hs.clock_flags & kClockFlagEvicting)) {
                    if (hs.clock_flags & kClockFlagHot) {
                        if (hot_in_clock_count > 0u) hot_in_clock_count--;
                    }
                    hs.clock_flags &= ~(kClockFlagInClock | kClockFlagHot);
                    continue;
                }
                if (hs.pinned_window > 0u) {
                    deferred_keep.push_back(vp);
                    continue;
                }

                bool is_hot = (hs.clock_flags & kClockFlagHot) != 0u;
                bool has_ref = (hs.clock_flags & kClockFlagRef) != 0u;
                if (is_hot) {
                    if (pass < 2 && hot_in_clock_count <= target_hot_pages) {
                        deferred_keep.push_back(vp);
                        continue;
                    }
                    if (has_ref && pass < 2) {
                        hs.clock_flags &= ~kClockFlagRef;
                        deferred_keep.push_back(vp);
                        continue;
                    }
                    if (hot_in_clock_count > target_hot_pages && !has_ref && pass < 2) {
                        // Demote unreferenced excess hot page to cold with a second chance
                        hs.clock_flags &= ~kClockFlagHot;
                        if (hot_in_clock_count > 0u) hot_in_clock_count--;
                        deferred_keep.push_back(vp);
                        continue;
                    }
                    if (pass < 2) {
                        deferred_keep.push_back(vp);
                        continue;
                    }
                } else if (has_ref && pass == 0) {
                    hs.clock_flags &= ~kClockFlagRef;
                    deferred_keep.push_back(vp);
                    continue;
                }

                uint64_t hot_tier = (hs.clock_flags & kClockFlagHot) ? 1ull : 0ull;
                uint64_t dirty_tier = static_cast<uint64_t>(hs.dirty_flushes);
                uint64_t freq_tier = static_cast<uint64_t>(hs.access_freq);
                uint64_t burst_tier = static_cast<uint64_t>(hs.quantized_bursts);
                uint64_t score = (hot_tier << 56) | (dirty_tier << 48) | (freq_tier << 40) |
                                 (burst_tier << 28) |
                                 (static_cast<uint64_t>(hs.last_touch_seq) & 0x0FFFFFFFull);
                pool.push_back(ColdCand{score, vp, hs.quantized_bursts});
                if (pool.size() >= desired_pool && pass == 0) break;
            }
            for (uint32_t kvp : deferred_keep) {
                clock_ring.push_back(kvp);
            }
            deferred_keep.clear();
        }

        if (pool.empty()) return;

        std::sort(pool.begin(), pool.end(), [](const ColdCand& a, const ColdCand& b) {
            if (a.score != b.score) return a.score < b.score;
            return a.vp < b.vp;
        });

        out_cands.reserve(std::min<size_t>(pool.size(), max_cands));
        size_t i = 0;
        for (; i < pool.size() && out_cands.size() < max_cands; ++i) {
            uint32_t bytes = static_cast<uint32_t>(pool[i].bursts) * VRAMX_BURST_BYTES;
            if (bytes == 0u) bytes = VRAMX_PAGE_BYTES;
            if (out_planned_bytes + bytes > max_bytes) {
                if (!out_cands.empty()) break;
                continue;
            }
            uint32_t vp = pool[i].vp;
            HostPageState& hs = get_page_state(vp);
            hs.clock_flags &= ~kClockFlagInClock;
            if (hs.clock_flags & kClockFlagHot) {
                hs.clock_flags &= ~kClockFlagHot;
                if (hot_in_clock_count > 0u) hot_in_clock_count--;
            }
            hs.clock_flags |= kClockFlagEvicting;
            out_cands.push_back(vp);
            out_planned_bytes += bytes;
        }

        // Return unselected cold candidates cleanly into clock_ring
        for (size_t j = 0; j < pool.size(); ++j) {
            if (j < i && (get_page_state(pool[j].vp).clock_flags & kClockFlagEvicting)) continue;
            clock_ring.push_back(pool[j].vp);
        }
    }

    VramxStatus spill_cold_host_to_disk(uint64_t target_freed_bytes) {
        if (!disk_pool.is_open() || host_backed_count == 0u) return VramxStatus::OK;

        const uint64_t goal = std::max<uint64_t>(4ULL << 20, target_freed_bytes);
        uint64_t freed_so_far = 0ull;

        while (freed_so_far < goal && host_backed_count > 0u) {
            constexpr uint64_t kMaxBatchBytes = 8ULL << 20;
            uint64_t batch_limit = std::min<uint64_t>(kMaxBatchBytes, std::max<uint64_t>(4ULL << 20, goal - freed_so_far));

            struct DiskStageEntry {
                uint32_t vp;
                uint64_t old_host_slab;
                uint16_t bursts;
                uint8_t codec;
                uint32_t bytes;
                uint64_t new_disk_slab;
            };
            std::vector<DiskStageEntry> selected;
            std::vector<uint32_t> skipped_requeue;
            uint64_t batch_bytes = 0ull;
            uint32_t batch_bursts = 0u;

            size_t scan_budget = host_evict_fifo.size();
            while (scan_budget > 0u && !host_evict_fifo.empty() && batch_bytes < batch_limit) {
                scan_budget--;
                uint32_t vp = host_evict_fifo.front();
                host_evict_fifo.pop_front();
                HostPageState& hs = get_page_state(vp);
                hs.clock_flags &= ~kClockFlagInHostQueue;

                if (hs.residency != RES_HOST_BACKED || hs.quantized_bursts == 0u) {
                    continue;
                }
                if (hs.pinned_window > 0u || (hs.clock_flags & (kClockFlagEvicting | kClockFlagInFlight))) {
                    skipped_requeue.push_back(vp);
                    continue;
                }

                uint32_t pbytes = static_cast<uint32_t>(hs.quantized_bursts) * VRAMX_BURST_BYTES;
                if (!selected.empty() && batch_bytes + pbytes > kMaxBatchBytes) {
                    push_host_evict_queue(vp, hs);
                    break;
                }
                selected.push_back(DiskStageEntry{
                    vp, hs.host_slab_idx_32B, hs.quantized_bursts, hs.codec, pbytes, 0ull
                });
                batch_bytes += pbytes;
                batch_bursts += hs.quantized_bursts;
            }

            for (uint32_t svp : skipped_requeue) {
                HostPageState& hs = get_page_state(svp);
                if (hs.residency == RES_HOST_BACKED) push_host_evict_queue(svp, hs);
            }
            if (selected.empty()) break;

            if (should_fail_disk()) {
                for (const DiskStageEntry& se : selected) {
                    push_host_evict_queue(se.vp, get_page_state(se.vp));
                }
                stats.pte_rollbacks += selected.size();
                stats.last_status = VramxStatus::ERR_DISK_IO;
                return VramxStatus::ERR_DISK_IO;
            }

            // Try single contiguous bump run first for 1 sequential syscall; else free-list slabs.
            uint64_t run_start = disk_pool.alloc_contiguous_run(batch_bursts);
            bool used_contig = (run_start != UINT64_MAX);
            bool io_ok = false;

            if (used_contig) {
                if (h_disk_write_staging.size() < batch_bytes) {
                    h_disk_write_staging.resize(batch_bytes);
                }
                uint32_t cur_burst_off = 0u;
                for (DiskStageEntry& se : selected) {
                    se.new_disk_slab = run_start + cur_burst_off;
                    std::memcpy(
                        h_disk_write_staging.data() + (static_cast<size_t>(cur_burst_off) << VRAMX_BURST_SHIFT),
                        host_pool.ptr_from_idx(se.old_host_slab),
                        se.bytes);
                    cur_burst_off += se.bursts;
                }
                std::vector<DiskIoOp> wops{
                    DiskIoOp{run_start << VRAMX_BURST_SHIFT, h_disk_write_staging.data(), static_cast<uint32_t>(batch_bytes)}
                };
                io_ok = disk_pool.write_batch(std::move(wops), stats.disk_write_bytes, stats.disk_write_ops);
            } else {
                std::vector<DiskIoOp> wops;
                wops.reserve(selected.size());
                bool alloc_ok = true;
                for (size_t idx = 0u; idx < selected.size(); ++idx) {
                    uint64_t ds = disk_pool.alloc_disk_slab(selected[idx].bursts);
                    if (ds == UINT64_MAX) {
                        for (size_t k = 0u; k < idx; ++k) {
                            disk_pool.free_disk_slab(selected[k].new_disk_slab, selected[k].bursts);
                        }
                        alloc_ok = false;
                        break;
                    }
                    selected[idx].new_disk_slab = ds;
                    wops.push_back(DiskIoOp{
                        ds << VRAMX_BURST_SHIFT,
                        host_pool.ptr_from_idx(selected[idx].old_host_slab),
                        selected[idx].bytes
                    });
                }
                if (alloc_ok) {
                    io_ok = disk_pool.write_batch(std::move(wops), stats.disk_write_bytes, stats.disk_write_ops);
                }
            }

            if (!io_ok) {
                if (used_contig) {
                    for (const DiskStageEntry& se : selected) {
                        disk_pool.free_disk_slab(se.new_disk_slab, se.bursts);
                    }
                } else if (selected[0].new_disk_slab != 0ull) {
                    for (const DiskStageEntry& se : selected) {
                        if (se.new_disk_slab != UINT64_MAX) {
                            disk_pool.free_disk_slab(se.new_disk_slab, se.bursts);
                        }
                    }
                }
                for (const DiskStageEntry& se : selected) {
                    push_host_evict_queue(se.vp, get_page_state(se.vp));
                }
                stats.pte_rollbacks += selected.size();
                stats.last_status = VramxStatus::ERR_DISK_IO;
                return VramxStatus::ERR_DISK_IO;
            }

            // Ensure prior d2h_stream commits finished before flipping device PTEs to RES_DISK_BACKED
            sync_d2h();
            std::vector<PteRestoreOp> pte_ops;
            pte_ops.reserve(selected.size());
            for (const DiskStageEntry& se : selected) {
                HostPageState& hs = get_page_state(se.vp);
                host_pool.free_host_slab(se.old_host_slab, se.bursts);
                hs.host_slab_idx_32B = 0ull;
                hs.disk_slab_idx_32B = se.new_disk_slab;
                hs.residency = RES_DISK_BACKED;
                if (host_backed_count > 0u) host_backed_count--;
                disk_backed_count++;
                pte_ops.push_back(PteRestoreOp{
                    se.vp,
                    VramxPTE::make_disk_backed(
                        se.new_disk_slab, se.bursts, static_cast<VramxCodec>(se.codec), false)
                });
            }
            stats.peak_disk_used_bytes = std::max(stats.peak_disk_used_bytes, disk_pool.peak_used_bytes());
            launch_restore_ptes(pte_ops, current_epoch);
            freed_so_far += batch_bytes;
        }
        return VramxStatus::OK;
    }

    VramxStatus prefetch_disk_pages_to_host(const std::vector<uint32_t>& disk_vpages) {
        if (disk_vpages.empty()) return VramxStatus::OK;
        if (!disk_pool.is_open()) return VramxStatus::ERR_DISK_IO;

        uint64_t needed_host_bytes = 0ull;
        for (uint32_t vp : disk_vpages) {
            const HostPageState* hs = find_page_state(vp);
            if (hs != nullptr && hs->residency == RES_DISK_BACKED) {
                needed_host_bytes += static_cast<uint64_t>(hs->quantized_bursts) * VRAMX_BURST_BYTES;
            }
        }
        if (needed_host_bytes == 0ull) return VramxStatus::OK;

        if (host_pool.capacity_bytes() > 0ull &&
            (host_pool.used_bytes() + needed_host_bytes) * 100ull >= host_pool.capacity_bytes() * 85ull) {
            VramxStatus sp = spill_cold_host_to_disk(
                std::max<uint64_t>(4ULL << 20, needed_host_bytes + host_pool.capacity_bytes() / 10ull));
            if (sp == VramxStatus::ERR_DISK_IO) {
                stats.pte_rollbacks += disk_vpages.size();
                stats.last_status = sp;
                return sp;
            }
        }

        if (should_fail_disk()) {
            stats.pte_rollbacks += disk_vpages.size();
            stats.last_status = VramxStatus::ERR_DISK_IO;
            return VramxStatus::ERR_DISK_IO;
        }

        struct StagedDiskRead {
            uint32_t vp;
            uint64_t h_slab;
            uint64_t d_slab;
            uint16_t bursts;
            uint8_t codec;
        };
        std::vector<StagedDiskRead> staged;
        std::vector<DiskIoOp> rops;
        staged.reserve(disk_vpages.size());
        rops.reserve(disk_vpages.size());

        for (uint32_t vp : disk_vpages) {
            const HostPageState* hs = find_page_state(vp);
            if (hs == nullptr || hs->residency != RES_DISK_BACKED || hs->quantized_bursts == 0u) continue;
            uint64_t h_slab = alloc_host_slab_checked(hs->quantized_bursts);
            while (h_slab == UINT64_MAX && host_backed_count > 0u) {
                uint64_t prev_used = host_pool.used_bytes();
                VramxStatus sp = spill_cold_host_to_disk(std::max<uint64_t>(8ULL << 20, needed_host_bytes));
                if (sp == VramxStatus::ERR_DISK_IO) {
                    for (const StagedDiskRead& sr : staged) host_pool.free_host_slab(sr.h_slab, sr.bursts);
                    stats.pte_rollbacks += disk_vpages.size();
                    stats.last_status = sp;
                    return sp;
                }
                h_slab = alloc_host_slab_checked(hs->quantized_bursts);
                if (host_pool.used_bytes() >= prev_used) break;
            }
            if (h_slab == UINT64_MAX) {
                for (const StagedDiskRead& sr : staged) host_pool.free_host_slab(sr.h_slab, sr.bursts);
                stats.pte_rollbacks += disk_vpages.size();
                stats.last_status = VramxStatus::ERR_OOM_HOST;
                return VramxStatus::ERR_OOM_HOST;
            }
            uint32_t len = static_cast<uint32_t>(hs->quantized_bursts) * VRAMX_BURST_BYTES;
            staged.push_back(StagedDiskRead{
                vp, h_slab, hs->disk_slab_idx_32B, hs->quantized_bursts, hs->codec
            });
            rops.push_back(DiskIoOp{hs->disk_slab_idx_32B << VRAMX_BURST_SHIFT, host_pool.ptr_from_idx(h_slab), len});
        }

        if (!disk_pool.read_coalesced_scatter(std::move(rops), stats.disk_read_bytes, stats.disk_read_ops)) {
            for (const StagedDiskRead& sr : staged) {
                host_pool.free_host_slab(sr.h_slab, sr.bursts);
            }
            stats.pte_rollbacks += staged.size();
            stats.last_status = VramxStatus::ERR_DISK_IO;
            return VramxStatus::ERR_DISK_IO;
        }

        for (const StagedDiskRead& sr : staged) {
            HostPageState& hs = get_page_state(sr.vp);
            disk_pool.free_disk_slab(sr.d_slab, sr.bursts);
            if (disk_backed_count > 0u) disk_backed_count--;
            hs.disk_slab_idx_32B = 0ull;
            hs.host_slab_idx_32B = sr.h_slab;
            hs.residency = RES_HOST_BACKED;
            host_backed_count++;
            push_host_evict_queue(sr.vp, hs);
        }
        return VramxStatus::OK;
    }

    uint32_t finish_evict_slot(uint32_t slot) {
        PendingEvictBatch& pb = pending_evicts[slot];
        if (!pb.active) return 0u;
        wait_d2h_event(slot);

        auto rollback_evict_candidates = [&](VramxStatus st) -> uint32_t {
            for (uint32_t vp : pb.cand_vpages) {
                HostPageState& hs = get_page_state(vp);
                hs.clock_flags &= ~kClockFlagEvicting;
                if (hs.residency == RES_VRAM_COMPRESSED && !(hs.clock_flags & kClockFlagInClock)) {
                    hs.clock_flags |= kClockFlagInClock;
                    clock_ring.push_back(vp);
                }
            }
            stats.pte_rollbacks += pb.cand_vpages.size();
            stats.last_status = st;
            pb.status = st;
            pb.active = false;
            pb.cand_vpages.clear();
            return 0u;
        };

        uint32_t n_cands = pb.n_cands;
        uint32_t h_used_bytes = *h_evict_used_bytes[slot];
        uint32_t bulk_bytes = std::min(h_used_bytes, effective_evict_staging_bytes);
        if (bulk_bytes > pb.planned_bytes) {
            if (should_fail_dma()) {
                return rollback_evict_candidates(VramxStatus::ERR_DMA_FAILED);
            }
            // Direct Zone 2 page exceeded estimated burst size: top-up D2H tail safely
            d2h_async(
                h_evict_staging[slot] + pb.planned_bytes,
                d_evict_staging[slot] + pb.planned_bytes,
                bulk_bytes - pb.planned_bytes,
                STREAM_D2H);
            sync_d2h();
        }

        struct StagedEvictCommit {
            uint32_t vp;
            uint64_t h_slab;
            uint16_t bursts;
            uint8_t codec;
            uint32_t copy_bytes;
            uint32_t staging_off;
        };
        std::vector<StagedEvictCommit> staged_commits;
        staged_commits.reserve(n_cands);
        std::vector<uint32_t> zero_vpages;
        std::vector<uint32_t> overflow_requeue;

        // Pre-compute needed HostSlabPool bytes and proactively spill >85% cold host slabs to NVMe
        if (disk_pool.is_open() && host_pool.capacity_bytes() > 0ull) {
            uint64_t planned_host_bytes = 0ull;
            for (uint32_t i = 0u; i < n_cands; ++i) {
                const EvictMeta& em = h_evict_meta[slot][i];
                if (em.quantized_bursts > 0u &&
                    em.staging_byte_offset + em.quantized_bursts * VRAMX_BURST_BYTES <= bulk_bytes) {
                    planned_host_bytes += static_cast<uint64_t>(em.quantized_bursts) * VRAMX_BURST_BYTES;
                }
            }
            if (planned_host_bytes > 0ull &&
                (host_pool.used_bytes() + planned_host_bytes) * 100ull >= host_pool.capacity_bytes() * 85ull) {
                VramxStatus sp = spill_cold_host_to_disk(
                    std::max<uint64_t>(4ULL << 20, planned_host_bytes + (host_pool.capacity_bytes() / 10ull)));
                if (sp == VramxStatus::ERR_DISK_IO) {
                    return rollback_evict_candidates(VramxStatus::ERR_DISK_IO);
                }
            }
        }

        // Phase 1 (Transactional): allocate all host slabs BEFORE mutating any HostPageState or GPU PTEs
        for (uint32_t i = 0u; i < n_cands; ++i) {
            const EvictMeta& em = h_evict_meta[slot][i];
            if (em.quantized_bursts == 0u) {
                if (em.staging_byte_offset == 0xFFFFFFFEu) {
                    zero_vpages.push_back(em.vpage_id);
                } else {
                    overflow_requeue.push_back(em.vpage_id);
                }
                continue;
            }
            if (em.staging_byte_offset + em.quantized_bursts * VRAMX_BURST_BYTES > bulk_bytes) {
                overflow_requeue.push_back(em.vpage_id);
                continue;
            }
            uint64_t h_slab = alloc_host_slab_checked(em.quantized_bursts);
            while (h_slab == UINT64_MAX && disk_pool.is_open() && host_backed_count > 0u) {
                uint64_t prev_used = host_pool.used_bytes();
                VramxStatus sp = spill_cold_host_to_disk(8ULL << 20);
                if (sp == VramxStatus::ERR_DISK_IO) {
                    for (const StagedEvictCommit& sc : staged_commits) {
                        host_pool.free_host_slab(sc.h_slab, sc.bursts);
                    }
                    return rollback_evict_candidates(VramxStatus::ERR_DISK_IO);
                }
                h_slab = alloc_host_slab_checked(em.quantized_bursts);
                if (host_pool.used_bytes() >= prev_used) break;
            }
            if (h_slab == UINT64_MAX) {
                // Roll back ALL host slabs claimed in this eviction batch so Zone 2 stays 100% resident
                for (const StagedEvictCommit& sc : staged_commits) {
                    host_pool.free_host_slab(sc.h_slab, sc.bursts);
                }
                if (inject_host_countdown < 0) {
                    stats.runtime_errors++;
                    std::fprintf(stderr, "[vramx] Pinned HostSlabPool exhausted (rolled back eviction batch)!\n");
                }
                return rollback_evict_candidates(VramxStatus::ERR_OOM_HOST);
            }
            staged_commits.push_back(StagedEvictCommit{
                em.vpage_id,
                h_slab,
                static_cast<uint16_t>(em.quantized_bursts),
                static_cast<uint8_t>(em.codec),
                em.quantized_bursts * VRAMX_BURST_BYTES,
                em.staging_byte_offset
            });
        }

        if (bulk_bytes > 0u) {
            stats.pcie_d2h_ops++;
            stats.pcie_d2h_bytes += bulk_bytes;
            stats.bulk_d2h_transfers++;
            stats.bulk_d2h_bytes += bulk_bytes;
        }

        // Phase 2: copy staged bytes to host pool, mutate HostPageState, and commit PTE swaps on d2h_stream
        for (uint32_t zp : zero_vpages) {
            HostPageState& hs = get_page_state(zp);
            hs.clock_flags &= ~kClockFlagEvicting;
            if (hs.residency == RES_VRAM_COMPRESSED) {
                hs.residency = RES_ZERO_ELIDED;
                hs.quantized_bursts = 0u;
            }
        }
        uint32_t n_commits = 0u;
        for (const StagedEvictCommit& sc : staged_commits) {
            HostPageState& hs = get_page_state(sc.vp);
            hs.clock_flags &= ~kClockFlagEvicting;
            std::memcpy(
                host_pool.ptr_from_idx(sc.h_slab),
                h_evict_staging[slot] + sc.staging_off,
                sc.copy_bytes);

            VramxPTE new_pte = VramxPTE::make_host_backed(
                sc.h_slab, sc.bursts, static_cast<VramxCodec>(sc.codec), false);
            h_evict_commit_ops[slot][n_commits++] = EvictCommitOp{sc.vp, new_pte};

            hs.residency = RES_HOST_BACKED;
            hs.codec = sc.codec;
            hs.quantized_bursts = sc.bursts;
            hs.host_slab_idx_32B = sc.h_slab;
            hs.disk_slab_idx_32B = 0ull;
            push_host_evict_queue(sc.vp, hs);
            record_ghost_eviction(sc.vp, hs);
            host_backed_count++;
        }

        for (uint32_t vp : overflow_requeue) {
            HostPageState& hs = get_page_state(vp);
            hs.clock_flags &= ~kClockFlagEvicting;
            if (hs.residency == RES_VRAM_COMPRESSED && !(hs.clock_flags & kClockFlagInClock)) {
                hs.clock_flags |= kClockFlagInClock;
                clock_ring.push_back(vp);
            }
        }

        if (n_commits > 0u) {
            h2d_async(
                d_evict_commit_ops[slot], h_evict_commit_ops[slot],
                n_commits * sizeof(EvictCommitOp), STREAM_D2H);
            uint32_t c_blocks = (n_commits + 255u) / 256u;
            DeferredFreeQueue* evict_dfq = d_evict_df_queues[slot];
#ifdef VRAMX_USE_NVRTC
            void* args_com[] = {
                &d_evict_commit_ops[slot], &n_commits, &d_pte_table,
                &evict_dfq, &pb.target_epoch
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_commit_evict, c_blocks, 1, 1, 256, 1, 1, 0, d2h_stream, args_com, nullptr));
#else
            vramx_commit_evicted_ptes_kernel<<<c_blocks, 256u, 0, d2h_stream>>>(
                d_evict_commit_ops[slot], n_commits, d_pte_table, evict_dfq, pb.target_epoch);
#endif
            stats.host_evictions += n_commits;
            reclaim_evict_slot_on_d2h(slot, current_epoch);
        }

        pb.status = VramxStatus::OK;
        pb.active = false;
        pb.cand_vpages.clear();
        return n_commits;
    }

    uint32_t settle_all_pending_evicts() {
        uint32_t tot = 0u;
        for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
            tot += finish_evict_slot(s);
        }
        return tot;
    }

    bool launch_evict_slot_async(uint32_t target_pages, uint32_t slot, int wait_compute_slot) {
        if (cfg.host_pool_bytes == 0ull || effective_evict_staging_bytes == 0u) return false;
        uint32_t max_cands = std::min(target_pages, cfg.max_staging_pages);
        if (max_cands == 0u) return false;

        if (pending_evicts[slot].active) {
            finish_evict_slot(slot);
        }

        std::vector<uint32_t> cand_vpages;
        uint32_t planned_bytes = 0u;
        select_clockpro_eviction_candidates(
            max_cands, effective_evict_staging_bytes, cand_vpages, planned_bytes);
        if (cand_vpages.empty() || planned_bytes == 0u) return false;

        if (should_fail_dma()) {
            for (uint32_t vp : cand_vpages) {
                HostPageState& hs = get_page_state(vp);
                hs.clock_flags &= ~kClockFlagEvicting;
                if (hs.residency == RES_VRAM_COMPRESSED && !(hs.clock_flags & kClockFlagInClock)) {
                    hs.clock_flags |= kClockFlagInClock;
                    clock_ring.push_back(vp);
                }
            }
            stats.pte_rollbacks += cand_vpages.size();
            stats.last_status = VramxStatus::ERR_DMA_FAILED;
            pending_evicts[slot].status = VramxStatus::ERR_DMA_FAILED;
            return false;
        }

        uint32_t n_cands = static_cast<uint32_t>(cand_vpages.size());
        std::memcpy(h_cand_vpages[slot], cand_vpages.data(), n_cands * sizeof(uint32_t));

        if (wait_compute_slot >= 0) {
            d2h_wait_on_compute_event(static_cast<uint32_t>(wait_compute_slot));
        }

        h2d_async(d_cand_vpages[slot], h_cand_vpages[slot], n_cands * sizeof(uint32_t), STREAM_D2H);
        memset_zero_async(d_evict_used_bytes[slot], sizeof(uint32_t), STREAM_D2H);

        uint32_t warps_per_blk = 4u;
        uint32_t blocks = (n_cands + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
        void* args_pack[] = {
            &d_cand_vpages[slot], &n_cands, &d_pte_table, &d_alloc.zone2_base,
            &d_evict_staging[slot], &effective_evict_staging_bytes,
            &d_evict_used_bytes[slot], &d_evict_meta[slot]
        };
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_evict_pack, blocks, 1, 1, 128, 1, 1, 0, d2h_stream, args_pack, nullptr));
#else
        vramx_evict_measure_and_pack_kernel<<<blocks, 128u, 0, d2h_stream>>>(
            d_cand_vpages[slot], n_cands, d_pte_table, d_alloc.zone2_base,
            d_evict_staging[slot], effective_evict_staging_bytes,
            d_evict_used_bytes[slot], d_evict_meta[slot]);
#endif

        d2h_async(h_evict_meta[slot], d_evict_meta[slot], n_cands * sizeof(EvictMeta), STREAM_D2H);
        d2h_async(h_evict_used_bytes[slot], d_evict_used_bytes[slot], sizeof(uint32_t), STREAM_D2H);
        d2h_async(h_evict_staging[slot], d_evict_staging[slot], planned_bytes, STREAM_D2H);

#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventRecord(d2h_done[slot], d2h_stream));
#else
        VRAMX_CHECK_RT(cudaEventRecord(d2h_done[slot], d2h_stream));
#endif
        d2h_pending[slot] = true;
        pending_evicts[slot].active = true;
        pending_evicts[slot].planned_bytes = planned_bytes;
        pending_evicts[slot].n_cands = n_cands;
        pending_evicts[slot].target_epoch = current_epoch;
        pending_evicts[slot].cand_vpages = std::move(cand_vpages);
        pending_evicts[slot].status = VramxStatus::OK;
        return true;
    }

    uint32_t evict_cold_batch(uint32_t target_pages, VramxStatus* out_status = nullptr) {
        uint32_t s = next_evict_slot;
        next_evict_slot = (next_evict_slot + 1u) % kPipelineDepth;
        pending_evicts[s].status = VramxStatus::OK;
        if (!launch_evict_slot_async(target_pages, s, -1)) {
            if (pending_evicts[s].status != VramxStatus::OK) {
                if (out_status != nullptr) *out_status = pending_evicts[s].status;
                pending_evicts[s].status = VramxStatus::OK;
                return 0u;
            }
            uint32_t res = finish_evict_slot(s);
            if (out_status != nullptr) *out_status = pending_evicts[s].status;
            pending_evicts[s].status = VramxStatus::OK;
            return res;
        }
        uint32_t res = finish_evict_slot(s);
        if (out_status != nullptr) *out_status = pending_evicts[s].status;
        pending_evicts[s].status = VramxStatus::OK;
        return res;
    }

    // Decoupled Zone 2 headroom maintenance: drains any async D2H evictions first,
    // operating on d2h_stream without unnecessarily stalling compute_stream.
    void ensure_zone2_headroom(uint32_t min_free_superslabs, int active_compute_slot = -1) {
        uint32_t pending_h2d = 0u;
        for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
            if (h2d_pending[s]) pending_h2d += inflight_h2d_slabs[s];
        }
        uint32_t target = std::max(min_free_superslabs + pending_h2d, cfg.zone2_low_superslab_watermark);
        if (target >= cfg.zone2_superslabs) {
            sync_h2d();
            target = std::max(min_free_superslabs, cfg.zone2_low_superslab_watermark);
            if (target >= cfg.zone2_superslabs) target = cfg.zone2_superslabs / 2u;
        }

        // First settle any already-launched async D2H eviction batch(es)
        if (settle_all_pending_evicts() > 0u) {
            uint32_t free_after_settle = query_free_superslabs_now();
            if (free_after_settle >= target) return;
        } else {
            reclaim_all_evict_deferred(current_epoch);
            uint32_t free_ss = query_free_superslabs_now();
            if (free_ss >= target) return;
        }

        if (active_compute_slot < 0) {
            reclaim_deferred_epoch(current_epoch, -1);
            uint32_t free_ss = query_free_superslabs_now();
            if (free_ss >= target) return;
        }

        for (int attempt = 0; attempt < 64; ++attempt) {
            VramxStatus ev_st = VramxStatus::OK;
            uint32_t evicted = evict_cold_batch(cfg.max_staging_pages, &ev_st);
            if (evicted > 0u) {
                uint32_t free_ss = query_free_superslabs_now();
                if (free_ss >= target) break;
                continue;
            }
            if (ev_st != VramxStatus::OK) break;
            if (active_compute_slot >= 0) {
                reclaim_deferred_epoch(current_epoch, active_compute_slot);
                active_compute_slot = -1;
                uint32_t free_ss = query_free_superslabs_now();
                if (free_ss >= target) break;
                continue;
            }
            break;
        }
    }

    // Execute batched Zone 1->Zone 2 flushes, coalescing sequential frames into 64/256 KB
    // FlushExtentOp runs alongside isolated 4 KB scalar FlushOp fallback, with transactional rollback.
    VramxStatus execute_flush_ops(
            std::vector<FlushOp>& ops,
            const std::vector<uint32_t>* flush_frames,
            uint8_t* src_stage_base,
            bool release_zone1_frames) {
        if (ops.empty()) return VramxStatus::OK;

        bool any_probe_pending = false;
        for (const BufferDesc& b : buffers) {
            if (!b.probe_done && b.hint == CompressionHint::AUTO && !b.auto_uncompressed) {
                any_probe_pending = true;
                break;
            }
        }

        uint32_t total_ops = static_cast<uint32_t>(ops.size());
        uint32_t worst_case_slabs = std::max(16u, (total_ops + 63u) / 64u + 16u);
        ensure_zone2_headroom(worst_case_slabs, -1);

        uint32_t cap = std::max(256u, flush_ops_cap);
        std::vector<FlushResult> h_results(total_ops);
        std::vector<uint32_t> chunk_res_idx;
        BufferDesc* cached_bd = nullptr;

        uint32_t off = 0u;
        while (off < total_ops) {
            bool probe_small = false;
            if (any_probe_pending && (total_ops - off > 256u)) {
                BufferDesc* bd0 = find_buffer_for_vpage_cached(ops[off].vpage_id, cached_bd);
                if (bd0 != nullptr && !bd0->probe_done && !bd0->probe_small_done &&
                    bd0->hint == CompressionHint::AUTO && !bd0->auto_uncompressed) {
                    probe_small = true;
                    bd0->probe_small_done = true;
                }
            }
            uint32_t chunk = std::min(probe_small ? 256u : cap, total_ops - off);
            if (off > 0u && total_ops > cap) {
                uint32_t chunk_slabs = std::max(16u, (chunk + 63u) / 64u + 16u);
                ensure_zone2_headroom(chunk_slabs, -1);
            }
            if (should_fail_dma()) {
                stats.pte_rollbacks += (total_ops - off);
                stats.last_status = VramxStatus::ERR_DMA_FAILED;
                return VramxStatus::ERR_DMA_FAILED;
            }

            if (any_probe_pending && off > 0u) {
                for (uint32_t k = 0u; k < chunk; ++k) {
                    BufferDesc* bd = find_buffer_for_vpage_cached(ops[off + k].vpage_id, cached_bd);
                    if (bd != nullptr) {
                        ops[off + k].hint = static_cast<uint32_t>(effective_hint_for_buffer(*bd));
                    }
                }
            }

            // Pack contiguous runs into FlushExtentOp (>=2 pages up to ExtentHint) vs scalar FlushOp
            uint32_t n_scalar = 0u;
            uint32_t n_ext = 0u;
            chunk_res_idx.resize(chunk);
            struct PendingExtRec {
                uint32_t start_k;
                uint32_t count;
            };
            std::vector<PendingExtRec> ext_recs;
            std::vector<uint32_t> scalar_k;

            uint32_t k = 0u;
            while (k < chunk) {
                BufferDesc* bd = find_buffer_for_vpage_cached(ops[off + k].vpage_id, cached_bd);
                uint32_t max_grain = (bd != nullptr) ? extent_pages_for_buffer(*bd) : 1u;
                uint32_t run = 1u;
                if (max_grain >= 2u) {
                    while (k + run < chunk && run < max_grain &&
                           ops[off + k + run].vpage_id == ops[off + k + run - 1u].vpage_id + 1u &&
                           ops[off + k + run].zone1_frame == ops[off + k + run - 1u].zone1_frame + 1u &&
                           ops[off + k + run].domain == ops[off + k].domain &&
                           ops[off + k + run].hint == ops[off + k].hint) {
                        BufferDesc* bd_n = find_buffer_for_vpage_cached(ops[off + k + run].vpage_id, cached_bd);
                        if (bd_n != bd) break;
                        run++;
                    }
                }
                if (run >= 2u) {
                    ext_recs.push_back(PendingExtRec{k, run});
                    n_ext++;
                } else {
                    scalar_k.push_back(k);
                    n_scalar++;
                }
                k += run;
            }

            for (uint32_t si = 0u; si < n_scalar; ++si) {
                uint32_t sk = scalar_k[si];
                h_flush_ops[si] = ops[off + sk];
                chunk_res_idx[sk] = si;
            }
            uint32_t res_cursor = n_scalar;
            for (uint32_t ei = 0u; ei < n_ext; ++ei) {
                const PendingExtRec& er = ext_recs[ei];
                const FlushOp& base_op = ops[off + er.start_k];
                h_flush_extents[ei] = FlushExtentOp{
                    PageExtent{base_op.vpage_id, er.count},
                    base_op.zone1_frame,
                    base_op.domain,
                    base_op.epoch,
                    base_op.hint,
                    res_cursor
                };
                for (uint32_t p = 0u; p < er.count; ++p) {
                    chunk_res_idx[er.start_k + p] = res_cursor + p;
                }
                res_cursor += er.count;
            }

            memset_zero_async(d_fail_tmp, sizeof(uint32_t), STREAM_COMPUTE);
            if (n_scalar > 0u) {
                h2d_async(d_flush_ops, h_flush_ops, n_scalar * sizeof(FlushOp), STREAM_COMPUTE);
                uint32_t warps_per_blk = 4u;
                uint32_t blocks = (n_scalar + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
                void* args[] = {
                    &d_alloc, &d_flush_ops, &n_scalar, &d_pte_table, &src_stage_base,
                    &d_flush_results, &d_df_queues[active_df_idx], &d_fail_tmp
                };
                VRAMX_CHECK_DRV(cuLaunchKernel(
                    fn_flush, blocks, 1, 1, 128, 1, 1, 0, compute_stream, args, nullptr));
#else
                vramx_flush_zone1_to_zone2_kernel<<<blocks, 128u, 0, compute_stream>>>(
                    d_alloc, d_flush_ops, n_scalar, d_pte_table, src_stage_base,
                    d_flush_results, d_df_queues[active_df_idx], d_fail_tmp);
#endif
            }
            if (n_ext > 0u) {
                h2d_async(d_flush_extents, h_flush_extents, n_ext * sizeof(FlushExtentOp), STREAM_COMPUTE);
#ifdef VRAMX_USE_NVRTC
                void* args_e[] = {
                    &d_alloc, &d_flush_extents, &n_ext, &d_pte_table, &src_stage_base,
                    &d_flush_results, &d_df_queues[active_df_idx], &d_fail_tmp
                };
                VRAMX_CHECK_DRV(cuLaunchKernel(
                    fn_flush_extent, n_ext, 1, 1, 256, 1, 1, 0, compute_stream, args_e, nullptr));
#else
                vramx_flush_extents_to_zone2_kernel<<<n_ext, 256u, 0, compute_stream>>>(
                    d_alloc, d_flush_extents, n_ext, d_pte_table, src_stage_base,
                    d_flush_results, d_df_queues[active_df_idx], d_fail_tmp);
#endif
            }

            uint32_t h_fail = 0u;
            d2h_async(&h_fail, d_fail_tmp, sizeof(uint32_t), STREAM_COMPUTE);
            d2h_async(h_flush_results, d_flush_results, chunk * sizeof(FlushResult), STREAM_COMPUTE);
            sync_compute();
            if (h_fail > 0u) {
                memset_zero(d_fail_tmp, sizeof(uint32_t));
                if (inject_zone2_countdown < 0) {
                    stats.runtime_errors += h_fail;
                }
                if (release_zone1_frames) {
                    // Transactional rollback: restore all provisionally-committed pages back to Zone 1
                    // and enqueue their provisional Zone 2 slabs for immediate reclamation.
                    std::vector<PteRestoreOp> rb_ops;
                    rb_ops.reserve(chunk);
                    for (uint32_t k_i = 0u; k_i < chunk; ++k_i) {
                        const FlushResult& fr = h_flush_results[chunk_res_idx[k_i]];
                        if (fr.alloc_failed == 0u) {
                            const FlushOp& op = ops[off + k_i];
                            rb_ops.push_back(PteRestoreOp{
                                op.vpage_id,
                                VramxPTE::make_zone1_active(op.zone1_frame, true, 0u, 0u, CODEC_RAW_4KB)
                            });
                        }
                    }
                    launch_restore_ptes(rb_ops, current_epoch);
                    stats.pte_rollbacks += rb_ops.size();
                }
                stats.last_status = VramxStatus::ERR_OOM_VRAM;
                return VramxStatus::ERR_OOM_VRAM;
            }

            for (uint32_t k_i = 0u; k_i < chunk; ++k_i) {
                uint32_t i = off + k_i;
                uint32_t vp = ops[i].vpage_id;
                const FlushResult& fr = h_flush_results[chunk_res_idx[k_i]];
                h_results[i] = fr;
                if (fr.alloc_failed != 0u) continue;

                HostPageState& hs = get_page_state(vp);
                hs.residency = static_cast<uint8_t>(fr.residency);
                hs.codec = static_cast<uint8_t>(fr.codec);
                hs.quantized_bursts = static_cast<uint16_t>(fr.bursts);
                hs.zone1_frame = UINT32_MAX;
                hs.clock_flags &= ~kClockFlagInFlight;
                if (fr.residency == RES_VRAM_COMPRESSED) {
                    touch_clockpro(vp, hs, cur_submit_batch_id, true);
                }
                if (any_probe_pending) {
                    record_flush_hint_feedback(vp, fr, cached_bd);
                }

                if (release_zone1_frames && flush_frames != nullptr) {
                    uint32_t f = (*flush_frames)[i];
                    zone1_meta[f].vpage_id = UINT32_MAX;
                    zone1_meta[f].pin_count = 0u;
                    zone1_meta[f].dirty = false;
                    free_zone1_frames.push_back(f);
                }
                stats.zone1_flushes++;
            }

            if (any_probe_pending) {
                any_probe_pending = false;
                for (const BufferDesc& b : buffers) {
                    if (!b.probe_done && b.hint == CompressionHint::AUTO && !b.auto_uncompressed) {
                        any_probe_pending = true;
                        break;
                    }
                }
            }

            off += chunk;
            if (off < total_ops) {
                reclaim_deferred_epoch(current_epoch);
            }
        }
        reclaim_deferred_epoch(current_epoch);
        if (release_zone1_frames && cfg.zone1_frames > 0u &&
            free_zone1_frames.size() == cfg.zone1_frames) {
            // Keep completely free stack strictly contiguous ascending for next extent checkout
            free_zone1_frames.clear();
            for (uint32_t f = cfg.zone1_frames; f > 0u; --f) {
                free_zone1_frames.push_back(f - 1u);
            }
        }
        return VramxStatus::OK;
    }

    VramxStatus flush_zone1_internal(bool unpinned_only) {
        if (!virtual_pools_initialized) return VramxStatus::OK;
        std::vector<FlushOp> ops;
        std::vector<uint32_t> flush_frames;
        ops.reserve(zone1_meta.size());
        flush_frames.reserve(zone1_meta.size());
        BufferDesc* cached_bd = nullptr;

        for (uint32_t f = 0u; f < cfg.zone1_frames; ++f) {
            const Zone1FrameMeta& fm = zone1_meta[f];
            if (fm.vpage_id == UINT32_MAX) continue;
            if (unpinned_only && fm.pin_count > 0u) continue;
            if (fm.pin_count > 0u) continue;

            const HostPageState& hs = get_page_state(fm.vpage_id);
            BufferDesc* bd = find_buffer_for_vpage_cached(fm.vpage_id, cached_bd);
            CompressionHint h = (bd != nullptr) ? effective_hint_for_buffer(*bd) : CompressionHint::AUTO;
            ops.push_back(FlushOp{
                fm.vpage_id, f, hs.domain, current_epoch, static_cast<uint32_t>(h)
            });
            flush_frames.push_back(f);
        }
        return execute_flush_ops(ops, &flush_frames, d_zone1_base, true);
    }

    void init_virtualized_pools() {
        if (virtual_pools_initialized) return;

        effective_evict_staging_bytes =
            (cfg.host_pool_bytes > 0ull && cfg.staging_bytes > 0u && cfg.max_staging_pages > 0u)
            ? ((cfg.evict_staging_bytes > 0u) ? cfg.evict_staging_bytes : cfg.staging_bytes)
            : 0u;

        if (cfg.enable_native_fast_path) {
            size_t cur_free = 0ull, cur_tot = 0ull;
            query_vram_info(cur_free, cur_tot);
            size_t margin = std::max<size_t>(cfg.native_headroom_margin_bytes, 256ULL << 20);
            size_t pte_bytes = static_cast<size_t>(cfg.max_virtual_pages) * sizeof(VramxPTE);
            size_t stage_bytes =
                static_cast<size_t>(cfg.staging_bytes) * kPipelineDepth +
                static_cast<size_t>(effective_evict_staging_bytes) * kPipelineDepth +
                (32ULL << 20);
            size_t z1_bytes = static_cast<size_t>(cfg.zone1_frames) * VRAMX_PAGE_BYTES;
            if (cfg.zone1_frames > 32768u && cur_free < margin + pte_bytes + z1_bytes + stage_bytes + (512ULL << 20)) {
                cfg.zone1_frames = 32768u;
                cfg.zone1_low_watermark = 8192u;
                z1_bytes = static_cast<size_t>(cfg.zone1_frames) * VRAMX_PAGE_BYTES;
            }
            size_t fixed_non_z2 = pte_bytes + z1_bytes + stage_bytes;
            if (cur_free > margin + fixed_non_z2) {
                size_t z2_avail = cur_free - margin - fixed_non_z2;
                uint32_t max_z2 = static_cast<uint32_t>(z2_avail / (VRAMX_SUPERSLAB_BYTES + 272ull));
                if (max_z2 < cfg.zone2_superslabs) {
                    cfg.zone2_superslabs = std::max(64u, max_z2);
                    cfg.zone2_low_superslab_watermark = std::max(8u, cfg.zone2_superslabs / 8u);
                }
            } else {
                cfg.zone2_superslabs = std::min(cfg.zone2_superslabs, 256u);
                cfg.zone2_low_superslab_watermark = std::max(8u, cfg.zone2_superslabs / 8u);
            }
        }

        d_pte_table = dev_alloc<VramxPTE>(cfg.max_virtual_pages);
        d_alloc.num_superslabs = cfg.zone2_superslabs;
        d_alloc.zone2_base = dev_alloc<uint8_t>(
            static_cast<size_t>(cfg.zone2_superslabs) * VRAMX_SUPERSLAB_BYTES);
        d_alloc.slabs = dev_alloc<SuperSlabDesc>(cfg.zone2_superslabs);
        d_alloc.class_avail = dev_alloc<GlobalSlabBitmap>(VRAMX_NUM_SIZE_CLASSES);
        d_alloc.unbound = dev_alloc<GlobalSlabBitmap>(1);
        d_alloc.class_bind_lock = dev_alloc<uint32_t>(
            VRAMX_NUM_SIZE_CLASSES * VRAMX_BIND_LOCK_STRIPES);
        d_alloc.stats = dev_alloc<AllocStats>(1);
        memset_zero(d_alloc.unbound, sizeof(GlobalSlabBitmap));

        d_zone1_base = dev_alloc<uint8_t>(
            static_cast<size_t>(cfg.zone1_frames) * VRAMX_PAGE_BYTES);

        for (int i = 0; i < 2; ++i) {
            d_df_entries[i] = dev_alloc<DeferredFreeEntry>(cfg.deferred_queue_capacity);
            d_df_queues[i] = dev_alloc<DeferredFreeQueue>(1);
            DeferredFreeQueue h_q{d_df_entries[i], cfg.deferred_queue_capacity, 0u, 0u};
            h2d_sync(d_df_queues[i], &h_q, sizeof(DeferredFreeQueue));
        }
        active_df_idx = 0u;
        d_reclaimed_tmp = dev_alloc<uint32_t>(1);
        d_unbound_tmp = dev_alloc<uint32_t>(1);
        d_fail_tmp = dev_alloc<uint32_t>(1);
        memset_zero(d_fail_tmp, sizeof(uint32_t));
        d_inject_alloc_countdown = dev_alloc<int32_t>(1);
        if (inject_zone2_countdown >= 0) {
            h2d_sync(d_inject_alloc_countdown, &inject_zone2_countdown, sizeof(int32_t));
            d_alloc.inject_fail_countdown = d_inject_alloc_countdown;
        } else {
            d_alloc.inject_fail_countdown = nullptr;
        }

        if (cfg.host_pool_bytes > 0ull && cfg.staging_bytes > 0u && cfg.max_staging_pages > 0u) {
            for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
                d_evict_df_entries[s] = dev_alloc<DeferredFreeEntry>(cfg.deferred_queue_capacity);
                d_evict_df_queues[s] = dev_alloc<DeferredFreeQueue>(1);
                DeferredFreeQueue h_q{d_evict_df_entries[s], cfg.deferred_queue_capacity, 0u, 0u};
                h2d_sync(d_evict_df_queues[s], &h_q, sizeof(DeferredFreeQueue));
                d_evict_reclaimed_tmp[s] = dev_alloc<uint32_t>(1);
            }
            d_evict_spill_entries = dev_alloc<DeferredFreeEntry>(cfg.deferred_queue_capacity);
            d_evict_spill_queue = dev_alloc<DeferredFreeQueue>(1);
            DeferredFreeQueue h_sq{d_evict_spill_entries, cfg.deferred_queue_capacity, 0u, 0u};
            h2d_sync(d_evict_spill_queue, &h_sq, sizeof(DeferredFreeQueue));
        }

        if (cfg.staging_bytes > 0u && cfg.max_staging_pages > 0u) {
            for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
                h_prefetch_staging[s] = static_cast<uint8_t*>(host_pinned_alloc(cfg.staging_bytes));
                d_prefetch_staging[s] = dev_alloc<uint8_t>(cfg.staging_bytes);
                h_prefetch_meta[s] = static_cast<PrefetchMeta*>(
                    host_pinned_alloc(cfg.max_staging_pages * sizeof(PrefetchMeta)));
                d_prefetch_meta[s] = dev_alloc<PrefetchMeta>(cfg.max_staging_pages);
                h_prefetch_fail[s] = static_cast<uint32_t*>(host_pinned_alloc(sizeof(uint32_t)));
                *h_prefetch_fail[s] = 0u;
                d_prefetch_fail[s] = dev_alloc<uint32_t>(1);
                memset_zero(d_prefetch_fail[s], sizeof(uint32_t));
            }
        }

        uint32_t min_flush_cap = 4096u;
        uint32_t batch_checkout_cap = std::max(min_flush_cap, cfg.zone1_frames / 2u + 256u);
        checkout_ops_cap = (cfg.zone1_frames > 0u) ? batch_checkout_cap : 0u;
        if (checkout_ops_cap > 0u) {
            for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
                h_checkout_ops[s] = static_cast<CheckoutOp*>(
                    host_pinned_alloc(checkout_ops_cap * sizeof(CheckoutOp)));
                d_checkout_ops[s] = dev_alloc<CheckoutOp>(checkout_ops_cap);
                h_checkout_extents[s] = static_cast<CheckoutExtentOp*>(
                    host_pinned_alloc(checkout_ops_cap * sizeof(CheckoutExtentOp)));
                d_checkout_extents[s] = dev_alloc<CheckoutExtentOp>(checkout_ops_cap);
            }
        }

        flush_ops_cap = (cfg.zone1_frames > 0u) ? std::max(min_flush_cap, cfg.zone1_frames) : min_flush_cap;
        h_flush_ops = static_cast<FlushOp*>(
            host_pinned_alloc(flush_ops_cap * sizeof(FlushOp)));
        d_flush_ops = dev_alloc<FlushOp>(flush_ops_cap);
        h_flush_extents = static_cast<FlushExtentOp*>(
            host_pinned_alloc(flush_ops_cap * sizeof(FlushExtentOp)));
        d_flush_extents = dev_alloc<FlushExtentOp>(flush_ops_cap);
        h_flush_results = static_cast<FlushResult*>(
            host_pinned_alloc(flush_ops_cap * sizeof(FlushResult)));
        d_flush_results = dev_alloc<FlushResult>(flush_ops_cap);

        restore_ops_cap = std::max(flush_ops_cap, std::max(256u, cfg.max_staging_pages));
        h_restore_ops = static_cast<PteRestoreOp*>(
            host_pinned_alloc(restore_ops_cap * sizeof(PteRestoreOp)));
        d_restore_ops = dev_alloc<PteRestoreOp>(restore_ops_cap);

        if (cfg.host_pool_bytes > 0ull && effective_evict_staging_bytes > 0u && cfg.max_staging_pages > 0u) {
            for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
                h_evict_staging[s] = static_cast<uint8_t*>(host_pinned_alloc(effective_evict_staging_bytes));
                d_evict_staging[s] = dev_alloc<uint8_t>(effective_evict_staging_bytes);
                h_evict_meta[s] = static_cast<EvictMeta*>(
                    host_pinned_alloc(cfg.max_staging_pages * sizeof(EvictMeta)));
                d_evict_meta[s] = dev_alloc<EvictMeta>(cfg.max_staging_pages);
                h_cand_vpages[s] = static_cast<uint32_t*>(
                    host_pinned_alloc(cfg.max_staging_pages * sizeof(uint32_t)));
                d_cand_vpages[s] = dev_alloc<uint32_t>(cfg.max_staging_pages);
                h_evict_used_bytes[s] = static_cast<uint32_t*>(host_pinned_alloc(sizeof(uint32_t)));
                d_evict_used_bytes[s] = dev_alloc<uint32_t>(1);
                h_evict_commit_ops[s] = static_cast<EvictCommitOp*>(
                    host_pinned_alloc(cfg.max_staging_pages * sizeof(EvictCommitOp)));
                d_evict_commit_ops[s] = dev_alloc<EvictCommitOp>(cfg.max_staging_pages);
            }
        }

        if (cfg.host_pool_bytes > 0ull) {
            h_host_pool_raw = static_cast<uint8_t*>(host_pinned_alloc(cfg.host_pool_bytes));
            host_pool.init(h_host_pool_raw, cfg.host_pool_bytes);
        }
        if (cfg.disk_pool_bytes > 0ull && !cfg.disk_pool_path.empty()) {
            if (!disk_pool.open(cfg.disk_pool_path, cfg.disk_pool_bytes)) {
                std::fprintf(stderr, "[vramx] Failed to open DiskSlabPool at %s\n",
                             cfg.disk_pool_path.c_str());
                stats.last_status = VramxStatus::ERR_DISK_IO;
            }
            stats.io_uring_active = disk_pool.io_uring_active();
        }

        uint32_t num_chunks = (cfg.max_virtual_pages + kPageChunkSize - 1u) / kPageChunkSize;
        page_dir.resize(num_chunks);
        zone1_meta.resize(cfg.zone1_frames);
        free_zone1_frames.reserve(cfg.zone1_frames);
        for (uint32_t f = cfg.zone1_frames; f > 0u; --f) {
            free_zone1_frames.push_back(f - 1u);
        }

        uint32_t z2_4kb_pages = std::max(64u, cfg.zone2_superslabs * 64u);
        target_hot_pages = std::max(512u, z2_4kb_pages / 4u);
        max_hot_pages_cap = std::max(target_hot_pages, (z2_4kb_pages * 3u) / 4u);
        max_ghost_entries = std::max(8192u, z2_4kb_pages * 2u);
        hot_in_clock_count = 0u;

        uint32_t init_blocks = 256u;
#ifdef VRAMX_USE_NVRTC
        void* init_args[] = {
            &d_alloc, &d_pte_table, &cfg.max_virtual_pages, &cfg.zone2_superslabs
        };
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_init, init_blocks, 1, 1, 256, 1, 1, 0, compute_stream, init_args, nullptr));
#else
        vramx_init_runtime_kernel<<<init_blocks, 256u, 0, compute_stream>>>(
            d_alloc, d_pte_table, cfg.max_virtual_pages, cfg.zone2_superslabs);
#endif
        sync_compute();
        virtual_pools_initialized = true;
    }

    // Automatically demote all RES_NATIVE_DIRECT buffers into Zone 2 / HostSlabPool when
    // native VRAM budget is exceeded or FORCE_COMPRESSED is requested.
    void demote_native_buffers_to_virtualized() {
        sync_compute();
        sync_h2d();
        sync_d2h();

        struct SavedChunk {
            std::vector<uint32_t> vpages;
            std::vector<uint8_t> domains;
            std::vector<uint8_t> data;
        };
        std::vector<SavedChunk> saved;
        const uint32_t kBouncePages = 1024u; // 4 MiB chunks to keep staging small

        bool any_native = false;
        for (const BufferDesc& bd : buffers) {
            if (bd.native_ptr != nullptr) {
                any_native = true;
                break;
            }
        }

        if (any_native) {
            uint8_t* h_bounce = static_cast<uint8_t*>(
                host_pinned_alloc(static_cast<size_t>(kBouncePages) * VRAMX_PAGE_BYTES));
            SavedChunk cur{};
            for (BufferDesc& bd : buffers) {
                if (bd.native_ptr == nullptr) continue;
                uint32_t p = 0u;
                while (p < bd.num_pages) {
                    uint32_t take = std::min(kBouncePages, bd.num_pages - p);
                    size_t bytes = static_cast<size_t>(take) * VRAMX_PAGE_BYTES;
                    const uint8_t* dev_src =
                        static_cast<const uint8_t*>(bd.native_ptr) + static_cast<size_t>(p) * VRAMX_PAGE_BYTES;
                    d2h_sync(h_bounce, dev_src, bytes);

                    for (uint32_t i = 0u; i < take; ++i) {
                        const uint8_t* pg = h_bounce + static_cast<size_t>(i) * VRAMX_PAGE_BYTES;
                        const uint64_t* w64 = reinterpret_cast<const uint64_t*>(pg);
                        bool nonzero = false;
                        for (uint32_t u = 0u; u < VRAMX_PAGE_BYTES / 8u; ++u) {
                            if (w64[u] != 0ULL) {
                                nonzero = true;
                                break;
                            }
                        }
                        if (!nonzero) continue;
                        cur.vpages.push_back(bd.base_vpage + p + i);
                        cur.domains.push_back(static_cast<uint8_t>(bd.domain));
                        cur.data.insert(cur.data.end(), pg, pg + VRAMX_PAGE_BYTES);
                        if (cur.vpages.size() >= kBouncePages) {
                            saved.push_back(std::move(cur));
                            cur = SavedChunk{};
                        }
                    }
                    p += take;
                }
                dev_free(bd.native_ptr);
                bd.native_ptr = nullptr;
                bd.native_bytes = 0ull;
                stats.demotion_count++;
            }
            if (!cur.vpages.empty()) {
                saved.push_back(std::move(cur));
            }
            host_pinned_free(h_bounce);
        }

        total_native_bytes = 0ull;
        stats.native_direct_bytes = 0ull;
        init_virtualized_pools();

        // Populate host page metadata & compress saved non-zero chunks back to Zone 2
        for (const BufferDesc& bd : buffers) {
            for (uint32_t i = 0u; i < bd.num_pages; ++i) {
                HostPageState& hs = get_page_state(bd.base_vpage + i);
                hs.domain = static_cast<uint8_t>(bd.domain);
            }
        }

        if (!saved.empty()) {
            uint8_t* temp_stage = nullptr;
            uint32_t stage_cap_pages = kBouncePages;
            uint8_t* stage_ptr = d_zone1_base;
            if (cfg.zone1_frames > 0u) {
                stage_cap_pages = std::min(kBouncePages, cfg.zone1_frames);
            } else {
                temp_stage = dev_alloc<uint8_t>(static_cast<size_t>(stage_cap_pages) * VRAMX_PAGE_BYTES);
                stage_ptr = temp_stage;
            }

            for (SavedChunk& sc : saved) {
                uint32_t total_sc = static_cast<uint32_t>(sc.vpages.size());
                uint32_t off = 0u;
                while (off < total_sc) {
                    uint32_t sub = std::min({stage_cap_pages, flush_ops_cap, total_sc - off});
                    h2d_sync(
                        stage_ptr,
                        sc.data.data() + static_cast<size_t>(off) * VRAMX_PAGE_BYTES,
                        static_cast<size_t>(sub) * VRAMX_PAGE_BYTES);
                    std::vector<FlushOp> ops;
                    ops.reserve(sub);
                    for (uint32_t k = 0u; k < sub; ++k) {
                        uint32_t vp = sc.vpages[off + k];
                        BufferDesc* bd = find_buffer_for_vpage(vp);
                        CompressionHint h = (bd != nullptr)
                            ? effective_hint_for_buffer(*bd) : CompressionHint::AUTO;
                        ops.push_back(FlushOp{
                            vp, k, sc.domains[off + k], current_epoch, static_cast<uint32_t>(h)
                        });
                    }
                    execute_flush_ops(ops, nullptr, stage_ptr, false);
                    off += sub;
                }
                std::vector<uint32_t>().swap(sc.vpages);
                std::vector<uint8_t>().swap(sc.domains);
                std::vector<uint8_t>().swap(sc.data);
            }

            if (temp_stage != nullptr) {
                dev_free(temp_stage);
            }
        }
    }

    // Gather RES_HOST_BACKED pages needed by `batch` and issue coalesced H2D + commit on h2d_stream
    bool launch_prefetch_for_batch(
            const PreparedBatch& batch,
            uint32_t slot,
            uint32_t commit_epoch,
            int active_compute_slot) {
        if (cfg.host_pool_bytes == 0ull || cfg.staging_bytes == 0u || cfg.max_staging_pages == 0u) {
            return false;
        }
        std::vector<uint32_t> host_vpages;
        VramxStatus prev_slot_st = settle_prefetch_slot(slot);
        if (prev_slot_st != VramxStatus::OK) {
            prefetch_slot_status[slot] = prev_slot_st;
            stats.last_status = prev_slot_st;
            return false;
        }
        bool need_settle_evicts = false;
        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode == ACCESS_WRITE_DISCARD || ex.mode == ACCESS_WRITE_ZONE2_DIRECT) continue;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                const HostPageState* hs = find_page_state(ex.start_vpage + i);
                if (hs != nullptr && (hs->clock_flags & kClockFlagEvicting)) {
                    need_settle_evicts = true;
                    break;
                }
            }
            if (need_settle_evicts) break;
        }
        if (need_settle_evicts) {
            settle_all_pending_evicts();
        }

        std::vector<uint32_t> disk_vpages;
        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode == ACCESS_WRITE_DISCARD || ex.mode == ACCESS_WRITE_ZONE2_DIRECT) continue;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                uint32_t vp = ex.start_vpage + i;
                const HostPageState* hs = find_page_state(vp);
                if (hs != nullptr && hs->residency == RES_DISK_BACKED) {
                    disk_vpages.push_back(vp);
                }
            }
        }
        if (!disk_vpages.empty()) {
            VramxStatus dst = prefetch_disk_pages_to_host(disk_vpages);
            if (dst != VramxStatus::OK) {
                prefetch_slot_status[slot] = dst;
                stats.last_status = dst;
                return false;
            }
        }

        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode == ACCESS_WRITE_DISCARD || ex.mode == ACCESS_WRITE_ZONE2_DIRECT) continue;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                uint32_t vp = ex.start_vpage + i;
                const HostPageState* hs = find_page_state(vp);
                if (hs != nullptr && hs->residency == RES_HOST_BACKED) {
                    host_vpages.push_back(vp);
                }
            }
        }
        if (host_vpages.empty()) return false;
        return launch_prefetch_vpages(host_vpages, slot, commit_epoch, active_compute_slot);
    }

    VramxStatus settle_prefetch_slot(uint32_t slot) {
        wait_h2d_event(slot);
        if (staged_prefetch[slot].empty()) {
            VramxStatus st = prefetch_slot_status[slot];
            prefetch_slot_status[slot] = VramxStatus::OK;
            return st;
        }
        uint32_t pf_fail = (h_prefetch_fail[slot] != nullptr) ? *h_prefetch_fail[slot] : 0u;
        if (pf_fail == 0u) {
            for (const StagedPrefetchEntry& e : staged_prefetch[slot]) {
                host_pool.free_host_slab(e.host_slab_idx_32B, e.bursts);
                HostPageState* hs = find_mutable_page_state(e.vp);
                if (hs != nullptr) {
                    hs->clock_flags &= ~kClockFlagInFlight;
                }
            }
            staged_prefetch[slot].clear();
            prefetch_slot_status[slot] = VramxStatus::OK;
            return VramxStatus::OK;
        }

        // Prefetch commit failed (Zone 2 OOM): restore every page in this slot back to RES_HOST_BACKED
        sync_h2d();
        std::vector<PteRestoreOp> rb_ops;
        rb_ops.reserve(staged_prefetch[slot].size());
        for (const StagedPrefetchEntry& e : staged_prefetch[slot]) {
            VramxPTE host_pte = VramxPTE::make_host_backed(
                e.host_slab_idx_32B, e.bursts, static_cast<VramxCodec>(e.codec), false);
            rb_ops.push_back(PteRestoreOp{e.vp, host_pte});
            HostPageState& hs = get_page_state(e.vp);
            if (hs.clock_flags & kClockFlagInClock) {
                if (hs.clock_flags & kClockFlagHot) {
                    if (hot_in_clock_count > 0u) hot_in_clock_count--;
                }
            }
            hs.residency = RES_HOST_BACKED;
            hs.host_slab_idx_32B = e.host_slab_idx_32B;
            hs.disk_slab_idx_32B = 0ull;
            hs.quantized_bursts = e.bursts;
            hs.codec = e.codec;
            hs.last_batch_id = e.prior_last_batch_id;
            hs.last_touch_seq = e.prior_last_touch_seq;
            hs.access_freq = e.prior_access_freq;
            hs.clock_flags = static_cast<uint8_t>(e.prior_clock_flags & ~(kClockFlagInClock | kClockFlagInFlight | kClockFlagInHostQueue));
            push_host_evict_queue(e.vp, hs);
            host_backed_count++;
        }
        launch_restore_ptes(rb_ops, current_epoch);
        stats.pte_rollbacks += rb_ops.size();
        if (inject_zone2_countdown < 0) {
            stats.runtime_errors += pf_fail;
        }
        staged_prefetch[slot].clear();
        prefetch_slot_status[slot] = VramxStatus::ERR_OOM_VRAM;
        stats.last_status = VramxStatus::ERR_OOM_VRAM;
        return VramxStatus::ERR_OOM_VRAM;
    }

    HostPageState* find_mutable_page_state(uint32_t vpage_id) {
        uint32_t dir_idx = vpage_id >> kPageChunkShift;
        if (dir_idx >= page_dir.size() || !page_dir[dir_idx]) return nullptr;
        return &page_dir[dir_idx]->pages[vpage_id & kPageChunkMask];
    }

    bool launch_prefetch_vpages(
            const std::vector<uint32_t>& host_vpages,
            uint32_t slot,
            uint32_t commit_epoch,
            int active_compute_slot) {
        VramxStatus prev_st = settle_prefetch_slot(slot);
        if (prev_st != VramxStatus::OK) {
            prefetch_slot_status[slot] = prev_st;
            return false;
        }

        uint32_t cursor = 0u;
        uint32_t total_pf = static_cast<uint32_t>(host_vpages.size());
        while (cursor < total_pf) {
            VramxStatus chunk_st = settle_prefetch_slot(slot);
            if (chunk_st != VramxStatus::OK) {
                prefetch_slot_status[slot] = chunk_st;
                return false;
            }
            if (should_fail_dma()) {
                stats.pte_rollbacks += (total_pf - cursor);
                stats.last_status = VramxStatus::ERR_DMA_FAILED;
                prefetch_slot_status[slot] = VramxStatus::ERR_DMA_FAILED;
                return false;
            }

            uint32_t staged_bytes = 0u;
            uint32_t staged_pages = 0u;
            uint32_t needed_bursts = 0u;
            std::vector<StagedPrefetchEntry> chunk_entries;

            while (cursor + staged_pages < total_pf && staged_pages < cfg.max_staging_pages) {
                uint32_t vp = host_vpages[cursor + staged_pages];
                HostPageState& hs = get_page_state(vp);
                if (hs.residency != RES_HOST_BACKED) break;
                uint32_t bytes = static_cast<uint32_t>(hs.quantized_bursts) * VRAMX_BURST_BYTES;
                if (staged_bytes + bytes > cfg.staging_bytes) break;

                std::memcpy(
                    h_prefetch_staging[slot] + staged_bytes,
                    host_pool.ptr_from_idx(hs.host_slab_idx_32B),
                    bytes);
                h_prefetch_meta[slot][staged_pages] = PrefetchMeta{
                    vp, staged_bytes, hs.quantized_bursts, hs.codec
                };

                StagedPrefetchEntry se{
                    vp,
                    hs.host_slab_idx_32B,
                    hs.quantized_bursts,
                    hs.codec,
                    hs.clock_flags,
                    hs.last_batch_id,
                    hs.last_touch_seq,
                    hs.access_freq
                };
                chunk_entries.push_back(se);

                on_host_prefetch_refault(hs);
                hs.clock_flags |= kClockFlagInFlight;
                hs.host_slab_idx_32B = 0ull;
                hs.residency = RES_VRAM_COMPRESSED;
                touch_clockpro(vp, hs, cur_submit_batch_id, false);
                if (host_backed_count > 0u) host_backed_count--;

                staged_bytes += bytes;
                needed_bursts += hs.quantized_bursts;
                staged_pages++;
            }

            if (staged_pages == 0u) break;

            uint32_t needed_slabs = std::max(4u, (needed_bursts >> VRAMX_SUPERSLAB_SHIFT) + 8u);
            ensure_zone2_headroom(needed_slabs, active_compute_slot);

            // Wait on d2h_stream if any eviction slot just reclaimed slabs before committing
            for (uint32_t es = 0u; es < kPipelineDepth; ++es) {
                h2d_wait_on_d2h_event(es);
            }

            // ONE bulk H2D cudaMemcpyAsync for all compressed slabs in this chunk on h2d_stream
            staged_prefetch[slot] = std::move(chunk_entries);
            *h_prefetch_fail[slot] = 0u;
            memset_zero_async(d_prefetch_fail[slot], sizeof(uint32_t), STREAM_H2D);
            h2d_async(d_prefetch_staging[slot], h_prefetch_staging[slot], staged_bytes, STREAM_H2D);
            h2d_async(
                d_prefetch_meta[slot],
                h_prefetch_meta[slot],
                staged_pages * sizeof(PrefetchMeta),
                STREAM_H2D);
            stats.pcie_h2d_ops++;
            stats.pcie_h2d_bytes += staged_bytes;
            stats.bulk_h2d_transfers++;
            stats.bulk_h2d_bytes += staged_bytes;
            stats.host_prefetches += staged_pages;

            uint32_t warps_per_blk = 4u;
            uint32_t blocks = (staged_pages + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &d_alloc, &d_prefetch_meta[slot], &staged_pages,
                &d_prefetch_staging[slot], &d_pte_table, &commit_epoch, &d_prefetch_fail[slot]
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_commit_prefetch, blocks, 1, 1, 128, 1, 1, 0, h2d_stream, args, nullptr));
            d2h_async(h_prefetch_fail[slot], d_prefetch_fail[slot], sizeof(uint32_t), STREAM_H2D);
            VRAMX_CHECK_DRV(cuEventRecord(h2d_done[slot], h2d_stream));
#else
            vramx_commit_prefetched_pages_kernel<<<blocks, 128u, 0, h2d_stream>>>(
                d_alloc, d_prefetch_meta[slot], staged_pages,
                d_prefetch_staging[slot], d_pte_table, commit_epoch, d_prefetch_fail[slot]);
            d2h_async(h_prefetch_fail[slot], d_prefetch_fail[slot], sizeof(uint32_t), STREAM_H2D);
            VRAMX_CHECK_RT(cudaEventRecord(h2d_done[slot], h2d_stream));
#endif
            h2d_pending[slot] = true;
            inflight_h2d_slabs[slot] = needed_slabs;
            cursor += staged_pages;
        }
        prefetch_slot_status[slot] = VramxStatus::OK;
        return true;
    }

    uint32_t count_batch_new_zone1(const PreparedBatch& batch) const {
        uint32_t needed_new = 0u;
        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode == ACCESS_READ_ONLY || ex.mode == ACCESS_WRITE_ZONE2_DIRECT) continue;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                const HostPageState* hs = find_page_state(ex.start_vpage + i);
                if (hs == nullptr || hs->zone1_frame == UINT32_MAX) {
                    needed_new++;
                }
            }
        }
        return needed_new;
    }

    VramxStatus checkout_batch_to_zone1(
            const PreparedBatch& batch,
            std::vector<uint32_t>& out_pinned_frames,
            uint32_t slot) {
        std::vector<CheckoutOp> scalar_ops;
        std::vector<CheckoutExtentOp> ext_ops;
        out_pinned_frames.reserve(256u);

        struct CheckoutSnapshot {
            uint32_t vp;
            HostPageState hs;
            uint32_t f;
            bool allocated_new;
        };
        std::vector<CheckoutSnapshot> tx_log;
        auto rollback_checkout_tx = [&](VramxStatus st) -> VramxStatus {
            for (auto it = tx_log.rbegin(); it != tx_log.rend(); ++it) {
                HostPageState& hs = get_page_state(it->vp);
                hs = it->hs;
                if (it->hs.clock_flags & kClockFlagInClock) {
                    clock_ring.push_back(it->vp);
                    if (it->hs.clock_flags & kClockFlagHot) hot_in_clock_count++;
                }
                if (it->allocated_new) {
                    zone1_meta[it->f].vpage_id = UINT32_MAX;
                    zone1_meta[it->f].pin_count = 0u;
                    zone1_meta[it->f].dirty = false;
                    free_zone1_frames.push_back(it->f);
                } else if (zone1_meta[it->f].pin_count > 0u) {
                    zone1_meta[it->f].pin_count--;
                }
            }
            out_pinned_frames.clear();
            stats.pte_rollbacks += tx_log.size();
            stats.last_status = st;
            return st;
        };

        uint32_t needed_new = count_batch_new_zone1(batch);
        if (free_zone1_frames.size() < needed_new) {
            VramxStatus fst = flush_zone1_internal(true);
            if (fst != VramxStatus::OK) return fst;
        }
        if (free_zone1_frames.size() < needed_new) {
            std::fprintf(stderr, "[vramx] Zone 1 exhausted: need %u, free %zu\n",
                         needed_new, free_zone1_frames.size());
            stats.runtime_errors++;
            stats.last_status = VramxStatus::ERR_OOM_VRAM;
            return VramxStatus::ERR_OOM_VRAM;
        }

        CheckoutExtentOp cur_ext{};
        uint32_t cur_ext_max = 1u;
        bool have_ext = false;

        auto flush_cur_ext = [&]() {
            if (!have_ext) return;
            if (cur_ext.extent.count >= 2u) {
                ext_ops.push_back(cur_ext);
            } else {
                scalar_ops.push_back(CheckoutOp{
                    cur_ext.extent.start_vpage,
                    cur_ext.start_zone1_frame,
                    cur_ext.mode,
                    cur_ext.epoch
                });
            }
            have_ext = false;
        };

        for (const ExtentSpan& ex : batch.unique_extents) {
            const BufferDesc& bd = buffers[ex.buffer_id];
            uint32_t ex_grain = extent_pages_for_buffer(bd);
            if (ex.mode == ACCESS_WRITE_ZONE2_DIRECT) {
                flush_cur_ext();
                continue;
            }
            if (ex.mode == ACCESS_READ_ONLY) {
                flush_cur_ext();
                for (uint32_t i = 0u; i < ex.count; ++i) {
                    uint32_t vp = ex.start_vpage + i;
                    HostPageState* hs = find_mutable_page_state(vp);
                    if (hs != nullptr && (hs->clock_flags & kClockFlagEvicting)) {
                        settle_all_pending_evicts();
                    }
                    if (hs != nullptr && (hs->residency == RES_HOST_BACKED || hs->residency == RES_DISK_BACKED)) {
                        stats.pte_state_conflicts++;
                        return rollback_checkout_tx(VramxStatus::ERR_PTE_STATE_CONFLICT);
                    }
                    if (hs != nullptr && hs->residency == RES_VRAM_COMPRESSED) {
                        touch_clockpro(vp, *hs, cur_submit_batch_id, false);
                    }
                }
                continue;
            }

            for (uint32_t i = 0u; i < ex.count; ++i) {
                uint32_t vp = ex.start_vpage + i;
                HostPageState& hs = get_page_state(vp);
                if (hs.clock_flags & kClockFlagEvicting) {
                    settle_all_pending_evicts();
                }
                if (ex.mode != ACCESS_WRITE_DISCARD &&
                    (hs.residency == RES_HOST_BACKED || hs.residency == RES_DISK_BACKED)) {
                    stats.pte_state_conflicts++;
                    return rollback_checkout_tx(VramxStatus::ERR_PTE_STATE_CONFLICT);
                }
                hs.domain = static_cast<uint8_t>(bd.domain);
                if (hs.zone1_frame != UINT32_MAX) {
                    flush_cur_ext();
                    uint32_t f = hs.zone1_frame;
                    tx_log.push_back(CheckoutSnapshot{vp, hs, f, false});
                    zone1_meta[f].pin_count++;
                    zone1_meta[f].dirty = true;
                    zone1_meta[f].last_touch_seq = ++touch_seq;
                    out_pinned_frames.push_back(f);
                    continue;
                }

                uint32_t f = free_zone1_frames.back();
                free_zone1_frames.pop_back();
                tx_log.push_back(CheckoutSnapshot{vp, hs, f, true});
                zone1_meta[f].vpage_id = vp;
                zone1_meta[f].pin_count = 1u;
                zone1_meta[f].dirty = true;
                zone1_meta[f].last_touch_seq = ++touch_seq;
                out_pinned_frames.push_back(f);

                CheckoutMode c_mode = CHECKOUT_DECOMPRESS;
                if (ex.mode == ACCESS_WRITE_DISCARD) {
                    c_mode = CHECKOUT_DISCARD;
                    if (hs.residency == RES_VRAM_COMPRESSED) {
                        pending_compute_df_est++;
                    }
                    if (hs.residency == RES_HOST_BACKED) {
                        host_pool.free_host_slab(hs.host_slab_idx_32B, hs.quantized_bursts);
                        hs.host_slab_idx_32B = 0ull;
                        hs.clock_flags &= ~kClockFlagInGhost;
                        if (host_backed_count > 0u) host_backed_count--;
                    } else if (hs.residency == RES_DISK_BACKED) {
                        disk_pool.free_disk_slab(hs.disk_slab_idx_32B, hs.quantized_bursts);
                        hs.disk_slab_idx_32B = 0ull;
                        hs.clock_flags &= ~kClockFlagInGhost;
                        if (disk_backed_count > 0u) disk_backed_count--;
                    }
                } else if (hs.residency == RES_ZERO_ELIDED) {
                    c_mode = CHECKOUT_ZERO;
                } else {
                    c_mode = CHECKOUT_DECOMPRESS;
                }

                if (hs.clock_flags & kClockFlagInClock) {
                    hs.clock_flags &= ~kClockFlagInClock;
                    if (hs.clock_flags & kClockFlagHot) {
                        if (hot_in_clock_count > 0u) hot_in_clock_count--;
                    }
                }
                hs.residency = RES_ZONE1_ACTIVE;
                hs.zone1_frame = f;
                hs.quantized_bursts = 0u;
                hs.clock_flags |= kClockFlagInFlight;
                stats.zone1_checkouts++;

                uint32_t m_u32 = static_cast<uint32_t>(c_mode);
                if (have_ext && ex_grain >= 2u &&
                    cur_ext.extent.count < cur_ext_max &&
                    vp == cur_ext.extent.start_vpage + cur_ext.extent.count &&
                    f == cur_ext.start_zone1_frame + cur_ext.extent.count &&
                    m_u32 == cur_ext.mode &&
                    current_epoch == cur_ext.epoch) {
                    cur_ext.extent.count++;
                } else {
                    flush_cur_ext();
                    cur_ext = CheckoutExtentOp{PageExtent{vp, 1u}, f, m_u32, current_epoch};
                    cur_ext_max = ex_grain;
                    have_ext = true;
                }
            }
        }
        flush_cur_ext();

        uint32_t total_scalar = static_cast<uint32_t>(scalar_ops.size());
        for (uint32_t off = 0u; off < total_scalar; off += checkout_ops_cap) {
            uint32_t chunk = std::min(checkout_ops_cap, total_scalar - off);
            std::memcpy(h_checkout_ops[slot], scalar_ops.data() + off, chunk * sizeof(CheckoutOp));
            h2d_async(d_checkout_ops[slot], h_checkout_ops[slot], chunk * sizeof(CheckoutOp), STREAM_COMPUTE);
            uint32_t warps_per_blk = 4u;
            uint32_t blocks = (chunk + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &d_checkout_ops[slot], &chunk, &d_pte_table, &d_alloc.zone2_base,
                &d_zone1_base, &d_df_queues[active_df_idx], &d_fail_tmp
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_checkout, blocks, 1, 1, 128, 1, 1, 0, compute_stream, args, nullptr));
#else
            vramx_checkout_to_zone1_kernel<<<blocks, 128u, 0, compute_stream>>>(
                d_checkout_ops[slot], chunk, d_pte_table, d_alloc.zone2_base,
                d_zone1_base, d_df_queues[active_df_idx], d_fail_tmp);
#endif
            if (off + chunk < total_scalar) {
                sync_compute();
            }
        }

        uint32_t total_ext = static_cast<uint32_t>(ext_ops.size());
        for (uint32_t off = 0u; off < total_ext; off += checkout_ops_cap) {
            uint32_t chunk = std::min(checkout_ops_cap, total_ext - off);
            std::memcpy(h_checkout_extents[slot], ext_ops.data() + off, chunk * sizeof(CheckoutExtentOp));
            h2d_async(d_checkout_extents[slot], h_checkout_extents[slot], chunk * sizeof(CheckoutExtentOp), STREAM_COMPUTE);
#ifdef VRAMX_USE_NVRTC
            void* args_e[] = {
                &d_checkout_extents[slot], &chunk, &d_pte_table, &d_alloc.zone2_base,
                &d_zone1_base, &d_df_queues[active_df_idx], &d_fail_tmp
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_checkout_extent, chunk, 1, 1, 256, 1, 1, 0, compute_stream, args_e, nullptr));
#else
            vramx_checkout_extents_to_zone1_kernel<<<chunk, 256u, 0, compute_stream>>>(
                d_checkout_extents[slot], chunk, d_pte_table, d_alloc.zone2_base,
                d_zone1_base, d_df_queues[active_df_idx], d_fail_tmp);
#endif
            if (off + chunk < total_ext) {
                sync_compute();
            }
        }
        return VramxStatus::OK;
    }

    // Prepare Zone 2 headroom and reclaim any stale Zone 1 / host bindings for direct Zone 2 writes.
    void prepare_direct_zone2_for_batch(const PreparedBatch& batch, int active_compute_slot) {
        uint32_t n_direct = 0u;
        bool need_settle = false;
        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode != ACCESS_WRITE_ZONE2_DIRECT) continue;
            n_direct += ex.count;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                const HostPageState* hs = find_page_state(ex.start_vpage + i);
                if (hs != nullptr && (hs->clock_flags & kClockFlagEvicting)) {
                    need_settle = true;
                    break;
                }
            }
            if (need_settle) break;
        }
        if (need_settle) {
            settle_all_pending_evicts();
        }
        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode != ACCESS_WRITE_ZONE2_DIRECT) continue;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                HostPageState& hs = get_page_state(ex.start_vpage + i);
                if (hs.zone1_frame != UINT32_MAX) {
                    uint32_t f = hs.zone1_frame;
                    zone1_meta[f].vpage_id = UINT32_MAX;
                    zone1_meta[f].pin_count = 0u;
                    zone1_meta[f].dirty = false;
                    free_zone1_frames.push_back(f);
                    hs.zone1_frame = UINT32_MAX;
                }
                if (hs.residency == RES_HOST_BACKED) {
                    host_pool.free_host_slab(hs.host_slab_idx_32B, hs.quantized_bursts);
                    hs.host_slab_idx_32B = 0ull;
                    hs.quantized_bursts = 0u;
                    hs.clock_flags &= ~kClockFlagInGhost;
                    if (host_backed_count > 0u) host_backed_count--;
                    hs.residency = RES_ZERO_ELIDED;
                } else if (hs.residency == RES_DISK_BACKED) {
                    disk_pool.free_disk_slab(hs.disk_slab_idx_32B, hs.quantized_bursts);
                    hs.disk_slab_idx_32B = 0ull;
                    hs.quantized_bursts = 0u;
                    hs.clock_flags &= ~kClockFlagInGhost;
                    if (disk_backed_count > 0u) disk_backed_count--;
                    hs.residency = RES_ZERO_ELIDED;
                }
                hs.clock_flags |= kClockFlagInFlight;
            }
        }
        if (n_direct > 0u) {
            uint32_t worst_slabs = std::max(16u, (n_direct + 63u) / 64u + 16u);
            ensure_zone2_headroom(worst_slabs, active_compute_slot);
        }
    }

    // Record direct Zone 2 compressed writes in Clock-Pro tracking after kernel completion.
    void commit_direct_zone2_for_batch(const PreparedBatch& batch, uint32_t batch_id) {
        for (const ExtentSpan& ex : batch.unique_extents) {
            if (ex.mode != ACCESS_WRITE_ZONE2_DIRECT) continue;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                uint32_t vp = ex.start_vpage + i;
                HostPageState& hs = get_page_state(vp);
                hs.residency = RES_VRAM_COMPRESSED;
                hs.zone1_frame = UINT32_MAX;
                hs.clock_flags &= ~kClockFlagInFlight;
                if (hs.quantized_bursts == 0u) hs.quantized_bursts = 48u;
                touch_clockpro(vp, hs, batch_id, true);
            }
        }
    }
};

DeviceCapabilities Runtime::query_device_capabilities(int device_id) {
    DeviceCapabilities caps{};
    caps.device_id = device_id;
#ifdef VRAMX_USE_NVRTC
    VRAMX_CHECK_DRV(cuInit(0));
    int dev_count = 0;
    VRAMX_CHECK_DRV(cuDeviceGetCount(&dev_count));
    if (dev_count <= 0) return caps;
    if (device_id < 0 || device_id >= dev_count) device_id = 0;
    caps.device_id = device_id;

    CUdevice dev{};
    VRAMX_CHECK_DRV(cuDeviceGet(&dev, device_id));
    char name_buf[256] = {};
    if (cuDeviceGetName(name_buf, sizeof(name_buf), dev) == CUDA_SUCCESS) {
        caps.device_name = name_buf;
    }
    cuDeviceGetAttribute(&caps.sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&caps.sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    caps.arch = caps.sm_major * 10 + caps.sm_minor;
    cuDeviceGetAttribute(&caps.max_smem_per_block, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev);
    cuDeviceGetAttribute(&caps.max_smem_per_block_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
    cuDeviceGetAttribute(&caps.multiprocessor_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cuDeviceGetAttribute(&caps.warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
    cuDeviceGetAttribute(&caps.async_engine_count, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, dev);
    cuDeviceGetAttribute(&caps.mem_clock_khz, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
    cuDeviceGetAttribute(&caps.mem_bus_width_bits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);

    size_t tot_b = 0ull;
    if (cuDeviceTotalMem(&tot_b, dev) == CUDA_SUCCESS) {
        caps.total_vram_bytes = tot_b;
    }

    CUcontext prev_ctx = nullptr;
    cuCtxGetCurrent(&prev_ctx);
    bool created_temp = false;
    CUdevice cur_ctx_dev = -1;
    if (prev_ctx != nullptr) {
        cuCtxGetDevice(&cur_ctx_dev);
    }
    if (prev_ctx == nullptr || cur_ctx_dev != dev) {
        CUcontext tmp_ctx = nullptr;
        if (cuCtxCreate(&tmp_ctx, nullptr, 0, dev) == CUDA_SUCCESS) {
            created_temp = true;
        }
    }
    size_t free_b = 0ull, total_b = 0ull;
    if (cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS) {
        caps.free_vram_bytes = free_b;
        if (total_b > 0ull) caps.total_vram_bytes = total_b;
    } else {
        caps.free_vram_bytes = caps.total_vram_bytes;
    }
    if (created_temp) {
        CUcontext tmp_ctx = nullptr;
        cuCtxPopCurrent(&tmp_ctx);
        if (tmp_ctx != nullptr) cuCtxDestroy(tmp_ctx);
        if (prev_ctx != nullptr) cuCtxPushCurrent(prev_ctx);
    }
#else
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return caps;
    if (device_id < 0 || device_id >= dev_count) device_id = 0;
    caps.device_id = device_id;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != device_id) cudaSetDevice(device_id);

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
        caps.device_name = prop.name;
        caps.total_vram_bytes = prop.totalGlobalMem;
        caps.sm_major = prop.major;
        caps.sm_minor = prop.minor;
        caps.arch = prop.major * 10 + prop.minor;
        caps.warp_size = prop.warpSize;
        caps.multiprocessor_count = prop.multiProcessorCount;
        caps.async_engine_count = prop.asyncEngineCount;
    }
    cudaDeviceGetAttribute(&caps.max_smem_per_block, cudaDevAttrMaxSharedMemoryPerBlock, device_id);
    cudaDeviceGetAttribute(&caps.max_smem_per_block_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id);
    cudaDeviceGetAttribute(&caps.mem_clock_khz, cudaDevAttrMemoryClockRate, device_id);
    cudaDeviceGetAttribute(&caps.mem_bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device_id);
    size_t free_b = 0ull, total_b = 0ull;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        caps.free_vram_bytes = free_b;
        if (total_b > 0ull) caps.total_vram_bytes = total_b;
    } else {
        caps.free_vram_bytes = caps.total_vram_bytes;
    }
    if (prev_dev != device_id) cudaSetDevice(prev_dev);
#endif
    if (caps.mem_clock_khz > 0 && caps.mem_bus_width_bits > 0) {
        caps.peak_vram_gbps =
            2.0 * (static_cast<double>(caps.mem_clock_khz) * 1000.0) *
            (static_cast<double>(caps.mem_bus_width_bits) / 8.0) / 1.0e9;
    }
    return caps;
}

RuntimeConfig Runtime::compute_auto_config(const RuntimeConfig& in, const DeviceCapabilities& caps) {
    RuntimeConfig out = in;
    size_t total_ref = (in.override_vram_budget_bytes > 0ull)
        ? in.override_vram_budget_bytes
        : caps.total_vram_bytes;
    size_t free_ref = (in.override_vram_budget_bytes > 0ull)
        ? in.override_vram_budget_bytes
        : ((caps.free_vram_bytes > 0ull) ? caps.free_vram_bytes : total_ref);
    if (total_ref == 0ull) total_ref = 4ULL << 30;
    if (free_ref == 0ull) free_ref = total_ref;

    if (out.native_headroom_margin_bytes == 0ull) {
        out.native_headroom_margin_bytes = std::max<size_t>(
            256ULL << 20, (total_ref * 6ull) / 100ull);
    }

    if (out.zone1_frames == RuntimeConfig::kAutoZone1Frames) {
        size_t four_pct = (free_ref * 4ull) / 100ull;
        size_t z1_bytes = std::clamp<size_t>(four_pct, 64ULL << 20, 512ULL << 20);
        out.zone1_frames = static_cast<uint32_t>(z1_bytes / VRAMX_PAGE_BYTES);
    }

    if (out.zone2_superslabs == 0u) {
        size_t z2_target = (free_ref * 70ull) / 100ull;
        size_t evict_sb = (out.host_pool_bytes > 0ull) ? out.evict_staging_bytes : 0u;
        size_t pte_bytes = static_cast<size_t>(out.max_virtual_pages) * sizeof(VramxPTE);
        size_t z1_bytes = static_cast<size_t>(out.zone1_frames) * VRAMX_PAGE_BYTES;
        size_t stage_bytes =
            static_cast<size_t>(out.staging_bytes) * kPipelineDepth +
            evict_sb * kPipelineDepth +
            (32ULL << 20);
        size_t margin_floor = std::max<size_t>(out.native_headroom_margin_bytes, 320ULL << 20);
        size_t reserve = margin_floor + pte_bytes + z1_bytes + stage_bytes;
        if (free_ref > reserve) {
            z2_target = std::min(z2_target, free_ref - reserve);
        } else {
            z2_target = std::min<size_t>(z2_target, free_ref / size_t(2));
        }
        uint32_t max_z2 = static_cast<uint32_t>(z2_target / (VRAMX_SUPERSLAB_BYTES + 272ull));
        out.zone2_superslabs = std::max(64u, max_z2);
    }

    if (out.zone1_low_watermark == 0u) {
        out.zone1_low_watermark = (out.zone1_frames > 0u)
            ? std::max(1u, out.zone1_frames / 4u)
            : 0u;
    }
    if (out.zone2_low_superslab_watermark == 0u) {
        out.zone2_low_superslab_watermark = std::max(8u, out.zone2_superslabs / 8u);
    }
    return out;
}

Runtime::Runtime() : impl_(std::make_unique<Impl>()) {}
Runtime::~Runtime() { shutdown(); }

void Runtime::init(const RuntimeConfig& cfg) {
    if (impl_->initialized) shutdown();
    impl_->raw_cfg = cfg;
    DeviceCapabilities live_caps = query_device_capabilities(cfg.device_id);
    impl_->live_arch = (live_caps.arch > 0) ? live_caps.arch : 86;

    DeviceCapabilities eff_caps = live_caps;
    if (cfg.force_simulated_arch > 0) {
        eff_caps.arch = cfg.force_simulated_arch;
        eff_caps.sm_major = cfg.force_simulated_arch / 10;
        eff_caps.sm_minor = cfg.force_simulated_arch % 10;
    }
    if (cfg.override_vram_budget_bytes > 0ull) {
        eff_caps.total_vram_bytes = cfg.override_vram_budget_bytes;
        eff_caps.free_vram_bytes = cfg.override_vram_budget_bytes;
    }
    impl_->dev_caps = eff_caps;
    impl_->cfg = compute_auto_config(cfg, eff_caps);
    impl_->stats = RuntimeStats{};
    impl_->stats.async_engine_count = static_cast<uint32_t>(std::max(0, eff_caps.async_engine_count));
    impl_->next_free_vpage = 0u;
    impl_->touch_seq = 1u;
    impl_->cur_submit_batch_id = 1u;
    impl_->current_epoch = 1u;
    impl_->host_backed_count = 0u;
    impl_->disk_backed_count = 0u;
    impl_->hot_in_clock_count = 0u;
    impl_->next_evict_slot = 0u;
    impl_->total_native_bytes = 0ull;
    impl_->native_budget_bytes = 0ull;
    impl_->virtual_pools_initialized = false;
    impl_->pending_compute_df_est = 0ull;
    impl_->inject_zone2_countdown = -1;
    impl_->inject_host_countdown = -1;
    impl_->inject_dma_countdown = -1;
    impl_->inject_disk_countdown = -1;

#ifdef VRAMX_USE_NVRTC
    dlopen("/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0",
           RTLD_NOW | RTLD_GLOBAL);
    VRAMX_CHECK_DRV(cuInit(0));
    VRAMX_CHECK_DRV(cuDeviceGet(&impl_->dev, eff_caps.device_id));
    if (impl_->cfg.use_primary_context) {
        impl_->owns_ctx = false;
        impl_->pushed_primary_ctx = false;
        VRAMX_CHECK_DRV(cuDevicePrimaryCtxRetain(&impl_->ctx, impl_->dev));
        CUcontext cur_ctx = nullptr;
        cuCtxGetCurrent(&cur_ctx);
        if (cur_ctx != impl_->ctx) {
            VRAMX_CHECK_DRV(cuCtxPushCurrent(impl_->ctx));
            impl_->pushed_primary_ctx = true;
        }
    } else {
        impl_->owns_ctx = true;
        impl_->pushed_primary_ctx = false;
        VRAMX_CHECK_DRV(cuCtxCreate(&impl_->ctx, nullptr, 0, impl_->dev));
    }
    VRAMX_CHECK_DRV(cuStreamCreate(&impl_->compute_stream, CU_STREAM_NON_BLOCKING));
    VRAMX_CHECK_DRV(cuStreamCreate(&impl_->h2d_stream, CU_STREAM_NON_BLOCKING));
    VRAMX_CHECK_DRV(cuStreamCreate(&impl_->d2h_stream, CU_STREAM_NON_BLOCKING));
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        VRAMX_CHECK_DRV(cuEventCreate(&impl_->h2d_done[s], CU_EVENT_DISABLE_TIMING));
        VRAMX_CHECK_DRV(cuEventCreate(&impl_->d2h_done[s], CU_EVENT_DISABLE_TIMING));
        VRAMX_CHECK_DRV(cuEventCreate(&impl_->compute_done[s], CU_EVENT_DISABLE_TIMING));
        impl_->h2d_pending[s] = false;
        impl_->d2h_pending[s] = false;
        impl_->compute_pending[s] = false;
        impl_->inflight_h2d_slabs[s] = 0u;
        impl_->prefetch_slot_status[s] = VramxStatus::OK;
    }

    // Compile runtime_kernels.cuh dynamically for live GPU architecture
    std::string pte_src = load_text_file(impl_->cfg.source_dir + "/vramx_pte.cuh");
    std::string slab_src = load_text_file(impl_->cfg.source_dir + "/slab_alloc.cuh");
    std::string bdi_src = load_text_file(impl_->cfg.source_dir + "/bdi_codec.cuh");
    std::string pv_src = load_text_file(impl_->cfg.source_dir + "/page_view.cuh");
    std::string rt_k_src = load_text_file(impl_->cfg.source_dir + "/runtime_kernels.cuh");

    const char* hdr_names[4] = {
        "vramx_pte.cuh", "slab_alloc.cuh", "bdi_codec.cuh", "page_view.cuh"
    };
    const char* hdr_srcs[4] = {
        pte_src.c_str(), slab_src.c_str(), bdi_src.c_str(), pv_src.c_str()
    };

    nvrtcProgram prog{};
    VRAMX_CHECK_NVRTC(nvrtcCreateProgram(
        &prog, rt_k_src.c_str(), "runtime_kernels.cuh", 4, hdr_srcs, hdr_names));
    std::string arch_opt = "--gpu-architecture=sm_" + std::to_string(impl_->live_arch);
    const char* opts[] = {
        arch_opt.c_str(),
        "--std=c++17",
        "-lineinfo",
        "-DVRAMX_DEVICE_ONLY"
    };
    nvrtcResult comp = nvrtcCompileProgram(prog, 4, opts);
    size_t log_sz = 0;
    VRAMX_CHECK_NVRTC(nvrtcGetProgramLogSize(prog, &log_sz));
    if (log_sz > 1) {
        std::string log(log_sz, '\0');
        VRAMX_CHECK_NVRTC(nvrtcGetProgramLog(prog, &log[0]));
        std::printf("[vramx runtime NVRTC log]\n%s\n", log.c_str());
    }
    if (comp != NVRTC_SUCCESS) {
        std::fprintf(stderr, "[vramx] Failed to compile runtime_kernels.cuh via NVRTC!\n");
        std::exit(1);
    }
    size_t cubin_sz = 0;
    VRAMX_CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz);
    VRAMX_CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));
    VRAMX_CHECK_NVRTC(nvrtcDestroyProgram(&prog));

    VRAMX_CHECK_DRV(cuModuleLoadData(&impl_->rt_mod, cubin.data()));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_init, impl_->rt_mod, "vramx_init_runtime_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_checkout, impl_->rt_mod, "vramx_checkout_to_zone1_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_checkout_extent, impl_->rt_mod, "vramx_checkout_extents_to_zone1_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_flush, impl_->rt_mod, "vramx_flush_zone1_to_zone2_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_flush_extent, impl_->rt_mod, "vramx_flush_extents_to_zone2_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_commit_prefetch, impl_->rt_mod, "vramx_commit_prefetched_pages_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_evict_pack, impl_->rt_mod, "vramx_evict_measure_and_pack_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_commit_evict, impl_->rt_mod, "vramx_commit_evicted_ptes_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_restore, impl_->rt_mod, "vramx_restore_ptes_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_reclaim, impl_->rt_mod, "vramx_reclaim_epoch_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_count_unbound, impl_->rt_mod, "vramx_count_unbound_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_compress_linear, impl_->rt_mod, "vramx_compress_linear_pages_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_materialize_linear, impl_->rt_mod, "vramx_materialize_linear_pages_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_reset_ptes, impl_->rt_mod, "vramx_reset_buffer_ptes_kernel"));
#else
    VRAMX_CHECK_RT(cudaSetDevice(eff_caps.device_id));
    VRAMX_CHECK_RT(cudaStreamCreateWithFlags(&impl_->compute_stream, cudaStreamNonBlocking));
    VRAMX_CHECK_RT(cudaStreamCreateWithFlags(&impl_->h2d_stream, cudaStreamNonBlocking));
    VRAMX_CHECK_RT(cudaStreamCreateWithFlags(&impl_->d2h_stream, cudaStreamNonBlocking));
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        VRAMX_CHECK_RT(cudaEventCreateWithFlags(&impl_->h2d_done[s], cudaEventDisableTiming));
        VRAMX_CHECK_RT(cudaEventCreateWithFlags(&impl_->d2h_done[s], cudaEventDisableTiming));
        VRAMX_CHECK_RT(cudaEventCreateWithFlags(&impl_->compute_done[s], cudaEventDisableTiming));
        impl_->h2d_pending[s] = false;
        impl_->d2h_pending[s] = false;
        impl_->compute_pending[s] = false;
        impl_->inflight_h2d_slabs[s] = 0u;
        impl_->prefetch_slot_status[s] = VramxStatus::OK;
    }
#endif

    if (impl_->cfg.enable_native_fast_path) {
        size_t free_b = 0ull, total_b = 0ull;
        impl_->query_vram_info(free_b, total_b);
        if (impl_->cfg.override_vram_budget_bytes > 0ull) {
            free_b = std::min(free_b, impl_->cfg.override_vram_budget_bytes);
        }
        size_t margin = impl_->cfg.native_headroom_margin_bytes;
        impl_->native_budget_bytes = (free_b > margin) ? (free_b - margin) : 0ull;
        impl_->virtual_pools_initialized = false;
    } else {
        impl_->init_virtualized_pools();
    }
    impl_->initialized = true;
}

void Runtime::shutdown() {
    if (!impl_ || !impl_->initialized) return;
    synchronize();

    for (BufferDesc& bd : impl_->buffers) {
        if (bd.native_ptr != nullptr) {
            impl_->dev_free(bd.native_ptr);
            bd.native_ptr = nullptr;
            bd.native_bytes = 0ull;
        }
        for (void* mp : bd.materialized_ptrs) {
            if (mp != nullptr) impl_->dev_free(mp);
        }
        bd.materialized_ptrs.clear();
    }
    impl_->disk_pool.close();
    impl_->h_disk_write_staging.clear();
    impl_->host_evict_fifo.clear();
    impl_->free_vranges.clear();
    impl_->disk_backed_count = 0u;
    impl_->host_backed_count = 0u;
    impl_->total_native_bytes = 0ull;
    impl_->native_budget_bytes = 0ull;

    impl_->dev_free(impl_->d_pte_table); impl_->d_pte_table = nullptr;
    impl_->dev_free(impl_->d_alloc.zone2_base); impl_->d_alloc.zone2_base = nullptr;
    impl_->dev_free(impl_->d_alloc.slabs); impl_->d_alloc.slabs = nullptr;
    impl_->dev_free(impl_->d_alloc.class_avail); impl_->d_alloc.class_avail = nullptr;
    impl_->dev_free(impl_->d_alloc.unbound); impl_->d_alloc.unbound = nullptr;
    impl_->dev_free(impl_->d_alloc.class_bind_lock); impl_->d_alloc.class_bind_lock = nullptr;
    impl_->dev_free(impl_->d_alloc.stats); impl_->d_alloc.stats = nullptr;
    impl_->d_alloc = Zone2SlabAllocator{};
    impl_->dev_free(impl_->d_zone1_base); impl_->d_zone1_base = nullptr;

    for (int i = 0; i < 2; ++i) {
        impl_->dev_free(impl_->d_df_entries[i]); impl_->d_df_entries[i] = nullptr;
        impl_->dev_free(impl_->d_df_queues[i]); impl_->d_df_queues[i] = nullptr;
    }
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        impl_->dev_free(impl_->d_evict_df_entries[s]); impl_->d_evict_df_entries[s] = nullptr;
        impl_->dev_free(impl_->d_evict_df_queues[s]); impl_->d_evict_df_queues[s] = nullptr;
        impl_->dev_free(impl_->d_evict_reclaimed_tmp[s]); impl_->d_evict_reclaimed_tmp[s] = nullptr;
        impl_->host_pinned_free(impl_->h_prefetch_staging[s]); impl_->h_prefetch_staging[s] = nullptr;
        impl_->dev_free(impl_->d_prefetch_staging[s]); impl_->d_prefetch_staging[s] = nullptr;
        impl_->host_pinned_free(impl_->h_prefetch_meta[s]); impl_->h_prefetch_meta[s] = nullptr;
        impl_->dev_free(impl_->d_prefetch_meta[s]); impl_->d_prefetch_meta[s] = nullptr;
        impl_->host_pinned_free(impl_->h_evict_staging[s]); impl_->h_evict_staging[s] = nullptr;
        impl_->dev_free(impl_->d_evict_staging[s]); impl_->d_evict_staging[s] = nullptr;
        impl_->host_pinned_free(impl_->h_evict_meta[s]); impl_->h_evict_meta[s] = nullptr;
        impl_->dev_free(impl_->d_evict_meta[s]); impl_->d_evict_meta[s] = nullptr;
        impl_->host_pinned_free(impl_->h_cand_vpages[s]); impl_->h_cand_vpages[s] = nullptr;
        impl_->dev_free(impl_->d_cand_vpages[s]); impl_->d_cand_vpages[s] = nullptr;
        impl_->host_pinned_free(impl_->h_evict_used_bytes[s]); impl_->h_evict_used_bytes[s] = nullptr;
        impl_->dev_free(impl_->d_evict_used_bytes[s]); impl_->d_evict_used_bytes[s] = nullptr;
        impl_->host_pinned_free(impl_->h_evict_commit_ops[s]); impl_->h_evict_commit_ops[s] = nullptr;
        impl_->dev_free(impl_->d_evict_commit_ops[s]); impl_->d_evict_commit_ops[s] = nullptr;
        impl_->host_pinned_free(impl_->h_checkout_ops[s]); impl_->h_checkout_ops[s] = nullptr;
        impl_->dev_free(impl_->d_checkout_ops[s]); impl_->d_checkout_ops[s] = nullptr;
        impl_->host_pinned_free(impl_->h_checkout_extents[s]); impl_->h_checkout_extents[s] = nullptr;
        impl_->dev_free(impl_->d_checkout_extents[s]); impl_->d_checkout_extents[s] = nullptr;
        impl_->host_pinned_free(impl_->h_prefetch_fail[s]); impl_->h_prefetch_fail[s] = nullptr;
        impl_->dev_free(impl_->d_prefetch_fail[s]); impl_->d_prefetch_fail[s] = nullptr;
        impl_->staged_prefetch[s].clear();
        impl_->pending_evicts[s] = PendingEvictBatch{};
    }
    impl_->dev_free(impl_->d_evict_spill_entries); impl_->d_evict_spill_entries = nullptr;
    impl_->dev_free(impl_->d_evict_spill_queue); impl_->d_evict_spill_queue = nullptr;
    impl_->dev_free(impl_->d_reclaimed_tmp); impl_->d_reclaimed_tmp = nullptr;
    impl_->dev_free(impl_->d_unbound_tmp); impl_->d_unbound_tmp = nullptr;
    impl_->dev_free(impl_->d_fail_tmp); impl_->d_fail_tmp = nullptr;
    impl_->dev_free(impl_->d_inject_alloc_countdown); impl_->d_inject_alloc_countdown = nullptr;
    impl_->host_pinned_free(impl_->h_restore_ops); impl_->h_restore_ops = nullptr;
    impl_->dev_free(impl_->d_restore_ops); impl_->d_restore_ops = nullptr;
    impl_->host_pinned_free(impl_->h_flush_ops); impl_->h_flush_ops = nullptr;
    impl_->dev_free(impl_->d_flush_ops); impl_->d_flush_ops = nullptr;
    impl_->host_pinned_free(impl_->h_flush_extents); impl_->h_flush_extents = nullptr;
    impl_->dev_free(impl_->d_flush_extents); impl_->d_flush_extents = nullptr;
    impl_->host_pinned_free(impl_->h_flush_results); impl_->h_flush_results = nullptr;
    impl_->dev_free(impl_->d_flush_results); impl_->d_flush_results = nullptr;
    impl_->host_pinned_free(impl_->h_host_pool_raw); impl_->h_host_pool_raw = nullptr;

    impl_->page_dir.clear();
    impl_->zone1_meta.clear();
    impl_->free_zone1_frames.clear();
    impl_->clock_ring.clear();
    impl_->ghost_ring.clear();
    impl_->buffers.clear();
    impl_->virtual_pools_initialized = false;

#ifdef VRAMX_USE_NVRTC
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        if (impl_->h2d_done[s]) { cuEventDestroy(impl_->h2d_done[s]); impl_->h2d_done[s] = nullptr; }
        if (impl_->d2h_done[s]) { cuEventDestroy(impl_->d2h_done[s]); impl_->d2h_done[s] = nullptr; }
        if (impl_->compute_done[s]) { cuEventDestroy(impl_->compute_done[s]); impl_->compute_done[s] = nullptr; }
    }
    if (impl_->compute_stream) { cuStreamDestroy(impl_->compute_stream); impl_->compute_stream = nullptr; }
    if (impl_->h2d_stream) { cuStreamDestroy(impl_->h2d_stream); impl_->h2d_stream = nullptr; }
    if (impl_->d2h_stream) { cuStreamDestroy(impl_->d2h_stream); impl_->d2h_stream = nullptr; }
    if (impl_->rt_mod) { cuModuleUnload(impl_->rt_mod); impl_->rt_mod = nullptr; }
    if (impl_->ctx) {
        if (impl_->owns_ctx) {
            cuCtxDestroy(impl_->ctx);
        } else {
            if (impl_->pushed_primary_ctx) {
                CUcontext cur_ctx = nullptr;
                cuCtxGetCurrent(&cur_ctx);
                if (cur_ctx == impl_->ctx) {
                    CUcontext popped = nullptr;
                    cuCtxPopCurrent(&popped);
                }
                impl_->pushed_primary_ctx = false;
            }
            cuDevicePrimaryCtxRelease(impl_->dev);
        }
        impl_->ctx = nullptr;
    }
#else
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        if (impl_->h2d_done[s]) { cudaEventDestroy(impl_->h2d_done[s]); impl_->h2d_done[s] = nullptr; }
        if (impl_->d2h_done[s]) { cudaEventDestroy(impl_->d2h_done[s]); impl_->d2h_done[s] = nullptr; }
        if (impl_->compute_done[s]) { cudaEventDestroy(impl_->compute_done[s]); impl_->compute_done[s] = nullptr; }
    }
    if (impl_->compute_stream) { cudaStreamDestroy(impl_->compute_stream); impl_->compute_stream = nullptr; }
    if (impl_->h2d_stream) { cudaStreamDestroy(impl_->h2d_stream); impl_->h2d_stream = nullptr; }
    if (impl_->d2h_stream) { cudaStreamDestroy(impl_->d2h_stream); impl_->d2h_stream = nullptr; }
#endif
    impl_->initialized = false;
}

uint32_t Runtime::alloc_virtual_range(
        uint32_t num_pages,
        BdiDomain domain,
        CompressionHint hint,
        ExtentHint extent_hint,
        uint32_t& out_base_vpage,
        void** out_native_ptr) {
    assert(impl_->initialized);
    if (out_native_ptr != nullptr) *out_native_ptr = nullptr;

    uint32_t found_vpage = UINT32_MAX;
    if (num_pages > 0u) {
        for (size_t i = 0u; i < impl_->free_vranges.size(); ++i) {
            if (impl_->free_vranges[i].second >= num_pages) {
                found_vpage = impl_->free_vranges[i].first;
                if (impl_->free_vranges[i].second == num_pages) {
                    impl_->free_vranges.erase(impl_->free_vranges.begin() + static_cast<ptrdiff_t>(i));
                } else {
                    impl_->free_vranges[i].first += num_pages;
                    impl_->free_vranges[i].second -= num_pages;
                }
                break;
            }
        }
    }
    if (found_vpage != UINT32_MAX) {
        out_base_vpage = found_vpage;
    } else {
        if (impl_->next_free_vpage + num_pages > impl_->cfg.max_virtual_pages) {
            std::fprintf(stderr, "[vramx] Virtual address space exhausted (%u + %u > %u)\n",
                         impl_->next_free_vpage, num_pages, impl_->cfg.max_virtual_pages);
            std::exit(1);
        }
        out_base_vpage = impl_->next_free_vpage;
        impl_->next_free_vpage += num_pages;
    }

    uint32_t id = static_cast<uint32_t>(impl_->buffers.size());

    void* nat_ptr = nullptr;
    size_t req_bytes = static_cast<size_t>(num_pages) * VRAMX_PAGE_BYTES;
    if (num_pages > 0u && impl_->cfg.enable_native_fast_path && !impl_->virtual_pools_initialized) {
        bool try_native = (hint != CompressionHint::FORCE_COMPRESSED);
        if (try_native) {
            size_t cur_free = 0ull, cur_tot = 0ull;
            impl_->query_vram_info(cur_free, cur_tot);
            size_t margin = impl_->cfg.native_headroom_margin_bytes;
            size_t rem_margin = (cur_free > margin) ? (cur_free - margin) : 0ull;
            if (impl_->total_native_bytes + req_bytes <= impl_->native_budget_bytes &&
                req_bytes <= rem_margin) {
                nat_ptr = impl_->dev_alloc<uint8_t>(req_bytes);
                impl_->memset_zero(nat_ptr, req_bytes);
                impl_->total_native_bytes += req_bytes;
                impl_->stats.native_direct_bytes = impl_->total_native_bytes;
            } else {
                impl_->demote_native_buffers_to_virtualized();
            }
        } else {
            impl_->demote_native_buffers_to_virtualized();
        }
    }

    bool non_auto = (hint != CompressionHint::AUTO);
    BufferDesc bd{};
    bd.base_vpage = out_base_vpage;
    bd.num_pages = num_pages;
    bd.domain = domain;
    bd.hint = hint;
    bd.extent_hint = extent_hint;
    bd.native_ptr = nat_ptr;
    bd.native_bytes = (nat_ptr != nullptr) ? req_bytes : 0ull;
    bd.byte_size = req_bytes;
    bd.freed = false;
    bd.probe_small_done = non_auto;
    bd.probe_done = non_auto;
    impl_->buffers.push_back(std::move(bd));
    if (out_native_ptr != nullptr) *out_native_ptr = nat_ptr;
    return id;
}

uint32_t Runtime::alloc_raw_buffer(
        size_t bytes,
        BdiDomain domain,
        CompressionHint hint,
        ExtentHint extent_hint) {
    assert(impl_->initialized);
    uint32_t num_pages = static_cast<uint32_t>((bytes + VRAMX_PAGE_BYTES - 1ull) / VRAMX_PAGE_BYTES);
    if (num_pages == 0u && bytes > 0ull) num_pages = 1u;
    uint32_t base_vp = 0u;
    uint32_t id = alloc_virtual_range(num_pages, domain, hint, extent_hint, base_vp, nullptr);
    impl_->buffers[id].byte_size = bytes;
    return id;
}

void Runtime::free_buffer(uint32_t buffer_id) {
    if (!impl_ || !impl_->initialized || buffer_id >= impl_->buffers.size()) return;
    BufferDesc& bd = impl_->buffers[buffer_id];
    if (bd.freed) return;
    synchronize();

    if (bd.native_ptr != nullptr) {
        impl_->dev_free(bd.native_ptr);
        if (impl_->total_native_bytes >= bd.native_bytes) {
            impl_->total_native_bytes -= bd.native_bytes;
        } else {
            impl_->total_native_bytes = 0ull;
        }
        impl_->stats.native_direct_bytes = impl_->total_native_bytes;
        bd.native_ptr = nullptr;
        bd.native_bytes = 0ull;
    }
    for (void* mp : bd.materialized_ptrs) {
        if (mp != nullptr) impl_->dev_free(mp);
    }
    bd.materialized_ptrs.clear();

    if (impl_->virtual_pools_initialized && bd.num_pages > 0u) {
        for (uint32_t i = 0u; i < bd.num_pages; ++i) {
            uint32_t vp = bd.base_vpage + i;
            HostPageState* hs = impl_->find_mutable_page_state(vp);
            if (hs == nullptr) continue;
            if (hs->zone1_frame != UINT32_MAX) {
                uint32_t f = hs->zone1_frame;
                impl_->zone1_meta[f].vpage_id = UINT32_MAX;
                impl_->zone1_meta[f].pin_count = 0u;
                impl_->zone1_meta[f].dirty = false;
                impl_->free_zone1_frames.push_back(f);
                hs->zone1_frame = UINT32_MAX;
            }
            if (hs->residency == RES_HOST_BACKED) {
                impl_->host_pool.free_host_slab(hs->host_slab_idx_32B, hs->quantized_bursts);
                if (impl_->host_backed_count > 0u) impl_->host_backed_count--;
            } else if (hs->residency == RES_DISK_BACKED) {
                impl_->disk_pool.free_disk_slab(hs->disk_slab_idx_32B, hs->quantized_bursts);
                if (impl_->disk_backed_count > 0u) impl_->disk_backed_count--;
            }
            if (hs->clock_flags & kClockFlagInClock) {
                if ((hs->clock_flags & kClockFlagHot) && impl_->hot_in_clock_count > 0u) {
                    impl_->hot_in_clock_count--;
                }
            }
            *hs = HostPageState{};
        }

        uint32_t blocks = (bd.num_pages + 255u) / 256u;
        uint32_t epoch = impl_->current_epoch++;
        DeferredFreeQueue* dfq = impl_->d_df_queues[impl_->active_df_idx];
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&bd.base_vpage, &bd.num_pages, &impl_->d_pte_table, &dfq, &epoch};
        VRAMX_CHECK_DRV(cuLaunchKernel(
            impl_->fn_reset_ptes, blocks, 1, 1, 256, 1, 1, 0, impl_->compute_stream, args, nullptr));
#else
        vramx_reset_buffer_ptes_kernel<<<blocks, 256u, 0, impl_->compute_stream>>>(
            bd.base_vpage, bd.num_pages, impl_->d_pte_table, dfq, epoch);
#endif
        impl_->sync_compute();
        impl_->reclaim_deferred_epoch(epoch, -1);
    }

    if (bd.num_pages > 0u) {
        impl_->free_vranges.emplace_back(bd.base_vpage, bd.num_pages);
        if (impl_->free_vranges.size() > 1u) {
            std::sort(impl_->free_vranges.begin(), impl_->free_vranges.end());
            std::vector<std::pair<uint32_t, uint32_t>> merged;
            merged.reserve(impl_->free_vranges.size());
            for (const auto& r : impl_->free_vranges) {
                if (!merged.empty() && merged.back().first + merged.back().second == r.first) {
                    merged.back().second += r.second;
                } else {
                    merged.push_back(r);
                }
            }
            impl_->free_vranges.swap(merged);
        }
    }
    bd.freed = true;
}

size_t Runtime::buffer_bytes(uint32_t buffer_id) const {
    if (!impl_ || !impl_->initialized || buffer_id >= impl_->buffers.size()) return 0ull;
    return impl_->buffers[buffer_id].freed ? 0ull : impl_->buffers[buffer_id].byte_size;
}

VramxStatus Runtime::upload_buffer(
        uint32_t buffer_id,
        const void* src_ptr,
        size_t bytes,
        size_t byte_offset,
        bool src_is_device) {
    if (!impl_ || !impl_->initialized || buffer_id >= impl_->buffers.size()) {
        return VramxStatus::ERR_INVALID_ARG;
    }
    BufferDesc& bd = impl_->buffers[buffer_id];
    if (bd.freed || byte_offset + bytes > bd.byte_size) {
        impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
        return VramxStatus::ERR_INVALID_ARG;
    }
    if (bytes == 0ull) {
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }
    if (src_ptr == nullptr) {
        impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
        return VramxStatus::ERR_INVALID_ARG;
    }

    if (!impl_->virtual_pools_initialized && bd.native_ptr != nullptr) {
        impl_->sync_compute();
        uint8_t* dst = static_cast<uint8_t*>(bd.native_ptr) + byte_offset;
        if (src_is_device) {
            impl_->d2d_sync(dst, src_ptr, bytes);
        } else {
            impl_->h2d_sync(dst, src_ptr, bytes);
        }
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }

    if (!impl_->virtual_pools_initialized) {
        impl_->demote_native_buffers_to_virtualized();
    }

    // Handle arbitrary sub-page offsets via aligned read-modify-write on boundary pages.
    if ((byte_offset % VRAMX_PAGE_BYTES) != 0ull) {
        uint32_t first_rel_pg = static_cast<uint32_t>(byte_offset / VRAMX_PAGE_BYTES);
        uint32_t end_rel_pg = static_cast<uint32_t>((byte_offset + bytes + VRAMX_PAGE_BYTES - 1ull) / VRAMX_PAGE_BYTES);
        size_t span_bytes = static_cast<size_t>(end_rel_pg - first_rel_pg) * VRAMX_PAGE_BYTES;
        size_t span_off = static_cast<size_t>(first_rel_pg) * VRAMX_PAGE_BYTES;
        size_t valid_span = std::min(span_bytes, bd.byte_size - span_off);
        std::vector<uint8_t> h_patch(span_bytes, 0u);
        VramxStatus d_st = download_buffer(buffer_id, h_patch.data(), valid_span, span_off, false);
        if (d_st != VramxStatus::OK) return d_st;
        size_t head_trim = byte_offset - span_off;
        if (src_is_device) {
            impl_->d2h_sync(h_patch.data() + head_trim, src_ptr, bytes);
        } else {
            std::memcpy(h_patch.data() + head_trim, src_ptr, bytes);
        }
        return upload_buffer(buffer_id, h_patch.data(), valid_span, span_off, false);
    }

    synchronize();
    uint32_t rel_page_start = static_cast<uint32_t>(byte_offset / VRAMX_PAGE_BYTES);
    uint32_t total_pages = static_cast<uint32_t>((bytes + VRAMX_PAGE_BYTES - 1ull) / VRAMX_PAGE_BYTES);
    uint32_t max_chunk = std::min<uint32_t>(
        1024u, std::min<uint32_t>(impl_->flush_ops_cap, std::max<uint32_t>(64u, impl_->cfg.zone2_superslabs * 16u)));
    uint8_t* d_stage = nullptr;
    if (!src_is_device) {
        d_stage = impl_->dev_alloc<uint8_t>(static_cast<size_t>(max_chunk) * VRAMX_PAGE_BYTES);
    }

    uint32_t done_pages = 0u;
    VramxStatus ret_status = VramxStatus::OK;
    while (done_pages < total_pages) {
        uint32_t take = std::min(max_chunk, total_pages - done_pages);
        uint32_t vp0 = bd.base_vpage + rel_page_start + done_pages;
        size_t chunk_byte_off = static_cast<size_t>(done_pages) * VRAMX_PAGE_BYTES;
        size_t chunk_valid_bytes = std::min<size_t>(
            static_cast<size_t>(take) * VRAMX_PAGE_BYTES, bytes - chunk_byte_off);

        for (uint32_t i = 0u; i < take; ++i) {
            HostPageState& hs = impl_->get_page_state(vp0 + i);
            if (hs.zone1_frame != UINT32_MAX) {
                uint32_t f = hs.zone1_frame;
                impl_->zone1_meta[f].vpage_id = UINT32_MAX;
                impl_->zone1_meta[f].pin_count = 0u;
                impl_->zone1_meta[f].dirty = false;
                impl_->free_zone1_frames.push_back(f);
                hs.zone1_frame = UINT32_MAX;
            }
            if (hs.residency == RES_HOST_BACKED) {
                impl_->host_pool.free_host_slab(hs.host_slab_idx_32B, hs.quantized_bursts);
                hs.host_slab_idx_32B = 0ull;
                if (impl_->host_backed_count > 0u) impl_->host_backed_count--;
            } else if (hs.residency == RES_DISK_BACKED) {
                impl_->disk_pool.free_disk_slab(hs.disk_slab_idx_32B, hs.quantized_bursts);
                hs.disk_slab_idx_32B = 0ull;
                if (impl_->disk_backed_count > 0u) impl_->disk_backed_count--;
            }
            hs.residency = RES_ZERO_ELIDED;
            hs.quantized_bursts = 0u;
            hs.clock_flags &= ~kClockFlagInFlight;
        }

        uint32_t worst_slabs = std::max(8u, (take + 63u) / 64u + 8u);
        impl_->stats.last_status = VramxStatus::OK;
        impl_->ensure_zone2_headroom(worst_slabs, -1);
        if (impl_->stats.last_status == VramxStatus::ERR_DISK_IO ||
            impl_->stats.last_status == VramxStatus::ERR_OOM_HOST) {
            ret_status = impl_->stats.last_status;
            break;
        }

        const uint8_t* d_in_ptr = nullptr;
        if (src_is_device) {
            d_in_ptr = static_cast<const uint8_t*>(src_ptr) + chunk_byte_off;
        } else {
            impl_->h2d_sync(d_stage, static_cast<const uint8_t*>(src_ptr) + chunk_byte_off, chunk_valid_bytes);
            d_in_ptr = d_stage;
        }

        uint32_t hint_u32 = static_cast<uint32_t>(impl_->effective_hint_for_buffer(bd));
        uint32_t dom_u32 = static_cast<uint32_t>(bd.domain);
        uint32_t remaining = take;
        uint32_t sub_off = 0u;
        while (remaining > 0u) {
            uint32_t cur_vp = vp0 + sub_off;
            const uint8_t* cur_in = d_in_ptr + static_cast<size_t>(sub_off) * VRAMX_PAGE_BYTES;
            uint64_t cur_valid = (chunk_valid_bytes > static_cast<size_t>(sub_off) * VRAMX_PAGE_BYTES)
                ? static_cast<uint64_t>(chunk_valid_bytes - static_cast<size_t>(sub_off) * VRAMX_PAGE_BYTES)
                : 0ull;
            uint32_t blocks = (remaining + 3u) / 4u;
            uint32_t epoch = impl_->current_epoch++;
            DeferredFreeQueue* dfq = impl_->d_df_queues[impl_->active_df_idx];
            impl_->memset_zero_async(impl_->d_fail_tmp, sizeof(uint32_t), STREAM_COMPUTE);
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &cur_vp, &remaining, &cur_in, &cur_valid, &dom_u32, &hint_u32,
                &epoch, &impl_->d_alloc, &impl_->d_pte_table, &impl_->d_flush_results,
                &dfq, &impl_->d_fail_tmp
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                impl_->fn_compress_linear, blocks, 1, 1, 128, 1, 1, 0, impl_->compute_stream, args, nullptr));
#else
            vramx_compress_linear_pages_kernel<<<blocks, 128u, 0, impl_->compute_stream>>>(
                cur_vp, remaining, cur_in, cur_valid, dom_u32, hint_u32, epoch,
                impl_->d_alloc, impl_->d_pte_table, impl_->d_flush_results, dfq, impl_->d_fail_tmp);
#endif
            impl_->sync_compute();
            uint32_t h_fail = 0u;
            impl_->d2h_sync(&h_fail, impl_->d_fail_tmp, sizeof(uint32_t));
            impl_->d2h_sync(impl_->h_flush_results, impl_->d_flush_results, remaining * sizeof(FlushResult));

            uint32_t batch_id = impl_->cur_submit_batch_id++;
            uint32_t first_fail_idx = remaining;
            for (uint32_t i = 0u; i < remaining; ++i) {
                const FlushResult& fr = impl_->h_flush_results[i];
                if (fr.alloc_failed != 0u) {
                    if (first_fail_idx == remaining) first_fail_idx = i;
                    continue;
                }
                HostPageState& hs = impl_->get_page_state(cur_vp + i);
                hs.domain = static_cast<uint8_t>(dom_u32);
                hs.residency = static_cast<uint8_t>(fr.residency);
                hs.codec = static_cast<uint8_t>(fr.codec);
                hs.quantized_bursts = static_cast<uint16_t>(fr.bursts);
                if (fr.residency == RES_VRAM_COMPRESSED) {
                    impl_->touch_clockpro(cur_vp + i, hs, batch_id, true);
                } else {
                    if (hs.clock_flags & kClockFlagInClock) {
                        hs.clock_flags &= ~kClockFlagInClock;
                        if ((hs.clock_flags & kClockFlagHot) && impl_->hot_in_clock_count > 0u) {
                            impl_->hot_in_clock_count--;
                        }
                    }
                }
            }
            impl_->reclaim_deferred_epoch(epoch, -1);

            if (h_fail == 0u) break;

            // Compress retry on tight Zone 2: evict cold pages cleanly and retry failed tail
            impl_->ensure_zone2_headroom(std::max(8u, (remaining + 63u) / 64u + 4u), -1);
            if (first_fail_idx == 0u) {
                if (impl_->query_free_superslabs_now() == 0u && impl_->host_backed_count == 0u) {
                    ret_status = (impl_->stats.last_status != VramxStatus::OK)
                        ? impl_->stats.last_status : VramxStatus::ERR_OOM_VRAM;
                    break;
                }
            }
            // Retry compact contiguous subset starting at first_fail_idx (non-failed earlier skipped/or handled)
            // Compact individual failed gaps directly cleanly by advancing sub_off
            if (first_fail_idx == 0u && remaining > 1u) {
                // Retry half chunks if huge
                sub_off += first_fail_idx;
                remaining -= first_fail_idx;
            } else if (first_fail_idx > 0u) {
                sub_off += first_fail_idx;
                remaining -= first_fail_idx;
            } else {
                // Could not make progress
                ret_status = VramxStatus::ERR_OOM_VRAM;
                break;
            }
        }
        if (ret_status != VramxStatus::OK) break;
        done_pages += take;
    }

    if (d_stage != nullptr) impl_->dev_free(d_stage);
    impl_->stats.last_status = ret_status;
    return ret_status;
}

VramxStatus Runtime::download_buffer(
        uint32_t buffer_id,
        void* dst_ptr,
        size_t bytes,
        size_t byte_offset,
        bool dst_is_device) {
    if (!impl_ || !impl_->initialized || buffer_id >= impl_->buffers.size()) {
        return VramxStatus::ERR_INVALID_ARG;
    }
    BufferDesc& bd = impl_->buffers[buffer_id];
    if (bd.freed || byte_offset + bytes > bd.byte_size) {
        impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
        return VramxStatus::ERR_INVALID_ARG;
    }
    if (bytes == 0ull) {
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }
    if (dst_ptr == nullptr) {
        impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
        return VramxStatus::ERR_INVALID_ARG;
    }

    if (!impl_->virtual_pools_initialized && bd.native_ptr != nullptr) {
        impl_->sync_compute();
        const uint8_t* src = static_cast<const uint8_t*>(bd.native_ptr) + byte_offset;
        if (dst_is_device) {
            impl_->d2d_sync(dst_ptr, src, bytes);
        } else {
            impl_->d2h_sync(dst_ptr, src, bytes);
        }
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }

    if (!impl_->virtual_pools_initialized) {
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }

    synchronize();
    uint32_t first_rel_pg = static_cast<uint32_t>(byte_offset / VRAMX_PAGE_BYTES);
    uint32_t end_rel_pg = static_cast<uint32_t>((byte_offset + bytes + VRAMX_PAGE_BYTES - 1ull) / VRAMX_PAGE_BYTES);
    uint32_t total_pages = end_rel_pg - first_rel_pg;
    uint32_t max_chunk = std::min<uint32_t>(
        1024u, std::min<uint32_t>(impl_->cfg.max_staging_pages, std::max<uint32_t>(64u, impl_->cfg.zone2_superslabs * 16u)));
    uint8_t* d_stage = impl_->dev_alloc<uint8_t>(static_cast<size_t>(max_chunk) * VRAMX_PAGE_BYTES);

    size_t dst_cursor = 0ull;
    uint32_t done_pages = 0u;
    VramxStatus ret_status = VramxStatus::OK;

    while (done_pages < total_pages) {
        uint32_t take = std::min(max_chunk, total_pages - done_pages);
        uint32_t vp0 = bd.base_vpage + first_rel_pg + done_pages;

        // Pin chunk window so internal evictions never evict a page belonging to the active chunk
        std::vector<uint32_t> disk_vps;
        for (uint32_t i = 0u; i < take; ++i) {
            HostPageState& hs = impl_->get_page_state(vp0 + i);
            hs.pinned_window++;
            if (hs.residency == RES_DISK_BACKED) {
                disk_vps.push_back(vp0 + i);
            }
        }

        auto unpin_chunk = [&]() {
            for (uint32_t i = 0u; i < take; ++i) {
                HostPageState& hs = impl_->get_page_state(vp0 + i);
                if (hs.pinned_window > 0u) hs.pinned_window--;
            }
        };

        if (!disk_vps.empty()) {
            VramxStatus dst = impl_->prefetch_disk_pages_to_host(disk_vps);
            if (dst != VramxStatus::OK) {
                unpin_chunk();
                ret_status = dst;
                break;
            }
        }

        std::vector<uint32_t> host_vps;
        for (uint32_t i = 0u; i < take; ++i) {
            const HostPageState* hs = impl_->find_page_state(vp0 + i);
            if (hs != nullptr && hs->residency == RES_HOST_BACKED) {
                host_vps.push_back(vp0 + i);
            }
        }
        if (!host_vps.empty()) {
            bool ok = impl_->launch_prefetch_vpages(host_vps, 0u, impl_->current_epoch++, -1);
            VramxStatus pf_st = impl_->settle_prefetch_slot(0u);
            if (!ok || pf_st != VramxStatus::OK) {
                unpin_chunk();
                ret_status = (pf_st != VramxStatus::OK) ? pf_st : impl_->stats.last_status;
                if (ret_status == VramxStatus::OK) ret_status = VramxStatus::ERR_OOM_VRAM;
                break;
            }
        }

        size_t chunk_global_start = static_cast<size_t>(first_rel_pg + done_pages) * VRAMX_PAGE_BYTES;
        size_t chunk_global_end = chunk_global_start + static_cast<size_t>(take) * VRAMX_PAGE_BYTES;
        size_t copy_start = std::max(chunk_global_start, byte_offset);
        size_t copy_end = std::min(chunk_global_end, byte_offset + bytes);
        size_t copy_len = copy_end - copy_start;
        size_t head_trim = copy_start - chunk_global_start;
        uint64_t valid_bytes = static_cast<uint64_t>(take) * VRAMX_PAGE_BYTES;

        uint32_t blocks = (take + 3u) / 4u;
        impl_->memset_zero_async(impl_->d_fail_tmp, sizeof(uint32_t), STREAM_COMPUTE);
#ifdef VRAMX_USE_NVRTC
        void* args[] = {
            &vp0, &take, &impl_->d_pte_table, &impl_->d_alloc.zone2_base,
            &impl_->d_zone1_base, &d_stage, &valid_bytes, &impl_->d_fail_tmp
        };
        VRAMX_CHECK_DRV(cuLaunchKernel(
            impl_->fn_materialize_linear, blocks, 1, 1, 128, 1, 1, 0, impl_->compute_stream, args, nullptr));
#else
        vramx_materialize_linear_pages_kernel<<<blocks, 128u, 0, impl_->compute_stream>>>(
            vp0, take, impl_->d_pte_table, impl_->d_alloc.zone2_base,
            impl_->d_zone1_base, d_stage, valid_bytes, impl_->d_fail_tmp);
#endif
        impl_->sync_compute();
        uint32_t h_fail = 0u;
        impl_->d2h_sync(&h_fail, impl_->d_fail_tmp, sizeof(uint32_t));
        unpin_chunk();

        if (h_fail > 0u) {
            ret_status = VramxStatus::ERR_PTE_STATE_CONFLICT;
            break;
        }
        if (copy_len > 0ull) {
            if (dst_is_device) {
                impl_->d2d_sync(static_cast<uint8_t*>(dst_ptr) + dst_cursor, d_stage + head_trim, copy_len);
            } else {
                impl_->d2h_sync(static_cast<uint8_t*>(dst_ptr) + dst_cursor, d_stage + head_trim, copy_len);
            }
            dst_cursor += copy_len;
        }
        done_pages += take;
    }

    impl_->dev_free(d_stage);
    impl_->stats.last_status = ret_status;
    return ret_status;
}

void* Runtime::acquire_native_cuda_ptr(uint32_t buffer_id, size_t* out_bytes) {
    if (!impl_ || !impl_->initialized || buffer_id >= impl_->buffers.size()) return nullptr;
    BufferDesc& bd = impl_->buffers[buffer_id];
    if (bd.freed) return nullptr;
    if (out_bytes != nullptr) *out_bytes = bd.byte_size;
    if (bd.byte_size == 0ull) return nullptr;

    if (!impl_->virtual_pools_initialized && bd.native_ptr != nullptr) {
        impl_->sync_compute();
        return bd.native_ptr;
    }

    void* mat = impl_->dev_alloc<uint8_t>(bd.byte_size);
    if (mat == nullptr) return nullptr;
    VramxStatus st = download_buffer(buffer_id, mat, bd.byte_size, 0ull, true);
    if (st != VramxStatus::OK) {
        impl_->dev_free(mat);
        return nullptr;
    }
    bd.materialized_ptrs.push_back(mat);
    return mat;
}

void Runtime::release_native_cuda_ptr(uint32_t buffer_id, void* cuda_ptr, bool dirty_writeback) {
    if (!impl_ || !impl_->initialized || cuda_ptr == nullptr || buffer_id >= impl_->buffers.size()) return;
    BufferDesc& bd = impl_->buffers[buffer_id];
    if (bd.freed) return;
    if (cuda_ptr == bd.native_ptr) {
        impl_->sync_compute();
        return;
    }
    auto it = std::find(bd.materialized_ptrs.begin(), bd.materialized_ptrs.end(), cuda_ptr);
    if (it == bd.materialized_ptrs.end()) return;
    if (dirty_writeback && bd.byte_size > 0ull) {
        (void)upload_buffer(buffer_id, cuda_ptr, bd.byte_size, 0ull, true);
    }
    bd.materialized_ptrs.erase(it);
    impl_->dev_free(cuda_ptr);
}

void Runtime::submit(const std::vector<TileTask>& tasks) {
    (void)try_submit(tasks);
}

VramxStatus Runtime::try_submit(const std::vector<TileTask>& tasks) {
    if (tasks.empty()) {
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }

    // Fast path: bypass batching, Zone 1 staging, and flushes when all referenced buffers
    // are resident as RES_NATIVE_DIRECT in contiguous native VRAM.
    bool all_native = !impl_->virtual_pools_initialized;
    if (all_native) {
        auto check_span = [&](uint32_t buf_id, uint32_t vp_off, uint32_t pg_cnt) {
            if (buf_id >= impl_->buffers.size()) return false;
            const BufferDesc& bd = impl_->buffers[buf_id];
            if (vp_off + pg_cnt > bd.num_pages) return false;
            if (bd.native_ptr == nullptr) {
                all_native = false;
            }
            return true;
        };
        for (const TileTask& t : tasks) {
            if (t.page_count > 0u && !check_span(t.buffer_id, t.vpage_offset, t.page_count)) {
                impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
                return VramxStatus::ERR_INVALID_ARG;
            }
            for (const TileSpan& sp : t.extra_spans) {
                if (sp.page_count > 0u && !check_span(sp.buffer_id, sp.vpage_offset, sp.page_count)) {
                    impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
                    return VramxStatus::ERR_INVALID_ARG;
                }
            }
            if (!all_native) break;
        }
    }

    if (all_native) {
        for (const TileTask& t : tasks) {
            if (t.launch_fn) {
                t.launch_fn(*this, 0u, compute_stream());
            }
        }
        impl_->sync_compute();
        impl_->stats.batches_executed++;
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }

    if (!impl_->virtual_pools_initialized) {
        impl_->demote_native_buffers_to_virtualized();
    }

    auto combine_access_mode = [](AccessMode old_m, AccessMode new_m) -> AccessMode {
        if (old_m == ACCESS_READ_ONLY) return new_m;
        if (new_m == ACCESS_READ_ONLY) return old_m;
        if ((old_m == ACCESS_WRITE_DISCARD && new_m == ACCESS_READ_WRITE) ||
            (old_m == ACCESS_READ_WRITE && new_m == ACCESS_WRITE_DISCARD)) {
            return ACCESS_READ_WRITE;
        }
        if (new_m == ACCESS_WRITE_ZONE2_DIRECT) return ACCESS_WRITE_ZONE2_DIRECT;
        return old_m;
    };

    auto merge_mode_extent = [&](std::vector<ExtentSpan>& exts,
                                 uint32_t s, uint32_t e,
                                 AccessMode mode, uint32_t buf_id) {
        if (s >= e) return;
        if (exts.empty()) {
            exts.push_back(ExtentSpan{s, e - s, mode, buf_id});
            return;
        }
        uint32_t back_end = exts.back().start_vpage + exts.back().count;
        if (s >= back_end) {
            if (s == back_end && exts.back().mode == mode && exts.back().buffer_id == buf_id) {
                exts.back().count += (e - s);
            } else {
                exts.push_back(ExtentSpan{s, e - s, mode, buf_id});
            }
            return;
        }
        auto it = std::lower_bound(
            exts.begin(), exts.end(), s,
            [](const ExtentSpan& a, uint32_t val) {
                return (a.start_vpage + a.count) < val;
            });
        std::vector<ExtentSpan> rep;
        uint32_t cur = s;
        auto push_piece = [&](uint32_t ps, uint32_t pc, AccessMode pm, uint32_t pbuf) {
            if (pc == 0u) return;
            if (!rep.empty() &&
                rep.back().start_vpage + rep.back().count == ps &&
                rep.back().mode == pm && rep.back().buffer_id == pbuf) {
                rep.back().count += pc;
            } else {
                rep.push_back(ExtentSpan{ps, pc, pm, pbuf});
            }
        };

        auto erase_begin = it;
        while (it != exts.end() && it->start_vpage <= e) {
            uint32_t is = it->start_vpage;
            uint32_t ie = it->start_vpage + it->count;
            if (is < cur) {
                push_piece(is, cur - is, it->mode, it->buffer_id);
            }
            if (cur < std::min(is, e)) {
                push_piece(cur, std::min(is, e) - cur, mode, buf_id);
                cur = std::min(is, e);
            }
            uint32_t os = std::max(is, cur);
            uint32_t oe = std::min(ie, e);
            if (oe > os) {
                AccessMode cm = combine_access_mode(it->mode, mode);
                push_piece(os, oe - os, cm, buf_id);
                cur = oe;
            }
            if (ie > oe && oe >= s) {
                push_piece(oe, ie - oe, it->mode, it->buffer_id);
            }
            ++it;
        }
        if (cur < e) {
            push_piece(cur, e - cur, mode, buf_id);
        }
        size_t pos = static_cast<size_t>(erase_begin - exts.begin());
        exts.erase(erase_begin, it);
        exts.insert(exts.begin() + static_cast<ptrdiff_t>(pos), rep.begin(), rep.end());
    };

    const uint32_t z2_worst_pages = std::max(
        1u, (impl_->cfg.zone2_superslabs * VRAMX_SUPERSLAB_BYTES) / VRAMX_PAGE_BYTES);
    const uint32_t max_batch_total_pages = std::max(1u, z2_worst_pages / (kPipelineDepth + 1u));
    const uint32_t max_batch_write_pages = std::max(1u, impl_->cfg.zone1_frames / 2u);
    const uint32_t max_batch_direct_pages = std::max(1u, std::min(z2_worst_pages / 8u, 32768u));

    std::vector<PreparedBatch> batches;
    PreparedBatch cur_batch;
    IntervalSet batch_all;
    IntervalSet batch_write;
    IntervalSet batch_direct;

    auto flush_cur_batch = [&]() {
        if (cur_batch.tasks.empty()) return;
        batches.push_back(std::move(cur_batch));
        cur_batch = PreparedBatch{};
        batch_all.clear();
        batch_write.clear();
        batch_direct.clear();
    };

    auto for_each_span = [&](const TileTask& t, auto&& fn) {
        if (t.page_count > 0u) {
            fn(t.buffer_id, t.vpage_offset, t.page_count, t.access_mode);
        }
        for (const TileSpan& sp : t.extra_spans) {
            if (sp.page_count > 0u) {
                fn(sp.buffer_id, sp.vpage_offset, sp.page_count, sp.access_mode);
            }
        }
    };

    for (const TileTask& t : tasks) {
        uint32_t new_total = 0u;
        uint32_t new_writes = 0u;
        uint32_t new_direct = 0u;
        for_each_span(t, [&](uint32_t buf_id, uint32_t vp_off, uint32_t pg_cnt, AccessMode mode) {
            assert(buf_id < impl_->buffers.size());
            BufferDesc& bd = impl_->buffers[buf_id];
            assert(vp_off + pg_cnt <= bd.num_pages);
            bd.total_spans_submitted++;
            if (pg_cnt < 16u) bd.small_spans_submitted++;

            uint32_t s = bd.base_vpage + vp_off;
            uint32_t e = s + pg_cnt;
            new_total += batch_all.count_new(s, e);
            if (mode == ACCESS_WRITE_ZONE2_DIRECT) {
                new_direct += batch_direct.count_new(s, e);
            } else if (mode != ACCESS_READ_ONLY) {
                new_writes += batch_write.count_new(s, e);
            }
        });

        if (!cur_batch.tasks.empty() &&
            (batch_all.total_count + new_total > max_batch_total_pages ||
             batch_write.total_count + new_writes > max_batch_write_pages ||
             batch_direct.total_count + new_direct > max_batch_direct_pages)) {
            flush_cur_batch();
        }

        cur_batch.tasks.push_back(&t);
        for_each_span(t, [&](uint32_t buf_id, uint32_t vp_off, uint32_t pg_cnt, AccessMode mode) {
            const BufferDesc& bd = impl_->buffers[buf_id];
            uint32_t s = bd.base_vpage + vp_off;
            uint32_t e = s + pg_cnt;
            batch_all.add(s, e);
            if (mode == ACCESS_WRITE_ZONE2_DIRECT) {
                batch_direct.add(s, e);
            } else if (mode != ACCESS_READ_ONLY) {
                batch_write.add(s, e);
            }
            merge_mode_extent(cur_batch.unique_extents, s, e, mode, buf_id);
        });
    }
    flush_cur_batch();

    auto pin_batch_window = [&](const PreparedBatch& b_ref, int delta) {
        for (const ExtentSpan& ex : b_ref.unique_extents) {
            for (uint32_t i = 0u; i < ex.count; ++i) {
                HostPageState& hs = impl_->get_page_state(ex.start_vpage + i);
                if (delta > 0) {
                    hs.pinned_window += static_cast<uint32_t>(delta);
                } else if (hs.pinned_window >= static_cast<uint32_t>(-delta)) {
                    hs.pinned_window -= static_cast<uint32_t>(-delta);
                }
            }
        }
    };

    struct BatchExecSlot {
        bool active = false;
        size_t batch_idx = 0u;
        uint32_t epoch = 0u;
        uint32_t batch_id = 0u;
        bool prefetched = false;
        std::vector<uint32_t> pinned_z1;
    };
    BatchExecSlot exec_slots[kPipelineDepth]{};

    VramxStatus submit_status = VramxStatus::OK;
    auto settle_compute_slot = [&](uint32_t s) {
        if (!exec_slots[s].active) return;
        impl_->wait_compute_event(s);
        VramxStatus pf_st = impl_->settle_prefetch_slot(s);
        if (pf_st != VramxStatus::OK && submit_status == VramxStatus::OK) {
            submit_status = pf_st;
        }
        impl_->stats.batches_executed++;
        for (uint32_t f : exec_slots[s].pinned_z1) {
            if (impl_->zone1_meta[f].pin_count > 0u) {
                impl_->zone1_meta[f].pin_count--;
            }
        }
        exec_slots[s].pinned_z1.clear();
        pin_batch_window(batches[exec_slots[s].batch_idx], -1);
        impl_->commit_direct_zone2_for_batch(batches[exec_slots[s].batch_idx], exec_slots[s].batch_id);
        exec_slots[s].active = false;
    };

    const size_t N = batches.size();
    const size_t prime_cnt = std::min<size_t>(2u, N);
    for (size_t k = 0; k < prime_cnt; ++k) {
        uint32_t sk = static_cast<uint32_t>(k % kPipelineDepth);
        pin_batch_window(batches[k], +1);
        exec_slots[sk].prefetched = impl_->launch_prefetch_for_batch(
            batches[k], sk, impl_->current_epoch + static_cast<uint32_t>(k), -1);
        if (impl_->prefetch_slot_status[sk] != VramxStatus::OK) {
            submit_status = impl_->prefetch_slot_status[sk];
            impl_->prefetch_slot_status[sk] = VramxStatus::OK;
            pin_batch_window(batches[k], -1);
            for (size_t j = 0; j < k; ++j) {
                uint32_t sj = static_cast<uint32_t>(j % kPipelineDepth);
                impl_->settle_prefetch_slot(sj);
                pin_batch_window(batches[j], -1);
            }
            impl_->settle_all_pending_evicts();
            impl_->reclaim_deferred_epoch(impl_->current_epoch, -1);
            impl_->stats.last_status = submit_status;
            return submit_status;
        }
    }

    const size_t soft_z2_pages = static_cast<size_t>(impl_->cfg.zone2_superslabs) * 96u;
    for (size_t b = 0; b < N; ++b) {
        uint32_t cur = static_cast<uint32_t>(b % kPipelineDepth);
        if (exec_slots[cur].prefetched) {
            if (impl_->inject_zone2_countdown >= 0 || impl_->inject_dma_countdown >= 0 ||
                impl_->prefetch_slot_status[cur] != VramxStatus::OK) {
                VramxStatus pf_st = impl_->settle_prefetch_slot(cur);
                if (pf_st != VramxStatus::OK) {
                    submit_status = pf_st;
                    break;
                }
            } else {
                impl_->compute_wait_on_h2d_event(cur);
            }
            exec_slots[cur].prefetched = false;
        }

        // Ensure Zone 1 frames before checking out Batch b
        uint32_t needed_z1 = impl_->count_batch_new_zone1(batches[b]);
        if (impl_->free_zone1_frames.size() < needed_z1 && b >= 1u) {
            uint32_t prev_s = static_cast<uint32_t>((b - 1u) % kPipelineDepth);
            settle_compute_slot(prev_s);
            impl_->reclaim_deferred_epoch(impl_->current_epoch);
        }

        // Settle active slots first if any Zone 2 direct write touches a pinned Zone 1 frame
        for (const ExtentSpan& ex : batches[b].unique_extents) {
            if (ex.mode != ACCESS_WRITE_ZONE2_DIRECT) continue;
            bool need_unpin = false;
            for (uint32_t i = 0u; i < ex.count; ++i) {
                const HostPageState* hs = impl_->find_page_state(ex.start_vpage + i);
                if (hs != nullptr && hs->zone1_frame != UINT32_MAX &&
                    impl_->zone1_meta[hs->zone1_frame].pin_count > 0u) {
                    need_unpin = true;
                    break;
                }
            }
            if (need_unpin) {
                for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
                    settle_compute_slot(s);
                }
                break;
            }
        }

        uint32_t batch_epoch = impl_->current_epoch++;
        uint32_t batch_id = impl_->cur_submit_batch_id++;
        int last_active_slot = (b >= 1u && exec_slots[(b - 1u) % kPipelineDepth].active)
            ? static_cast<int>((b - 1u) % kPipelineDepth)
            : -1;
        impl_->prepare_direct_zone2_for_batch(batches[b], last_active_slot);
        VramxStatus chk_st = impl_->checkout_batch_to_zone1(batches[b], exec_slots[cur].pinned_z1, cur);
        if (chk_st != VramxStatus::OK) {
            submit_status = chk_st;
            pin_batch_window(batches[b], -1);
            if (b + 1u < N) pin_batch_window(batches[b + 1u], -1);
            break;
        }

        // Launch Batch b kernels on compute_stream
        for (const TileTask* tp : batches[b].tasks) {
            if (tp->launch_fn) {
                tp->launch_fn(*this, static_cast<uint32_t>(b), compute_stream());
            }
        }

#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventRecord(impl_->compute_done[cur], impl_->compute_stream));
#else
        VRAMX_CHECK_RT(cudaEventRecord(impl_->compute_done[cur], impl_->compute_stream));
#endif
        impl_->compute_pending[cur] = true;
        exec_slots[cur].active = true;
        exec_slots[cur].batch_idx = b;
        exec_slots[cur].epoch = batch_epoch;
        exec_slots[cur].batch_id = batch_id;

        // While Batch b executes on compute_stream: settle Batch b-1, queue prefetch(b+2) on
        // h2d_stream, and kick non-blocking cold eviction on d2h_stream when Zone 2 fills.
        if (b >= 1u) {
            uint32_t prev_s = static_cast<uint32_t>((b - 1u) % kPipelineDepth);
            settle_compute_slot(prev_s);
        }

        if (b + 2u < N) {
            uint32_t next2_s = static_cast<uint32_t>((b + 2u) % kPipelineDepth);
            settle_compute_slot(next2_s);
            pin_batch_window(batches[b + 2u], +1);
            exec_slots[next2_s].prefetched = impl_->launch_prefetch_for_batch(
                batches[b + 2u], next2_s, impl_->current_epoch + 1u, static_cast<int>(cur));
            if (impl_->prefetch_slot_status[next2_s] != VramxStatus::OK) {
                submit_status = impl_->prefetch_slot_status[next2_s];
                pin_batch_window(batches[b + 2u], -1);
                if (b + 1u < N) pin_batch_window(batches[b + 1u], -1);
                break;
            }
        }

        if (impl_->clock_ring.size() > soft_z2_pages) {
            uint32_t e_slot = impl_->next_evict_slot;
            if (!impl_->pending_evicts[e_slot].active) {
                impl_->next_evict_slot = (e_slot + 1u) % kPipelineDepth;
                impl_->launch_evict_slot_async(
                    impl_->cfg.max_staging_pages, e_slot, static_cast<int>(cur));
            }
        }

        // Reclaim deferred frees only when approaching queue capacity or Zone 1 needs flushing
        if (impl_->pending_compute_df_est >= impl_->cfg.deferred_queue_capacity / 2u ||
            impl_->free_zone1_frames.size() < impl_->cfg.zone1_low_watermark) {
            impl_->reclaim_deferred_epoch(batch_epoch, static_cast<int>(cur));
            if (impl_->free_zone1_frames.size() < impl_->cfg.zone1_low_watermark) {
                VramxStatus fst = impl_->flush_zone1_internal(true);
                if (fst != VramxStatus::OK) {
                    submit_status = fst;
                    if (b + 1u < N) pin_batch_window(batches[b + 1u], -1);
                    if (b + 2u < N) pin_batch_window(batches[b + 2u], -1);
                    break;
                }
            }
        }
    }

    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        settle_compute_slot(s);
        VramxStatus pf_st = impl_->settle_prefetch_slot(s);
        if (pf_st != VramxStatus::OK && submit_status == VramxStatus::OK) {
            submit_status = pf_st;
        }
    }
    impl_->settle_all_pending_evicts();
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        if (impl_->pending_evicts[s].status != VramxStatus::OK && submit_status == VramxStatus::OK) {
            submit_status = impl_->pending_evicts[s].status;
        }
        impl_->pending_evicts[s].status = VramxStatus::OK;
    }
    impl_->reclaim_deferred_epoch(impl_->current_epoch, -1);

    uint32_t h_fail = 0u;
    impl_->d2h_sync(&h_fail, impl_->d_fail_tmp, sizeof(uint32_t));
    if (h_fail > 0u) {
        if (impl_->inject_zone2_countdown < 0) {
            impl_->stats.runtime_errors += h_fail;
        }
        impl_->memset_zero(impl_->d_fail_tmp, sizeof(uint32_t));
    }
    impl_->stats.last_status = submit_status;
    return submit_status;
}

void Runtime::flush_zone1() {
    (void)try_flush_zone1();
}

VramxStatus Runtime::try_flush_zone1() {
    synchronize();
    if (!impl_->virtual_pools_initialized) {
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }
    VramxStatus st = impl_->flush_zone1_internal(true);
    impl_->stats.last_status = st;
    return st;
}

void Runtime::evict_cold_vram_to_host(uint32_t target_pages) {
    (void)try_evict_cold_vram_to_host(target_pages);
}

VramxStatus Runtime::try_evict_cold_vram_to_host(uint32_t target_pages) {
    synchronize();
    if (!impl_->virtual_pools_initialized) {
        impl_->stats.last_status = VramxStatus::OK;
        return VramxStatus::OK;
    }
    VramxStatus ev_st = VramxStatus::OK;
    impl_->evict_cold_batch(target_pages, &ev_st);
    impl_->reclaim_all_evict_deferred(impl_->current_epoch);
    impl_->reclaim_deferred_epoch(impl_->current_epoch, -1);
    impl_->stats.last_status = ev_st;
    return ev_st;
}

void Runtime::inject_fail_after_n_zone2_allocs(int32_t countdown) {
    impl_->inject_zone2_countdown = countdown;
    impl_->sync_zone2_fault_injection();
}

void Runtime::inject_fail_host_alloc(int32_t countdown) {
    impl_->inject_host_countdown = countdown;
}

void Runtime::inject_fail_dma_op(int32_t countdown) {
    impl_->inject_dma_countdown = countdown;
}

void Runtime::inject_fail_disk_io(int32_t countdown) {
    impl_->inject_disk_countdown = countdown;
}

void Runtime::clear_fault_injections() {
    impl_->inject_zone2_countdown = -1;
    impl_->inject_host_countdown = -1;
    impl_->inject_dma_countdown = -1;
    impl_->inject_disk_countdown = -1;
    impl_->sync_zone2_fault_injection();
}

DeviceCapabilities Runtime::device_capabilities() const {
    return impl_->dev_caps;
}

RuntimeConfig Runtime::resolved_config() const {
    return impl_->cfg;
}

VramxStatus Runtime::last_status() const {
    return impl_->stats.last_status;
}

bool Runtime::set_kernel_max_dynamic_smem(void* kernel_or_fn, uint32_t smem_bytes) {
    if (kernel_or_fn == nullptr) return false;
    if (smem_bytes <= static_cast<uint32_t>(impl_->dev_caps.max_smem_per_block)) {
        return true;
    }
    if (smem_bytes > static_cast<uint32_t>(impl_->dev_caps.max_smem_per_block_optin)) {
        impl_->stats.last_status = VramxStatus::ERR_INVALID_ARG;
        return false;
    }
#ifdef VRAMX_USE_NVRTC
    CUresult r = cuFuncSetAttribute(
        reinterpret_cast<CUfunction>(kernel_or_fn),
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        static_cast<int>(smem_bytes));
    return r == CUDA_SUCCESS;
#else
    cudaError_t r = cudaFuncSetAttribute(
        kernel_or_fn,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    return r == cudaSuccess;
#endif
}

void Runtime::reclaim_deferred() {
    synchronize();
    if (!impl_->virtual_pools_initialized) return;
    impl_->reclaim_all_evict_deferred(impl_->current_epoch);
    impl_->reclaim_deferred_epoch(impl_->current_epoch, -1);
}

void Runtime::synchronize() {
    impl_->sync_compute();
    impl_->sync_h2d();
    impl_->sync_d2h();
    if (impl_->virtual_pools_initialized) {
        impl_->settle_all_pending_evicts();
        for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
            impl_->settle_prefetch_slot(s);
        }
    }
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        impl_->h2d_pending[s] = false;
        impl_->d2h_pending[s] = false;
        impl_->compute_pending[s] = false;
        impl_->inflight_h2d_slabs[s] = 0u;
        impl_->pending_evicts[s].status = VramxStatus::OK;
    }
}

uint32_t Runtime::query_free_zone2_superslabs() {
    return impl_->query_free_superslabs_now();
}

RuntimeStats Runtime::get_stats() {
    synchronize();
    RuntimeStats out = impl_->stats;
    out.virtualized_active = impl_->virtual_pools_initialized;
    out.zone2_total_superslabs = impl_->virtual_pools_initialized ? impl_->cfg.zone2_superslabs : 0u;
    out.native_direct_bytes = impl_->total_native_bytes;
    if (!impl_->virtual_pools_initialized) {
        return out;
    }
    out.free_zone1_frames = static_cast<uint32_t>(impl_->free_zone1_frames.size());
    out.active_zone1_frames = impl_->cfg.zone1_frames - out.free_zone1_frames;
    out.free_zone2_superslabs = impl_->query_free_superslabs_now();
    out.host_backed_pages = impl_->host_backed_count;
    out.host_pool_used_bytes = impl_->host_pool.used_bytes();
    out.disk_backed_pages = impl_->disk_backed_count;
    out.peak_disk_used_bytes = std::max(out.peak_disk_used_bytes, impl_->disk_pool.peak_used_bytes());
    out.io_uring_active = impl_->disk_pool.io_uring_active();
    impl_->d2h_sync(&out.alloc_stats, impl_->d_alloc.stats, sizeof(AllocStats));
    DeferredFreeQueue h_q{};
    impl_->d2h_sync(&h_q, impl_->d_df_queues[impl_->active_df_idx], sizeof(DeferredFreeQueue));
    out.deferred_overflow_errors += h_q.overflow_errors;
    for (uint32_t s = 0u; s < kPipelineDepth; ++s) {
        if (impl_->d_evict_df_queues[s] != nullptr) {
            DeferredFreeQueue h_evq{};
            impl_->d2h_sync(&h_evq, impl_->d_evict_df_queues[s], sizeof(DeferredFreeQueue));
            out.deferred_overflow_errors += h_evq.overflow_errors;
        }
    }
    return out;
}

void Runtime::set_buffer_compression_hint(uint32_t buffer_id, CompressionHint hint) {
    assert(impl_->initialized && buffer_id < impl_->buffers.size());
    bool non_auto = (hint != CompressionHint::AUTO);
    impl_->buffers[buffer_id].hint = hint;
    impl_->buffers[buffer_id].flush_eval_count = 0u;
    impl_->buffers[buffer_id].flush_raw_count = 0u;
    impl_->buffers[buffer_id].auto_uncompressed = false;
    impl_->buffers[buffer_id].probe_small_done = non_auto;
    impl_->buffers[buffer_id].probe_done = non_auto;
    if (hint == CompressionHint::FORCE_COMPRESSED && !impl_->virtual_pools_initialized) {
        impl_->demote_native_buffers_to_virtualized();
    }
}

void Runtime::set_buffer_extent_hint(uint32_t buffer_id, ExtentHint hint) {
    assert(impl_->initialized && buffer_id < impl_->buffers.size());
    impl_->buffers[buffer_id].extent_hint = hint;
}

void* Runtime::device_native_ptr(uint32_t buffer_id) const {
    assert(impl_->initialized && buffer_id < impl_->buffers.size());
    return impl_->buffers[buffer_id].native_ptr;
}

bool Runtime::is_buffer_native_direct(uint32_t buffer_id) const {
    assert(impl_->initialized && buffer_id < impl_->buffers.size());
    return impl_->buffers[buffer_id].native_ptr != nullptr;
}

CompressionHint Runtime::effective_compression_hint(uint32_t buffer_id) const {
    assert(impl_->initialized && buffer_id < impl_->buffers.size());
    return impl_->effective_hint_for_buffer(impl_->buffers[buffer_id]);
}

ExtentHint Runtime::effective_extent_hint(uint32_t buffer_id) const {
    assert(impl_->initialized && buffer_id < impl_->buffers.size());
    return impl_->effective_extent_hint_for_buffer(impl_->buffers[buffer_id]);
}

VramxPTE* Runtime::device_pte_table() const { return impl_->d_pte_table; }
uint8_t* Runtime::device_zone2_base() const { return impl_->d_alloc.zone2_base; }
uint8_t* Runtime::device_zone1_base() const { return impl_->d_zone1_base; }
Zone2SlabAllocator Runtime::device_allocator() const { return impl_->d_alloc; }
DeferredFreeQueue* Runtime::device_deferred_queue() const {
    return impl_->d_df_queues[impl_->active_df_idx];
}
uint32_t* Runtime::device_fail_counter() const { return impl_->d_fail_tmp; }
void* Runtime::compute_stream() const { return reinterpret_cast<void*>(impl_->compute_stream); }
void* Runtime::copy_stream() const { return reinterpret_cast<void*>(impl_->h2d_stream); }
void* Runtime::h2d_stream() const { return reinterpret_cast<void*>(impl_->h2d_stream); }
void* Runtime::d2h_stream() const { return reinterpret_cast<void*>(impl_->d2h_stream); }
uint32_t Runtime::current_epoch() const { return impl_->current_epoch; }

#ifdef VRAMX_USE_NVRTC
void* Runtime::compile_cuda_module(const std::string& cu_file_path) {
    std::string pte_src = load_text_file(impl_->cfg.source_dir + "/vramx_pte.cuh");
    std::string slab_src = load_text_file(impl_->cfg.source_dir + "/slab_alloc.cuh");
    std::string bdi_src = load_text_file(impl_->cfg.source_dir + "/bdi_codec.cuh");
    std::string pv_src = load_text_file(impl_->cfg.source_dir + "/page_view.cuh");
    std::string rt_k_src = load_text_file(impl_->cfg.source_dir + "/runtime_kernels.cuh");
    std::string user_src = load_text_file(cu_file_path);

    std::vector<const char*> hdr_names = {
        "vramx_pte.cuh", "slab_alloc.cuh", "bdi_codec.cuh", "page_view.cuh", "runtime_kernels.cuh"
    };
    std::vector<const char*> hdr_srcs = {
        pte_src.c_str(), slab_src.c_str(), bdi_src.c_str(), pv_src.c_str(), rt_k_src.c_str()
    };
    std::string sb_src;
    {
        std::ifstream ifs_sb(impl_->cfg.source_dir + "/shared_basis_1t.cuh", std::ios::binary);
        if (ifs_sb) {
            std::ostringstream oss_sb;
            oss_sb << ifs_sb.rdbuf();
            sb_src = oss_sb.str();
            hdr_names.push_back("shared_basis_1t.cuh");
            hdr_srcs.push_back(sb_src.c_str());
        }
    }

    nvrtcProgram prog{};
    VRAMX_CHECK_NVRTC(nvrtcCreateProgram(
        &prog, user_src.c_str(), cu_file_path.c_str(),
        static_cast<int>(hdr_names.size()), hdr_srcs.data(), hdr_names.data()));
    std::string inc_opt = "-I" + impl_->cfg.source_dir;
    std::string arch_opt = "--gpu-architecture=sm_" + std::to_string(impl_->live_arch);
    const char* opts[] = {
        arch_opt.c_str(),
        "--std=c++17",
        "-lineinfo",
        "-DVRAMX_DEVICE_ONLY",
        inc_opt.c_str()
    };
    nvrtcResult comp = nvrtcCompileProgram(prog, 5, opts);
    size_t log_sz = 0;
    VRAMX_CHECK_NVRTC(nvrtcGetProgramLogSize(prog, &log_sz));
    if (log_sz > 1) {
        std::string log(log_sz, '\0');
        VRAMX_CHECK_NVRTC(nvrtcGetProgramLog(prog, &log[0]));
        std::printf("[vramx user NVRTC log]\n%s\n", log.c_str());
    }
    if (comp != NVRTC_SUCCESS) {
        std::fprintf(stderr, "[vramx] User CUDA NVRTC compilation failed: %s\n", cu_file_path.c_str());
        std::exit(1);
    }
    size_t cubin_sz = 0;
    VRAMX_CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz);
    VRAMX_CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));
    VRAMX_CHECK_NVRTC(nvrtcDestroyProgram(&prog));

    CUmodule mod{};
    VRAMX_CHECK_DRV(cuModuleLoadData(&mod, cubin.data()));
    return reinterpret_cast<void*>(mod);
}

void Runtime::unload_cuda_module(void* module_handle) {
    if (module_handle != nullptr) {
        VRAMX_CHECK_DRV(cuModuleUnload(reinterpret_cast<CUmodule>(module_handle)));
    }
}

void* Runtime::get_kernel_function(void* module_handle, const char* kernel_name) {
    CUmodule mod = reinterpret_cast<CUmodule>(module_handle);
    CUfunction fn{};
    VRAMX_CHECK_DRV(cuModuleGetFunction(&fn, mod, kernel_name));
    return reinterpret_cast<void*>(fn);
}

void Runtime::launch_function(
        void* fn_handle,
        uint32_t grid_x,
        uint32_t block_x,
        uint32_t shared_bytes,
        void* stream_handle,
        void** args) {
    if (shared_bytes > static_cast<uint32_t>(impl_->dev_caps.max_smem_per_block)) {
        (void)set_kernel_max_dynamic_smem(fn_handle, shared_bytes);
    }
    CUfunction fn = reinterpret_cast<CUfunction>(fn_handle);
    CUstream stream = reinterpret_cast<CUstream>(stream_handle);
    VRAMX_CHECK_DRV(cuLaunchKernel(
        fn, grid_x, 1, 1, block_x, 1, 1, shared_bytes, stream, args, nullptr));
}

void Runtime::launch_kernel(
        void* module_handle,
        const char* kernel_name,
        uint32_t grid_x,
        uint32_t block_x,
        uint32_t shared_bytes,
        void* stream_handle,
        void** args) {
    void* fn_handle = get_kernel_function(module_handle, kernel_name);
    launch_function(fn_handle, grid_x, block_x, shared_bytes, stream_handle, args);
}
#endif

} // namespace vramx
