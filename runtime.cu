#include "runtime.hpp"
#include "runtime_kernels.cuh"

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
class HostSlabPool {
public:
    void init(uint8_t* pinned_base, uint64_t pool_bytes) {
        base_ = pinned_base;
        max_superslabs_ = pool_bytes / VRAMX_SUPERSLAB_BYTES;
        next_superslab_ = 0ull;
        used_bytes_ = 0ull;
        for (uint32_t c = 0u; c < VRAMX_NUM_SIZE_CLASSES; ++c) {
            free_lists_[c].clear();
        }
    }

    uint64_t alloc_host_slab(uint32_t raw_bursts) {
        int cls = burst_to_size_class(raw_bursts);
        if (cls < 0) return UINT64_MAX;
        uint32_t cb = size_class_bursts(cls);

        if (free_lists_[cls].empty()) {
            if (next_superslab_ >= max_superslabs_) {
                return UINT64_MAX;
            }
            uint64_t ss_idx = next_superslab_++;
            uint64_t base_burst = ss_idx << VRAMX_SUPERSLAB_SHIFT;
            uint32_t n_slots = slots_in_superslab(cls);
            free_lists_[cls].reserve(n_slots);
            // Push in reverse so low addresses pop first
            for (uint32_t i = n_slots; i > 0u; --i) {
                free_lists_[cls].push_back(base_burst + static_cast<uint64_t>(i - 1u) * cb);
            }
        }
        uint64_t slab_idx = free_lists_[cls].back();
        free_lists_[cls].pop_back();
        used_bytes_ += static_cast<uint64_t>(cb) * VRAMX_BURST_BYTES;
        return slab_idx;
    }

    void free_host_slab(uint64_t host_slab_idx_32B, uint32_t quantized_bursts) {
        int cls = burst_to_size_class(quantized_bursts);
        if (cls < 0) return;
        uint32_t cb = size_class_bursts(cls);
        free_lists_[cls].push_back(host_slab_idx_32B);
        uint64_t bytes = static_cast<uint64_t>(cb) * VRAMX_BURST_BYTES;
        used_bytes_ = (used_bytes_ >= bytes) ? (used_bytes_ - bytes) : 0ull;
    }

    uint8_t* ptr_from_idx(uint64_t host_slab_idx_32B) const {
        return base_ + (host_slab_idx_32B << VRAMX_BURST_SHIFT);
    }

    uint64_t used_bytes() const { return used_bytes_; }

private:
    uint8_t* base_ = nullptr;
    uint64_t max_superslabs_ = 0ull;
    uint64_t next_superslab_ = 0ull;
    uint64_t used_bytes_ = 0ull;
    std::vector<uint64_t> free_lists_[VRAMX_NUM_SIZE_CLASSES];
};

struct HostPageState {
    uint8_t residency = RES_ZERO_ELIDED;
    uint8_t codec = CODEC_RAW_4KB;
    uint8_t domain = BDI_UNSIGNED_U32;
    uint8_t reserved = 0u;
    uint16_t quantized_bursts = 0u;
    uint32_t pinned_window = 0u;
    uint32_t zone1_frame = UINT32_MAX;
    uint32_t last_touch_seq = 0u;
    uint64_t host_slab_idx_32B = 0ull;
};

static constexpr uint32_t kPageChunkShift = 10u; // 1,024 pages per host directory chunk
static constexpr uint32_t kPageChunkSize = 1u << kPageChunkShift;
static constexpr uint32_t kPageChunkMask = kPageChunkSize - 1u;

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
    void* native_ptr = nullptr;
    size_t native_bytes = 0ull;
    uint32_t flush_eval_count = 0u;
    uint32_t flush_raw_count = 0u;
    bool auto_uncompressed = false;
    bool probe_small_done = false;
    bool probe_done = false;
};

struct PreparedBatch {
    std::vector<const TileTask*> tasks;
    std::vector<std::pair<uint32_t, AccessMode>> unique_pages; // (vpage_id, strongest mode)
    uint32_t needed_new_zone1 = 0u;
};

} // namespace

struct Runtime::Impl {
    RuntimeConfig cfg{};
    bool initialized = false;
    bool virtual_pools_initialized = false;
    size_t native_budget_bytes = 0ull;
    size_t total_native_bytes = 0ull;

#ifdef VRAMX_USE_NVRTC
    CUdevice dev{};
    CUcontext ctx{};
    CUmodule rt_mod{};
    CUstream compute_stream{};
    CUstream copy_stream{};
    CUevent copy_done[2]{};
    CUevent compute_done[2]{};
    bool copy_pending[2] = {false, false};
    bool compute_pending[2] = {false, false};
    CUfunction fn_init{};
    CUfunction fn_checkout{};
    CUfunction fn_flush{};
    CUfunction fn_commit_prefetch{};
    CUfunction fn_evict_pack{};
    CUfunction fn_commit_evict{};
    CUfunction fn_reclaim{};
    CUfunction fn_count_unbound{};
#else
    cudaStream_t compute_stream{};
    cudaStream_t copy_stream{};
    cudaEvent_t copy_done[2]{};
    cudaEvent_t compute_done[2]{};
    bool copy_pending[2] = {false, false};
    bool compute_pending[2] = {false, false};
#endif

    // Device pools & metadata
    VramxPTE* d_pte_table = nullptr;
    Zone2SlabAllocator d_alloc{};
    uint8_t* d_zone1_base = nullptr;

    // Ping-pong DeferredFreeQueue (compute_stream vs dedicated copy_stream eviction queue)
    DeferredFreeEntry* d_df_entries[2] = {nullptr, nullptr};
    DeferredFreeQueue* d_df_queues[2] = {nullptr, nullptr};
    uint32_t active_df_idx = 0u;
    DeferredFreeEntry* d_evict_df_entries[2] = {nullptr, nullptr};
    DeferredFreeQueue* d_evict_df_queues[2] = {nullptr, nullptr};
    uint32_t active_evict_df_idx = 0u;
    uint32_t* d_reclaimed_tmp = nullptr;
    uint32_t* d_evict_reclaimed_tmp = nullptr;
    uint32_t* d_unbound_tmp = nullptr;
    uint32_t* d_fail_tmp = nullptr;

    // Double-buffered prefetch staging + Checkout/Flush/Evict scratch
    uint8_t* h_prefetch_staging[2] = {nullptr, nullptr};
    uint8_t* d_prefetch_staging[2] = {nullptr, nullptr};
    PrefetchMeta* h_prefetch_meta[2] = {nullptr, nullptr};
    PrefetchMeta* d_prefetch_meta[2] = {nullptr, nullptr};

    CheckoutOp* d_checkout_ops = nullptr;
    uint32_t checkout_ops_cap = 0u;
    FlushOp* d_flush_ops = nullptr;
    FlushResult* d_flush_results = nullptr;
    uint32_t flush_ops_cap = 0u;

    uint8_t* h_evict_staging = nullptr;
    uint8_t* d_evict_staging = nullptr;
    EvictMeta* h_evict_meta = nullptr;
    EvictMeta* d_evict_meta = nullptr;
    uint32_t* d_cand_vpages = nullptr;
    uint32_t* d_evict_used_bytes = nullptr;
    EvictCommitOp* d_evict_commit_ops = nullptr;

    // Host memory & virtualization tables
    uint8_t* h_host_pool_raw = nullptr;
    HostSlabPool host_pool;
    std::vector<BufferDesc> buffers;
    uint32_t next_free_vpage = 0u;
    std::vector<std::unique_ptr<HostPageChunk>> page_dir;
    std::vector<Zone1FrameMeta> zone1_meta;
    std::vector<uint32_t> free_zone1_frames;
    std::deque<std::pair<uint32_t, uint32_t>> vram_lru;
    uint32_t touch_seq = 1u;
    uint32_t current_epoch = 1u;
    uint32_t host_backed_count = 0u;

    RuntimeStats stats{};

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

    void memset_zero_async(void* d_ptr, size_t bytes, bool use_copy_stream) {
        if (d_ptr == nullptr || bytes == 0u) return;
#ifdef VRAMX_USE_NVRTC
        CUstream s = use_copy_stream ? copy_stream : compute_stream;
        VRAMX_CHECK_DRV(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(d_ptr), 0, bytes, s));
#else
        cudaStream_t s = use_copy_stream ? copy_stream : compute_stream;
        VRAMX_CHECK_RT(cudaMemsetAsync(d_ptr, 0, bytes, s));
#endif
    }

    void h2d_sync(void* d_dst, const void* h_src, size_t bytes) {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_dst), h_src, bytes));
        // Ensure stream-0 pageable DMA staging finishes before CU_STREAM_NON_BLOCKING kernels read it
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

    void h2d_async(void* d_dst, const void* h_src, size_t bytes, bool use_copy_stream) {
#ifdef VRAMX_USE_NVRTC
        CUstream s = use_copy_stream ? copy_stream : compute_stream;
        VRAMX_CHECK_DRV(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(d_dst), h_src, bytes, s));
#else
        cudaStream_t s = use_copy_stream ? copy_stream : compute_stream;
        VRAMX_CHECK_RT(cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, s));
#endif
    }

    void d2h_async(void* h_dst, const void* d_src, size_t bytes, bool use_copy_stream) {
#ifdef VRAMX_USE_NVRTC
        CUstream s = use_copy_stream ? copy_stream : compute_stream;
        VRAMX_CHECK_DRV(cuMemcpyDtoHAsync(h_dst, reinterpret_cast<CUdeviceptr>(d_src), bytes, s));
#else
        cudaStream_t s = use_copy_stream ? copy_stream : compute_stream;
        VRAMX_CHECK_RT(cudaMemcpyAsync(h_dst, d_src, bytes, cudaMemcpyDeviceToHost, s));
#endif
    }

    void sync_compute() {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamSynchronize(compute_stream));
#else
        VRAMX_CHECK_RT(cudaStreamSynchronize(compute_stream));
#endif
    }

    void sync_copy() {
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamSynchronize(copy_stream));
#else
        VRAMX_CHECK_RT(cudaStreamSynchronize(copy_stream));
#endif
    }

    void wait_copy_event(uint32_t slot) {
        if (!copy_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventSynchronize(copy_done[slot]));
#else
        VRAMX_CHECK_RT(cudaEventSynchronize(copy_done[slot]));
#endif
        copy_pending[slot] = false;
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

    void compute_wait_on_copy_event(uint32_t slot) {
        if (!copy_pending[slot]) return;
#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuStreamWaitEvent(compute_stream, copy_done[slot], 0u));
#else
        VRAMX_CHECK_RT(cudaStreamWaitEvent(compute_stream, copy_done[slot], 0u));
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

    void touch_vram_lru(uint32_t vpage_id, HostPageState& hs) {
        uint32_t seq = ++touch_seq;
        hs.last_touch_seq = seq;
        vram_lru.emplace_back(vpage_id, seq);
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
        memset_zero_async(d_unbound_tmp, sizeof(uint32_t), true);
        uint32_t max_leaf = (d_alloc.num_superslabs + 63u) >> 6;
        uint32_t blocks = std::max(1u, (max_leaf + 255u) / 256u);
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_alloc.unbound, &d_alloc.num_superslabs, &d_unbound_tmp};
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_count_unbound, blocks, 1, 1, 256, 1, 1, 0, copy_stream, args, nullptr));
#else
        vramx_count_unbound_kernel<<<blocks, 256u, 0, copy_stream>>>(
            d_alloc.unbound, d_alloc.num_superslabs, d_unbound_tmp);
#endif
        uint32_t h_cnt = 0u;
        d2h_async(&h_cnt, d_unbound_tmp, sizeof(uint32_t), true);
        sync_copy();
        return h_cnt;
    }

    void reclaim_queue_epoch_on_stream(
            DeferredFreeQueue* (&queues)[2],
            DeferredFreeEntry* (&entries)[2],
            uint32_t& active_idx,
            uint32_t* rec_tmp,
            uint32_t up_to_epoch,
            bool on_copy_stream,
            int wait_compute_slot) {
        if (queues[0] == nullptr || queues[1] == nullptr || rec_tmp == nullptr) return;
        if (on_copy_stream) {
            sync_copy();
        } else if (wait_compute_slot >= 0) {
            wait_compute_event(static_cast<uint32_t>(wait_compute_slot));
        } else {
            // Drain any recorded compute batch events without touching copy_stream
            if (compute_pending[0]) wait_compute_event(0u);
            if (compute_pending[1]) wait_compute_event(1u);
            sync_compute();
        }

        uint32_t src_idx = active_idx;
        uint32_t dst_idx = src_idx ^ 1u;
        DeferredFreeQueue h_src{};
        d2h_async(&h_src, queues[src_idx], sizeof(DeferredFreeQueue), on_copy_stream);
        if (on_copy_stream) sync_copy(); else sync_compute();

        if (h_src.overflow_errors > 0u) {
            stats.deferred_overflow_errors += h_src.overflow_errors;
        }
        if (h_src.count == 0u) return;

        DeferredFreeQueue h_dst{entries[dst_idx], cfg.deferred_queue_capacity, 0u, 0u};
        h2d_async(queues[dst_idx], &h_dst, sizeof(DeferredFreeQueue), on_copy_stream);
        memset_zero_async(rec_tmp, sizeof(uint32_t), on_copy_stream);

        uint32_t blocks = (h_src.count + 255u) / 256u;
        if (blocks == 0u) blocks = 1u;
#ifdef VRAMX_USE_NVRTC
        CUstream target_stream = on_copy_stream ? copy_stream : compute_stream;
        void* args[] = {
            &d_alloc, &queues[src_idx], &queues[dst_idx], &up_to_epoch, &rec_tmp
        };
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_reclaim, blocks, 1, 1, 256, 1, 1, 0, target_stream, args, nullptr));
#else
        cudaStream_t target_stream = on_copy_stream ? copy_stream : compute_stream;
        vramx_reclaim_epoch_kernel<<<blocks, 256u, 0, target_stream>>>(
            d_alloc, queues[src_idx], queues[dst_idx], up_to_epoch, rec_tmp);
#endif
        uint32_t h_rec = 0u;
        d2h_async(&h_rec, rec_tmp, sizeof(uint32_t), on_copy_stream);
        h_src.count = 0u;
        h_src.overflow_errors = 0u;
        h2d_async(queues[src_idx], &h_src, sizeof(DeferredFreeQueue), on_copy_stream);
        if (on_copy_stream) sync_copy(); else sync_compute();

        stats.reclaimed_slabs += h_rec;
        active_idx = dst_idx;
    }

    void reclaim_deferred_epoch(uint32_t up_to_epoch, int wait_compute_slot = -1) {
        reclaim_queue_epoch_on_stream(
            d_df_queues, d_df_entries, active_df_idx, d_reclaimed_tmp,
            up_to_epoch, false, wait_compute_slot);
    }

    void reclaim_evict_deferred_on_copy(uint32_t up_to_epoch) {
        reclaim_queue_epoch_on_stream(
            d_evict_df_queues, d_evict_df_entries, active_evict_df_idx, d_evict_reclaimed_tmp,
            up_to_epoch, true, -1);
    }

    // Evict up to `target_pages` cold RES_VRAM_COMPRESSED pages from Zone 2 to Host RAM
    uint32_t evict_cold_batch(uint32_t target_pages) {
        uint32_t max_cands = std::min(target_pages, cfg.max_staging_pages);
        if (cfg.host_pool_bytes == 0ull || cfg.staging_bytes == 0u || max_cands == 0u) return 0u;

        std::vector<uint32_t> cand_vpages;
        cand_vpages.reserve(max_cands);
        std::vector<std::pair<uint32_t, uint32_t>> deferred_lru;

        while (!vram_lru.empty() && cand_vpages.size() < max_cands) {
            auto entry = vram_lru.front();
            vram_lru.pop_front();
            uint32_t vp = entry.first;
            HostPageState& hs = get_page_state(vp);
            if (hs.last_touch_seq != entry.second) continue; // Superseded by newer touch
            if (hs.residency != RES_VRAM_COMPRESSED) continue;
            if (hs.pinned_window > 0u) {
                deferred_lru.push_back(entry);
                continue;
            }
            cand_vpages.push_back(vp);
        }
        // Preserve active window LRU entries
        for (auto it = deferred_lru.rbegin(); it != deferred_lru.rend(); ++it) {
            vram_lru.push_front(*it);
        }
        if (cand_vpages.empty()) return 0u;

        uint32_t n_cands = static_cast<uint32_t>(cand_vpages.size());
        h2d_async(d_cand_vpages, cand_vpages.data(), n_cands * sizeof(uint32_t), true);
        uint32_t zero_u = 0u;
        h2d_async(d_evict_used_bytes, &zero_u, sizeof(uint32_t), true);

        uint32_t warps_per_blk = 4u;
        uint32_t blocks = (n_cands + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
        void* args_pack[] = {
            &d_cand_vpages, &n_cands, &d_pte_table, &d_alloc.zone2_base,
            &d_evict_staging, &cfg.staging_bytes, &d_evict_used_bytes, &d_evict_meta
        };
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_evict_pack, blocks, 1, 1, 128, 1, 1, 0, copy_stream, args_pack, nullptr));
#else
        vramx_evict_measure_and_pack_kernel<<<blocks, 128u, 0, copy_stream>>>(
            d_cand_vpages, n_cands, d_pte_table, d_alloc.zone2_base,
            d_evict_staging, cfg.staging_bytes, d_evict_used_bytes, d_evict_meta);
#endif

        uint32_t h_used_bytes = 0u;
        d2h_async(h_evict_meta, d_evict_meta, n_cands * sizeof(EvictMeta), true);
        d2h_async(&h_used_bytes, d_evict_used_bytes, sizeof(uint32_t), true);
        sync_copy();

        uint32_t bulk_bytes = std::min(h_used_bytes, cfg.staging_bytes);
        if (bulk_bytes == 0u) return 0u;

        // ONE bulk D2H DMA into pinned staging buffer
        d2h_async(h_evict_staging, d_evict_staging, bulk_bytes, true);
        sync_copy();
        stats.bulk_d2h_transfers++;
        stats.bulk_d2h_bytes += bulk_bytes;

        std::vector<EvictCommitOp> commits;
        commits.reserve(n_cands);
        std::vector<uint32_t> overflow_requeue;

        for (uint32_t i = 0u; i < n_cands; ++i) {
            const EvictMeta& em = h_evict_meta[i];
            if (em.quantized_bursts == 0u) {
                HostPageState& hs = get_page_state(em.vpage_id);
                if (em.staging_byte_offset == 0xFFFFFFFEu) {
                    if (hs.residency == RES_VRAM_COMPRESSED) {
                        hs.residency = RES_ZERO_ELIDED;
                        hs.quantized_bursts = 0u;
                    }
                } else if (hs.residency == RES_VRAM_COMPRESSED) {
                    // Staging filled before this candidate; requeue if still VRAM_COMPRESSED
                    overflow_requeue.push_back(em.vpage_id);
                }
                continue;
            }
            uint64_t h_slab = host_pool.alloc_host_slab(em.quantized_bursts);
            if (h_slab == UINT64_MAX) {
                stats.runtime_errors++;
                std::fprintf(stderr, "[vramx] Pinned HostSlabPool exhausted!\n");
                break;
            }
            uint32_t copy_bytes = em.quantized_bursts * VRAMX_BURST_BYTES;
            std::memcpy(
                host_pool.ptr_from_idx(h_slab),
                h_evict_staging + em.staging_byte_offset,
                copy_bytes);

            VramxPTE new_pte = VramxPTE::make_host_backed(
                h_slab, em.quantized_bursts, static_cast<VramxCodec>(em.codec), false);
            commits.push_back(EvictCommitOp{em.vpage_id, new_pte});

            HostPageState& hs = get_page_state(em.vpage_id);
            hs.residency = RES_HOST_BACKED;
            hs.codec = static_cast<uint8_t>(em.codec);
            hs.quantized_bursts = static_cast<uint16_t>(em.quantized_bursts);
            hs.host_slab_idx_32B = h_slab;
            host_backed_count++;
        }

        for (uint32_t vp : overflow_requeue) {
            HostPageState& hs = get_page_state(vp);
            touch_vram_lru(vp, hs);
        }

        if (commits.empty()) return 0u;

        uint32_t n_commits = static_cast<uint32_t>(commits.size());
        h2d_async(d_evict_commit_ops, commits.data(), n_commits * sizeof(EvictCommitOp), true);
        uint32_t c_blocks = (n_commits + 255u) / 256u;
        DeferredFreeQueue* evict_dfq = (d_evict_df_queues[active_evict_df_idx] != nullptr)
            ? d_evict_df_queues[active_evict_df_idx]
            : d_df_queues[active_df_idx];
#ifdef VRAMX_USE_NVRTC
        void* args_com[] = {
            &d_evict_commit_ops, &n_commits, &d_pte_table,
            &evict_dfq, &current_epoch
        };
        VRAMX_CHECK_DRV(cuLaunchKernel(
            fn_commit_evict, c_blocks, 1, 1, 256, 1, 1, 0, copy_stream, args_com, nullptr));
#else
        vramx_commit_evicted_ptes_kernel<<<c_blocks, 256u, 0, copy_stream>>>(
            d_evict_commit_ops, n_commits, d_pte_table,
            evict_dfq, current_epoch);
#endif
        sync_copy();
        stats.host_evictions += n_commits;
        return n_commits;
    }

    // Decoupled Zone 2 headroom maintenance: operates strictly on copy_stream + dedicated eviction
    // DeferredFreeQueue while Batch b executes concurrently on compute_stream (never calls full
    // sync_compute() unless cold eviction is exhausted and a specific pending compute event must settle).
    void ensure_zone2_headroom(uint32_t min_free_superslabs, int active_compute_slot = -1) {
        uint32_t target = std::max(min_free_superslabs, cfg.zone2_low_superslab_watermark);
        if (target >= cfg.zone2_superslabs) target = cfg.zone2_superslabs / 2u;

        // First drain any already-queued copy-stream eviction frees without touching compute_stream
        reclaim_evict_deferred_on_copy(current_epoch);
        uint32_t free_ss = query_free_superslabs_now();
        if (free_ss >= target) return;

        // Only touch compute_stream's deferred queue immediately if no active compute batch is running
        if (active_compute_slot < 0) {
            reclaim_deferred_epoch(current_epoch, -1);
            free_ss = query_free_superslabs_now();
            if (free_ss >= target) return;
        }

        for (int attempt = 0; attempt < 64; ++attempt) {
            uint32_t evicted = evict_cold_batch(cfg.max_staging_pages);
            if (evicted > 0u) {
                reclaim_evict_deferred_on_copy(current_epoch);
                free_ss = query_free_superslabs_now();
                if (free_ss >= target) break;
                continue;
            }
            if (active_compute_slot >= 0) {
                // Only synchronize the specific completed-batch event as a last resort
                reclaim_deferred_epoch(current_epoch, active_compute_slot);
                active_compute_slot = -1;
                free_ss = query_free_superslabs_now();
                if (free_ss >= target) break;
                continue;
            }
            break;
        }
    }

    // Execute batched vramx_flush_zone1_to_zone2_kernel across `ops`.
    // Zero steady-state probe overhead: once initial 256-page probes settle (`probe_done`),
    // skips per-page buffer lookups, chunk splitting, and extra headroom/reclaim calls.
    void execute_flush_ops(
            std::vector<FlushOp>& ops,
            const std::vector<uint32_t>* flush_frames,
            uint8_t* src_stage_base,
            bool release_zone1_frames) {
        if (ops.empty()) return;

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
        BufferDesc* cached_bd = nullptr;

        uint32_t off = 0u;
        while (off < total_ops) {
            // Split at most ONE 256-page probe chunk per buffer while any probe is unsettled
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

            if (any_probe_pending && off > 0u) {
                for (uint32_t k = 0u; k < chunk; ++k) {
                    BufferDesc* bd = find_buffer_for_vpage_cached(ops[off + k].vpage_id, cached_bd);
                    if (bd != nullptr) {
                        ops[off + k].hint = static_cast<uint32_t>(effective_hint_for_buffer(*bd));
                    }
                }
            }

            h2d_async(d_flush_ops, ops.data() + off, chunk * sizeof(FlushOp), false);
            memset_zero_async(d_fail_tmp, sizeof(uint32_t), false);

            uint32_t warps_per_blk = 4u;
            uint32_t blocks = (chunk + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &d_alloc, &d_flush_ops, &chunk, &d_pte_table, &src_stage_base,
                &d_flush_results, &d_df_queues[active_df_idx], &d_fail_tmp
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_flush, blocks, 1, 1, 128, 1, 1, 0, compute_stream, args, nullptr));
#else
            vramx_flush_zone1_to_zone2_kernel<<<blocks, 128u, 0, compute_stream>>>(
                d_alloc, d_flush_ops, chunk, d_pte_table, src_stage_base,
                d_flush_results, d_df_queues[active_df_idx], d_fail_tmp);
#endif
            uint32_t h_fail = 0u;
            d2h_async(&h_fail, d_fail_tmp, sizeof(uint32_t), false);
            d2h_async(h_results.data() + off, d_flush_results, chunk * sizeof(FlushResult), false);
            sync_compute();
            if (h_fail > 0u) {
                stats.runtime_errors += h_fail;
            }

            for (uint32_t k = 0u; k < chunk; ++k) {
                uint32_t i = off + k;
                uint32_t vp = ops[i].vpage_id;
                const FlushResult& fr = h_results[i];
                if (fr.alloc_failed != 0u) continue;

                HostPageState& hs = get_page_state(vp);
                hs.residency = static_cast<uint8_t>(fr.residency);
                hs.codec = static_cast<uint8_t>(fr.codec);
                hs.quantized_bursts = static_cast<uint16_t>(fr.bursts);
                hs.zone1_frame = UINT32_MAX;
                if (fr.residency == RES_VRAM_COMPRESSED) {
                    touch_vram_lru(vp, hs);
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
    }

    void flush_zone1_internal(bool unpinned_only) {
        if (!virtual_pools_initialized) return;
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
        execute_flush_ops(ops, &flush_frames, d_zone1_base, true);
    }

    void init_virtualized_pools() {
        if (virtual_pools_initialized) return;

        if (cfg.enable_native_fast_path) {
            size_t cur_free = 0ull, cur_tot = 0ull;
            query_vram_info(cur_free, cur_tot);
            size_t margin = std::max<size_t>(cfg.native_headroom_margin_bytes, 256ULL << 20);
            size_t pte_bytes = static_cast<size_t>(cfg.max_virtual_pages) * sizeof(VramxPTE);
            size_t stage_bytes = static_cast<size_t>(cfg.staging_bytes) * 3ull + (48ULL << 20);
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

        if (cfg.host_pool_bytes > 0ull && cfg.staging_bytes > 0u && cfg.max_staging_pages > 0u) {
            for (int i = 0; i < 2; ++i) {
                d_evict_df_entries[i] = dev_alloc<DeferredFreeEntry>(cfg.deferred_queue_capacity);
                d_evict_df_queues[i] = dev_alloc<DeferredFreeQueue>(1);
                DeferredFreeQueue h_q{d_evict_df_entries[i], cfg.deferred_queue_capacity, 0u, 0u};
                h2d_sync(d_evict_df_queues[i], &h_q, sizeof(DeferredFreeQueue));
            }
            active_evict_df_idx = 0u;
            d_evict_reclaimed_tmp = dev_alloc<uint32_t>(1);
        }

        if (cfg.staging_bytes > 0u && cfg.max_staging_pages > 0u) {
            for (int i = 0; i < 2; ++i) {
                h_prefetch_staging[i] = static_cast<uint8_t*>(host_pinned_alloc(cfg.staging_bytes));
                d_prefetch_staging[i] = dev_alloc<uint8_t>(cfg.staging_bytes);
                h_prefetch_meta[i] = static_cast<PrefetchMeta*>(
                    host_pinned_alloc(cfg.max_staging_pages * sizeof(PrefetchMeta)));
                d_prefetch_meta[i] = dev_alloc<PrefetchMeta>(cfg.max_staging_pages);
            }
        }

        uint32_t min_flush_cap = 4096u;
        checkout_ops_cap = (cfg.zone1_frames > 0u) ? std::max(min_flush_cap, cfg.zone1_frames) : 0u;
        d_checkout_ops = dev_alloc<CheckoutOp>(checkout_ops_cap);
        flush_ops_cap = (cfg.zone1_frames > 0u) ? std::max(min_flush_cap, cfg.zone1_frames) : min_flush_cap;
        d_flush_ops = dev_alloc<FlushOp>(flush_ops_cap);
        d_flush_results = dev_alloc<FlushResult>(flush_ops_cap);

        if (cfg.host_pool_bytes > 0ull && cfg.staging_bytes > 0u && cfg.max_staging_pages > 0u) {
            h_evict_staging = static_cast<uint8_t*>(host_pinned_alloc(cfg.staging_bytes));
            d_evict_staging = dev_alloc<uint8_t>(cfg.staging_bytes);
            h_evict_meta = static_cast<EvictMeta*>(
                host_pinned_alloc(cfg.max_staging_pages * sizeof(EvictMeta)));
            d_evict_meta = dev_alloc<EvictMeta>(cfg.max_staging_pages);
            d_cand_vpages = dev_alloc<uint32_t>(cfg.max_staging_pages);
            d_evict_used_bytes = dev_alloc<uint32_t>(1);
            d_evict_commit_ops = dev_alloc<EvictCommitOp>(cfg.max_staging_pages);
        }

        if (cfg.host_pool_bytes > 0ull) {
            h_host_pool_raw = static_cast<uint8_t*>(host_pinned_alloc(cfg.host_pool_bytes));
            host_pool.init(h_host_pool_raw, cfg.host_pool_bytes);
        }

        uint32_t num_chunks = (cfg.max_virtual_pages + kPageChunkSize - 1u) / kPageChunkSize;
        page_dir.resize(num_chunks);
        zone1_meta.resize(cfg.zone1_frames);
        free_zone1_frames.reserve(cfg.zone1_frames);
        for (uint32_t f = cfg.zone1_frames; f > 0u; --f) {
            free_zone1_frames.push_back(f - 1u);
        }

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
        sync_copy();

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

    // Gather RES_HOST_BACKED pages needed by `batch` and issue bulk H2D + commit on copy_stream
    bool launch_prefetch_for_batch(
            const PreparedBatch& batch,
            uint32_t slot,
            uint32_t commit_epoch,
            int active_compute_slot) {
        std::vector<uint32_t> host_vpages;
        for (const auto& kv : batch.unique_pages) {
            uint32_t vp = kv.first;
            AccessMode mode = kv.second;
            if (mode == ACCESS_WRITE_DISCARD || mode == ACCESS_WRITE_ZONE2_DIRECT) continue; // Full overwrite skips host prefetch
            const HostPageState* hs = find_page_state(vp);
            if (hs != nullptr && hs->residency == RES_HOST_BACKED) {
                host_vpages.push_back(vp);
            }
        }
        if (host_vpages.empty()) return false;

        wait_copy_event(slot);

        // Chunk by staging_bytes / max_staging_pages
        uint32_t cursor = 0u;
        uint32_t total_pf = static_cast<uint32_t>(host_vpages.size());
        while (cursor < total_pf) {
            // Wait if reusing `slot` across multiple sub-chunks
            wait_copy_event(slot);

            uint32_t staged_bytes = 0u;
            uint32_t staged_pages = 0u;
            uint32_t needed_bursts = 0u;

            while (cursor + staged_pages < total_pf && staged_pages < cfg.max_staging_pages) {
                uint32_t vp = host_vpages[cursor + staged_pages];
                HostPageState& hs = get_page_state(vp);
                uint32_t bytes = static_cast<uint32_t>(hs.quantized_bursts) * VRAMX_BURST_BYTES;
                if (staged_bytes + bytes > cfg.staging_bytes) break;

                std::memcpy(
                    h_prefetch_staging[slot] + staged_bytes,
                    host_pool.ptr_from_idx(hs.host_slab_idx_32B),
                    bytes);
                h_prefetch_meta[slot][staged_pages] = PrefetchMeta{
                    vp, staged_bytes, hs.quantized_bursts, hs.codec
                };

                host_pool.free_host_slab(hs.host_slab_idx_32B, hs.quantized_bursts);
                hs.host_slab_idx_32B = 0ull;
                hs.residency = RES_VRAM_COMPRESSED;
                touch_vram_lru(vp, hs);
                if (host_backed_count > 0u) host_backed_count--;

                staged_bytes += bytes;
                needed_bursts += hs.quantized_bursts;
                staged_pages++;
            }

            if (staged_pages == 0u) break;

            uint32_t needed_slabs = std::max(2u, (needed_bursts >> VRAMX_SUPERSLAB_SHIFT) + 4u);
            ensure_zone2_headroom(needed_slabs, active_compute_slot);

            // ONE bulk H2D cudaMemcpyAsync for all compressed slabs in this chunk
            h2d_async(d_prefetch_staging[slot], h_prefetch_staging[slot], staged_bytes, true);
            h2d_async(
                d_prefetch_meta[slot],
                h_prefetch_meta[slot],
                staged_pages * sizeof(PrefetchMeta),
                true);
            stats.bulk_h2d_transfers++;
            stats.bulk_h2d_bytes += staged_bytes;
            stats.host_prefetches += staged_pages;

            uint32_t warps_per_blk = 4u;
            uint32_t blocks = (staged_pages + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &d_alloc, &d_prefetch_meta[slot], &staged_pages,
                &d_prefetch_staging[slot], &d_pte_table, &commit_epoch, &d_fail_tmp
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_commit_prefetch, blocks, 1, 1, 128, 1, 1, 0, copy_stream, args, nullptr));
            VRAMX_CHECK_DRV(cuEventRecord(copy_done[slot], copy_stream));
#else
            vramx_commit_prefetched_pages_kernel<<<blocks, 128u, 0, copy_stream>>>(
                d_alloc, d_prefetch_meta[slot], staged_pages,
                d_prefetch_staging[slot], d_pte_table, commit_epoch, d_fail_tmp);
            VRAMX_CHECK_RT(cudaEventRecord(copy_done[slot], copy_stream));
#endif
            copy_pending[slot] = true;
            cursor += staged_pages;
        }
        return true;
    }

    void checkout_batch_to_zone1(const PreparedBatch& batch, std::vector<uint32_t>& out_pinned_frames) {
        std::vector<CheckoutOp> ops;
        out_pinned_frames.reserve(batch.unique_pages.size());

        // Count how many new Zone 1 frames this batch needs
        uint32_t needed_new = 0u;
        for (const auto& kv : batch.unique_pages) {
            if (kv.second == ACCESS_READ_ONLY || kv.second == ACCESS_WRITE_ZONE2_DIRECT) continue;
            const HostPageState* hs = find_page_state(kv.first);
            if (hs == nullptr || hs->zone1_frame == UINT32_MAX) {
                needed_new++;
            }
        }

        if (free_zone1_frames.size() < needed_new ||
            (free_zone1_frames.size() - needed_new) < cfg.zone1_low_watermark) {
            if (free_zone1_frames.size() < needed_new) {
                flush_zone1_internal(true);
            }
        }
        if (free_zone1_frames.size() < needed_new) {
            std::fprintf(stderr, "[vramx] Zone 1 exhausted: need %u, free %zu\n",
                         needed_new, free_zone1_frames.size());
            stats.runtime_errors++;
            return;
        }

        for (const auto& kv : batch.unique_pages) {
            uint32_t vp = kv.first;
            AccessMode mode = kv.second;
            HostPageState& hs = get_page_state(vp);
            if (mode == ACCESS_WRITE_ZONE2_DIRECT) {
                continue;
            }
            if (mode == ACCESS_READ_ONLY) {
                if (hs.residency == RES_VRAM_COMPRESSED) {
                    touch_vram_lru(vp, hs);
                }
                continue;
            }

            if (hs.zone1_frame != UINT32_MAX) {
                uint32_t f = hs.zone1_frame;
                zone1_meta[f].pin_count++;
                zone1_meta[f].dirty = true;
                zone1_meta[f].last_touch_seq = ++touch_seq;
                out_pinned_frames.push_back(f);
                continue;
            }

            uint32_t f = free_zone1_frames.back();
            free_zone1_frames.pop_back();
            zone1_meta[f].vpage_id = vp;
            zone1_meta[f].pin_count = 1u;
            zone1_meta[f].dirty = true;
            zone1_meta[f].last_touch_seq = ++touch_seq;
            out_pinned_frames.push_back(f);

            CheckoutMode c_mode = CHECKOUT_DECOMPRESS;
            if (mode == ACCESS_WRITE_DISCARD) {
                c_mode = CHECKOUT_DISCARD;
                if (hs.residency == RES_HOST_BACKED) {
                    host_pool.free_host_slab(hs.host_slab_idx_32B, hs.quantized_bursts);
                    hs.host_slab_idx_32B = 0ull;
                    if (host_backed_count > 0u) host_backed_count--;
                }
            } else if (hs.residency == RES_ZERO_ELIDED) {
                c_mode = CHECKOUT_ZERO;
            } else {
                c_mode = CHECKOUT_DECOMPRESS;
            }

            hs.residency = RES_ZONE1_ACTIVE;
            hs.zone1_frame = f;
            hs.quantized_bursts = 0u;
            ops.push_back(CheckoutOp{vp, f, static_cast<uint32_t>(c_mode), current_epoch});
            stats.zone1_checkouts++;
        }

        if (ops.empty()) return;

        uint32_t total_ops = static_cast<uint32_t>(ops.size());
        for (uint32_t off = 0u; off < total_ops; off += checkout_ops_cap) {
            uint32_t chunk = std::min(checkout_ops_cap, total_ops - off);
            h2d_async(d_checkout_ops, ops.data() + off, chunk * sizeof(CheckoutOp), false);

            uint32_t warps_per_blk = 4u;
            uint32_t blocks = (chunk + warps_per_blk - 1u) / warps_per_blk;
#ifdef VRAMX_USE_NVRTC
            void* args[] = {
                &d_checkout_ops, &chunk, &d_pte_table, &d_alloc.zone2_base,
                &d_zone1_base, &d_df_queues[active_df_idx], &d_fail_tmp
            };
            VRAMX_CHECK_DRV(cuLaunchKernel(
                fn_checkout, blocks, 1, 1, 128, 1, 1, 0, compute_stream, args, nullptr));
#else
            vramx_checkout_to_zone1_kernel<<<blocks, 128u, 0, compute_stream>>>(
                d_checkout_ops, chunk, d_pte_table, d_alloc.zone2_base,
                d_zone1_base, d_df_queues[active_df_idx], d_fail_tmp);
#endif
        }
    }

    // Prepare Zone 2 headroom and reclaim any stale Zone 1 / host bindings for direct Zone 2 writes.
    void prepare_direct_zone2_for_batch(const PreparedBatch& batch) {
        uint32_t n_direct = 0u;
        for (const auto& kv : batch.unique_pages) {
            if (kv.second != ACCESS_WRITE_ZONE2_DIRECT) continue;
            n_direct++;
            HostPageState& hs = get_page_state(kv.first);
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
                if (host_backed_count > 0u) host_backed_count--;
                hs.residency = RES_ZERO_ELIDED;
            }
        }
        if (n_direct > 0u) {
            uint32_t worst_slabs = std::max(16u, (n_direct + 63u) / 64u + 16u);
            ensure_zone2_headroom(worst_slabs, -1);
        }
    }

    // Record direct Zone 2 compressed writes in host LRU tracking after kernel completion.
    void commit_direct_zone2_for_batch(const PreparedBatch& batch) {
        for (const auto& kv : batch.unique_pages) {
            if (kv.second != ACCESS_WRITE_ZONE2_DIRECT) continue;
            HostPageState& hs = get_page_state(kv.first);
            hs.residency = RES_VRAM_COMPRESSED;
            hs.zone1_frame = UINT32_MAX;
            touch_vram_lru(kv.first, hs);
        }
    }
};

Runtime::Runtime() : impl_(std::make_unique<Impl>()) {}
Runtime::~Runtime() { shutdown(); }

void Runtime::init(const RuntimeConfig& cfg) {
    if (impl_->initialized) shutdown();
    impl_->cfg = cfg;
    impl_->stats = RuntimeStats{};
    impl_->next_free_vpage = 0u;
    impl_->touch_seq = 1u;
    impl_->current_epoch = 1u;
    impl_->host_backed_count = 0u;
    impl_->total_native_bytes = 0ull;
    impl_->native_budget_bytes = 0ull;
    impl_->virtual_pools_initialized = false;
    if (impl_->cfg.zone1_low_watermark == 0u) {
        impl_->cfg.zone1_low_watermark = (impl_->cfg.zone1_frames > 0u)
            ? std::max(1u, impl_->cfg.zone1_frames / 4u)
            : 0u;
    }
    if (impl_->cfg.zone2_low_superslab_watermark == 0u) {
        impl_->cfg.zone2_low_superslab_watermark = std::max(8u, impl_->cfg.zone2_superslabs / 8u);
    }

#ifdef VRAMX_USE_NVRTC
    dlopen("/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0",
           RTLD_NOW | RTLD_GLOBAL);
    VRAMX_CHECK_DRV(cuInit(0));
    VRAMX_CHECK_DRV(cuDeviceGet(&impl_->dev, 0));
    VRAMX_CHECK_DRV(cuCtxCreate(&impl_->ctx, nullptr, 0, impl_->dev));
    VRAMX_CHECK_DRV(cuStreamCreate(&impl_->compute_stream, CU_STREAM_NON_BLOCKING));
    VRAMX_CHECK_DRV(cuStreamCreate(&impl_->copy_stream, CU_STREAM_NON_BLOCKING));
    for (int i = 0; i < 2; ++i) {
        VRAMX_CHECK_DRV(cuEventCreate(&impl_->copy_done[i], CU_EVENT_DISABLE_TIMING));
        VRAMX_CHECK_DRV(cuEventCreate(&impl_->compute_done[i], CU_EVENT_DISABLE_TIMING));
        impl_->copy_pending[i] = false;
        impl_->compute_pending[i] = false;
    }

    // Compile runtime_kernels.cuh to sm_86 CUBIN with -lineinfo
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
    const char* opts[] = {
        "--gpu-architecture=sm_86",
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
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_flush, impl_->rt_mod, "vramx_flush_zone1_to_zone2_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_commit_prefetch, impl_->rt_mod, "vramx_commit_prefetched_pages_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_evict_pack, impl_->rt_mod, "vramx_evict_measure_and_pack_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_commit_evict, impl_->rt_mod, "vramx_commit_evicted_ptes_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_reclaim, impl_->rt_mod, "vramx_reclaim_epoch_kernel"));
    VRAMX_CHECK_DRV(cuModuleGetFunction(&impl_->fn_count_unbound, impl_->rt_mod, "vramx_count_unbound_kernel"));
#else
    VRAMX_CHECK_RT(cudaStreamCreateWithFlags(&impl_->compute_stream, cudaStreamNonBlocking));
    VRAMX_CHECK_RT(cudaStreamCreateWithFlags(&impl_->copy_stream, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        VRAMX_CHECK_RT(cudaEventCreateWithFlags(&impl_->copy_done[i], cudaEventDisableTiming));
        VRAMX_CHECK_RT(cudaEventCreateWithFlags(&impl_->compute_done[i], cudaEventDisableTiming));
        impl_->copy_pending[i] = false;
        impl_->compute_pending[i] = false;
    }
#endif

    if (impl_->cfg.enable_native_fast_path) {
        size_t free_b = 0ull, total_b = 0ull;
        impl_->query_vram_info(free_b, total_b);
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
    }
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
        impl_->dev_free(impl_->d_evict_df_entries[i]); impl_->d_evict_df_entries[i] = nullptr;
        impl_->dev_free(impl_->d_evict_df_queues[i]); impl_->d_evict_df_queues[i] = nullptr;
        impl_->host_pinned_free(impl_->h_prefetch_staging[i]); impl_->h_prefetch_staging[i] = nullptr;
        impl_->dev_free(impl_->d_prefetch_staging[i]); impl_->d_prefetch_staging[i] = nullptr;
        impl_->host_pinned_free(impl_->h_prefetch_meta[i]); impl_->h_prefetch_meta[i] = nullptr;
        impl_->dev_free(impl_->d_prefetch_meta[i]); impl_->d_prefetch_meta[i] = nullptr;
    }
    impl_->dev_free(impl_->d_reclaimed_tmp); impl_->d_reclaimed_tmp = nullptr;
    impl_->dev_free(impl_->d_evict_reclaimed_tmp); impl_->d_evict_reclaimed_tmp = nullptr;
    impl_->dev_free(impl_->d_unbound_tmp); impl_->d_unbound_tmp = nullptr;
    impl_->dev_free(impl_->d_fail_tmp); impl_->d_fail_tmp = nullptr;
    impl_->dev_free(impl_->d_checkout_ops); impl_->d_checkout_ops = nullptr;
    impl_->dev_free(impl_->d_flush_ops); impl_->d_flush_ops = nullptr;
    impl_->dev_free(impl_->d_flush_results); impl_->d_flush_results = nullptr;
    impl_->host_pinned_free(impl_->h_evict_staging); impl_->h_evict_staging = nullptr;
    impl_->dev_free(impl_->d_evict_staging); impl_->d_evict_staging = nullptr;
    impl_->host_pinned_free(impl_->h_evict_meta); impl_->h_evict_meta = nullptr;
    impl_->dev_free(impl_->d_evict_meta); impl_->d_evict_meta = nullptr;
    impl_->dev_free(impl_->d_cand_vpages); impl_->d_cand_vpages = nullptr;
    impl_->dev_free(impl_->d_evict_used_bytes); impl_->d_evict_used_bytes = nullptr;
    impl_->dev_free(impl_->d_evict_commit_ops); impl_->d_evict_commit_ops = nullptr;
    impl_->host_pinned_free(impl_->h_host_pool_raw); impl_->h_host_pool_raw = nullptr;

    impl_->page_dir.clear();
    impl_->zone1_meta.clear();
    impl_->free_zone1_frames.clear();
    impl_->vram_lru.clear();
    impl_->buffers.clear();
    impl_->virtual_pools_initialized = false;

#ifdef VRAMX_USE_NVRTC
    for (int i = 0; i < 2; ++i) {
        if (impl_->copy_done[i]) { cuEventDestroy(impl_->copy_done[i]); impl_->copy_done[i] = nullptr; }
        if (impl_->compute_done[i]) { cuEventDestroy(impl_->compute_done[i]); impl_->compute_done[i] = nullptr; }
    }
    if (impl_->compute_stream) { cuStreamDestroy(impl_->compute_stream); impl_->compute_stream = nullptr; }
    if (impl_->copy_stream) { cuStreamDestroy(impl_->copy_stream); impl_->copy_stream = nullptr; }
    if (impl_->rt_mod) { cuModuleUnload(impl_->rt_mod); impl_->rt_mod = nullptr; }
    if (impl_->ctx) { cuCtxDestroy(impl_->ctx); impl_->ctx = nullptr; }
#else
    for (int i = 0; i < 2; ++i) {
        if (impl_->copy_done[i]) { cudaEventDestroy(impl_->copy_done[i]); impl_->copy_done[i] = nullptr; }
        if (impl_->compute_done[i]) { cudaEventDestroy(impl_->compute_done[i]); impl_->compute_done[i] = nullptr; }
    }
    if (impl_->compute_stream) { cudaStreamDestroy(impl_->compute_stream); impl_->compute_stream = nullptr; }
    if (impl_->copy_stream) { cudaStreamDestroy(impl_->copy_stream); impl_->copy_stream = nullptr; }
#endif
    impl_->initialized = false;
}

uint32_t Runtime::alloc_virtual_range(
        uint32_t num_pages,
        BdiDomain domain,
        CompressionHint hint,
        uint32_t& out_base_vpage,
        void** out_native_ptr) {
    assert(impl_->initialized);
    if (out_native_ptr != nullptr) *out_native_ptr = nullptr;
    if (impl_->next_free_vpage + num_pages > impl_->cfg.max_virtual_pages) {
        std::fprintf(stderr, "[vramx] Virtual address space exhausted (%u + %u > %u)\n",
                     impl_->next_free_vpage, num_pages, impl_->cfg.max_virtual_pages);
        std::exit(1);
    }
    uint32_t id = static_cast<uint32_t>(impl_->buffers.size());
    out_base_vpage = impl_->next_free_vpage;
    impl_->next_free_vpage += num_pages;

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
    impl_->buffers.push_back(BufferDesc{
        out_base_vpage, num_pages, domain, hint, nat_ptr,
        (nat_ptr != nullptr) ? req_bytes : 0ull, 0u, 0u, false, non_auto, non_auto
    });
    if (impl_->virtual_pools_initialized) {
        for (uint32_t i = 0u; i < num_pages; ++i) {
            HostPageState& hs = impl_->get_page_state(out_base_vpage + i);
            hs.domain = static_cast<uint8_t>(domain);
        }
    }
    if (out_native_ptr != nullptr) *out_native_ptr = nat_ptr;
    return id;
}

void Runtime::submit(const std::vector<TileTask>& tasks) {
    if (tasks.empty()) return;

    // Fast path: bypass batching, Zone 1 staging, and flushes when all referenced buffers
    // are resident as RES_NATIVE_DIRECT in contiguous native VRAM.
    bool all_native = !impl_->virtual_pools_initialized;
    if (all_native) {
        auto check_span = [&](uint32_t buf_id, uint32_t vp_off, uint32_t pg_cnt) {
            assert(buf_id < impl_->buffers.size());
            const BufferDesc& bd = impl_->buffers[buf_id];
            assert(vp_off + pg_cnt <= bd.num_pages);
            if (bd.native_ptr == nullptr) {
                all_native = false;
            }
        };
        for (const TileTask& t : tasks) {
            if (t.page_count > 0u) check_span(t.buffer_id, t.vpage_offset, t.page_count);
            for (const TileSpan& sp : t.extra_spans) {
                if (sp.page_count > 0u) check_span(sp.buffer_id, sp.vpage_offset, sp.page_count);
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
        return;
    }

    if (!impl_->virtual_pools_initialized) {
        impl_->demote_native_buffers_to_virtualized();
    }

    // Partition tasks into batches bounded by available Zone 1 frames and Zone 2 headroom
    const uint32_t z2_worst_pages = std::max(
        1u, (impl_->cfg.zone2_superslabs * VRAMX_SUPERSLAB_BYTES) / VRAMX_PAGE_BYTES);
    const uint32_t max_batch_total_pages = std::max(1u, z2_worst_pages / 2u);
    const uint32_t max_batch_write_pages = std::max(1u, impl_->cfg.zone1_frames);
    const uint32_t max_batch_direct_pages = std::max(1u, std::min(z2_worst_pages / 8u, 32768u));

    std::vector<PreparedBatch> batches;
    PreparedBatch cur_batch;
    std::unordered_set<uint32_t> batch_all_pages;
    std::unordered_set<uint32_t> batch_write_pages;
    std::unordered_set<uint32_t> batch_direct_pages;
    std::unordered_map<uint32_t, AccessMode> batch_mode_map;

    auto flush_cur_batch = [&]() {
        if (cur_batch.tasks.empty()) return;
        cur_batch.unique_pages.reserve(batch_mode_map.size());
        for (const auto& kv : batch_mode_map) {
            cur_batch.unique_pages.push_back(kv);
        }
        batches.push_back(std::move(cur_batch));
        cur_batch = PreparedBatch{};
        batch_all_pages.clear();
        batch_write_pages.clear();
        batch_direct_pages.clear();
        batch_mode_map.clear();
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
            const BufferDesc& bd = impl_->buffers[buf_id];
            assert(vp_off + pg_cnt <= bd.num_pages);
            uint32_t span_base = bd.base_vpage + vp_off;
            for (uint32_t i = 0u; i < pg_cnt; ++i) {
                uint32_t vp = span_base + i;
                HostPageState& hs = impl_->get_page_state(vp);
                hs.domain = static_cast<uint8_t>(bd.domain);
                if (batch_all_pages.find(vp) == batch_all_pages.end()) new_total++;
                if (mode == ACCESS_WRITE_ZONE2_DIRECT) {
                    if (batch_direct_pages.find(vp) == batch_direct_pages.end()) new_direct++;
                } else if (mode != ACCESS_READ_ONLY &&
                           batch_write_pages.find(vp) == batch_write_pages.end()) {
                    new_writes++;
                }
            }
        });

        if (!cur_batch.tasks.empty() &&
            (batch_all_pages.size() + new_total > max_batch_total_pages ||
             batch_write_pages.size() + new_writes > max_batch_write_pages ||
             batch_direct_pages.size() + new_direct > max_batch_direct_pages)) {
            flush_cur_batch();
        }

        cur_batch.tasks.push_back(&t);
        for_each_span(t, [&](uint32_t buf_id, uint32_t vp_off, uint32_t pg_cnt, AccessMode mode) {
            const BufferDesc& bd = impl_->buffers[buf_id];
            uint32_t span_base = bd.base_vpage + vp_off;
            for (uint32_t i = 0u; i < pg_cnt; ++i) {
                uint32_t vp = span_base + i;
                batch_all_pages.insert(vp);
                if (mode == ACCESS_WRITE_ZONE2_DIRECT) {
                    batch_direct_pages.insert(vp);
                } else if (mode != ACCESS_READ_ONLY) {
                    batch_write_pages.insert(vp);
                }
                auto it = batch_mode_map.find(vp);
                if (it == batch_mode_map.end()) {
                    batch_mode_map.emplace(vp, mode);
                } else {
                    if (it->second == ACCESS_READ_ONLY) {
                        it->second = mode;
                    } else if (it->second == ACCESS_WRITE_DISCARD && mode == ACCESS_READ_WRITE) {
                        it->second = ACCESS_READ_WRITE;
                    }
                }
            }
        });
    }
    flush_cur_batch();

    auto pin_batch_window = [&](const PreparedBatch& b_ref, int delta) {
        for (const auto& kv : b_ref.unique_pages) {
            HostPageState& hs = impl_->get_page_state(kv.first);
            if (delta > 0) {
                hs.pinned_window += static_cast<uint32_t>(delta);
            } else if (hs.pinned_window >= static_cast<uint32_t>(-delta)) {
                hs.pinned_window -= static_cast<uint32_t>(-delta);
            }
        }
    };

    // Prime Batch 0 host prefetch on copy_stream
    pin_batch_window(batches[0], +1);
    bool cur_prefetched = impl_->launch_prefetch_for_batch(
        batches[0], 0u, impl_->current_epoch, -1);

    for (size_t b = 0; b < batches.size(); ++b) {
        uint32_t cur_slot = static_cast<uint32_t>(b & 1u);
        if (cur_prefetched) {
            impl_->compute_wait_on_copy_event(cur_slot);
        }

        std::vector<uint32_t> pinned_z1_frames;
        impl_->prepare_direct_zone2_for_batch(batches[b]);
        impl_->checkout_batch_to_zone1(batches[b], pinned_z1_frames);

        // Launch Batch b kernels on compute_stream
        for (const TileTask* tp : batches[b].tasks) {
            if (tp->launch_fn) {
                tp->launch_fn(*this, static_cast<uint32_t>(b), compute_stream());
            }
        }

#ifdef VRAMX_USE_NVRTC
        VRAMX_CHECK_DRV(cuEventRecord(impl_->compute_done[cur_slot], impl_->compute_stream));
#else
        VRAMX_CHECK_RT(cudaEventRecord(impl_->compute_done[cur_slot], impl_->compute_stream));
#endif
        impl_->compute_pending[cur_slot] = true;

        // Double-buffered overlap: prepare and prefetch Batch b+1 on copy_stream
        // while Batch b executes on compute_stream (never calling full sync_compute()).
        bool next_prefetched = false;
        if (b + 1 < batches.size()) {
            uint32_t next_slot = static_cast<uint32_t>((b + 1) & 1u);
            pin_batch_window(batches[b + 1], +1);
            next_prefetched = impl_->launch_prefetch_for_batch(
                batches[b + 1], next_slot, impl_->current_epoch + 1u, static_cast<int>(cur_slot));
        }

        // Synchronize ONLY Batch b's completion event (leaving Batch b+1 prefetch asynchronous)
        impl_->wait_compute_event(cur_slot);
        impl_->stats.batches_executed++;

        // Release Zone 1 pins and active window pins for Batch b
        for (uint32_t f : pinned_z1_frames) {
            if (impl_->zone1_meta[f].pin_count > 0u) {
                impl_->zone1_meta[f].pin_count--;
            }
        }
        pin_batch_window(batches[b], -1);

        // Reclaim Batch b's freed Zone 2 slabs at batch boundary without blocking copy_stream
        uint32_t completed_epoch = impl_->current_epoch;
        impl_->current_epoch++;
        impl_->reclaim_deferred_epoch(completed_epoch, static_cast<int>(cur_slot));
        impl_->commit_direct_zone2_for_batch(batches[b]);

        // Flush unpinned Zone 1 frames when watermark is reached
        if (impl_->free_zone1_frames.size() < impl_->cfg.zone1_low_watermark) {
            impl_->flush_zone1_internal(true);
        }

        cur_prefetched = next_prefetched;
    }

    uint32_t h_fail = 0u;
    impl_->d2h_sync(&h_fail, impl_->d_fail_tmp, sizeof(uint32_t));
    if (h_fail > 0u) {
        impl_->stats.runtime_errors += h_fail;
        impl_->memset_zero(impl_->d_fail_tmp, sizeof(uint32_t));
    }
}

void Runtime::flush_zone1() {
    synchronize();
    if (!impl_->virtual_pools_initialized) return;
    impl_->flush_zone1_internal(true);
}

void Runtime::evict_cold_vram_to_host(uint32_t target_pages) {
    synchronize();
    if (!impl_->virtual_pools_initialized) return;
    impl_->evict_cold_batch(target_pages);
    impl_->reclaim_evict_deferred_on_copy(impl_->current_epoch);
    impl_->reclaim_deferred_epoch(impl_->current_epoch, -1);
}

void Runtime::reclaim_deferred() {
    synchronize();
    if (!impl_->virtual_pools_initialized) return;
    impl_->reclaim_evict_deferred_on_copy(impl_->current_epoch);
    impl_->reclaim_deferred_epoch(impl_->current_epoch, -1);
}

void Runtime::synchronize() {
    impl_->sync_compute();
    impl_->sync_copy();
    impl_->copy_pending[0] = false;
    impl_->copy_pending[1] = false;
    impl_->compute_pending[0] = false;
    impl_->compute_pending[1] = false;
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
    impl_->d2h_sync(&out.alloc_stats, impl_->d_alloc.stats, sizeof(AllocStats));
    DeferredFreeQueue h_q{};
    impl_->d2h_sync(&h_q, impl_->d_df_queues[impl_->active_df_idx], sizeof(DeferredFreeQueue));
    out.deferred_overflow_errors += h_q.overflow_errors;
    if (impl_->d_evict_df_queues[impl_->active_evict_df_idx] != nullptr) {
        DeferredFreeQueue h_evq{};
        impl_->d2h_sync(
            &h_evq, impl_->d_evict_df_queues[impl_->active_evict_df_idx], sizeof(DeferredFreeQueue));
        out.deferred_overflow_errors += h_evq.overflow_errors;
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

VramxPTE* Runtime::device_pte_table() const { return impl_->d_pte_table; }
uint8_t* Runtime::device_zone2_base() const { return impl_->d_alloc.zone2_base; }
uint8_t* Runtime::device_zone1_base() const { return impl_->d_zone1_base; }
Zone2SlabAllocator Runtime::device_allocator() const { return impl_->d_alloc; }
DeferredFreeQueue* Runtime::device_deferred_queue() const {
    return impl_->d_df_queues[impl_->active_df_idx];
}
uint32_t* Runtime::device_fail_counter() const { return impl_->d_fail_tmp; }
void* Runtime::compute_stream() const { return reinterpret_cast<void*>(impl_->compute_stream); }
void* Runtime::copy_stream() const { return reinterpret_cast<void*>(impl_->copy_stream); }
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
    const char* opts[] = {
        "--gpu-architecture=sm_86",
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
