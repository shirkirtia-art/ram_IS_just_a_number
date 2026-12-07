#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bdi_codec.cuh"
#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

namespace vramx {

class Runtime;

enum AccessMode : uint32_t {
    ACCESS_READ_ONLY         = 0u,
    ACCESS_READ_WRITE        = 1u,
    ACCESS_WRITE_DISCARD     = 2u,
    ACCESS_WRITE_ZONE2_DIRECT = 3u
};

enum class ExtentHint : uint8_t {
    AUTO         = 0u, // Default sequential buffers >= 64 MiB to 64/256 KB; sparse/indexed to 4 KB
    PAGE_4KB     = 1u, // Force 4 KB page batching & eviction granularity
    EXTENT_64KB  = 2u, // Coalesce 16 contiguous 4 KB pages (64 KB) per extent
    EXTENT_256KB = 3u  // Coalesce 64 contiguous 4 KB pages (256 KB) per extent
};

template <typename T>
struct buffer {
    uint32_t buffer_id = 0u;
    uint32_t base_vpage = 0u;
    uint32_t num_pages = 0u;
    size_t count = 0u;
    BdiDomain domain = BDI_UNSIGNED_U32;
    CompressionHint hint = CompressionHint::AUTO;
    ExtentHint extent_hint = ExtentHint::AUTO;
    T* native_ptr = nullptr;
    bool is_native_direct = false;
    Runtime* owner_rt = nullptr;

    static constexpr uint32_t elements_per_page() {
        return static_cast<uint32_t>(VRAMX_PAGE_BYTES / sizeof(T));
    }

    uint32_t vpage_of(size_t elem_idx) const {
        return base_vpage + static_cast<uint32_t>(elem_idx / elements_per_page());
    }

    uint32_t elem_offset_in_page(size_t elem_idx) const {
        return static_cast<uint32_t>(elem_idx % elements_per_page());
    }

    inline void set_compression_hint(CompressionHint new_hint);
    inline void set_extent_hint(ExtentHint new_hint);
};

struct TileSpan {
    uint32_t buffer_id = 0u;
    uint32_t vpage_offset = 0u;
    uint32_t page_count = 0u;
    AccessMode access_mode = ACCESS_READ_ONLY;
};

struct TileTask {
    uint32_t buffer_id = 0u;
    uint32_t vpage_offset = 0u;
    uint32_t page_count = 0u;
    AccessMode access_mode = ACCESS_READ_ONLY;
    std::function<void(Runtime& rt, uint32_t batch_idx, void* compute_stream)> launch_fn;
    std::vector<TileSpan> extra_spans{};
};

struct RuntimeConfig {
    uint32_t max_virtual_pages = 16777216u;               // 64 GiB virtual space (128 MiB PTE table)
    uint32_t zone2_superslabs = 9830u;                    // ~2.4 GiB Zone 2 pool (256 KiB super-slabs)
    uint32_t zone1_frames = 131072u;                      // 512 MiB Zone 1 scratchpad (4 KB frames)
    uint64_t host_pool_bytes = 1024ull * 1024ull * 1024ull; // 1 GiB pinned compressed host pool
    uint32_t staging_bytes = 8u * 1024u * 1024u;          // 8 MiB per H2D triple-buffered staging slot
    uint32_t evict_staging_bytes = 8u * 1024u * 1024u;    // 8 MiB per D2H triple-buffered staging slot
    uint32_t max_staging_pages = 2048u;                   // Max pages per bulk H2D/D2H batch
    uint32_t zone1_low_watermark = 0u;                    // Auto: zone1_frames / 4
    uint32_t zone2_low_superslab_watermark = 0u;          // Auto: max(8u, zone2_superslabs / 8)
    uint32_t deferred_queue_capacity = 262144u;           // Deferred free entries per ping-pong queue
    std::string source_dir = ".";                         // Directory containing .cuh files (NVRTC)
    bool enable_native_fast_path = true;                  // Lazy Zone 1/2: use native VRAM when within budget
    size_t native_headroom_margin_bytes = 256ull * 1024ull * 1024ull;
};

struct RuntimeStats {
    uint64_t zone1_checkouts = 0ull;
    uint64_t zone1_flushes = 0ull;
    uint64_t host_evictions = 0ull;
    uint64_t host_prefetches = 0ull;
    uint64_t bulk_d2h_transfers = 0ull;
    uint64_t bulk_h2d_transfers = 0ull;
    uint64_t bulk_d2h_bytes = 0ull;
    uint64_t bulk_h2d_bytes = 0ull;
    uint64_t reclaimed_slabs = 0ull;
    uint64_t batches_executed = 0ull;
    uint32_t active_zone1_frames = 0u;
    uint32_t free_zone1_frames = 0u;
    uint32_t free_zone2_superslabs = 0u;
    uint32_t host_backed_pages = 0u;
    uint64_t host_pool_used_bytes = 0ull;
    AllocStats alloc_stats{};
    uint32_t deferred_overflow_errors = 0u;
    uint32_t runtime_errors = 0u;
    bool virtualized_active = false;
    uint32_t zone2_total_superslabs = 0u;
    uint64_t native_direct_bytes = 0ull;
    uint64_t demotion_count = 0ull;
    uint64_t clockpro_hot_promotions = 0ull;
    uint64_t eviction_re_faults = 0ull;
    uint64_t pcie_h2d_bytes = 0ull;
    uint64_t pcie_d2h_bytes = 0ull;
    uint64_t pcie_h2d_ops = 0ull;
    uint64_t pcie_d2h_ops = 0ull;
    uint32_t async_engine_count = 0u;
};

class Runtime {
public:
    Runtime();
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    void init(const RuntimeConfig& cfg = RuntimeConfig{});
    void shutdown();

    template <typename T>
    buffer<T> alloc_buffer(
            size_t count,
            BdiDomain domain = BDI_UNSIGNED_U32,
            CompressionHint hint = CompressionHint::AUTO,
            ExtentHint extent_hint = ExtentHint::AUTO) {
        static_assert((VRAMX_PAGE_BYTES % sizeof(T)) == 0u,
                      "vramx::buffer<T> requires sizeof(T) to divide 4,096 bytes");
        buffer<T> buf{};
        buf.count = count;
        buf.domain = domain;
        buf.hint = hint;
        buf.extent_hint = extent_hint;
        uint64_t total_bytes = static_cast<uint64_t>(count) * sizeof(T);
        uint32_t num_pages = static_cast<uint32_t>((total_bytes + VRAMX_PAGE_BYTES - 1ull) / VRAMX_PAGE_BYTES);
        if (num_pages == 0u && count > 0u) num_pages = 1u;
        buf.num_pages = num_pages;
        void* raw_native = nullptr;
        buf.buffer_id = alloc_virtual_range(
            num_pages, domain, hint, extent_hint, buf.base_vpage, &raw_native);
        buf.native_ptr = reinterpret_cast<T*>(raw_native);
        buf.is_native_direct = (raw_native != nullptr);
        buf.owner_rt = this;
        return buf;
    }

    void set_buffer_compression_hint(uint32_t buffer_id, CompressionHint hint);
    void set_buffer_extent_hint(uint32_t buffer_id, ExtentHint hint);
    void* device_native_ptr(uint32_t buffer_id) const;
    bool is_buffer_native_direct(uint32_t buffer_id) const;
    CompressionHint effective_compression_hint(uint32_t buffer_id) const;
    ExtentHint effective_extent_hint(uint32_t buffer_id) const;

    template <typename T>
    T* buffer_native_ptr(const buffer<T>& buf) const {
        return reinterpret_cast<T*>(device_native_ptr(buf.buffer_id));
    }

    // Submit tile tasks partitioned into Zone 1 / Zone 2 bounded batches with
    // double-buffered PCIe prefetch on copy_stream overlapped with compute_stream.
    void submit(const std::vector<TileTask>& tasks);

    // Compress and evict all unpinned Zone 1 frames back to Zone 2
    void flush_zone1();

    // Evict cold RES_VRAM_COMPRESSED pages from Zone 2 to pinned Host RAM
    void evict_cold_vram_to_host(uint32_t target_pages = 4096u);

    // Reclaim all pending DeferredFreeQueue slabs up to current_epoch
    void reclaim_deferred();

    // Wait for all streams and retrieve live runtime counters
    void synchronize();
    RuntimeStats get_stats();
    uint32_t query_free_zone2_superslabs();

    // Device pointers and stream handles for user kernels
    VramxPTE* device_pte_table() const;
    uint8_t* device_zone2_base() const;
    uint8_t* device_zone1_base() const;
    Zone2SlabAllocator device_allocator() const;
    DeferredFreeQueue* device_deferred_queue() const;
    uint32_t* device_fail_counter() const;
    void* compute_stream() const;
    void* copy_stream() const;
    void* h2d_stream() const;
    void* d2h_stream() const;
    uint32_t current_epoch() const;

#ifdef VRAMX_USE_NVRTC
    // Compile user CUDA source in the Runtime's active CUcontext (with -lineinfo on sm_86)
    void* compile_cuda_module(const std::string& cu_file_path);
    void unload_cuda_module(void* module_handle);
    void* get_kernel_function(void* module_handle, const char* kernel_name);
    void launch_function(
        void* fn_handle,
        uint32_t grid_x,
        uint32_t block_x,
        uint32_t shared_bytes,
        void* stream_handle,
        void** args);
    void launch_kernel(
        void* module_handle,
        const char* kernel_name,
        uint32_t grid_x,
        uint32_t block_x,
        uint32_t shared_bytes,
        void* stream_handle,
        void** args);
#endif

private:
    uint32_t alloc_virtual_range(
        uint32_t num_pages,
        BdiDomain domain,
        CompressionHint hint,
        ExtentHint extent_hint,
        uint32_t& out_base_vpage,
        void** out_native_ptr);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

template <typename T>
inline void buffer<T>::set_compression_hint(CompressionHint new_hint) {
    hint = new_hint;
    if (owner_rt != nullptr) {
        owner_rt->set_buffer_compression_hint(buffer_id, new_hint);
        native_ptr = reinterpret_cast<T*>(owner_rt->device_native_ptr(buffer_id));
        is_native_direct = (native_ptr != nullptr);
    }
}

template <typename T>
inline void buffer<T>::set_extent_hint(ExtentHint new_hint) {
    extent_hint = new_hint;
    if (owner_rt != nullptr) {
        owner_rt->set_buffer_extent_hint(buffer_id, new_hint);
    }
}

} // namespace vramx
