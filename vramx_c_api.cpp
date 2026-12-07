#include "vramx_c_api.h"
#include "runtime.hpp"

#include <dlfcn.h>
#include <sys/stat.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

struct VramxRuntimeHandle {
    std::unique_ptr<vramx::Runtime> rt;
};

namespace {

bool file_exists_capi(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

std::string resolve_capi_source_dir(const char* requested) {
    if (requested != nullptr && requested[0] != '\0') {
        if (file_exists_capi(std::string(requested) + "/runtime_kernels.cuh")) {
            return std::string(requested);
        }
        return std::string(requested);
    }
    if (file_exists_capi("./runtime_kernels.cuh")) {
        return ".";
    }
#ifdef VRAMX_SRC_DIR
    if (file_exists_capi(std::string(VRAMX_SRC_DIR) + "/runtime_kernels.cuh")) {
        return std::string(VRAMX_SRC_DIR);
    }
#endif
    Dl_info dli{};
    if (::dladdr(reinterpret_cast<const void*>(&vramx_runtime_create), &dli) != 0 &&
        dli.dli_fname != nullptr) {
        std::string so_path(dli.dli_fname);
        size_t p1 = so_path.find_last_of('/');
        if (p1 != std::string::npos) {
            std::string dir1 = so_path.substr(0, p1);
            if (file_exists_capi(dir1 + "/runtime_kernels.cuh")) return dir1;
            size_t p2 = dir1.find_last_of('/');
            if (p2 != std::string::npos) {
                std::string dir2 = dir1.substr(0, p2);
                if (file_exists_capi(dir2 + "/runtime_kernels.cuh")) return dir2;
            }
        }
    }
    return ".";
}

} // namespace

extern "C" {

void vramx_default_config(VramxConfigC* out_cfg) {
    if (out_cfg == nullptr) return;
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->max_virtual_pages = 8388608u; // 32 GiB virtual address space
    out_cfg->zone2_superslabs = 0u;        // Auto
    out_cfg->zone1_frames = vramx::RuntimeConfig::kAutoZone1Frames;
    out_cfg->host_pool_bytes = 1024ull * 1024ull * 1024ull;
    out_cfg->disk_pool_bytes = 0ull;
    out_cfg->disk_pool_path = "/tmp/vramx_nvme_swap.bin";
    out_cfg->source_dir = nullptr;
    out_cfg->staging_bytes = 4u * 1024u * 1024u;
    out_cfg->evict_staging_bytes = 4u * 1024u * 1024u;
    out_cfg->max_staging_pages = 1024u;
    out_cfg->device_id = 0;
    out_cfg->enable_native_fast_path = 1u;
    out_cfg->use_primary_context = 1u;
}

int32_t vramx_runtime_create(const VramxConfigC* cfg, vramx_runtime_t* out_rt) {
    if (out_rt == nullptr) return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    *out_rt = nullptr;

    VramxConfigC eff_c{};
    if (cfg != nullptr) {
        eff_c = *cfg;
    } else {
        vramx_default_config(&eff_c);
    }

    vramx::RuntimeConfig rc{};
    if (eff_c.max_virtual_pages > 0u) rc.max_virtual_pages = eff_c.max_virtual_pages;
    rc.zone2_superslabs = eff_c.zone2_superslabs;
    rc.zone1_frames = eff_c.zone1_frames;
    rc.host_pool_bytes = eff_c.host_pool_bytes;
    rc.disk_pool_bytes = eff_c.disk_pool_bytes;
    if (eff_c.disk_pool_path != nullptr && eff_c.disk_pool_path[0] != '\0') {
        rc.disk_pool_path = eff_c.disk_pool_path;
    }
    rc.source_dir = resolve_capi_source_dir(eff_c.source_dir);
    if (eff_c.staging_bytes > 0u) rc.staging_bytes = eff_c.staging_bytes;
    if (eff_c.evict_staging_bytes > 0u) rc.evict_staging_bytes = eff_c.evict_staging_bytes;
    if (eff_c.max_staging_pages > 0u) rc.max_staging_pages = eff_c.max_staging_pages;
    rc.device_id = eff_c.device_id;
    rc.enable_native_fast_path = (eff_c.enable_native_fast_path != 0u);
    rc.use_primary_context = (eff_c.use_primary_context != 0u);

    auto handle = std::make_unique<VramxRuntimeHandle>();
    handle->rt = std::make_unique<vramx::Runtime>();
    handle->rt->init(rc);
    vramx::VramxStatus init_st = handle->rt->last_status();
    if (init_st != vramx::VramxStatus::OK) {
        return static_cast<int32_t>(init_st);
    }
    *out_rt = handle.release();
    return static_cast<int32_t>(vramx::VramxStatus::OK);
}

void vramx_runtime_destroy(vramx_runtime_t rt) {
    if (rt == nullptr) return;
    if (rt->rt) {
        rt->rt->shutdown();
    }
    delete rt;
}

int32_t vramx_runtime_stats(vramx_runtime_t rt, VramxStatsC* out_stats) {
    if (rt == nullptr || !rt->rt || out_stats == nullptr) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    vramx::RuntimeStats st = rt->rt->get_stats();
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->zone1_checkouts = st.zone1_checkouts;
    out_stats->zone1_flushes = st.zone1_flushes;
    out_stats->host_evictions = st.host_evictions;
    out_stats->host_prefetches = st.host_prefetches;
    out_stats->host_pool_used_bytes = st.host_pool_used_bytes;
    out_stats->disk_write_bytes = st.disk_write_bytes;
    out_stats->disk_read_bytes = st.disk_read_bytes;
    out_stats->disk_write_ops = st.disk_write_ops;
    out_stats->disk_read_ops = st.disk_read_ops;
    out_stats->peak_disk_used_bytes = st.peak_disk_used_bytes;
    out_stats->native_direct_bytes = st.native_direct_bytes;
    out_stats->demotion_count = st.demotion_count;
    out_stats->pte_rollbacks = st.pte_rollbacks;
    out_stats->reclaimed_slabs = st.reclaimed_slabs;
    out_stats->zone2_total_superslabs = st.zone2_total_superslabs;
    out_stats->free_zone2_superslabs = st.free_zone2_superslabs;
    out_stats->host_backed_pages = st.host_backed_pages;
    out_stats->disk_backed_pages = st.disk_backed_pages;
    out_stats->runtime_errors = st.runtime_errors;
    out_stats->last_status = static_cast<int32_t>(st.last_status);
    out_stats->virtualized_active = st.virtualized_active ? 1u : 0u;
    out_stats->io_uring_active = st.io_uring_active ? 1u : 0u;
    return static_cast<int32_t>(vramx::VramxStatus::OK);
}

int32_t vramx_buffer_alloc(
        vramx_runtime_t rt,
        size_t bytes,
        uint8_t domain,
        uint8_t compression_hint,
        uint8_t extent_hint,
        uint32_t* out_buffer_id) {
    if (rt == nullptr || !rt->rt || out_buffer_id == nullptr) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    if (domain > static_cast<uint8_t>(vramx::BDI_FLOAT_F32) ||
        compression_hint > static_cast<uint8_t>(vramx::CompressionHint::FORCE_COMPRESSED) ||
        extent_hint > static_cast<uint8_t>(vramx::ExtentHint::EXTENT_256KB)) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    *out_buffer_id = rt->rt->alloc_raw_buffer(
        bytes,
        static_cast<vramx::BdiDomain>(domain),
        static_cast<vramx::CompressionHint>(compression_hint),
        static_cast<vramx::ExtentHint>(extent_hint));
    return static_cast<int32_t>(rt->rt->last_status());
}

void vramx_buffer_free(vramx_runtime_t rt, uint32_t buffer_id) {
    if (rt == nullptr || !rt->rt) return;
    rt->rt->free_buffer(buffer_id);
}

int32_t vramx_buffer_upload(
        vramx_runtime_t rt,
        uint32_t buffer_id,
        const void* host_src,
        size_t bytes,
        size_t byte_offset) {
    if (rt == nullptr || !rt->rt) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    return static_cast<int32_t>(rt->rt->upload_buffer(buffer_id, host_src, bytes, byte_offset, false));
}

int32_t vramx_buffer_download(
        vramx_runtime_t rt,
        uint32_t buffer_id,
        void* host_dst,
        size_t bytes,
        size_t byte_offset) {
    if (rt == nullptr || !rt->rt) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    return static_cast<int32_t>(rt->rt->download_buffer(buffer_id, host_dst, bytes, byte_offset, false));
}

int32_t vramx_buffer_upload_cuda(
        vramx_runtime_t rt,
        uint32_t buffer_id,
        uint64_t dev_src_ptr,
        size_t bytes,
        size_t byte_offset) {
    if (rt == nullptr || !rt->rt) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    return static_cast<int32_t>(rt->rt->upload_buffer(
        buffer_id, reinterpret_cast<const void*>(static_cast<uintptr_t>(dev_src_ptr)), bytes, byte_offset, true));
}

int32_t vramx_buffer_download_cuda(
        vramx_runtime_t rt,
        uint32_t buffer_id,
        uint64_t dev_dst_ptr,
        size_t bytes,
        size_t byte_offset) {
    if (rt == nullptr || !rt->rt) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    return static_cast<int32_t>(rt->rt->download_buffer(
        buffer_id, reinterpret_cast<void*>(static_cast<uintptr_t>(dev_dst_ptr)), bytes, byte_offset, true));
}

int32_t vramx_buffer_acquire_native_cuda_ptr(
        vramx_runtime_t rt,
        uint32_t buffer_id,
        uint64_t* out_cuda_ptr,
        size_t* out_bytes) {
    if (rt == nullptr || !rt->rt || out_cuda_ptr == nullptr) {
        return static_cast<int32_t>(vramx::VramxStatus::ERR_INVALID_ARG);
    }
    *out_cuda_ptr = 0ull;
    size_t sz = 0ull;
    void* p = rt->rt->acquire_native_cuda_ptr(buffer_id, &sz);
    if (out_bytes != nullptr) *out_bytes = sz;
    if (p == nullptr && sz > 0ull) {
        vramx::VramxStatus st = rt->rt->last_status();
        return static_cast<int32_t>(st != vramx::VramxStatus::OK ? st : vramx::VramxStatus::ERR_OOM_VRAM);
    }
    *out_cuda_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    return static_cast<int32_t>(vramx::VramxStatus::OK);
}

void vramx_buffer_release_native_cuda_ptr(
        vramx_runtime_t rt,
        uint32_t buffer_id,
        uint64_t cuda_ptr,
        uint8_t dirty_writeback) {
    if (rt == nullptr || !rt->rt) return;
    rt->rt->release_native_cuda_ptr(
        buffer_id,
        reinterpret_cast<void*>(static_cast<uintptr_t>(cuda_ptr)),
        dirty_writeback != 0u);
}

const char* vramx_c_status_string(int32_t status_code) {
    return vramx::status_string(static_cast<vramx::VramxStatus>(status_code));
}

} // extern "C"
