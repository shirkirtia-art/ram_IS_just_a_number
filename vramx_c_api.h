#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VramxRuntimeHandle* vramx_runtime_t;

enum VramxDomainC {
    VRAMX_DOMAIN_U32 = 0,
    VRAMX_DOMAIN_I32 = 1,
    VRAMX_DOMAIN_F32 = 2
};

enum VramxCompressionHintC {
    VRAMX_HINT_AUTO             = 0,
    VRAMX_HINT_UNCOMPRESSED     = 1,
    VRAMX_HINT_FORCE_COMPRESSED = 2
};

enum VramxExtentHintC {
    VRAMX_EXTENT_AUTO   = 0,
    VRAMX_EXTENT_4KB    = 1,
    VRAMX_EXTENT_64KB   = 2,
    VRAMX_EXTENT_256KB  = 3
};

typedef struct VramxConfigC {
    uint32_t max_virtual_pages;
    uint32_t zone2_superslabs;
    uint32_t zone1_frames;
    uint64_t host_pool_bytes;
    uint64_t disk_pool_bytes;
    const char* disk_pool_path;
    const char* source_dir;
    uint32_t staging_bytes;
    uint32_t evict_staging_bytes;
    uint32_t max_staging_pages;
    int32_t device_id;
    uint8_t enable_native_fast_path;
    uint8_t use_primary_context;
} VramxConfigC;

typedef struct VramxStatsC {
    uint64_t zone1_checkouts;
    uint64_t zone1_flushes;
    uint64_t host_evictions;
    uint64_t host_prefetches;
    uint64_t host_pool_used_bytes;
    uint64_t disk_write_bytes;
    uint64_t disk_read_bytes;
    uint64_t disk_write_ops;
    uint64_t disk_read_ops;
    uint64_t peak_disk_used_bytes;
    uint64_t native_direct_bytes;
    uint64_t demotion_count;
    uint64_t pte_rollbacks;
    uint64_t reclaimed_slabs;
    uint32_t zone2_total_superslabs;
    uint32_t free_zone2_superslabs;
    uint32_t host_backed_pages;
    uint32_t disk_backed_pages;
    uint32_t runtime_errors;
    int32_t last_status;
    uint8_t virtualized_active;
    uint8_t io_uring_active;
} VramxStatsC;

void vramx_default_config(VramxConfigC* out_cfg);

int32_t vramx_runtime_create(const VramxConfigC* cfg, vramx_runtime_t* out_rt);
void vramx_runtime_destroy(vramx_runtime_t rt);
int32_t vramx_runtime_stats(vramx_runtime_t rt, VramxStatsC* out_stats);

int32_t vramx_buffer_alloc(
    vramx_runtime_t rt,
    size_t bytes,
    uint8_t domain,
    uint8_t compression_hint,
    uint8_t extent_hint,
    uint32_t* out_buffer_id);

void vramx_buffer_free(vramx_runtime_t rt, uint32_t buffer_id);

int32_t vramx_buffer_upload(
    vramx_runtime_t rt,
    uint32_t buffer_id,
    const void* host_src,
    size_t bytes,
    size_t byte_offset);

int32_t vramx_buffer_download(
    vramx_runtime_t rt,
    uint32_t buffer_id,
    void* host_dst,
    size_t bytes,
    size_t byte_offset);

int32_t vramx_buffer_upload_cuda(
    vramx_runtime_t rt,
    uint32_t buffer_id,
    uint64_t dev_src_ptr,
    size_t bytes,
    size_t byte_offset);

int32_t vramx_buffer_download_cuda(
    vramx_runtime_t rt,
    uint32_t buffer_id,
    uint64_t dev_dst_ptr,
    size_t bytes,
    size_t byte_offset);

int32_t vramx_buffer_acquire_native_cuda_ptr(
    vramx_runtime_t rt,
    uint32_t buffer_id,
    uint64_t* out_cuda_ptr,
    size_t* out_bytes);

void vramx_buffer_release_native_cuda_ptr(
    vramx_runtime_t rt,
    uint32_t buffer_id,
    uint64_t cuda_ptr,
    uint8_t dirty_writeback);

const char* vramx_c_status_string(int32_t status_code);

#ifdef __cplusplus
}
#endif
