#ifndef VRAMX_DEVICE_ONLY
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "runtime.hpp"
#endif

#include "bdi_codec.cuh"
#include "page_view.cuh"
#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

// ============================================================================
// User Device Kernels (compiled by both nvcc -arch=sm_86 and NVRTC -lineinfo)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

// Deterministic element generator for Test 1 (unsigned uint32)
__device__ __forceinline__ uint32_t expected_t1_word(uint32_t rel_page, uint32_t elem) {
    return rel_page * 1000u + (elem & 63u);
}

// Deterministic element generator for Test 2 (7/8 compressible int32, 1/8 high-entropy random)
__device__ __forceinline__ int32_t expected_t2_word(uint32_t rel_page, uint32_t elem) {
    if ((rel_page & 7u) == 7u) {
        uint32_t x = (rel_page * 747796405u) ^ (elem * 2891336453u) ^ 0x9E3779B9u;
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        return static_cast<int32_t>(x);
    }
    int32_t base = static_cast<int32_t>((rel_page % 257u)) - 128;
    // Alternating +-512 deltas -> 11 bits -> snaps to bw=16 (~2x compressed)
    int32_t delta = static_cast<int32_t>((elem & 31u) * 32u) - 512;
    return base + delta;
}

extern "C" __global__ void t1_write_discard_kernel(
        const vramx::VramxPTE* pte_table,
        uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        uint32_t* native_ptr,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(my_tlb);
    }

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t vpage = base_vpage + rel_page;
    uint32_t* ptr = vramx::page_view<uint32_t>::acquire_write(
        my_tlb, pte_table, vpage, zone1_base, nullptr, nullptr, native_ptr, rel_page);
    if (ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        ptr[elem] = expected_t1_word(rel_page, elem);
    }
}

extern "C" __global__ void t1_atomic_add_kernel(
        const vramx::VramxPTE* pte_table,
        uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        uint32_t add_val,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    vramx::warp_tlb_invalidate(my_tlb);

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t vpage = base_vpage + rel_page;
    uint32_t* ptr = vramx::page_view<uint32_t>::acquire_zone1_write(
        my_tlb, pte_table, vpage, zone1_base);
    if (ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        atomicAdd(&ptr[elem], add_val);
    }
}

extern "C" __global__ void t1_verify_read_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        uint32_t add_val,
        uint32_t expect_zero,
        const uint32_t* native_ptr,
        uint32_t* fail_count) {
    __shared__ alignas(16) uint32_t smem_dec[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(my_tlb);
    }

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t vpage = base_vpage + rel_page;
    vramx::page_view<uint32_t> view = vramx::page_view<uint32_t>::acquire_read(
        my_tlb, pte_table, vpage, zone2_base, zone1_base, smem_dec[warp_in_blk],
        nullptr, nullptr, native_ptr, rel_page);
    if (!view.ok || view.ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        uint32_t exp = (expect_zero != 0u) ? 0u : (expected_t1_word(rel_page, elem) + add_val);
        if (view[elem] != exp) {
            atomicAdd(fail_count, 1u);
        }
    }
}

extern "C" __global__ void t3_write_random_kernel(
        const vramx::VramxPTE* pte_table,
        uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        uint32_t* native_ptr,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    if (native_ptr == nullptr) {
        vramx::warp_tlb_invalidate(my_tlb);
    }

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t* ptr = vramx::page_view<uint32_t>::acquire_write(
        my_tlb, pte_table, base_vpage + rel_page, zone1_base,
        nullptr, nullptr, native_ptr, rel_page);
    if (ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        uint32_t x = (rel_page * 747796405u) ^ (elem * 2891336453u) ^ 0x9E3779B9u;
        x ^= x >> 16;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        ptr[elem] = x;
    }
}

extern "C" __global__ void t2_write_discard_kernel(
        const vramx::VramxPTE* pte_table,
        uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    vramx::warp_tlb_invalidate(my_tlb);

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t vpage = base_vpage + rel_page;
    int32_t* ptr = vramx::page_view<int32_t>::acquire_zone1_write(
        my_tlb, pte_table, vpage, zone1_base);
    if (ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        ptr[elem] = expected_t2_word(rel_page, elem);
    }
}

extern "C" __global__ void t2_atomic_add_i32_kernel(
        const vramx::VramxPTE* pte_table,
        uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        int32_t add_val,
        uint32_t* fail_count) {
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    vramx::warp_tlb_invalidate(my_tlb);

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t vpage = base_vpage + rel_page;
    int32_t* ptr = vramx::page_view<int32_t>::acquire_zone1_write(
        my_tlb, pte_table, vpage, zone1_base);
    if (ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        atomicAdd(reinterpret_cast<int*>(&ptr[elem]), static_cast<int>(add_val));
    }
}

extern "C" __global__ void t2_verify_read_i32_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t base_vpage,
        uint32_t vpage_offset,
        uint32_t page_count,
        int32_t add_val,
        uint32_t* fail_count) {
    __shared__ alignas(16) int32_t smem_dec[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t warp_in_blk = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_blk;
    if (global_warp >= page_count) return;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_blk];
    vramx::warp_tlb_invalidate(my_tlb);

    uint32_t rel_page = vpage_offset + global_warp;
    uint32_t vpage = base_vpage + rel_page;
    vramx::page_view<int32_t> view = vramx::page_view<int32_t>::acquire_read(
        my_tlb, pte_table, vpage, zone2_base, zone1_base, smem_dec[warp_in_blk]);
    if (!view.ok || view.ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t elem = c * 32u + lane;
        int32_t exp = static_cast<int32_t>(
            static_cast<uint32_t>(expected_t2_word(rel_page, elem)) +
            static_cast<uint32_t>(add_val));
        if (view[elem] != exp) {
            atomicAdd(fail_count, 1u);
        }
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__

// ============================================================================
// Host Test Suite
// ============================================================================
#ifndef VRAMX_DEVICE_ONLY

#ifdef VRAMX_USE_NVRTC
#include <cuda.h>
#define CHECK_CU_T(call)                                                               \
    do {                                                                               \
        CUresult _e = (call);                                                          \
        if (_e != CUDA_SUCCESS) {                                                      \
            const char* _s = nullptr;                                                  \
            cuGetErrorString(_e, &_s);                                                 \
            std::fprintf(stderr, "CUDA Driver error %d (%s) at %s:%d\n",              \
                         static_cast<int>(_e), _s ? _s : "?", __FILE__, __LINE__);     \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#else
#include <cuda_runtime.h>
#define CHECK_RT_T(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d\n",              \
                         static_cast<int>(_e), cudaGetErrorString(_e),                 \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)
#endif

static bool file_exists(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return static_cast<bool>(ifs);
}

static std::string resolve_source_dir(const char* argv0) {
    if (file_exists("./runtime_kernels.cuh")) return ".";
    if (argv0 != nullptr) {
        std::string exe_path(argv0);
        size_t pos = exe_path.find_last_of('/');
        if (pos != std::string::npos) {
            std::string dir = exe_path.substr(0, pos);
            if (file_exists(dir + "/runtime_kernels.cuh")) return dir;
        }
    }
#ifdef VRAMX_SRC_DIR
    if (file_exists(std::string(VRAMX_SRC_DIR) + "/runtime_kernels.cuh")) return VRAMX_SRC_DIR;
#endif
    return ".";
}

static uint32_t* alloc_fail_counter(vramx::Runtime&) {
#ifdef VRAMX_USE_NVRTC
    CUdeviceptr p = 0;
    CHECK_CU_T(cuMemAlloc(&p, sizeof(uint32_t)));
    CHECK_CU_T(cuMemsetD8(p, 0, sizeof(uint32_t)));
    return reinterpret_cast<uint32_t*>(p);
#else
    uint32_t* p = nullptr;
    CHECK_RT_T(cudaMalloc(&p, sizeof(uint32_t)));
    CHECK_RT_T(cudaMemset(p, 0, sizeof(uint32_t)));
    return p;
#endif
}

static uint32_t read_and_free_fail_counter(uint32_t* d_fail) {
    uint32_t h_fail = 0u;
#ifdef VRAMX_USE_NVRTC
    CHECK_CU_T(cuMemcpyDtoH(&h_fail, reinterpret_cast<CUdeviceptr>(d_fail), sizeof(uint32_t)));
    CHECK_CU_T(cuMemFree(reinterpret_cast<CUdeviceptr>(d_fail)));
#else
    CHECK_RT_T(cudaMemcpy(&h_fail, d_fail, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_RT_T(cudaFree(d_fail));
#endif
    return h_fail;
}

int main(int argc, char** argv) {
    std::string src_dir = resolve_source_dir(argc > 0 ? argv[0] : nullptr);

    // ------------------------------------------------------------------------
    // Test 1: 16 GiB Zero-Cost Virtual Buffer + Zone 1 Checkout / atomicAdd / Flush
    // ------------------------------------------------------------------------
    {
        vramx::RuntimeConfig cfg;
        cfg.enable_native_fast_path = false;
        cfg.max_virtual_pages = 16777216u; // 64 GiB virtual space (128 MiB PTE table)
        cfg.zone2_superslabs = 8192u;      // 2.0 GiB Zone 2 pool
        cfg.zone1_frames = 65536u;         // 256 MiB Zone 1 scratchpad
        cfg.host_pool_bytes = 256ull * 1024ull * 1024ull;
        cfg.staging_bytes = 8u * 1024u * 1024u;
        cfg.source_dir = src_dir;

        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif

        // Allocate 16 GiB virtual buffer (4,294,967,296 uint32_t elements = 4,194,304 pages)
        const size_t elems_16gb = 4ULL << 30;
        vramx::buffer<uint32_t> big_buf = rt.alloc_buffer<uint32_t>(
            elems_16gb, vramx::BDI_UNSIGNED_U32);
        assert(big_buf.num_pages == 4194304u);

        vramx::RuntimeStats st0 = rt.get_stats();
        assert(st0.free_zone2_superslabs == cfg.zone2_superslabs);
        assert(st0.active_zone1_frames == 0u);
        assert(st0.host_pool_used_bytes == 0ull);

        uint32_t* d_fail = alloc_fail_counter(rt);
        const uint32_t off_a = 0u;
        const uint32_t off_b = 2000000u; // ~7.6 GiB offset inside 16 GiB virtual buffer
        const uint32_t tile_pages = 1024u;

        // Pass 1: ACCESS_WRITE_DISCARD (skips decompression)
        std::vector<vramx::TileTask> pass1;
        for (uint32_t off : {off_a, off_b}) {
            pass1.push_back(vramx::TileTask{
                big_buf.buffer_id, off, tile_pages, vramx::ACCESS_WRITE_DISCARD,
                [=, &big_buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = big_buf.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = tile_pages;
                    uint32_t* nat = r.buffer_native_ptr(big_buf);
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &base_vp, &vo, &pc, &nat, &df};
                    r.launch_kernel(user_mod, "t1_write_discard_kernel", blocks, 128u, 0u, stream, args);
#else
                    t1_write_discard_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, base_vp, vo, pc, nat, d_fail);
#endif
                }
            });
        }
        rt.submit(pass1);

        // Pass 2: ACCESS_READ_WRITE native atomicAdd(+7) in Zone 1
        const uint32_t add_val = 7u;
        std::vector<vramx::TileTask> pass2;
        for (uint32_t off : {off_a, off_b}) {
            pass2.push_back(vramx::TileTask{
                big_buf.buffer_id, off, tile_pages, vramx::ACCESS_READ_WRITE,
                [=, &big_buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = big_buf.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = tile_pages;
                    uint32_t av = add_val;
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &base_vp, &vo, &pc, &av, &df};
                    r.launch_kernel(user_mod, "t1_atomic_add_kernel", blocks, 128u, 0u, stream, args);
#else
                    t1_atomic_add_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, base_vp, vo, pc, av, d_fail);
#endif
                }
            });
        }
        rt.submit(pass2);

        // Flush Zone 1 back to Zone 2 compressed pool
        rt.flush_zone1();
        vramx::RuntimeStats st_flushed = rt.get_stats();
        assert(st_flushed.active_zone1_frames == 0u);
        assert(st_flushed.zone1_flushes == 2048u);
        assert(st_flushed.free_zone2_superslabs < cfg.zone2_superslabs);

        // Pass 3: Verify written ranges (+7) AND untouched zero-elided range at offset 1,000,000
        std::vector<vramx::TileTask> pass3;
        struct VerifyRange { uint32_t off; uint32_t exp_zero; };
        for (VerifyRange vr : {VerifyRange{off_a, 0u}, VerifyRange{off_b, 0u}, VerifyRange{1000000u, 1u}}) {
            pass3.push_back(vramx::TileTask{
                big_buf.buffer_id, vr.off, tile_pages, vramx::ACCESS_READ_ONLY,
                [=, &big_buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    const uint8_t* z2 = r.device_zone2_base();
                    const uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = big_buf.base_vpage;
                    uint32_t vo = vr.off;
                    uint32_t pc = tile_pages;
                    uint32_t av = add_val;
                    uint32_t ez = vr.exp_zero;
                    const uint32_t* nat = r.buffer_native_ptr(big_buf);
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z2, &z1, &base_vp, &vo, &pc, &av, &ez, &nat, &df};
                    r.launch_kernel(user_mod, "t1_verify_read_kernel", blocks, 128u, 0u, stream, args);
#else
                    t1_verify_read_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z2, z1, base_vp, vo, pc, av, ez, nat, d_fail);
#endif
                }
            });
        }
        rt.submit(pass3);

        vramx::RuntimeStats st_end = rt.get_stats();
        uint32_t h_fail = read_and_free_fail_counter(d_fail);
        assert(h_fail == 0u);
        assert(st_end.runtime_errors == 0u);
        assert(st_end.alloc_stats.double_free_errors == 0u);
        assert(st_end.alloc_stats.invalid_state_errors == 0u);

        std::printf("[PASS] Test 1: 16 GiB virtual alloc (0 B initial physical), Zone 1 checkout/atomicAdd, flush (%lu flushed), bit-exact read\n",
                    static_cast<unsigned long>(st_end.zone1_flushes));
#ifdef VRAMX_USE_NVRTC
        rt.unload_cuda_module(user_mod);
#endif
        rt.shutdown();
    }

    // ------------------------------------------------------------------------
    // Test 2: 512 MiB Buffer in Constrained 64 MiB Zone 2 + 16 MiB Zone 1 + 1 GiB Host RAM
    // ------------------------------------------------------------------------
    {
        vramx::RuntimeConfig cfg;
        cfg.enable_native_fast_path = false;
        cfg.max_virtual_pages = 262144u;   // 1 GiB virtual space
        cfg.zone2_superslabs = 256u;       // 64 MiB Zone 2
        cfg.zone1_frames = 4096u;          // 16 MiB Zone 1
        cfg.host_pool_bytes = 1024ull * 1024ull * 1024ull; // 1 GiB pinned Host RAM
        cfg.staging_bytes = 8u * 1024u * 1024u;            // 8 MiB bulk DMA staging
        cfg.max_staging_pages = 2048u;
        cfg.zone1_low_watermark = 1024u;
        cfg.zone2_low_superslab_watermark = 48u;
        cfg.source_dir = src_dir;

        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif

        // 512 MiB virtual buffer = 131,072 pages = 134,217,728 int32_t elements
        // (8x Zone 2 capacity, 32x Zone 1 capacity)
        const uint32_t total_pages = 131072u;
        const size_t total_elems = static_cast<size_t>(total_pages) * vramx::VRAMX_PAGE_WORDS;
        vramx::buffer<int32_t> buf = rt.alloc_buffer<int32_t>(total_elems, vramx::BDI_SIGNED_I32);
        assert(buf.num_pages == total_pages);

        uint32_t* d_fail = alloc_fail_counter(rt);
        const uint32_t tile_pages = 2048u; // 8 MiB per tile task -> 64 tile tasks = 512 MiB
        const uint32_t num_tiles = total_pages / tile_pages;

        // Pass 1: Write all 512 MiB via ACCESS_WRITE_DISCARD (forces Zone 1 flushes & Zone 2->Host evictions)
        std::vector<vramx::TileTask> write_tasks;
        write_tasks.reserve(num_tiles);
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            uint32_t off = t * tile_pages;
            write_tasks.push_back(vramx::TileTask{
                buf.buffer_id, off, tile_pages, vramx::ACCESS_WRITE_DISCARD,
                [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = buf.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = tile_pages;
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &base_vp, &vo, &pc, &df};
                    r.launch_kernel(user_mod, "t2_write_discard_kernel", blocks, 128u, 0u, stream, args);
#else
                    t2_write_discard_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, base_vp, vo, pc, d_fail);
#endif
                }
            });
        }
        rt.submit(write_tasks);
        rt.flush_zone1();

        vramx::RuntimeStats st_w = rt.get_stats();
        std::printf("[Phase 3 Spillover After 512 MiB Write] evictions=%lu (d2h=%lu, %.1f MiB) host_pages=%u zone1_flushes=%lu\n",
                    static_cast<unsigned long>(st_w.host_evictions),
                    static_cast<unsigned long>(st_w.bulk_d2h_transfers),
                    static_cast<double>(st_w.bulk_d2h_bytes) / (1024.0 * 1024.0),
                    st_w.host_backed_pages,
                    static_cast<unsigned long>(st_w.zone1_flushes));
        assert(st_w.host_evictions > 0ull);
        assert(st_w.bulk_d2h_transfers > 0ull);

        // Pass 2: Read-Modify-Write (ACCESS_READ_WRITE + atomicAdd(+13)) across all 512 MiB
        // Exercises double-buffered bulk PCIe prefetch on copy_stream overlapped with compute_stream.
        const int32_t add_i32 = 13;
        std::vector<vramx::TileTask> rmw_tasks;
        rmw_tasks.reserve(num_tiles);
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            uint32_t off = t * tile_pages;
            rmw_tasks.push_back(vramx::TileTask{
                buf.buffer_id, off, tile_pages, vramx::ACCESS_READ_WRITE,
                [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = buf.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = tile_pages;
                    int32_t av = add_i32;
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &base_vp, &vo, &pc, &av, &df};
                    r.launch_kernel(user_mod, "t2_atomic_add_i32_kernel", blocks, 128u, 0u, stream, args);
#else
                    t2_atomic_add_i32_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, base_vp, vo, pc, av, d_fail);
#endif
                }
            });
        }
        rt.submit(rmw_tasks);
        rt.flush_zone1();

        // Pass 3: Read-only verification across all 134,217,728 int32_t elements (512 MiB)
        std::vector<vramx::TileTask> verify_tasks;
        verify_tasks.reserve(num_tiles);
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            uint32_t off = t * tile_pages;
            verify_tasks.push_back(vramx::TileTask{
                buf.buffer_id, off, tile_pages, vramx::ACCESS_READ_ONLY,
                [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    const uint8_t* z2 = r.device_zone2_base();
                    const uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = buf.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = tile_pages;
                    int32_t av = add_i32;
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z2, &z1, &base_vp, &vo, &pc, &av, &df};
                    r.launch_kernel(user_mod, "t2_verify_read_i32_kernel", blocks, 128u, 0u, stream, args);
#else
                    t2_verify_read_i32_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z2, z1, base_vp, vo, pc, av, d_fail);
#endif
                }
            });
        }
        rt.submit(verify_tasks);

        vramx::RuntimeStats st_final = rt.get_stats();
        uint32_t h_fail = read_and_free_fail_counter(d_fail);

        std::printf("[PASS] Test 2: 512 MiB oversubscribed inside 64 MiB Zone 2 + 16 MiB Zone 1 (0 bit diffs)\n");
        std::printf("  batches=%lu checkouts=%lu flushes=%lu reclaimed_slabs=%lu\n",
                    static_cast<unsigned long>(st_final.batches_executed),
                    static_cast<unsigned long>(st_final.zone1_checkouts),
                    static_cast<unsigned long>(st_final.zone1_flushes),
                    static_cast<unsigned long>(st_final.reclaimed_slabs));
        std::printf("  evictions=%lu (d2h_bulk=%lu, %.1f MiB) prefetches=%lu (h2d_bulk=%lu, %.1f MiB)\n",
                    static_cast<unsigned long>(st_final.host_evictions),
                    static_cast<unsigned long>(st_final.bulk_d2h_transfers),
                    static_cast<double>(st_final.bulk_d2h_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long>(st_final.host_prefetches),
                    static_cast<unsigned long>(st_final.bulk_h2d_transfers),
                    static_cast<double>(st_final.bulk_h2d_bytes) / (1024.0 * 1024.0));

        assert(h_fail == 0u);
        assert(st_final.runtime_errors == 0u);
        assert(st_final.deferred_overflow_errors == 0u);
        assert(st_final.alloc_stats.double_free_errors == 0u);
        assert(st_final.alloc_stats.invalid_state_errors == 0u);
        assert(st_final.host_evictions > 0ull);
        assert(st_final.host_prefetches > 0ull);
        assert(st_final.bulk_d2h_transfers > 0ull);
        assert(st_final.bulk_h2d_transfers > 0ull);
        assert(st_final.reclaimed_slabs > 0ull);

#ifdef VRAMX_USE_NVRTC
        rt.unload_cuda_module(user_mod);
#endif
        rt.shutdown();
    }

    // ------------------------------------------------------------------------
    // Test 3: RES_NATIVE_DIRECT Fast Path, 1.0 GiB -> Virtualized Demotion Parity & Auto-Bypass
    // ------------------------------------------------------------------------
    {
        vramx::RuntimeConfig cfg;
        cfg.enable_native_fast_path = true;
        cfg.native_headroom_margin_bytes = 256ull * 1024ull * 1024ull;
        cfg.max_virtual_pages = 2097152u; // 8 GiB virtual space
        cfg.zone2_superslabs = 4096u;     // 1.0 GiB Zone 2 pool (sufficient for 1.0 GiB @ 2.67x)
        cfg.zone1_frames = 32768u;        // 128 MiB Zone 1 scratchpad
        cfg.host_pool_bytes = 3ULL << 30; // 3.0 GiB Host RAM
        cfg.staging_bytes = 8u * 1024u * 1024u;
        cfg.source_dir = src_dir;

        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif

        vramx::RuntimeStats st_init = rt.get_stats();
        assert(!st_init.virtualized_active);
        assert(st_init.zone2_total_superslabs == 0u);
        assert(st_init.native_direct_bytes == 0ull);

        // Allocate 1.0 GiB buffer (262,144 pages): must land in RES_NATIVE_DIRECT
        const uint32_t pages_1gb = 262144u;
        const size_t elems_1gb = static_cast<size_t>(pages_1gb) * vramx::VRAMX_PAGE_WORDS;
        vramx::buffer<uint32_t> buf_a = rt.alloc_buffer<uint32_t>(
            elems_1gb, vramx::BDI_UNSIGNED_U32);
        assert(buf_a.is_native_direct);
        assert(buf_a.native_ptr != nullptr);
        assert(rt.is_buffer_native_direct(buf_a.buffer_id));
        vramx::RuntimeStats st_nat = rt.get_stats();
        assert(!st_nat.virtualized_active);
        assert(st_nat.native_direct_bytes == (1ULL << 30));

        uint32_t* d_fail = alloc_fail_counter(rt);

        // Populate full 1.0 GiB via RES_NATIVE_DIRECT fast path (bypasses Zone 1/PTE)
        const uint32_t tile_pages = 16384u;
        std::vector<vramx::TileTask> fill_tasks;
        for (uint32_t off = 0u; off < pages_1gb; off += tile_pages) {
            uint32_t cnt = std::min(tile_pages, pages_1gb - off);
            fill_tasks.push_back(vramx::TileTask{
                buf_a.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=, &buf_a](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = buf_a.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = cnt;
                    uint32_t* nat = r.buffer_native_ptr(buf_a);
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &base_vp, &vo, &pc, &nat, &df};
                    r.launch_kernel(user_mod, "t1_write_discard_kernel", blocks, 128u, 0u, stream, args);
#else
                    t1_write_discard_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, base_vp, vo, pc, nat, d_fail);
#endif
                }
            });
        }
        rt.submit(fill_tasks);
        vramx::RuntimeStats st_after_fill = rt.get_stats();
        assert(!st_after_fill.virtualized_active);
        assert(st_after_fill.zone1_flushes == 0ull);
        assert(st_after_fill.zone1_checkouts == 0ull);

        // Trigger seamless pressure demotion by allocating 3.0 GiB buffer (exceeds 4 GB VRAM)
        const uint32_t pages_3gb = 786432u;
        const size_t elems_3gb = static_cast<size_t>(pages_3gb) * vramx::VRAMX_PAGE_WORDS;
        vramx::buffer<uint32_t> buf_b = rt.alloc_buffer<uint32_t>(
            elems_3gb, vramx::BDI_UNSIGNED_U32);
        assert(!buf_b.is_native_direct);
        assert(buf_b.native_ptr == nullptr);
        assert(!rt.is_buffer_native_direct(buf_a.buffer_id));
        assert(rt.buffer_native_ptr(buf_a) == nullptr);

        vramx::RuntimeStats st_dem = rt.get_stats();
        assert(st_dem.virtualized_active);
        assert(st_dem.demotion_count >= 1ull);
        assert(st_dem.native_direct_bytes == 0ull);

        // Read back full 1.0 GiB of buf_a from virtualized Zone 2 and verify 0 bit diffs
        std::vector<vramx::TileTask> ver_tasks;
        for (uint32_t off = 0u; off < pages_1gb; off += tile_pages) {
            uint32_t cnt = std::min(tile_pages, pages_1gb - off);
            ver_tasks.push_back(vramx::TileTask{
                buf_a.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                [=, &buf_a](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    const uint8_t* z2 = r.device_zone2_base();
                    const uint8_t* z1 = r.device_zone1_base();
                    uint32_t base_vp = buf_a.base_vpage;
                    uint32_t vo = off;
                    uint32_t pc = cnt;
                    uint32_t av = 0u;
                    uint32_t ez = 0u;
                    const uint32_t* nat = r.buffer_native_ptr(buf_a);
                    uint32_t* df = d_fail;
                    uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z2, &z1, &base_vp, &vo, &pc, &av, &ez, &nat, &df};
                    r.launch_kernel(user_mod, "t1_verify_read_kernel", blocks, 128u, 0u, stream, args);
#else
                    t1_verify_read_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z2, z1, base_vp, vo, pc, av, ez, nat, d_fail);
#endif
                }
            });
        }
        rt.submit(ver_tasks);

        // Write 512 random pages into buf_b and flush -> triggers >=90% RAW auto-bypass promotion
        const uint32_t rand_pages = 512u;
        std::vector<vramx::TileTask> rand_tasks;
        rand_tasks.push_back(vramx::TileTask{
            buf_b.buffer_id, 0u, rand_pages, vramx::ACCESS_WRITE_DISCARD,
            [=, &buf_b](vramx::Runtime& r, uint32_t, void* stream) {
                const vramx::VramxPTE* ptes = r.device_pte_table();
                uint8_t* z1 = r.device_zone1_base();
                uint32_t base_vp = buf_b.base_vpage;
                uint32_t vo = 0u;
                uint32_t pc = rand_pages;
                uint32_t* nat = r.buffer_native_ptr(buf_b);
                uint32_t* df = d_fail;
                uint32_t blocks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                void* args[] = {&ptes, &z1, &base_vp, &vo, &pc, &nat, &df};
                r.launch_kernel(user_mod, "t3_write_random_kernel", blocks, 128u, 0u, stream, args);
#else
                t3_write_random_kernel<<<blocks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                    ptes, z1, base_vp, vo, pc, nat, d_fail);
#endif
            }
        });
        rt.submit(rand_tasks);
        rt.flush_zone1();
        assert(rt.effective_compression_hint(buf_b.buffer_id) == vramx::CompressionHint::UNCOMPRESSED);

        // Explicit UNCOMPRESSED hint also takes effect immediately
        vramx::buffer<uint32_t> buf_c = rt.alloc_buffer<uint32_t>(
            16u * vramx::VRAMX_PAGE_WORDS, vramx::BDI_UNSIGNED_U32, vramx::CompressionHint::UNCOMPRESSED);
        assert(rt.effective_compression_hint(buf_c.buffer_id) == vramx::CompressionHint::UNCOMPRESSED);

        vramx::RuntimeStats st_end = rt.get_stats();
        uint32_t h_fail = read_and_free_fail_counter(d_fail);
        assert(h_fail == 0u);
        assert(st_end.runtime_errors == 0u);
        assert(st_end.deferred_overflow_errors == 0u);
        assert(st_end.alloc_stats.double_free_errors == 0u);
        assert(st_end.alloc_stats.invalid_state_errors == 0u);

        std::printf("[PASS] Test 3: 1.0 GiB RES_NATIVE_DIRECT -> pressure demotion (%lu demoted) -> virtualized read (0 bit diffs) + auto-bypass UNCOMPRESSED\n",
                    static_cast<unsigned long>(st_end.demotion_count));

#ifdef VRAMX_USE_NVRTC
        rt.unload_cuda_module(user_mod);
#endif
        rt.shutdown();
    }

    std::printf("\nALL PHASE 3 TESTS PASSED ON RTX 2050 (-arch=sm_86)\n");
    return 0;
}

#endif // VRAMX_DEVICE_ONLY
