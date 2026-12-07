#ifndef VRAMX_DEVICE_ONLY
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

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

    // ------------------------------------------------------------------------
    // Test 4: Clock-Pro Anti-Thrashing, Extent Coalescing (64/256 KB),
    //         and Triple-Buffered Coalesced PCIe Staging
    // ------------------------------------------------------------------------
    {
        // (a) Clock-Pro anti-thrashing under tight 64 MiB Zone 2 with hot working set + cold scans
        {
            vramx::RuntimeConfig cfg;
            cfg.enable_native_fast_path = false;
            cfg.max_virtual_pages = 262144u; // 1 GiB virtual space
            cfg.zone2_superslabs = 256u;     // 64 MiB Zone 2 pool
            cfg.zone1_frames = 2048u;        // 8 MiB Zone 1 scratchpad
            cfg.host_pool_bytes = 512ull * 1024ull * 1024ull;
            cfg.staging_bytes = 4u * 1024u * 1024u;
            cfg.evict_staging_bytes = 4u * 1024u * 1024u;
            cfg.max_staging_pages = 1024u;
            cfg.source_dir = src_dir;

            vramx::Runtime rt;
            rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
            void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif
            uint32_t* d_fail = alloc_fail_counter(rt);

            const uint32_t hot_pages = 8192u;   // 32 MiB uncompressed (~12 MiB compressed)
            const uint32_t cold_pages = 49152u; // 192 MiB uncompressed (~72 MiB compressed)
            vramx::buffer<uint32_t> hot_buf = rt.alloc_buffer<uint32_t>(
                static_cast<size_t>(hot_pages) * vramx::VRAMX_PAGE_WORDS,
                vramx::BDI_UNSIGNED_U32, vramx::CompressionHint::AUTO,
                vramx::ExtentHint::EXTENT_64KB);
            vramx::buffer<uint32_t> cold_buf = rt.alloc_buffer<uint32_t>(
                static_cast<size_t>(cold_pages) * vramx::VRAMX_PAGE_WORDS,
                vramx::BDI_UNSIGNED_U32, vramx::CompressionHint::AUTO,
                vramx::ExtentHint::EXTENT_256KB);

            auto make_write_tasks = [&](const vramx::buffer<uint32_t>& buf, uint32_t pages) {
                std::vector<vramx::TileTask> tasks;
                const uint32_t tile = 1024u;
                for (uint32_t off = 0u; off < pages; off += tile) {
                    uint32_t cnt = std::min(tile, pages - off);
                    tasks.push_back(vramx::TileTask{
                        buf.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                        [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                            const vramx::VramxPTE* ptes = r.device_pte_table();
                            uint8_t* z1 = r.device_zone1_base();
                            uint32_t base_vp = buf.base_vpage;
                            uint32_t vo = off;
                            uint32_t pc = cnt;
                            uint32_t* nat = r.buffer_native_ptr(buf);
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
                return tasks;
            };

            auto make_read_tasks = [&](const vramx::buffer<uint32_t>& buf, uint32_t start_off, uint32_t pages) {
                std::vector<vramx::TileTask> tasks;
                const uint32_t tile = 1024u;
                for (uint32_t off = start_off; off < start_off + pages; off += tile) {
                    uint32_t cnt = std::min(tile, start_off + pages - off);
                    tasks.push_back(vramx::TileTask{
                        buf.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                        [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                            const vramx::VramxPTE* ptes = r.device_pte_table();
                            const uint8_t* z2 = r.device_zone2_base();
                            const uint8_t* z1 = r.device_zone1_base();
                            uint32_t base_vp = buf.base_vpage;
                            uint32_t vo = off;
                            uint32_t pc = cnt;
                            uint32_t av = 0u;
                            uint32_t ez = 0u;
                            const uint32_t* nat = r.buffer_native_ptr(buf);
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
                return tasks;
            };

            rt.submit(make_write_tasks(hot_buf, hot_pages));
            rt.flush_zone1();
            // Cold scan overflows 64 MiB Zone 2 and evicts initial hot pages into ghost ring
            rt.submit(make_write_tasks(cold_buf, cold_pages));
            rt.flush_zone1();

            // Sweep 1 over hot_buf: triggers ghost re-faults & Clock-Pro hot promotions
            uint64_t rf_before_hot1 = rt.get_stats().eviction_re_faults;
            rt.submit(make_read_tasks(hot_buf, 0u, hot_pages));
            vramx::RuntimeStats st_hot1 = rt.get_stats();
            uint64_t hot_refaults_pass1 = st_hot1.eviction_re_faults - rf_before_hot1;
            assert(st_hot1.clockpro_hot_promotions > 0ull);
            assert(hot_refaults_pass1 > 0ull);

            // Cyclic cold chunks interleaved with hot accesses: promoted hot pages must resist eviction
            uint64_t hot_refaults_steady = 0ull;
            for (uint32_t round = 0u; round < 3u; ++round) {
                for (uint32_t slice = 0u; slice < cold_pages; slice += 16384u) {
                    rt.submit(make_read_tasks(cold_buf, slice, std::min(16384u, cold_pages - slice)));
                    uint64_t rf_b = rt.get_stats().eviction_re_faults;
                    rt.submit(make_read_tasks(hot_buf, 0u, hot_pages));
                    if (round >= 1u) {
                        hot_refaults_steady += (rt.get_stats().eviction_re_faults - rf_b);
                    }
                }
            }

            vramx::RuntimeStats st_end = rt.get_stats();
            uint32_t h_fail = read_and_free_fail_counter(d_fail);
            assert(h_fail == 0u);
            assert(hot_refaults_steady < hot_refaults_pass1 * 2ull);
            assert(st_end.runtime_errors == 0u);
            assert(st_end.deferred_overflow_errors == 0u);
            assert(st_end.alloc_stats.double_free_errors == 0u);
            assert(st_end.alloc_stats.invalid_state_errors == 0u);

            std::printf("[PASS] Test 4a (Clock-Pro): promotions=%lu, pass1_hot_refaults=%lu, steady_hot_refaults_over_6_sweeps=%lu (0 bit diffs)\n",
                        static_cast<unsigned long>(st_end.clockpro_hot_promotions),
                        static_cast<unsigned long>(hot_refaults_pass1),
                        static_cast<unsigned long>(hot_refaults_steady));

#ifdef VRAMX_USE_NVRTC
            rt.unload_cuda_module(user_mod);
#endif
            rt.shutdown();
        }

        // (b) EXTENT_256KB coalescing + triple-buffered coalesced PCIe staging over 512 MiB R/W
        {
            vramx::RuntimeConfig cfg;
            cfg.enable_native_fast_path = false;
            cfg.max_virtual_pages = 524288u; // 2 GiB virtual space
            cfg.zone2_superslabs = 512u;     // 128 MiB Zone 2 pool (< 192 MiB compressed -> spills to host)
            cfg.zone1_frames = 8192u;        // 32 MiB Zone 1 scratchpad
            cfg.host_pool_bytes = 512ull * 1024ull * 1024ull;
            cfg.staging_bytes = 4u * 1024u * 1024u;
            cfg.evict_staging_bytes = 4u * 1024u * 1024u;
            cfg.max_staging_pages = 1024u;
            cfg.source_dir = src_dir;

            vramx::Runtime rt;
            rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
            void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif
            uint32_t* d_fail = alloc_fail_counter(rt);

            const uint32_t seq_pages = 131072u; // 512 MiB uncompressed
            vramx::buffer<uint32_t> seq_buf = rt.alloc_buffer<uint32_t>(
                static_cast<size_t>(seq_pages) * vramx::VRAMX_PAGE_WORDS,
                vramx::BDI_UNSIGNED_U32, vramx::CompressionHint::AUTO,
                vramx::ExtentHint::EXTENT_256KB);
            assert(rt.effective_extent_hint(seq_buf.buffer_id) == vramx::ExtentHint::EXTENT_256KB);

            const uint32_t tile = 4096u;
            std::vector<vramx::TileTask> write_tasks;
            std::vector<vramx::TileTask> rmw_tasks;
            std::vector<vramx::TileTask> ver_tasks;
            for (uint32_t off = 0u; off < seq_pages; off += tile) {
                uint32_t cnt = std::min(tile, seq_pages - off);
                write_tasks.push_back(vramx::TileTask{
                    seq_buf.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                    [=, &seq_buf](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        uint8_t* z1 = r.device_zone1_base();
                        uint32_t base_vp = seq_buf.base_vpage;
                        uint32_t vo = off;
                        uint32_t pc = cnt;
                        uint32_t* nat = r.buffer_native_ptr(seq_buf);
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
                rmw_tasks.push_back(vramx::TileTask{
                    seq_buf.buffer_id, off, cnt, vramx::ACCESS_READ_WRITE,
                    [=, &seq_buf](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        uint8_t* z1 = r.device_zone1_base();
                        uint32_t base_vp = seq_buf.base_vpage;
                        uint32_t vo = off;
                        uint32_t pc = cnt;
                        uint32_t av = 7u;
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
                ver_tasks.push_back(vramx::TileTask{
                    seq_buf.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                    [=, &seq_buf](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        const uint8_t* z2 = r.device_zone2_base();
                        const uint8_t* z1 = r.device_zone1_base();
                        uint32_t base_vp = seq_buf.base_vpage;
                        uint32_t vo = off;
                        uint32_t pc = cnt;
                        uint32_t av = 7u;
                        uint32_t ez = 0u;
                        const uint32_t* nat = r.buffer_native_ptr(seq_buf);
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

            rt.submit(write_tasks);
            rt.submit(rmw_tasks);
            rt.flush_zone1();
            rt.submit(ver_tasks);

            vramx::RuntimeStats st_end = rt.get_stats();
            uint32_t h_fail = read_and_free_fail_counter(d_fail);
            assert(h_fail == 0u);
            assert(st_end.async_engine_count >= 1u);
            assert(st_end.host_evictions > 0ull);
            assert(st_end.host_prefetches > 0ull);
            assert(st_end.pcie_d2h_ops > 0ull && st_end.pcie_d2h_ops < st_end.host_evictions);
            assert(st_end.pcie_h2d_ops > 0ull && st_end.pcie_h2d_ops < st_end.host_prefetches);
            assert(st_end.pcie_d2h_bytes == st_end.bulk_d2h_bytes);
            assert(st_end.pcie_h2d_bytes == st_end.bulk_h2d_bytes);
            assert(st_end.runtime_errors == 0u);
            assert(st_end.deferred_overflow_errors == 0u);
            assert(st_end.alloc_stats.double_free_errors == 0u);
            assert(st_end.alloc_stats.invalid_state_errors == 0u);

            std::printf("[PASS] Test 4b (256KB Extents + 3-slot PCIe): engines=%u, H2D=%lu/%lu ops (%.1f pg/op), D2H=%lu/%lu ops (%.1f pg/op), 0 bit diffs\n",
                        st_end.async_engine_count,
                        static_cast<unsigned long>(st_end.pcie_h2d_ops),
                        static_cast<unsigned long>(st_end.host_prefetches),
                        static_cast<double>(st_end.host_prefetches) / static_cast<double>(st_end.pcie_h2d_ops),
                        static_cast<unsigned long>(st_end.pcie_d2h_ops),
                        static_cast<unsigned long>(st_end.host_evictions),
                        static_cast<double>(st_end.host_evictions) / static_cast<double>(st_end.pcie_d2h_ops));

#ifdef VRAMX_USE_NVRTC
            rt.unload_cuda_module(user_mod);
#endif
            rt.shutdown();
        }
    }

    // ------------------------------------------------------------------------
    // Test 5: Hardware-Aware Auto-Config, Transactional PTE Rollback,
    //         Fault Injection & Tight Concurrent Stress
    // ------------------------------------------------------------------------
    {
        // (a) Multi-GPU / Multi-Arch DeviceCapabilities & Deterministic Auto-Config Scaling
        vramx::DeviceCapabilities live_caps = vramx::Runtime::query_device_capabilities(0);
        assert(live_caps.total_vram_bytes > 0ull);
        assert(live_caps.free_vram_bytes > 0ull);
        assert(live_caps.sm_major >= 7);
        assert(live_caps.warp_size == 32);
        assert(live_caps.async_engine_count >= 1);
        assert(live_caps.max_smem_per_block >= 49152);
        assert(live_caps.max_smem_per_block_optin >= live_caps.max_smem_per_block);
        assert(live_caps.peak_vram_gbps > 0.0);

        auto verify_sim_profile = [](uint64_t total_gb, int sim_arch,
                                     size_t exp_z1_min_mb, size_t exp_z1_max_mb) {
            vramx::DeviceCapabilities sc{};
            sc.total_vram_bytes = total_gb << 30;
            sc.free_vram_bytes = total_gb << 30;
            sc.sm_major = sim_arch / 10;
            sc.sm_minor = sim_arch % 10;
            sc.arch = sim_arch;
            vramx::RuntimeConfig base{};
            base.override_vram_budget_bytes = total_gb << 30;
            base.force_simulated_arch = sim_arch;
            vramx::RuntimeConfig resolved = vramx::Runtime::compute_auto_config(base, sc);
            size_t z1_mb = (static_cast<size_t>(resolved.zone1_frames) * vramx::VRAMX_PAGE_BYTES) >> 20;
            size_t z2_mb = (static_cast<size_t>(resolved.zone2_superslabs) * vramx::VRAMX_SUPERSLAB_BYTES) >> 20;
            size_t margin_mb = resolved.native_headroom_margin_bytes >> 20;
            assert(z1_mb >= exp_z1_min_mb && z1_mb <= exp_z1_max_mb);
            assert(z2_mb >= ((total_gb << 10) * 55ull) / 100ull);
            assert(margin_mb >= 256ull);
            return resolved;
        };

        vramx::RuntimeConfig c8  = verify_sim_profile(8ull,  80, 64ull,  512ull);
        vramx::RuntimeConfig c24 = verify_sim_profile(24ull, 89, 512ull, 512ull);
        vramx::RuntimeConfig c80 = verify_sim_profile(80ull, 90, 512ull, 512ull);
        assert(c80.zone2_superslabs > c24.zone2_superslabs && c24.zone2_superslabs > c8.zone2_superslabs);

        // Also test live Runtime init with force_simulated_arch=89 + 512 MiB simulated VRAM budget
        {
            vramx::RuntimeConfig sim_cfg{};
            sim_cfg.enable_native_fast_path = false;
            sim_cfg.max_virtual_pages = 262144u;
            sim_cfg.host_pool_bytes = 64ull * 1024ull * 1024ull;
            sim_cfg.staging_bytes = 4u * 1024u * 1024u;
            sim_cfg.evict_staging_bytes = 4u * 1024u * 1024u;
            sim_cfg.max_staging_pages = 1024u;
            sim_cfg.force_simulated_arch = 89;
            sim_cfg.override_vram_budget_bytes = 512ull * 1024ull * 1024ull;
            sim_cfg.source_dir = src_dir;

            vramx::Runtime rt_sim;
            rt_sim.init(sim_cfg);
            assert(rt_sim.device_capabilities().arch == 89);
            assert(rt_sim.resolved_config().zone1_frames == 16384u); // Clamped 64 MiB floor
            assert(rt_sim.resolved_config().native_headroom_margin_bytes == (256ULL << 20));
#ifdef VRAMX_USE_NVRTC
            void* sim_mod = rt_sim.compile_cuda_module(src_dir + "/test_phase3.cu");
            void* fn_vr = rt_sim.get_kernel_function(sim_mod, "t1_verify_read_kernel");
            assert(rt_sim.set_kernel_max_dynamic_smem(fn_vr, 49152u));
            assert(!rt_sim.set_kernel_max_dynamic_smem(fn_vr, 1048576u));
            rt_sim.unload_cuda_module(sim_mod);
#else
            assert(rt_sim.set_kernel_max_dynamic_smem(
                reinterpret_cast<void*>(t1_verify_read_kernel), 49152u));
            assert(!rt_sim.set_kernel_max_dynamic_smem(
                reinterpret_cast<void*>(t1_verify_read_kernel), 1048576u));
#endif
            rt_sim.shutdown();
        }
        std::printf("[PASS] Test 5a (Multi-GPU AutoConfig): live=%s sm_%d%d VRAM=%.1f/%.1f MiB SMEM=%d/%d KB Peak=%.1f GB/s | sim 8G/24G/80G verified\n",
                    live_caps.device_name.c_str(), live_caps.sm_major, live_caps.sm_minor,
                    static_cast<double>(live_caps.free_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(live_caps.total_vram_bytes) / (1024.0 * 1024.0),
                    live_caps.max_smem_per_block / 1024, live_caps.max_smem_per_block_optin / 1024,
                    live_caps.peak_vram_gbps);

        // (b) & (c) Fault-Injection Transactional Rollback (Zone 2 OOM, HostSlabPool OOM, DMA Fault)
        {
            vramx::RuntimeConfig cfg;
            cfg.enable_native_fast_path = false;
            cfg.max_virtual_pages = 524288u;
            cfg.zone2_superslabs = 256u;     // 64 MiB Zone 2 pool
            cfg.zone1_frames = 4096u;        // 16 MiB Zone 1 scratchpad
            cfg.host_pool_bytes = 256ull * 1024ull * 1024ull;
            cfg.staging_bytes = 4u * 1024u * 1024u;
            cfg.evict_staging_bytes = 4u * 1024u * 1024u;
            cfg.max_staging_pages = 1024u;
            cfg.source_dir = src_dir;

            vramx::Runtime rt;
            rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
            void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif
            uint32_t* d_fail = alloc_fail_counter(rt);

            auto write_buf = [&](const vramx::buffer<uint32_t>& buf, uint32_t pages) {
                std::vector<vramx::TileTask> tasks;
                for (uint32_t off = 0u; off < pages; off += 512u) {
                    uint32_t cnt = std::min(512u, pages - off);
                    tasks.push_back(vramx::TileTask{
                        buf.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                        [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                            const vramx::VramxPTE* ptes = r.device_pte_table();
                            uint8_t* z1 = r.device_zone1_base();
                            uint32_t base_vp = buf.base_vpage, vo = off, pc = cnt;
                            uint32_t* nat = r.buffer_native_ptr(buf);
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
                return rt.try_submit(tasks);
            };

            auto verify_buf = [&](const vramx::buffer<uint32_t>& buf, uint32_t pages, uint32_t add_v) {
                std::vector<vramx::TileTask> tasks;
                for (uint32_t off = 0u; off < pages; off += 1024u) {
                    uint32_t cnt = std::min(1024u, pages - off);
                    tasks.push_back(vramx::TileTask{
                        buf.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                        [=, &buf](vramx::Runtime& r, uint32_t, void* stream) {
                            const vramx::VramxPTE* ptes = r.device_pte_table();
                            const uint8_t* z2 = r.device_zone2_base();
                            const uint8_t* z1 = r.device_zone1_base();
                            uint32_t base_vp = buf.base_vpage, vo = off, pc = cnt, av = add_v, ez = 0u;
                            const uint32_t* nat = r.buffer_native_ptr(buf);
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
                return rt.try_submit(tasks);
            };

            // Test 5b: Zone 2 OOM mid-flush rolls back cleanly & keeps both committed + Zone 1 pages valid
            vramx::buffer<uint32_t> buf_a = rt.alloc_buffer<uint32_t>(
                1024u * vramx::VRAMX_PAGE_WORDS, vramx::BDI_UNSIGNED_U32);
            vramx::buffer<uint32_t> buf_b = rt.alloc_buffer<uint32_t>(
                512u * vramx::VRAMX_PAGE_WORDS, vramx::BDI_UNSIGNED_U32);
            assert(write_buf(buf_a, 1024u) == vramx::VramxStatus::OK);
            assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);

            assert(write_buf(buf_b, 512u) == vramx::VramxStatus::OK);
            rt.inject_fail_after_n_zone2_allocs(32);
            vramx::VramxStatus z2_oom_st = rt.try_flush_zone1();
            assert(z2_oom_st == vramx::VramxStatus::ERR_OOM_VRAM);
            assert(rt.last_status() == vramx::VramxStatus::ERR_OOM_VRAM);
            vramx::RuntimeStats st_rb1 = rt.get_stats();
            assert(st_rb1.pte_rollbacks > 0ull);
            assert(st_rb1.alloc_stats.double_free_errors == 0u);
            assert(st_rb1.alloc_stats.invalid_state_errors == 0u);

            rt.clear_fault_injections();
            assert(verify_buf(buf_a, 1024u, 0u) == vramx::VramxStatus::OK);
            assert(verify_buf(buf_b, 512u, 0u) == vramx::VramxStatus::OK);
            assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);
            assert(verify_buf(buf_b, 512u, 0u) == vramx::VramxStatus::OK);

            // Test 5c: HostSlabPool OOM + DMA fault during eviction roll back uncommitted evictions
            vramx::buffer<uint32_t> buf_c = rt.alloc_buffer<uint32_t>(
                8192u * vramx::VRAMX_PAGE_WORDS, vramx::BDI_UNSIGNED_U32);
            assert(write_buf(buf_c, 8192u) == vramx::VramxStatus::OK);
            assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);

            uint64_t host_used_before = rt.get_stats().host_pool_used_bytes;
            rt.inject_fail_host_alloc(16);
            vramx::VramxStatus host_oom_st = rt.try_evict_cold_vram_to_host(256u);
            assert(host_oom_st == vramx::VramxStatus::ERR_OOM_HOST);
            assert(rt.get_stats().host_pool_used_bytes == host_used_before);

            rt.clear_fault_injections();
            rt.inject_fail_dma_op(0);
            vramx::VramxStatus dma_st = rt.try_evict_cold_vram_to_host(256u);
            assert(dma_st == vramx::VramxStatus::ERR_DMA_FAILED);
            assert(rt.get_stats().host_pool_used_bytes == host_used_before);

            assert(verify_buf(buf_a, 1024u, 0u) == vramx::VramxStatus::OK);
            assert(verify_buf(buf_b, 512u, 0u) == vramx::VramxStatus::OK);
            assert(verify_buf(buf_c, 8192u, 0u) == vramx::VramxStatus::OK);

            rt.clear_fault_injections();
            assert(rt.try_evict_cold_vram_to_host(1024u) == vramx::VramxStatus::OK);
            assert(rt.get_stats().host_backed_pages > 0u);
            assert(verify_buf(buf_a, 1024u, 0u) == vramx::VramxStatus::OK);
            assert(verify_buf(buf_c, 8192u, 0u) == vramx::VramxStatus::OK);

            vramx::RuntimeStats st_end = rt.get_stats();
            uint32_t h_fail = read_and_free_fail_counter(d_fail);
            assert(h_fail == 0u);
            assert(st_end.runtime_errors == 0u);
            assert(st_end.alloc_stats.double_free_errors == 0u);
            assert(st_end.alloc_stats.invalid_state_errors == 0u);
            std::printf("[PASS] Test 5bc (Fault Injection): rollbacks=%lu, Z2 OOM + Host OOM + DMA fault recovered (0 bit diffs)\n",
                        static_cast<unsigned long>(st_end.pte_rollbacks));

#ifdef VRAMX_USE_NVRTC
            rt.unload_cuda_module(user_mod);
#endif
            rt.shutdown();
        }

        // (d) Tight 48 MiB Zone 2 + 8 MiB Zone 1 Overlapping Reader/Writer/Eviction/Prefetch Stress
        {
            vramx::RuntimeConfig cfg;
            cfg.enable_native_fast_path = false;
            cfg.max_virtual_pages = 524288u;
            cfg.zone2_superslabs = 192u;     // 48 MiB Zone 2 pool
            cfg.zone1_frames = 2048u;        // 8 MiB Zone 1 scratchpad
            cfg.host_pool_bytes = 512ull * 1024ull * 1024ull;
            cfg.staging_bytes = 4u * 1024u * 1024u;
            cfg.evict_staging_bytes = 4u * 1024u * 1024u;
            cfg.max_staging_pages = 1024u;
            cfg.source_dir = src_dir;

            vramx::Runtime rt;
            rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
            void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif
            uint32_t* d_fail = alloc_fail_counter(rt);

            const uint32_t pages = 24576u; // 96 MiB per buffer -> 192 MiB total inside 48 MiB Zone 2
            vramx::buffer<uint32_t> buf_rw = rt.alloc_buffer<uint32_t>(
                static_cast<size_t>(pages) * vramx::VRAMX_PAGE_WORDS,
                vramx::BDI_UNSIGNED_U32, vramx::CompressionHint::AUTO,
                vramx::ExtentHint::EXTENT_64KB);
            vramx::buffer<uint32_t> buf_ro = rt.alloc_buffer<uint32_t>(
                static_cast<size_t>(pages) * vramx::VRAMX_PAGE_WORDS,
                vramx::BDI_UNSIGNED_U32, vramx::CompressionHint::AUTO,
                vramx::ExtentHint::EXTENT_256KB);

            auto enqueue_write = [&](std::vector<vramx::TileTask>& t, const vramx::buffer<uint32_t>& b) {
                for (uint32_t off = 0u; off < pages; off += 1024u) {
                    uint32_t cnt = std::min(1024u, pages - off);
                    t.push_back(vramx::TileTask{
                        b.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                        [=, &b](vramx::Runtime& r, uint32_t, void* stream) {
                            const vramx::VramxPTE* ptes = r.device_pte_table();
                            uint8_t* z1 = r.device_zone1_base();
                            uint32_t base_vp = b.base_vpage, vo = off, pc = cnt;
                            uint32_t* nat = r.buffer_native_ptr(b);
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
            };

            std::vector<vramx::TileTask> init_tasks;
            enqueue_write(init_tasks, buf_ro);
            enqueue_write(init_tasks, buf_rw);
            assert(rt.try_submit(init_tasks) == vramx::VramxStatus::OK);
            assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);

            // Interleave RMW (+11) on buf_rw with read-verify on buf_ro in the SAME try_submit()
            std::vector<vramx::TileTask> mixed_tasks;
            for (uint32_t off = 0u; off < pages; off += 1024u) {
                uint32_t cnt = std::min(1024u, pages - off);
                mixed_tasks.push_back(vramx::TileTask{
                    buf_rw.buffer_id, off, cnt, vramx::ACCESS_READ_WRITE,
                    [=, &buf_rw](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        uint8_t* z1 = r.device_zone1_base();
                        uint32_t base_vp = buf_rw.base_vpage, vo = off, pc = cnt, av = 11u;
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
                mixed_tasks.push_back(vramx::TileTask{
                    buf_ro.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                    [=, &buf_ro](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        const uint8_t* z2 = r.device_zone2_base();
                        const uint8_t* z1 = r.device_zone1_base();
                        uint32_t base_vp = buf_ro.base_vpage, vo = off, pc = cnt, av = 0u, ez = 0u;
                        const uint32_t* nat = r.buffer_native_ptr(buf_ro);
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
            assert(rt.try_submit(mixed_tasks) == vramx::VramxStatus::OK);
            assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);

            std::vector<vramx::TileTask> ver_rw;
            for (uint32_t off = 0u; off < pages; off += 1024u) {
                uint32_t cnt = std::min(1024u, pages - off);
                ver_rw.push_back(vramx::TileTask{
                    buf_rw.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                    [=, &buf_rw](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        const uint8_t* z2 = r.device_zone2_base();
                        const uint8_t* z1 = r.device_zone1_base();
                        uint32_t base_vp = buf_rw.base_vpage, vo = off, pc = cnt, av = 11u, ez = 0u;
                        const uint32_t* nat = r.buffer_native_ptr(buf_rw);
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
            assert(rt.try_submit(ver_rw) == vramx::VramxStatus::OK);

            vramx::RuntimeStats st_stress = rt.get_stats();
            uint32_t h_fail = read_and_free_fail_counter(d_fail);
            assert(h_fail == 0u);
            assert(st_stress.pte_state_conflicts == 0ull);
            assert(st_stress.runtime_errors == 0u);
            assert(st_stress.deferred_overflow_errors == 0u);
            assert(st_stress.alloc_stats.double_free_errors == 0u);
            assert(st_stress.alloc_stats.invalid_state_errors == 0u);
            assert(st_stress.host_evictions > 0ull);
            assert(st_stress.host_prefetches > 0ull);

            std::printf("[PASS] Test 5d (48 MiB Z2 + 8 MiB Z1 Stress): conflicts=%lu, evict=%lu, prefetch=%lu (0 bit diffs)\n",
                        static_cast<unsigned long>(st_stress.pte_state_conflicts),
                        static_cast<unsigned long>(st_stress.host_evictions),
                        static_cast<unsigned long>(st_stress.host_prefetches));

#ifdef VRAMX_USE_NVRTC
            rt.unload_cuda_module(user_mod);
#endif
            rt.shutdown();
        }
    }

    // ------------------------------------------------------------------------
    // Test 6: Tier-4 NVMe DiskSlabPool (64 MiB Z2 + 128 MiB Host + 1 GiB NVMe,
    //         768 MiB dataset, disk R/W, ERR_DISK_IO rollback & unlink cleanup)
    // ------------------------------------------------------------------------
    {
        const std::string nvme_path = "/tmp/vramx_test6_nvme.bin";
        vramx::RuntimeConfig cfg;
        cfg.enable_native_fast_path = false;
        cfg.max_virtual_pages = 524288u;                 // 2 GiB virtual space
        cfg.zone2_superslabs = 256u;                     // 64 MiB Zone 2
        cfg.zone1_frames = 4096u;                        // 16 MiB Zone 1 scratchpad
        cfg.host_pool_bytes = 128ull * 1024ull * 1024ull;// 128 MiB Host RAM
        cfg.disk_pool_bytes = 1024ull * 1024ull * 1024ull;// 1.0 GiB NVMe DiskSlabPool
        cfg.disk_pool_path = nvme_path;
        cfg.staging_bytes = 4u * 1024u * 1024u;
        cfg.evict_staging_bytes = 4u * 1024u * 1024u;
        cfg.max_staging_pages = 1024u;
        cfg.source_dir = src_dir;

        vramx::Runtime rt;
        rt.init(cfg);
#ifdef VRAMX_USE_NVRTC
        void* user_mod = rt.compile_cuda_module(src_dir + "/test_phase3.cu");
#endif
        uint32_t* d_fail = alloc_fail_counter(rt);

        const uint32_t pages = 196608u; // 768 MiB compressible (~1.88x => ~408 MiB physical across Z2+Host+NVMe)
        auto nv_buf = rt.alloc_buffer<int32_t>(
            static_cast<size_t>(pages) * vramx::VRAMX_PAGE_WORDS,
            vramx::BDI_SIGNED_I32,
            vramx::CompressionHint::FORCE_COMPRESSED);

        // Pass 1: Populate full 768 MiB (spills cleanly VRAM -> Host -> NVMe)
        std::vector<vramx::TileTask> w_tasks;
        for (uint32_t off = 0u; off < pages; off += 1024u) {
            uint32_t cnt = std::min(1024u, pages - off);
            w_tasks.push_back(vramx::TileTask{
                nv_buf.buffer_id, off, cnt, vramx::ACCESS_WRITE_DISCARD,
                [=, &nv_buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t bv = nv_buf.base_vpage, vo = off, pc = cnt;
                    uint32_t* df = d_fail;
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &bv, &vo, &pc, &df};
                    r.launch_kernel(user_mod, "t2_write_discard_kernel", blks, 128u, 0u, stream, args);
#else
                    t2_write_discard_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, bv, vo, pc, df);
#endif
                }
            });
        }
        assert(rt.try_submit(w_tasks) == vramx::VramxStatus::OK);
        assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);

        // Force extra cold Zone 2 -> Host -> NVMe spillover cleanly, then verify ERR_DISK_IO rollback on eviction
        assert(rt.try_evict_cold_vram_to_host(4096u) == vramx::VramxStatus::OK);
        vramx::RuntimeStats st_after_write = rt.get_stats();
        assert(st_after_write.disk_write_bytes > 0ull);
        assert(st_after_write.disk_write_ops > 0ull);
        assert(st_after_write.peak_disk_used_bytes > 0ull);
        assert(st_after_write.disk_backed_pages > 0u);

        rt.inject_fail_disk_io(0);
        vramx::VramxStatus disk_ev_err = rt.try_evict_cold_vram_to_host(4096u);
        assert(disk_ev_err == vramx::VramxStatus::ERR_DISK_IO ||
               disk_ev_err == vramx::VramxStatus::OK);
        rt.clear_fault_injections();

        // Build verification task list (touches NVMe -> Host -> Zone 2)
        auto build_verify_tasks = [&](int32_t add_val) {
            std::vector<vramx::TileTask> v_tasks;
            for (uint32_t off = 0u; off < pages; off += 1024u) {
                uint32_t cnt = std::min(1024u, pages - off);
                v_tasks.push_back(vramx::TileTask{
                    nv_buf.buffer_id, off, cnt, vramx::ACCESS_READ_ONLY,
                    [=, &nv_buf](vramx::Runtime& r, uint32_t, void* stream) {
                        const vramx::VramxPTE* ptes = r.device_pte_table();
                        const uint8_t* z2 = r.device_zone2_base();
                        const uint8_t* z1 = r.device_zone1_base();
                        uint32_t bv = nv_buf.base_vpage, vo = off, pc = cnt;
                        int32_t av = add_val;
                        uint32_t* df = d_fail;
                        uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                        void* args[] = {&ptes, &z2, &z1, &bv, &vo, &pc, &av, &df};
                        r.launch_kernel(user_mod, "t2_verify_read_i32_kernel", blks, 128u, 0u, stream, args);
#else
                        t2_verify_read_i32_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                            ptes, z2, z1, bv, vo, pc, av, df);
#endif
                    }
                });
            }
            return v_tasks;
        };

        // Inject ERR_DISK_IO on NVMe prefetch and verify clean transactional rollback & recovery
        auto ver0 = build_verify_tasks(0);
        rt.inject_fail_disk_io(0);
        vramx::VramxStatus disk_pf_err = rt.try_submit(ver0);
        assert(disk_pf_err == vramx::VramxStatus::ERR_DISK_IO);
        rt.clear_fault_injections();
        assert(rt.try_submit(ver0) == vramx::VramxStatus::OK);

        // Pass 2: Full-dataset RMW (+7 across all 768 MiB) & bit-exact re-verify
        std::vector<vramx::TileTask> rmw_tasks;
        for (uint32_t off = 0u; off < pages; off += 1024u) {
            uint32_t cnt = std::min(1024u, pages - off);
            rmw_tasks.push_back(vramx::TileTask{
                nv_buf.buffer_id, off, cnt, vramx::ACCESS_READ_WRITE,
                [=, &nv_buf](vramx::Runtime& r, uint32_t, void* stream) {
                    const vramx::VramxPTE* ptes = r.device_pte_table();
                    uint8_t* z1 = r.device_zone1_base();
                    uint32_t bv = nv_buf.base_vpage, vo = off, pc = cnt;
                    int32_t av = 7;
                    uint32_t* df = d_fail;
                    uint32_t blks = (pc + 3u) / 4u;
#ifdef VRAMX_USE_NVRTC
                    void* args[] = {&ptes, &z1, &bv, &vo, &pc, &av, &df};
                    r.launch_kernel(user_mod, "t2_atomic_add_i32_kernel", blks, 128u, 0u, stream, args);
#else
                    t2_atomic_add_i32_kernel<<<blks, 128u, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
                        ptes, z1, bv, vo, pc, av, df);
#endif
                }
            });
        }
        assert(rt.try_submit(rmw_tasks) == vramx::VramxStatus::OK);
        assert(rt.try_flush_zone1() == vramx::VramxStatus::OK);
        assert(rt.try_submit(build_verify_tasks(7)) == vramx::VramxStatus::OK);

        vramx::RuntimeStats st_nvme = rt.get_stats();
        uint32_t h_fail = read_and_free_fail_counter(d_fail);
        assert(h_fail == 0u);
        assert(st_nvme.disk_write_bytes > 0ull);
        assert(st_nvme.disk_read_bytes > 0ull);
        assert(st_nvme.disk_write_ops > 0ull);
        assert(st_nvme.disk_read_ops > 0ull);
        assert(st_nvme.peak_disk_used_bytes > 0ull);
        assert(st_nvme.pte_rollbacks > 0ull);
        assert(st_nvme.runtime_errors == 0u);
        assert(st_nvme.deferred_overflow_errors == 0u);
        assert(st_nvme.alloc_stats.double_free_errors == 0u);
        assert(st_nvme.alloc_stats.invalid_state_errors == 0u);

        std::printf("[PASS] Test 6 (Tier-4 NVMe DiskSlabPool): io_uring=%d, W=%.1f MiB (%lu ops), R=%.1f MiB (%lu ops), peak=%.1f MiB, rollbacks=%lu (0 bit diffs)\n",
                    st_nvme.io_uring_active ? 1 : 0,
                    static_cast<double>(st_nvme.disk_write_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long>(st_nvme.disk_write_ops),
                    static_cast<double>(st_nvme.disk_read_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long>(st_nvme.disk_read_ops),
                    static_cast<double>(st_nvme.peak_disk_used_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long>(st_nvme.pte_rollbacks));

#ifdef VRAMX_USE_NVRTC
        rt.unload_cuda_module(user_mod);
#endif
        rt.shutdown();
        assert(::access(nvme_path.c_str(), F_OK) != 0);
    }

    std::printf("\nALL PHASE 3 TESTS PASSED ON RTX 2050 (-arch=sm_86)\n");
    return 0;
}

#endif // VRAMX_DEVICE_ONLY
