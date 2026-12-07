#ifndef VRAMX_DEVICE_ONLY
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#endif

#include "bdi_codec.cuh"
#include "page_view.cuh"
#include "slab_alloc.cuh"
#include "vramx_pte.cuh"

// ============================================================================
// Device Kernels (compiled identically by nvcc -arch=sm_86 and NVRTC sm_86)
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)

extern "C" __global__ void init_allocator_p2_kernel(
        vramx::Zone2SlabAllocator alloc,
        uint32_t num_superslabs) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_superslabs) {
        vramx::SuperSlabDesc& ss = alloc.slabs[tid];
        ss.meta = vramx::pack_slab_meta(
            vramx::SLAB_UNBOUND, vramx::VRAMX_UNBOUND_CLASS, 0u, 0u, 0u);
        ss.summary_mask = 0u;
        ss.reserved = 0u;
        for (uint32_t i = 0u; i < vramx::VRAMX_LEAF_WORDS_PER_SLAB; ++i) {
            ss.leaf_words[i] = 0ULL;
        }
        vramx::global_bitmap_set(alloc.unbound, tid);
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

// Test 1: Monotonic domain transforms & inverse bit-exactness across edge cases
extern "C" __global__ void test_domain_transforms_kernel(uint32_t* fail_count) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    auto check = [&](bool cond) {
        if (!cond) atomicAdd(fail_count, 1u);
    };

    // Signed i32 monotonic order across INT32_MIN, -1, 0, +1, INT32_MAX
    const uint32_t i32_samples[] = {
        0x80000000u, 0xFFFFFFF6u, 0xFFFFFFFFu, 0x00000000u, 0x00000001u, 0x0000000Au, 0x7FFFFFFFu
    };
    uint32_t prev_u = 0u;
    for (int i = 0; i < 7; ++i) {
        uint32_t u = vramx::bdi_forward_transform(i32_samples[i], vramx::BDI_SIGNED_I32);
        uint32_t rt = vramx::bdi_inverse_transform(u, vramx::BDI_SIGNED_I32);
        check(rt == i32_samples[i]);
        if (i > 0) check(u > prev_u);
        prev_u = u;
    }
    // Verify -1 .. +1 unsigned delta is exactly 2
    uint32_t u_neg1 = vramx::bdi_forward_transform(0xFFFFFFFFu, vramx::BDI_SIGNED_I32);
    uint32_t u_pos1 = vramx::bdi_forward_transform(0x00000001u, vramx::BDI_SIGNED_I32);
    check((u_pos1 - u_neg1) == 2u);

    // Float32 monotonic order across -inf, -1.0f, -0.001f, -0.0f, +0.0f, +0.001f, +1.0f, +inf
    const uint32_t f32_samples[] = {
        0xFF800000u, // -inf
        0xBF800000u, // -1.0f
        0xBA83126Fu, // -0.001f
        0x80000000u, // -0.0f
        0x00000000u, // +0.0f
        0x3A83126Fu, // +0.001f
        0x3F800000u, // +1.0f
        0x7F800000u  // +inf
    };
    prev_u = 0u;
    for (int i = 0; i < 8; ++i) {
        uint32_t u = vramx::bdi_forward_transform(f32_samples[i], vramx::BDI_FLOAT_F32);
        uint32_t rt = vramx::bdi_inverse_transform(u, vramx::BDI_FLOAT_F32);
        check(rt == f32_samples[i]);
        if (i > 0) check(u > prev_u);
        prev_u = u;
    }
    // Verify -0.0f .. +0.0f unsigned delta is exactly 1
    uint32_t u_neg0 = vramx::bdi_forward_transform(0x80000000u, vramx::BDI_FLOAT_F32);
    uint32_t u_pos0 = vramx::bdi_forward_transform(0x00000000u, vramx::BDI_FLOAT_F32);
    check((u_pos0 - u_neg0) == 1u);

    // NaN bit payloads preserve bit-exact round trip
    const uint32_t nan_pos = 0x7FC01234u;
    const uint32_t nan_neg = 0xFFC05678u;
    check(vramx::bdi_inverse_transform(
        vramx::bdi_forward_transform(nan_pos, vramx::BDI_FLOAT_F32), vramx::BDI_FLOAT_F32) == nan_pos);
    check(vramx::bdi_inverse_transform(
        vramx::bdi_forward_transform(nan_neg, vramx::BDI_FLOAT_F32), vramx::BDI_FLOAT_F32) == nan_neg);
}

// Test 2A: Exhaustive all-7 bit-widths (0, 1, 2, 4, 8, 16, 32) + Mixed chunks + Zero/RAW/Zone1/Host
// 1 warp per page (blockDim.x = 32) so each page exercises exact codec & page_view paths.
extern "C" __global__ void test_all_codecs_and_views_kernel(
        vramx::Zone2SlabAllocator alloc,
        const uint32_t* src_pages, // num_test_pages x 1024 words
        const uint32_t* domains,   // BdiDomain per page
        vramx::VramxPTE* pte_table,
        const uint8_t* zone1_base,
        uint32_t num_test_pages,
        uint32_t* out_words_used,
        uint32_t* out_direct_flags,
        uint32_t* fail_count) {
    __shared__ alignas(16) uint32_t smem_src[vramx::VRAMX_PAGE_WORDS];
    __shared__ alignas(16) uint32_t smem_dec[vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry warp_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t pid = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (pid >= num_test_pages) return;

    vramx::warp_tlb_invalidate(warp_tlb);

    // Load test page into SMEM
    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        smem_src[c * 32u + lane] = src_pages[pid * vramx::VRAMX_PAGE_WORDS + c * 32u + lane];
    }
    __syncwarp(0xFFFFFFFFu);

    vramx::BdiDomain dom = static_cast<vramx::BdiDomain>(domains[pid]);
    bool alloc_failed = false;
    vramx::VramxPTE pte = vramx::compress_page_and_alloc(
        alloc, smem_src, dom, false, 1u, &alloc_failed);
    if (alloc_failed) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    if (lane == 0u) {
        pte_table[pid] = pte;
        if (pte.residency() == vramx::RES_ZERO_ELIDED) {
            out_words_used[pid] = 0u;
        } else if (pte.codec() == vramx::CODEC_RAW_4KB) {
            out_words_used[pid] = vramx::VRAMX_PAGE_WORDS;
        } else {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(pte.zone2_ptr(alloc.zone2_base));
            out_words_used[pid] = hdr[0] >> 16;
        }
    }
    __threadfence();
    __syncwarp(0xFFFFFFFFu);

    // Acquire read view via page_view<uint32_t>::acquire_read
    vramx::page_view<uint32_t> view = vramx::page_view<uint32_t>::acquire_read(
        warp_tlb, pte_table, pid, alloc.zone2_base, zone1_base, smem_dec);
    if (!view.ok || view.ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }
    if (lane == 0u) {
        out_direct_flags[pid] = view.is_direct_global ? 1u : 0u;
    }

    // Verify bit-exact 1,024-word equality against original source
    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t idx = c * 32u + lane;
        if (view[idx] != smem_src[idx]) {
            atomicAdd(fail_count, 1u);
        }
    }
    __syncwarp(0xFFFFFFFFu);

    // Free Zone 2 slab cleanly after verification
    if (lane == 0u && pte.residency() == vramx::RES_VRAM_COMPRESSED) {
        alloc.free_slab(pte.vram_slab_32B(), pte.bursts());
    }
}

// Test 2B: Verify RES_ZONE1_ACTIVE direct pointer bypass and RES_HOST_BACKED rejection
extern "C" __global__ void test_zone1_and_host_views_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t z1_vpage,
        uint32_t host_vpage,
        const uint32_t* expected_z1_words,
        uint32_t* fail_count) {
    __shared__ alignas(16) uint32_t smem_dec[vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry warp_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];
    uint32_t lane = threadIdx.x & 31u;
    vramx::warp_tlb_invalidate(warp_tlb);

    // 1. RES_ZONE1_ACTIVE -> must return direct global pointer to Zone 1 with zero SMEM copy
    vramx::page_view<uint32_t> v_z1 = vramx::page_view<uint32_t>::acquire_read(
        warp_tlb, pte_table, z1_vpage, zone2_base, zone1_base, smem_dec);
    if (!v_z1.ok || !v_z1.is_direct_global ||
        reinterpret_cast<const uint8_t*>(v_z1.ptr) != v_z1.pte.zone1_ptr(zone1_base)) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
    } else {
        for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
            uint32_t idx = c * 32u + lane;
            if (v_z1[idx] != expected_z1_words[idx]) atomicAdd(fail_count, 1u);
        }
    }

    // 2. RES_HOST_BACKED -> must fail cleanly without crashing
    vramx::page_view<uint32_t> v_host = vramx::page_view<uint32_t>::acquire_read(
        warp_tlb, pte_table, host_vpage, zone2_base, zone1_base, smem_dec);
    if (v_host.ok || v_host.ptr != nullptr || v_host.is_direct_global) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
    }
}

// Test 2C: CompressionHint (AUTO, UNCOMPRESSED, FORCE_COMPRESSED), 32-word warp sample
// entropy pre-check, and 91-burst (>=1.40x) gain gate verification
extern "C" __global__ void test_hint_and_gain_gate_kernel(
        vramx::Zone2SlabAllocator alloc,
        const uint32_t* src_pages,
        const uint32_t* domains,
        const uint32_t* hints,
        vramx::VramxPTE* pte_table,
        const uint8_t* zone1_base,
        uint32_t num_pages,
        uint32_t* out_words_used,
        uint32_t* out_sample_bypass,
        uint32_t* fail_count) {
    __shared__ alignas(16) uint32_t smem_src[vramx::VRAMX_PAGE_WORDS];
    __shared__ alignas(16) uint32_t smem_dec[vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry warp_tlb[vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t pid = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    if (pid >= num_pages) return;

    vramx::warp_tlb_invalidate(warp_tlb);
    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        smem_src[c * 32u + lane] = src_pages[pid * vramx::VRAMX_PAGE_WORDS + c * 32u + lane];
    }
    __syncwarp(0xFFFFFFFFu);

    vramx::BdiDomain dom = static_cast<vramx::BdiDomain>(domains[pid]);
    vramx::CompressionHint hint = static_cast<vramx::CompressionHint>(hints[pid] & 0xFFu);
    bool sb = vramx::bdi_warp_sample_should_bypass(smem_src, dom);
    if (lane == 0u) {
        out_sample_bypass[pid] = sb ? 1u : 0u;
    }

    bool alloc_failed = false;
    vramx::VramxPTE pte = vramx::compress_page_and_alloc(
        alloc, smem_src, dom, false, 1u, &alloc_failed, hint);
    if (alloc_failed) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }

    if (lane == 0u) {
        pte_table[pid] = pte;
        if (pte.residency() == vramx::RES_ZERO_ELIDED) {
            out_words_used[pid] = 0u;
        } else if (pte.codec() == vramx::CODEC_RAW_4KB) {
            out_words_used[pid] = vramx::VRAMX_PAGE_WORDS;
        } else {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(pte.zone2_ptr(alloc.zone2_base));
            out_words_used[pid] = hdr[0] >> 16;
        }
    }
    __threadfence();
    __syncwarp(0xFFFFFFFFu);

    vramx::page_view<uint32_t> view = vramx::page_view<uint32_t>::acquire_read(
        warp_tlb, pte_table, pid, alloc.zone2_base, zone1_base, smem_dec);
    if (!view.ok || view.ptr == nullptr) {
        if (lane == 0u) atomicAdd(fail_count, 1u);
        return;
    }
    for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
        uint32_t idx = c * 32u + lane;
        if (view[idx] != smem_src[idx]) {
            atomicAdd(fail_count, 1u);
        }
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0u && pte.residency() == vramx::RES_VRAM_COMPRESSED) {
        alloc.free_slab(pte.vram_slab_32B(), pte.bursts());
    }
}

// Test 3: Batch Compression & Decompression Throughput / Ratio Benchmarks (4 warps/CTA)
extern "C" __global__ void bench_compress_batch_kernel(
        vramx::Zone2SlabAllocator alloc,
        const uint32_t* src_pages,
        vramx::VramxPTE* pte_table,
        uint32_t num_pages,
        uint32_t domain_u32,
        uint64_t* out_logical_bytes,
        uint64_t* out_quantized_bytes,
        uint32_t* out_zero_pages,
        uint32_t* out_bdi_pages,
        uint32_t* out_raw_pages,
        uint32_t* fail_count) {
    // 4 warps per block -> 4 x 4 KB = 16 KB SMEM
    __shared__ alignas(16) uint32_t smem_pages[4][vramx::VRAMX_PAGE_WORDS];

    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_block;
    uint32_t total_warps = gridDim.x * 4u;
    vramx::BdiDomain dom = static_cast<vramx::BdiDomain>(domain_u32);

    for (uint32_t pid = global_warp; pid < num_pages; pid += total_warps) {
        uint32_t* my_smem = smem_pages[warp_in_block];
        const uint4* src4 = reinterpret_cast<const uint4*>(src_pages + pid * vramx::VRAMX_PAGE_WORDS);
        uint4* dst4 = reinterpret_cast<uint4*>(my_smem);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            dst4[i * 32u + lane] = src4[i * 32u + lane];
        }
        __syncwarp(0xFFFFFFFFu);

        bool alloc_failed = false;
        vramx::VramxPTE pte = vramx::compress_page_and_alloc(
            alloc, my_smem, dom, false, 1u, &alloc_failed);
        if (alloc_failed) {
            if (lane == 0u) atomicAdd(fail_count, 1u);
            return;
        }
        if (lane == 0u) {
            pte_table[pid] = pte;
            atomicAdd(reinterpret_cast<unsigned long long*>(out_logical_bytes),
                      static_cast<unsigned long long>(vramx::VRAMX_PAGE_BYTES));
            if (pte.residency() == vramx::RES_ZERO_ELIDED) {
                atomicAdd(out_zero_pages, 1u);
            } else {
                atomicAdd(reinterpret_cast<unsigned long long*>(out_quantized_bytes),
                          static_cast<unsigned long long>(pte.bursts()) * vramx::VRAMX_BURST_BYTES);
                if (pte.codec() == vramx::CODEC_RAW_4KB) {
                    atomicAdd(out_raw_pages, 1u);
                } else {
                    atomicAdd(out_bdi_pages, 1u);
                }
            }
        }
        __syncwarp(0xFFFFFFFFu);
    }
}

extern "C" __global__ void bench_decompress_read_kernel(
        const vramx::VramxPTE* pte_table,
        const uint8_t* zone2_base,
        const uint8_t* zone1_base,
        uint32_t num_pages,
        uint32_t repeat_passes,
        uint32_t* out_page_checksums,
        uint32_t* tlb_hits,
        uint32_t* tlb_misses,
        uint32_t* fail_count) {
    // 4 warps per block: 4 x 4 KB scratch + 4 x 256 B SMEM TLB = 17 KB SMEM
    __shared__ alignas(16) uint32_t smem_dec[4][vramx::VRAMX_PAGE_WORDS];
    __shared__ vramx::WarpTlbEntry smem_tlb[4][vramx::VRAMX_WARP_TLB_ENTRIES];

    uint32_t warp_in_block = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t global_warp = blockIdx.x * 4u + warp_in_block;
    uint32_t total_warps = gridDim.x * 4u;

    vramx::WarpTlbEntry* my_tlb = smem_tlb[warp_in_block];
    vramx::warp_tlb_invalidate(my_tlb);

    // Tile across pages in small working windows of 8 pages per warp so repeat passes
    // exercise both BDI/RAW decompression and SMEM TLB hit behavior.
    const uint32_t window = 8u;
    for (uint32_t base_pid = global_warp * window; base_pid < num_pages; base_pid += total_warps * window) {
        for (uint32_t rep = 0u; rep < repeat_passes; ++rep) {
            for (uint32_t k = 0u; k < window; ++k) {
                uint32_t pid = base_pid + k;
                if (pid >= num_pages) break;

                vramx::page_view<uint32_t> view = vramx::page_view<uint32_t>::acquire_read(
                    my_tlb, pte_table, pid, zone2_base, zone1_base,
                    smem_dec[warp_in_block], tlb_hits, tlb_misses);
                if (!view.ok || view.ptr == nullptr) {
                    if (lane == 0u) atomicAdd(fail_count, 1u);
                    continue;
                }

                // Compute XOR/add checksum across all 1,024 words in the page
                uint32_t acc = 0u;
                #pragma unroll 4
                for (uint32_t c = 0u; c < vramx::VRAMX_BDI_CHUNKS; ++c) {
                    uint32_t w = view[c * 32u + lane];
                    acc ^= (w + (c * 32u + lane) * 2654435761u);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc ^= __shfl_xor_sync(0xFFFFFFFFu, acc, off);
                }
                if (lane == 0u && rep == 0u) {
                    out_page_checksums[pid] = acc;
                }
            }
        }
    }
}

extern "C" __global__ void free_benchmark_ptes_kernel(
        vramx::Zone2SlabAllocator alloc,
        vramx::VramxPTE* pte_table,
        uint32_t num_pages) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_pages) return;
    vramx::VramxPTE old_pte = vramx::atomic_swap_pte(
        &pte_table[tid], vramx::VramxPTE::make_zero_elided());
    if (old_pte.residency() == vramx::RES_VRAM_COMPRESSED) {
        alloc.free_slab(old_pte.vram_slab_32B(), old_pte.bursts());
    }
}

#endif // __CUDACC__ || __CUDACC_RTC__

// ============================================================================
// Host Harness (supports nvcc -arch=sm_86 and NVRTC --lineinfo on sm_86)
// ============================================================================
#ifndef VRAMX_DEVICE_ONLY

static bool file_exists(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    return static_cast<bool>(ifs);
}

static std::string resolve_source_dir(const char* argv0) {
    if (file_exists("./bdi_codec.cuh")) return ".";
    if (argv0 != nullptr) {
        std::string exe_path(argv0);
        size_t pos = exe_path.find_last_of('/');
        if (pos != std::string::npos) {
            std::string dir = exe_path.substr(0, pos);
            if (file_exists(dir + "/bdi_codec.cuh")) return dir;
        }
    }
#ifdef VRAMX_SRC_DIR
    if (file_exists(std::string(VRAMX_SRC_DIR) + "/bdi_codec.cuh")) return VRAMX_SRC_DIR;
#endif
    return ".";
}

#ifdef VRAMX_USE_NVRTC
#include <cuda.h>
#include <dlfcn.h>
#include <nvrtc.h>

#define CHECK_CU(call)                                                                 \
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

#define CHECK_NVRTC(call)                                                              \
    do {                                                                               \
        nvrtcResult _r = (call);                                                       \
        if (_r != NVRTC_SUCCESS) {                                                     \
            std::fprintf(stderr, "NVRTC error %d (%s) at %s:%d\n",                     \
                         static_cast<int>(_r), nvrtcGetErrorString(_r),                \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open source file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct DeviceRuntime {
    CUdevice dev{};
    CUcontext ctx{};
    CUmodule mod{};

    void init(const std::string& base_dir, const char* dump_cubin_path = nullptr) {
        dlopen("/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libnvrtc-builtins.so.13.0",
               RTLD_NOW | RTLD_GLOBAL);

        CHECK_CU(cuInit(0));
        CHECK_CU(cuDeviceGet(&dev, 0));
        char name[128] = {};
        int cc_maj = 0, cc_min = 0;
        CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));
        CHECK_CU(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
        CHECK_CU(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
        std::printf("[GPU] %s (sm_%d%d)\n", name, cc_maj, cc_min);

        CHECK_CU(cuCtxCreate(&ctx, nullptr, 0, dev));

        std::string pte_src = read_text_file(base_dir + "/vramx_pte.cuh");
        std::string slab_src = read_text_file(base_dir + "/slab_alloc.cuh");
        std::string bdi_src = read_text_file(base_dir + "/bdi_codec.cuh");
        std::string pv_src = read_text_file(base_dir + "/page_view.cuh");
        std::string test_src = read_text_file(base_dir + "/test_phase2.cu");

        const char* hdr_names[4] = {
            "vramx_pte.cuh", "slab_alloc.cuh", "bdi_codec.cuh", "page_view.cuh"
        };
        const char* hdr_srcs[4] = {
            pte_src.c_str(), slab_src.c_str(), bdi_src.c_str(), pv_src.c_str()
        };

        nvrtcProgram prog{};
        CHECK_NVRTC(nvrtcCreateProgram(
            &prog, test_src.c_str(), "test_phase2.cu", 4, hdr_srcs, hdr_names));
        std::string arch_opt = "--gpu-architecture=sm_" + std::to_string(cc_maj * 10 + cc_min);
        const char* opts[] = {
            arch_opt.c_str(),
            "--std=c++17",
            "-lineinfo",
            "-DVRAMX_DEVICE_ONLY"
        };
        nvrtcResult comp = nvrtcCompileProgram(prog, 4, opts);
        size_t log_sz = 0;
        CHECK_NVRTC(nvrtcGetProgramLogSize(prog, &log_sz));
        if (log_sz > 1) {
            std::string log(log_sz, '\0');
            CHECK_NVRTC(nvrtcGetProgramLog(prog, &log[0]));
            std::printf("[NVRTC Build Log]\n%s\n", log.c_str());
        }
        if (comp != NVRTC_SUCCESS) {
            std::fprintf(stderr, "NVRTC compilation failed!\n");
            std::exit(1);
        }
        size_t cubin_sz = 0;
        CHECK_NVRTC(nvrtcGetCUBINSize(prog, &cubin_sz));
        std::vector<char> cubin(cubin_sz);
        CHECK_NVRTC(nvrtcGetCUBIN(prog, cubin.data()));
        CHECK_NVRTC(nvrtcDestroyProgram(&prog));

        if (dump_cubin_path != nullptr) {
            std::ofstream ofs(dump_cubin_path, std::ios::binary);
            ofs.write(cubin.data(), static_cast<std::streamsize>(cubin.size()));
        }

        CHECK_CU(cuModuleLoadData(&mod, cubin.data()));
        std::printf("[NVRTC] Compiled test_phase2.cu -> sm_86 CUBIN with --lineinfo (%zu bytes)\n",
                    cubin_sz);
    }

    template <typename T>
    T* alloc(size_t count) {
        CUdeviceptr p = 0;
        CHECK_CU(cuMemAlloc(&p, count * sizeof(T)));
        return reinterpret_cast<T*>(p);
    }

    void memset_zero(void* d_ptr, size_t bytes) {
        CHECK_CU(cuMemsetD8(reinterpret_cast<CUdeviceptr>(d_ptr), 0, bytes));
    }

    void h2d(void* d_dst, const void* h_src, size_t bytes) {
        CHECK_CU(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_dst), h_src, bytes));
    }

    void d2h(void* h_dst, const void* d_src, size_t bytes) {
        CHECK_CU(cuMemcpyDtoH(h_dst, reinterpret_cast<CUdeviceptr>(d_src), bytes));
    }

    void free(void* d_ptr) {
        if (d_ptr != nullptr) CHECK_CU(cuMemFree(reinterpret_cast<CUdeviceptr>(d_ptr)));
    }

    void launch(const char* kernel_name, uint32_t grid_x, uint32_t block_x, void** args) {
        CUfunction fn{};
        CHECK_CU(cuModuleGetFunction(&fn, mod, kernel_name));
        CHECK_CU(cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, args, nullptr));
    }

    float launch_timed_ms(const char* kernel_name, uint32_t grid_x, uint32_t block_x, void** args) {
        CUevent e_start{}, e_stop{};
        CHECK_CU(cuEventCreate(&e_start, CU_EVENT_DEFAULT));
        CHECK_CU(cuEventCreate(&e_stop, CU_EVENT_DEFAULT));
        CUfunction fn{};
        CHECK_CU(cuModuleGetFunction(&fn, mod, kernel_name));
        CHECK_CU(cuEventRecord(e_start, nullptr));
        CHECK_CU(cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, args, nullptr));
        CHECK_CU(cuEventRecord(e_stop, nullptr));
        CHECK_CU(cuEventSynchronize(e_stop));
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, e_start, e_stop));
        cuEventDestroy(e_start);
        cuEventDestroy(e_stop);
        return ms;
    }

    void sync() { CHECK_CU(cuCtxSynchronize()); }

    void shutdown() {
        if (mod) cuModuleUnload(mod);
        if (ctx) cuCtxDestroy(ctx);
    }
};

#else // Native nvcc build path
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d\n",              \
                         static_cast<int>(_e), cudaGetErrorString(_e),                 \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

struct DeviceRuntime {
    void init(const std::string&, const char* = nullptr) {
        cudaDeviceProp prop{};
        CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
        std::printf("[GPU] %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    }

    template <typename T>
    T* alloc(size_t count) {
        T* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, count * sizeof(T)));
        return p;
    }

    void memset_zero(void* d_ptr, size_t bytes) { CHECK_CUDA(cudaMemset(d_ptr, 0, bytes)); }
    void h2d(void* d_dst, const void* h_src, size_t bytes) {
        CHECK_CUDA(cudaMemcpy(d_dst, h_src, bytes, cudaMemcpyHostToDevice));
    }
    void d2h(void* h_dst, const void* d_src, size_t bytes) {
        CHECK_CUDA(cudaMemcpy(h_dst, d_src, bytes, cudaMemcpyDeviceToHost));
    }
    void free(void* d_ptr) { if (d_ptr != nullptr) CHECK_CUDA(cudaFree(d_ptr)); }
    void sync() { CHECK_CUDA(cudaDeviceSynchronize()); }
    void shutdown() {}
};
#endif // VRAMX_USE_NVRTC

static vramx::Zone2SlabAllocator create_allocator(
        DeviceRuntime& rt, uint32_t num_superslabs) {
    vramx::Zone2SlabAllocator alloc{};
    alloc.num_superslabs = num_superslabs;
    alloc.zone2_base = rt.alloc<uint8_t>(
        static_cast<size_t>(num_superslabs) * vramx::VRAMX_SUPERSLAB_BYTES);
    alloc.slabs = rt.alloc<vramx::SuperSlabDesc>(num_superslabs);
    alloc.class_avail = rt.alloc<vramx::GlobalSlabBitmap>(vramx::VRAMX_NUM_SIZE_CLASSES);
    alloc.unbound = rt.alloc<vramx::GlobalSlabBitmap>(1);
    alloc.class_bind_lock = rt.alloc<uint32_t>(
        vramx::VRAMX_NUM_SIZE_CLASSES * vramx::VRAMX_BIND_LOCK_STRIPES);
    alloc.stats = rt.alloc<vramx::AllocStats>(1);

    rt.memset_zero(alloc.unbound, sizeof(vramx::GlobalSlabBitmap));
    rt.memset_zero(
        alloc.class_bind_lock,
        vramx::VRAMX_NUM_SIZE_CLASSES * vramx::VRAMX_BIND_LOCK_STRIPES * sizeof(uint32_t));

    uint32_t blocks = (num_superslabs + 255u) / 256u;
    if (blocks == 0u) blocks = 1u;
#ifdef VRAMX_USE_NVRTC
    void* args[] = {&alloc, &num_superslabs};
    rt.launch("init_allocator_p2_kernel", blocks, 256u, args);
#else
    init_allocator_p2_kernel<<<blocks, 256u>>>(alloc, num_superslabs);
#endif
    rt.sync();
    return alloc;
}

static void destroy_allocator(DeviceRuntime& rt, vramx::Zone2SlabAllocator& alloc) {
    rt.free(alloc.zone2_base);
    rt.free(alloc.slabs);
    rt.free(alloc.class_avail);
    rt.free(alloc.unbound);
    rt.free(alloc.class_bind_lock);
    rt.free(alloc.stats);
}

static uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static uint32_t float_as_u32(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t host_page_checksum(const uint32_t* page_words) {
    uint32_t acc = 0u;
    for (uint32_t i = 0u; i < vramx::VRAMX_PAGE_WORDS; ++i) {
        acc ^= (page_words[i] + i * 2654435761u);
    }
    return acc;
}

static void fill_bitwidth_page(uint32_t* dst, uint32_t bw, uint32_t base_val, uint32_t seed) {
    uint32_t rng = seed;
    uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((bw == 0u) ? 0u : ((1u << bw) - 1u));
    for (uint32_t i = 0u; i < vramx::VRAMX_PAGE_WORDS; ++i) {
        uint32_t d = (bw == 0u) ? 0u : (xorshift32(rng) & mask);
        dst[i] = base_val + d;
    }
}

int main(int argc, char** argv) {
    std::string base_dir = resolve_source_dir(argc > 0 ? argv[0] : nullptr);
    const char* dump_cubin = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-cubin") == 0) {
            dump_cubin = argv[i + 1];
        }
    }

    DeviceRuntime rt;
    rt.init(base_dir, dump_cubin);

    // ------------------------------------------------------------------------
    // Test 1: Monotonic BdiDomain Transforms
    // ------------------------------------------------------------------------
    {
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        rt.memset_zero(d_fail, sizeof(uint32_t));
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&d_fail};
        rt.launch("test_domain_transforms_kernel", 1u, 1u, args);
#else
        test_domain_transforms_kernel<<<1u, 1u>>>(d_fail);
#endif
        rt.sync();
        uint32_t h_fail = 0u;
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        rt.free(d_fail);
        assert(h_fail == 0u);
        std::printf("[PASS] Test 1: Monotonic uint32 domain transforms (U32, I32, F32 + NaN/-0.0f)\n");
    }

    // ------------------------------------------------------------------------
    // Test 2A: All 7 Snapped Bit-Widths + Mixed Chunks + Zero Elision + RAW Fallback
    // ------------------------------------------------------------------------
    {
        const uint32_t num_pages = 12u;
        std::vector<uint32_t> h_src(num_pages * vramx::VRAMX_PAGE_WORDS, 0u);
        std::vector<uint32_t> h_dom(num_pages, vramx::BDI_UNSIGNED_U32);

        // Page 0: bw = 0 (repeated constant 0x12345678u -> 144 B -> 5 raw bursts -> quantized 8 bursts / 16x)
        fill_bitwidth_page(&h_src[0 * 1024], 0u, 0x12345678u, 11u);
        // Page 1: bw = 1
        fill_bitwidth_page(&h_src[1 * 1024], 1u, 1000u, 22u);
        // Page 2: bw = 2
        fill_bitwidth_page(&h_src[2 * 1024], 2u, 2000u, 33u);
        // Page 3: bw = 4
        fill_bitwidth_page(&h_src[3 * 1024], 4u, 3000u, 44u);
        // Page 4: bw = 8
        fill_bitwidth_page(&h_src[4 * 1024], 8u, 4000u, 55u);
        // Page 5: bw = 16
        fill_bitwidth_page(&h_src[5 * 1024], 16u, 5000u, 66u);
        // Page 6: bw = 32 (incompressible -> >96 bursts -> RAW_4KB fallback)
        fill_bitwidth_page(&h_src[6 * 1024], 32u, 0u, 77u);
        // Page 7: All-zero page -> RES_ZERO_ELIDED
        // Page 8: Signed int32 zero-crossing (-8 .. +7)
        h_dom[8] = vramx::BDI_SIGNED_I32;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            int32_t v = static_cast<int32_t>((i & 15u)) - 8;
            std::memcpy(&h_src[8 * 1024 + i], &v, sizeof(v));
        }
        // Page 9: Float32 3D heat-grid values (298.15f + delta, ~2.5x-4x / 32-48 bursts)
        h_dom[9] = vramx::BDI_FLOAT_F32;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            // 1 ULP at 298.15f is ~3.05e-5 K; alternating narrow sub-tiles within <= 255 ULPs (~0.0078 K)
            float f = 298.15f + static_cast<float>((i & 31u) * 4u) * 3.0517578e-5f;
            h_src[9 * 1024 + i] = float_as_u32(f);
        }
        // Page 10: Mixed chunk bit-widths inside the same page (chunks alternate 0,1,2,4,8,16)
        uint32_t rng = 999u;
        const uint32_t bw_cycle[6] = {0u, 1u, 2u, 4u, 8u, 16u};
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint32_t bw = bw_cycle[c % 6u];
            uint32_t m = (bw == 0u) ? 0u : ((1u << bw) - 1u);
            for (uint32_t l = 0u; l < 32u; ++l) {
                h_src[10 * 1024 + c * 32u + l] = (c * 100000u) + (bw == 0u ? 0u : (xorshift32(rng) & m));
            }
        }
        // Page 11: Float32 with -0.0f, +0.0f, -inf, +inf, NaN payloads (RAW_4KB or BDI_FLOAT_F32)
        h_dom[11] = vramx::BDI_FLOAT_F32;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            h_src[11 * 1024 + i] = (i & 1u) ? 0x80000000u : 0x00000000u;
        }
        h_src[11 * 1024 + 500] = 0x7FC01234u;
        h_src[11 * 1024 + 501] = 0xFFC05678u;

        vramx::Zone2SlabAllocator alloc = create_allocator(rt, 64u);
        uint32_t* d_src = rt.alloc<uint32_t>(h_src.size());
        uint32_t* d_dom = rt.alloc<uint32_t>(num_pages);
        vramx::VramxPTE* d_ptes = rt.alloc<vramx::VramxPTE>(num_pages);
        uint32_t* d_words_used = rt.alloc<uint32_t>(num_pages);
        uint32_t* d_direct = rt.alloc<uint32_t>(num_pages);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        uint8_t* d_zone1 = rt.alloc<uint8_t>(vramx::VRAMX_PAGE_BYTES);

        rt.h2d(d_src, h_src.data(), h_src.size() * sizeof(uint32_t));
        rt.h2d(d_dom, h_dom.data(), num_pages * sizeof(uint32_t));
        rt.memset_zero(d_fail, sizeof(uint32_t));

        uint32_t np = num_pages;
#ifdef VRAMX_USE_NVRTC
        void* args[] = {&alloc, &d_src, &d_dom, &d_ptes, &d_zone1, &np, &d_words_used, &d_direct, &d_fail};
        rt.launch("test_all_codecs_and_views_kernel", num_pages, 32u, args);
#else
        test_all_codecs_and_views_kernel<<<num_pages, 32u>>>(
            alloc, d_src, d_dom, d_ptes, d_zone1, np, d_words_used, d_direct, d_fail);
#endif
        rt.sync();

        std::vector<uint32_t> h_words(num_pages, 0u);
        std::vector<uint32_t> h_direct(num_pages, 0u);
        std::vector<vramx::VramxPTE> h_ptes(num_pages);
        uint32_t h_fail = 0u;
        rt.d2h(h_words.data(), d_words_used, num_pages * sizeof(uint32_t));
        rt.d2h(h_direct.data(), d_direct, num_pages * sizeof(uint32_t));
        rt.d2h(h_ptes.data(), d_ptes, num_pages * sizeof(vramx::VramxPTE));
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        assert(h_fail == 0u);

        // Verify exact compressed word counts and codec/residency expectations:
        // bw=0: 4 + 32*1 = 36 words (144 B -> 5 raw bursts -> quantized 8 bursts / 256 B = 16x)
        assert(h_words[0] == 36u && h_ptes[0].bursts() == 8u && h_direct[0] == 0u);
        assert(h_words[1] == 68u && h_direct[1] == 0u);
        assert(h_words[2] == 100u && h_direct[2] == 0u);
        assert(h_words[3] == 164u && h_direct[3] == 0u);
        assert(h_words[4] == 292u && h_direct[4] == 0u);
        assert(h_words[5] == 548u && h_direct[5] == 0u);
        // Page 6 (bw=32): >768 words -> RAW_4KB fallback (128 bursts) with direct global bypass!
        assert(h_ptes[6].codec() == vramx::CODEC_RAW_4KB && h_ptes[6].bursts() == 128u &&
               h_words[6] == 1024u && h_direct[6] == 1u);
        // Page 7 (all zeros): RES_ZERO_ELIDED
        assert(h_ptes[7].residency() == vramx::RES_ZERO_ELIDED && h_words[7] == 0u && h_direct[7] == 0u);
        // Page 8 (signed zero-crossing -8..+7): bw=4 -> 164 words, quantized 24 bursts
        assert(h_words[8] == 164u && h_ptes[8].bursts() == 24u && h_ptes[8].codec() == vramx::CODEC_BDI_PACKED);
        // Page 9 (float32 3D heat-grid 298.15f + delta): bw=8 -> 292 words -> 48 bursts (2.67x)
        assert(h_words[9] == 292u && h_ptes[9].bursts() >= 32u && h_ptes[9].bursts() <= 48u &&
               h_ptes[9].codec() == vramx::CODEC_BDI_PACKED);
        // Page 11 (-0.0f/+0.0f + 2 NaN payloads): 31 chunks at bw=1 (delta 1), 1 chunk at bw=32 -> ~99 words!
        assert(h_words[11] < 160u && h_ptes[11].codec() == vramx::CODEC_BDI_PACKED);

        // Test 2B: RES_ZONE1_ACTIVE direct pointer bypass & RES_HOST_BACKED rejection
        std::vector<uint32_t> h_z1_words(vramx::VRAMX_PAGE_WORDS);
        for (uint32_t i = 0u; i < vramx::VRAMX_PAGE_WORDS; ++i) {
            h_z1_words[i] = 0xA5000000u ^ (i * 131u);
        }
        rt.h2d(d_zone1, h_z1_words.data(), vramx::VRAMX_PAGE_BYTES);
        uint32_t* d_z1_exp = rt.alloc<uint32_t>(vramx::VRAMX_PAGE_WORDS);
        rt.h2d(d_z1_exp, h_z1_words.data(), vramx::VRAMX_PAGE_BYTES);

        h_ptes[0] = vramx::VramxPTE::make_zone1_active(0u, true);
        h_ptes[1] = vramx::VramxPTE::make_host_backed(12345ULL, 16u, vramx::CODEC_BDI_PACKED);
        rt.h2d(d_ptes, h_ptes.data(), 2u * sizeof(vramx::VramxPTE));
        rt.memset_zero(d_fail, sizeof(uint32_t));

        uint32_t z1_vp = 0u, host_vp = 1u;
#ifdef VRAMX_USE_NVRTC
        void* args_z1[] = {&d_ptes, &alloc.zone2_base, &d_zone1, &z1_vp, &host_vp, &d_z1_exp, &d_fail};
        rt.launch("test_zone1_and_host_views_kernel", 1u, 32u, args_z1);
#else
        test_zone1_and_host_views_kernel<<<1u, 32u>>>(
            d_ptes, alloc.zone2_base, d_zone1, z1_vp, host_vp, d_z1_exp, d_fail);
#endif
        rt.sync();
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        assert(h_fail == 0u);

        rt.free(d_z1_exp);
        rt.free(d_src);
        rt.free(d_dom);
        rt.free(d_ptes);
        rt.free(d_words_used);
        rt.free(d_direct);
        rt.free(d_fail);
        rt.free(d_zone1);
        destroy_allocator(rt, alloc);
        std::printf("[PASS] Test 2: All 7 BDI bit-widths, mixed chunks, zero elision, RAW fallback, Zone1 direct & Host rejection\n");
    }

    // ------------------------------------------------------------------------
    // Test 2C: 32-word warp sample entropy check, 1.40x (91-burst) gain gate, and CompressionHint
    // ------------------------------------------------------------------------
    {
        uint32_t np = 8u;
        std::vector<uint32_t> h_src(np * vramx::VRAMX_PAGE_WORDS, 0u);
        std::vector<uint32_t> h_dom(np, vramx::BDI_UNSIGNED_U32);
        std::vector<uint32_t> h_hints(np, static_cast<uint32_t>(vramx::CompressionHint::AUTO));

        // Page 0: Full random noise + AUTO -> sample bypasses -> CODEC_RAW_4KB
        uint32_t rng_c = 0xDEADBEEFu;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            h_src[0 * 1024 + i] = xorshift32(rng_c);
        }

        // Page 1: F32 3D heat grid (298.15f + delta) + AUTO -> sample MUST NOT false-abort -> BDI
        h_dom[1] = vramx::BDI_FLOAT_F32;
        for (uint32_t i = 0u; i < 1024u; ++i) {
            float f = 298.15f + static_cast<float>((i & 31u) * 4u) * 3.0517578e-5f;
            h_src[1 * 1024 + i] = float_as_u32(f);
        }

        // Pages 2 & 3: Constructed ~93-raw-burst page (20 chunks @ bw=16, 12 chunks @ bw=32 = 740 words)
        // Lane 0 of every chunk is in [0..65535] so 32-word sample passes (bits<=16<=20),
        // exercising the exact 91-burst (1.40x) gain gate:
        // Page 2 (AUTO): 93 > 91 -> rejected -> CODEC_RAW_4KB
        // Page 3 (FORCE_COMPRESSED): 93 <= 96 -> packed -> CODEC_BDI_PACKED (words == 740, bursts == 96)
        auto fill_93_burst_page = [&](uint32_t* dst) {
            for (uint32_t c = 0u; c < 32u; ++c) {
                for (uint32_t l = 0u; l < 32u; ++l) {
                    if (c < 20u) {
                        dst[c * 32u + l] = (l * 1023u) & 0xFFFFu;
                    } else {
                        dst[c * 32u + l] = (l == 0u) ? 0u : ((l == 1u) ? 0x10000001u : (l * 7u));
                    }
                }
            }
        };
        fill_93_burst_page(&h_src[2 * 1024]);
        fill_93_burst_page(&h_src[3 * 1024]);
        h_hints[3] = static_cast<uint32_t>(vramx::CompressionHint::FORCE_COMPRESSED);

        // Page 4: Compressible bw=4 page + UNCOMPRESSED -> skips BDI -> CODEC_RAW_4KB
        for (uint32_t i = 0u; i < 1024u; ++i) {
            h_src[4 * 1024 + i] = 1000u + (i & 15u);
        }
        h_hints[4] = static_cast<uint32_t>(vramx::CompressionHint::UNCOMPRESSED);

        // Pages 5 & 6: Mixed chunk offsets (c * 100000u) -> global span 22 bits (> 20)
        // Page 5 (AUTO): 32-word sample bypasses -> CODEC_RAW_4KB
        // Page 6 (FORCE_COMPRESSED): ignores 32-word sample -> CODEC_BDI_PACKED
        for (uint32_t p_idx : {5u, 6u}) {
            for (uint32_t c = 0u; c < 32u; ++c) {
                for (uint32_t l = 0u; l < 32u; ++l) {
                    h_src[p_idx * 1024 + c * 32u + l] = (c * 100000u) + (l & 7u);
                }
            }
        }
        h_hints[6] = static_cast<uint32_t>(vramx::CompressionHint::FORCE_COMPRESSED);

        // Page 7: All-zero page + AUTO -> still elided as RES_ZERO_ELIDED
        // (h_src[7] is already 0)

        vramx::Zone2SlabAllocator alloc = create_allocator(rt, 64u);
        uint32_t* d_src = rt.alloc<uint32_t>(h_src.size());
        uint32_t* d_dom = rt.alloc<uint32_t>(np);
        uint32_t* d_hints = rt.alloc<uint32_t>(np);
        vramx::VramxPTE* d_ptes = rt.alloc<vramx::VramxPTE>(np);
        uint32_t* d_words_used = rt.alloc<uint32_t>(np);
        uint32_t* d_samp = rt.alloc<uint32_t>(np);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);
        uint8_t* d_zone1 = rt.alloc<uint8_t>(vramx::VRAMX_PAGE_BYTES);

        rt.h2d(d_src, h_src.data(), h_src.size() * sizeof(uint32_t));
        rt.h2d(d_dom, h_dom.data(), np * sizeof(uint32_t));
        rt.h2d(d_hints, h_hints.data(), np * sizeof(uint32_t));
        rt.memset_zero(d_fail, sizeof(uint32_t));

#ifdef VRAMX_USE_NVRTC
        void* args_2c[] = {
            &alloc, &d_src, &d_dom, &d_hints, &d_ptes, &d_zone1, &np,
            &d_words_used, &d_samp, &d_fail
        };
        rt.launch("test_hint_and_gain_gate_kernel", np, 32u, args_2c);
#else
        test_hint_and_gain_gate_kernel<<<np, 32u>>>(
            alloc, d_src, d_dom, d_hints, d_ptes, d_zone1, np,
            d_words_used, d_samp, d_fail);
#endif
        rt.sync();

        std::vector<uint32_t> h_words(np, 0u), h_samp(np, 0u);
        std::vector<vramx::VramxPTE> h_ptes(np);
        uint32_t h_fail = 0u;
        rt.d2h(h_words.data(), d_words_used, np * sizeof(uint32_t));
        rt.d2h(h_samp.data(), d_samp, np * sizeof(uint32_t));
        rt.d2h(h_ptes.data(), d_ptes, np * sizeof(vramx::VramxPTE));
        rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
        assert(h_fail == 0u);

        assert(h_samp[0] == 1u && h_ptes[0].codec() == vramx::CODEC_RAW_4KB);
        assert(h_samp[1] == 0u && h_ptes[1].codec() == vramx::CODEC_BDI_PACKED);
        assert(h_samp[2] == 0u && h_ptes[2].codec() == vramx::CODEC_RAW_4KB && h_words[2] == 1024u);
        assert(h_ptes[3].codec() == vramx::CODEC_BDI_PACKED && h_words[3] == 740u && h_ptes[3].bursts() == 96u);
        assert(h_ptes[4].codec() == vramx::CODEC_RAW_4KB && h_words[4] == 1024u);
        assert(h_samp[5] == 1u && h_ptes[5].codec() == vramx::CODEC_RAW_4KB);
        assert(h_ptes[6].codec() == vramx::CODEC_BDI_PACKED);
        assert(h_ptes[7].residency() == vramx::RES_ZERO_ELIDED && h_words[7] == 0u);

        rt.free(d_src);
        rt.free(d_dom);
        rt.free(d_hints);
        rt.free(d_ptes);
        rt.free(d_words_used);
        rt.free(d_samp);
        rt.free(d_fail);
        rt.free(d_zone1);
        destroy_allocator(rt, alloc);
        std::printf("[PASS] Test 2C: 32-word sample entropy gate, 91-burst (1.40x) gain gate, and CompressionHint (AUTO/UNCOMPRESSED/FORCE_COMPRESSED)\n");
    }

    // ------------------------------------------------------------------------
    // Test 3: Compression Ratios & Effective Throughput Benchmarks (64 MiB x 4 Workloads)
    // ------------------------------------------------------------------------
    {
        const uint32_t num_pages = 16384u; // 64 MiB logical per benchmark dataset
        const uint32_t total_words = num_pages * vramx::VRAMX_PAGE_WORDS;
        const uint32_t num_superslabs = 512u; // 128 MiB Zone 2 pool
        const uint32_t repeat_passes = 8u;    // 8 read passes -> 512 MiB logical reads

        vramx::Zone2SlabAllocator alloc = create_allocator(rt, num_superslabs);
        uint32_t* d_src = rt.alloc<uint32_t>(total_words);
        vramx::VramxPTE* d_ptes = rt.alloc<vramx::VramxPTE>(num_pages);
        uint32_t* d_checksums = rt.alloc<uint32_t>(num_pages);
        uint8_t* d_zone1 = rt.alloc<uint8_t>(vramx::VRAMX_PAGE_BYTES);
        uint64_t* d_log_bytes = rt.alloc<uint64_t>(1);
        uint64_t* d_q_bytes = rt.alloc<uint64_t>(1);
        uint32_t* d_z_cnt = rt.alloc<uint32_t>(1);
        uint32_t* d_bdi_cnt = rt.alloc<uint32_t>(1);
        uint32_t* d_raw_cnt = rt.alloc<uint32_t>(1);
        uint32_t* d_hits = rt.alloc<uint32_t>(1);
        uint32_t* d_misses = rt.alloc<uint32_t>(1);
        uint32_t* d_fail = rt.alloc<uint32_t>(1);

        std::vector<uint32_t> h_src(total_words);
        std::vector<uint32_t> h_expected_cksum(num_pages);
        std::vector<uint32_t> h_got_cksum(num_pages);

        struct WorkloadSpec {
            const char* name;
            vramx::BdiDomain domain;
            int kind;
        };
        const WorkloadSpec workloads[4] = {
            {"Constant/Sparse Zero Mix", vramx::BDI_UNSIGNED_U32, 0},
            {"Signed I32 Grid (-8..+7)", vramx::BDI_SIGNED_I32, 1},
            {"F32 3D Heat (298.15f+delta)", vramx::BDI_FLOAT_F32, 2},
            {"Adversarial Random Noise", vramx::BDI_UNSIGNED_U32, 3}
        };

        std::printf("\n[Phase 2 Benchmarks on RTX 2050: %u pages (64.0 MiB), %u read passes (512.0 MiB)]\n",
                    num_pages, repeat_passes);
        std::printf("%-28s | %8s | %10s | %10s | %10s | %9s\n",
                    "Workload", "Ratio", "Zone2 MiB", "Comp GB/s", "Read GB/s", "TLB Hit%");
        std::printf("-----------------------------+----------+------------+------------+------------+----------\n");

        for (int w = 0; w < 4; ++w) {
            uint32_t rng = 0x13579BDFu + static_cast<uint32_t>(w) * 97u;
            for (uint32_t p = 0u; p < num_pages; ++p) {
                uint32_t* pg = &h_src[p * vramx::VRAMX_PAGE_WORDS];
                if (workloads[w].kind == 0) {
                    if ((p & 3u) != 0u) {
                        std::memset(pg, 0, vramx::VRAMX_PAGE_BYTES);
                    } else {
                        for (uint32_t i = 0u; i < 1024u; ++i) {
                            pg[i] = (p * 1000u) + (i & 63u);
                        }
                    }
                } else if (workloads[w].kind == 1) {
                    int32_t base = static_cast<int32_t>(p % 17u) - 8;
                    for (uint32_t i = 0u; i < 1024u; ++i) {
                        int32_t val = base + static_cast<int32_t>(i & 15u) - 8;
                        std::memcpy(&pg[i], &val, sizeof(val));
                    }
                } else if (workloads[w].kind == 2) {
                    // 3D heat-grid values around 298.15 K with smooth sub-tile deltas (~2.67x-4x)
                    float base_t = 298.15f + static_cast<float>(p % 32u) * 0.01f;
                    for (uint32_t i = 0u; i < 1024u; ++i) {
                        uint32_t step = (i & 31u) * ((i & 64u) ? 2u : 4u);
                        float val = base_t + static_cast<float>(step) * 3.0517578e-5f;
                        pg[i] = float_as_u32(val);
                    }
                } else {
                    for (uint32_t i = 0u; i < 1024u; ++i) {
                        pg[i] = xorshift32(rng);
                    }
                }
                h_expected_cksum[p] = host_page_checksum(pg);
            }

            rt.h2d(d_src, h_src.data(), total_words * sizeof(uint32_t));
            rt.memset_zero(d_log_bytes, sizeof(uint64_t));
            rt.memset_zero(d_q_bytes, sizeof(uint64_t));
            rt.memset_zero(d_z_cnt, sizeof(uint32_t));
            rt.memset_zero(d_bdi_cnt, sizeof(uint32_t));
            rt.memset_zero(d_raw_cnt, sizeof(uint32_t));
            rt.memset_zero(d_hits, sizeof(uint32_t));
            rt.memset_zero(d_misses, sizeof(uint32_t));
            rt.memset_zero(d_fail, sizeof(uint32_t));

            uint32_t np = num_pages;
            uint32_t dom_u = static_cast<uint32_t>(workloads[w].domain);
            uint32_t grid_warps = 256u; // 256 blocks x 4 warps = 1,024 active warps
            uint32_t block_threads = 128u;

            float comp_ms = 0.0f;
#ifdef VRAMX_USE_NVRTC
            void* args_comp[] = {
                &alloc, &d_src, &d_ptes, &np, &dom_u,
                &d_log_bytes, &d_q_bytes, &d_z_cnt, &d_bdi_cnt, &d_raw_cnt, &d_fail
            };
            comp_ms = rt.launch_timed_ms("bench_compress_batch_kernel", grid_warps, block_threads, args_comp);
#else
            cudaEvent_t cs, ce;
            CHECK_CUDA(cudaEventCreate(&cs));
            CHECK_CUDA(cudaEventCreate(&ce));
            CHECK_CUDA(cudaEventRecord(cs));
            bench_compress_batch_kernel<<<grid_warps, block_threads>>>(
                alloc, d_src, d_ptes, np, dom_u,
                d_log_bytes, d_q_bytes, d_z_cnt, d_bdi_cnt, d_raw_cnt, d_fail);
            CHECK_CUDA(cudaEventRecord(ce));
            CHECK_CUDA(cudaEventSynchronize(ce));
            CHECK_CUDA(cudaEventElapsedTime(&comp_ms, cs, ce));
            cudaEventDestroy(cs);
            cudaEventDestroy(ce);
#endif

            uint32_t reps = repeat_passes;
            float read_ms = 0.0f;
#ifdef VRAMX_USE_NVRTC
            void* args_dec[] = {
                &d_ptes, &alloc.zone2_base, &d_zone1, &np, &reps,
                &d_checksums, &d_hits, &d_misses, &d_fail
            };
            read_ms = rt.launch_timed_ms("bench_decompress_read_kernel", grid_warps, block_threads, args_dec);
#else
            cudaEvent_t rs, re;
            CHECK_CUDA(cudaEventCreate(&rs));
            CHECK_CUDA(cudaEventCreate(&re));
            CHECK_CUDA(cudaEventRecord(rs));
            bench_decompress_read_kernel<<<grid_warps, block_threads>>>(
                d_ptes, alloc.zone2_base, d_zone1, np, reps,
                d_checksums, d_hits, d_misses, d_fail);
            CHECK_CUDA(cudaEventRecord(re));
            CHECK_CUDA(cudaEventSynchronize(re));
            CHECK_CUDA(cudaEventElapsedTime(&read_ms, rs, re));
            cudaEventDestroy(rs);
            cudaEventDestroy(re);
#endif

            uint64_t h_log = 0, h_q = 0;
            uint32_t h_z = 0, h_bdi = 0, h_raw = 0, h_hits = 0, h_misses = 0, h_fail = 0;
            rt.d2h(&h_log, d_log_bytes, sizeof(uint64_t));
            rt.d2h(&h_q, d_q_bytes, sizeof(uint64_t));
            rt.d2h(&h_z, d_z_cnt, sizeof(uint32_t));
            rt.d2h(&h_bdi, d_bdi_cnt, sizeof(uint32_t));
            rt.d2h(&h_raw, d_raw_cnt, sizeof(uint32_t));
            rt.d2h(&h_hits, d_hits, sizeof(uint32_t));
            rt.d2h(&h_misses, d_misses, sizeof(uint32_t));
            rt.d2h(&h_fail, d_fail, sizeof(uint32_t));
            rt.d2h(h_got_cksum.data(), d_checksums, num_pages * sizeof(uint32_t));

            assert(h_fail == 0u);
            for (uint32_t p = 0u; p < num_pages; ++p) {
                assert(h_got_cksum[p] == h_expected_cksum[p]);
            }

            double ratio = (h_q > 0ull) ? (static_cast<double>(h_log) / static_cast<double>(h_q)) : 999.0;
            double z2_mib = static_cast<double>(h_q) / (1024.0 * 1024.0);
            double comp_gbps = (static_cast<double>(h_log) / 1e9) / (static_cast<double>(comp_ms) / 1e3);
            double read_gbps = (static_cast<double>(h_log * repeat_passes) / 1e9) /
                               (static_cast<double>(read_ms) / 1e3);
            double tlb_hit_pct = 100.0 * static_cast<double>(h_hits) /
                                 static_cast<double>(h_hits + h_misses);

            std::printf("%-28s | %7.2fx | %10.2f | %10.2f | %10.2f | %8.2f%%\n",
                        workloads[w].name, ratio, z2_mib, comp_gbps, read_gbps, tlb_hit_pct);
            assert(tlb_hit_pct > 85.0);

            if (workloads[w].kind == 3) {
                assert(h_raw == num_pages); // Random noise must trigger 100% RAW_4KB fallback
            } else {
                assert(ratio >= 2.0);
            }

            // Free all Zone 2 slabs for next workload
            uint32_t free_blocks = (num_pages + 255u) / 256u;
#ifdef VRAMX_USE_NVRTC
            void* args_free[] = {&alloc, &d_ptes, &np};
            rt.launch("free_benchmark_ptes_kernel", free_blocks, 256u, args_free);
#else
            free_benchmark_ptes_kernel<<<free_blocks, 256u>>>(alloc, d_ptes, np);
#endif
            rt.sync();
        }

        rt.free(d_src);
        rt.free(d_ptes);
        rt.free(d_checksums);
        rt.free(d_zone1);
        rt.free(d_log_bytes);
        rt.free(d_q_bytes);
        rt.free(d_z_cnt);
        rt.free(d_bdi_cnt);
        rt.free(d_raw_cnt);
        rt.free(d_hits);
        rt.free(d_misses);
        rt.free(d_fail);
        destroy_allocator(rt, alloc);
    }

    rt.shutdown();
    std::printf("\nALL PHASE 2 TESTS PASSED ON RTX 2050 (-arch=sm_86)\n");
    return 0;
}

#endif // VRAMX_DEVICE_ONLY
