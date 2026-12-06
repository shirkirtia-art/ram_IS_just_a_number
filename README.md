# `libvramx` v2.1 — Explicit Tile-Aware GPU Memory Virtualization & Compression

`libvramx` is a tile-aware C++/CUDA virtual memory runtime for NVIDIA GPUs (`sm_86` Ampere verified) that expands usable GPU working-set capacity via whole-4 KB-page warp Base-Delta-Immediate (BDI) compression and out-of-core pinned System RAM spillover, without Unified Memory page-fault storms.

---

## Architecture Overview (v2.0 / v2.1)

For full design derivations and invariants, see [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md).

- **Whole-4 KB Page Granularity & 8-Byte Union `VramxPTE` (`vramx_pte.cuh`):**
  Maps a configurable virtual address space (`64 GiB` / `16,777,216` pages default) into four residency states (`RES_ZERO_ELIDED`, `RES_VRAM_COMPRESSED`, `RES_ZONE1_ACTIVE`, `RES_HOST_BACKED`) and two active storage codecs (`CODEC_BDI_PACKED`, `CODEC_RAW_4KB`), with `RES_HOST_BACKED` reinterpreting 51 bits as a 32-byte-aligned host slab index (addressing up to `64 PiB` of System RAM).
- **Warp-Private Tagged SMEM TLB (`WarpTlbEntry`):**
  16-entry × 16-byte (`256 B/warp`) warp-private Shared Memory TLB (`slot = vpage_id & 15`, `tag = vpage_id >> 4`) updated via uniform 16-byte `uint4` writes for Ampere Independent Thread Scheduling safety.
- **256 KiB Super-Slab Zone 2 Allocator (`slab_alloc.cuh`):**
  Manages compressed Zone 2 VRAM slabs across 12 quantized burst size classes (`{4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128}` × 32 B = `128 B` to `4,096 B`) using a 2-level bitmap (`SLAB_UNBOUND` / `SLAB_ACTIVE` / `SLAB_DRAINING` CAS transitions) and epoch-tagged `DeferredFreeQueue` reclamation.
- **Order-Preserving Warp BDI Codec (`bdi_codec.cuh`):**
  Converts `uint32_t`, `int32_t` (`^ 0x80000000u`), and `float` (IEEE-754 monotonic transform) elements into unsigned deltas across 32 chunks of 128 B, snaps chunk widths to `{0, 1, 2, 4, 8, 16, 32}` bits for 32-bit-aligned unpack/pack without cross-word funnel shifts, elides all-zero pages (`0 B` allocated), and falls back to `CODEC_RAW_4KB` above `96` bursts (`3,072 B`).
- **v2.1 Key Enhancements:**
  1. **Direct SMEM-to-Zone-2 Commit (`page_view<T>::commit_smem_page`):** Compresses a 4 KB Shared Memory output tile straight into a Zone 2 slab, atomically swaps the `VramxPTE`, and enqueues replaced Zone 2 slabs to `DeferredFreeQueue` (`ACCESS_WRITE_ZONE2_DIRECT`), bypassing Zone 1 checkout/flush completely.
  2. **4-Warp Parallel Radix Scatter:** Processes each 256-page super-tile across 4 warps (`128` threads) using per-warp 256-bin Shared Memory sub-counts and exclusive warp prefix sums for contention-free concurrent bucket emission.
  3. **Hardware-Coherent Zone 1 Checkout & Double-Buffered Host Spillover (`runtime.hpp`, `runtime.cu`):** Checks out `ACCESS_READ_WRITE` / `ACCESS_WRITE_DISCARD` pages into uncompressed 4 KB Zone 1 frames for native atomics/stores, and spills cold Zone 2 pages to a `HostSlabPool` (`cudaHostAlloc`) with overlapped bulk PCIe DMA prefetching on `copy_stream`.

---

## Build & Run

The [Makefile](Makefile) automatically selects `nvcc` when present on `PATH`, or falls back to `g++ -DVRAMX_USE_NVRTC` (loading CUDA/NVRTC headers and `libnvrtc.so*` from system or Python NVIDIA wheel paths). Built binaries are placed in `$(CURDIR)/build` (or `/tmp/vramx` if the source tree is read-only).

```bash
# Inspect detected toolchain and paths
make info

# Build all unit tests and the Phase 4 benchmark suite
make all

# Build and run Phase 1, Phase 2, and Phase 3 verification tests
make test

# Build and run the full RTX 2050 benchmark suite (2.0 GiB - 12.0 GiB)
make bench

# Override compiler mode or output directory explicitly
make USE_NVRTC=1 BIN_DIR=/tmp/vramx test
```

> **Note:** On the verification host (NVIDIA GeForce RTX 2050, `sm_86`), `nvcc` is not installed, so all verified builds and runs used the `VRAMX_USE_NVRTC` (`g++ -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC`) path.

---

## Quick API Usage

### Host Setup & Task Submission (`vramx::Runtime`, `vramx::buffer<T>`)

```cpp
#include "runtime.hpp"

vramx::RuntimeConfig cfg{};
cfg.zone2_superslabs = 9830u;                  // ~2.4 GiB Zone 2 pool
cfg.zone1_frames     = 32768u;                 // 128 MiB Zone 1 scratchpad
cfg.host_pool_bytes  = 6ULL << 30;             // 6 GiB pinned host spillover
cfg.source_dir       = VRAMX_SRC_DIR;          // path containing .cuh headers

vramx::Runtime rt;
rt.init(cfg);

auto in_buf  = rt.alloc_buffer<float>(num_elems, vramx::BDI_FLOAT_F32);
auto out_buf = rt.alloc_buffer<float>(num_elems, vramx::BDI_FLOAT_F32);

std::vector<vramx::TileTask> tasks;
tasks.push_back(vramx::TileTask{
    out_buf.buffer_id, 0u, tile_pages, vramx::ACCESS_WRITE_ZONE2_DIRECT,
    [&](vramx::Runtime& r, uint32_t, void* stream) {
        // Launch device kernel with:
        //   r.device_allocator(), r.device_pte_table(), r.device_zone1_base(),
        //   r.device_deferred_queue(), r.current_epoch(), r.device_fail_counter()
    },
    {vramx::TileSpan{in_buf.buffer_id, 0u, halo_pages, vramx::ACCESS_READ_ONLY}}
});

rt.submit(tasks);
rt.synchronize();
rt.shutdown();
```

### Device Kernel Accessors (`vramx::page_view<T>`)

```cpp
#include "page_view.cuh"

__shared__ alignas(16) float smem_in[WARPS][vramx::VRAMX_PAGE_WORDS];
__shared__ alignas(16) float smem_out[WARPS][vramx::VRAMX_PAGE_WORDS];
__shared__ vramx::WarpTlbEntry smem_tlb[WARPS][vramx::VRAMX_WARP_TLB_ENTRIES];

// 1. Warp-uniform invalidation at kernel entry
vramx::warp_tlb_invalidate(smem_tlb[wib]);

// 2. Read a compressed, raw, zero-elided, or Zone-1 page (zero-copy for RAW_4KB / Zone 1)
auto view = vramx::page_view<float>::acquire_read(
    smem_tlb[wib], pte_table, in_vpage, alloc.zone2_base, zone1_base, smem_in[wib]);

// 3a. In-place atomic/STG write via checked-out Zone 1 frame (ACCESS_READ_WRITE / ACCESS_WRITE_DISCARD)
float* z1_ptr = vramx::page_view<float>::acquire_zone1_write(
    smem_tlb[wib], pte_table, rw_vpage, zone1_base);

// 3b. Or compress 4 KB SMEM output directly to Zone 2 (ACCESS_WRITE_ZONE2_DIRECT)
vramx::page_view<float>::commit_smem_page(
    alloc, pte_table, out_vpage, smem_out[wib], vramx::BDI_FLOAT_F32,
    df_queue, epoch, fail_count);
```

---

## Verified RTX 2050 Results (`sm_86`, `VRAMX_USE_NVRTC`)

### Unit Tests (`make test`)
- **Phase 1 (`test_phase1`):** Passed Tests 1, 2 (`0` TLB fails), 3A (`131,072` simultaneous alloc/free ops), 3B (cross-class recycling across 64 slabs), 4 (`40,960` epoch-deferred reclaimed slabs), and 5 (`9,830` super-slab geometry).
- **Phase 2 (`test_phase2`):** Passed all monotonic domain transform checks (`U32`, `I32`, `F32` incl. `-0.0f`/`NaN`), all 7 snapped BDI widths, zero elision, `CODEC_RAW_4KB` fallback, Zone 1 / Host residency handling, and `16,384`-page × 8-pass throughput (`225.99 GB/s` sparse/const read, `56.73 GB/s` `f32` heat read, `105.43 GB/s` raw random read, `87.50%` TLB hit rate).
- **Phase 3 (`test_phase3`):** Passed `16 GiB` virtual allocation (`0 B` initial physical), Zone 1 checkout/`atomicAdd`/flush, and `512 MiB` oversubscribed inside `64 MiB` Zone 2 + `16 MiB` Zone 1 (`0` bit diffs across `80` batches / `374,784` D2H evictions / `262,144` H2D prefetches).

### Phase 4 End-to-End Benchmarks (`make bench`)

Configuration: `Zone2=9830 slabs (2457.5 MiB), Zone1=32768 frames (128.0 MiB), PTE=8388608 pages (64.0 MiB), HostCap=6.0 GiB`. Every `libvramx` run passed bit-exact hash parity against `Native cudaMalloc` / `UM-Def` / `UM-Pref`.

| Workload | VirtGiB | Ratio | Zone2 MiB | Host MiB | Native ms | UM-Def ms | UM-Pref ms | libvramx ms | vs UM-Pref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Incomp. Random Cross** | 2.0 | 1.00x | 2048.0 | 0.0 | 20.4 | 170.9 | 21.5 | 117.6 | 0.18x |
| **Incomp. Random Cross** | 3.0 | 1.00x | 2330.2 | 744.0 | 30.6 | 221.4 | 31.5 | 689.6 | 0.05x |
| **3D Jacobi Stencil** | 2.0 | 2.65x | 771.8 | 0.0 | 30.8 | 119.5 | 31.2 | 246.8 | 0.13x |
| **3D Jacobi Stencil** | 3.0 | 2.66x | 1156.8 | 0.0 | 46.5 | 178.2 | 47.1 | 338.3 | 0.14x |
| **3D Jacobi Stencil** | 6.0 | 2.66x | 2253.8 | 60.0 | OOM/N/A | 953.0 | 1303.1 | 694.0 | **1.88x** |
| **3D Jacobi Stencil** | 12.0 | 2.66x | 2256.8 | 2361.0 | OOM/N/A | 5489.3 | 3347.7 | 4215.3 | 0.79x |
| **Partitioned Radix Sort** | 2.0 | 1.99x | 1031.0 | 0.0 | 692.9 | 782.7 | 726.2 | 671.4 | **1.08x** |
| **Partitioned Radix Sort** | 3.0 | 1.99x | 1545.0 | 0.0 | 1037.1 | 1174.1 | 1088.8 | 983.2 | **1.11x** |
| **Partitioned Radix Sort** | 6.0 | 1.99x | 2276.5 | 813.0 | OOM/N/A | 2819.4 | 2587.6 | 2577.7 | **1.00x** |
| **Partitioned Radix Sort** | 12.0 | 1.99x | 2285.2 | 3882.0 | OOM/N/A | 9934.0 | 11390.8 | 8062.4 | **1.41x** |
| **Graph Traversal (2-Ph)** | 2.0 | 2.65x | 386.0 | 0.0 | 1.0 | 1.0 | 2.1 | 46.9 | 0.05x |
| **Graph Traversal (2-Ph)** | 3.0 | 2.65x | 580.2 | 0.0 | 1.5 | 1.6 | 3.2 | 81.0 | 0.04x |
| **Graph Traversal (2-Ph)** | 6.0 | 2.65x | 1157.5 | 0.0 | 3.1 | 3.1 | 6.9 | 203.9 | 0.03x |
| **Graph Traversal (2-Ph)** | 12.0 | 2.65x | 2214.0 | 102.0 | OOM/N/A | 173204.5 | 175271.8 | 1189.8 | **147.31x** |

---

## Repository Files

| File | Description |
| :--- | :--- |
| [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) | Finalized v2.0 architecture specification & hardware mapping |
| [Makefile](Makefile) | Auto-detecting `nvcc` / `g++ -DVRAMX_USE_NVRTC` build system |
| [README.md](README.md) | Architecture summary, build guide, API reference & v2.1 benchmark report |
| [vramx_pte.cuh](vramx_pte.cuh) | 8-byte union `VramxPTE`, burst quantization & warp-private SMEM TLB |
| [slab_alloc.cuh](slab_alloc.cuh) | 256 KiB super-slab Zone 2 allocator & epoch `DeferredFreeQueue` |
| [bdi_codec.cuh](bdi_codec.cuh) | Order-preserving `U32`/`I32`/`F32` warp BDI compressor & decompressor |
| [page_view.cuh](page_view.cuh) | `vramx::page_view<T>` read, Zone 1 write & `commit_smem_page` helpers |
| [runtime_kernels.cuh](runtime_kernels.cuh) | Checkout, flush, eviction-pack, prefetch-commit & epoch-reclaim GPU kernels |
| [runtime.hpp](runtime.hpp) | Public C++ host API (`Runtime`, `buffer<T>`, `TileTask`, `TileSpan`) |
| [runtime.cu](runtime.cu) | Host runtime, `HostSlabPool`, Zone 1/2 LRU scheduler & async DMA pipeline |
| [test_phase1.cu](test_phase1.cu) | Phase 1 unit tests (PTE union, SMEM TLB, Zone 2 allocator, deferred free) |
| [test_phase2.cu](test_phase2.cu) | Phase 2 unit tests & read/compress microbenchmarks |
| [test_phase3.cu](test_phase3.cu) | Phase 3 integration & oversubscribed host-spillover verification tests |
| [bench_suite.cu](bench_suite.cu) | Phase 4 workload benchmarks vs `cudaMalloc`, `UM-Def` & `UM-Pref` |
