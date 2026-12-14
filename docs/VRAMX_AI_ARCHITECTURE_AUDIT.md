# VRAMX-AI Architecture Audit (Phase 0 Forensics)

**Repository:** `shirkirtia-art/ram_IS_just_a_number` (`libvramx` `v3.7-nvme-pytorch` on `main`, branched to `feature/vramx-ai`)  
**Verified Hardware Target:** 4 GB NVIDIA GeForce RTX 2050 (`sm_86`), `CUDA 13` driver + `libnvrtc` (`USE_NVRTC=1`)

---

## 1. Current 4-Tier Memory Hierarchy

`libvramx` (`vramx::Runtime`, `vramx::buffer<T>`, `vramx::page_view<T>`) manages a 4-tier virtualized GPU memory hierarchy:

1. **Tier 1 — Zone 1 (`RES_ZONE1_ACTIVE`):**
   - Uncompressed 4 KB mutation scratchpad (`147.1 MiB` = `37,666` frames auto-sized on RTX 2050).
   - Serves arbitrary writes, atomics, and read-modify-write kernels without per-element decompression overhead.
2. **Tier 2 — Zone 2 (`RES_VRAM_COMPRESSED` + `RES_ZERO_ELIDED`):**
   - Compressed 256 KiB super-slab pool in GDDR6 VRAM (`2,572.0 MiB` = `10,288` slabs auto-sized on RTX 2050).
   - Managed by lock-free 2-level bitmaps (`slab_alloc.cuh`) across 12 quantized burst size classes (`128 B` to `4,096 B`) with epoch-tagged `DeferredFreeQueue` reclamation.
3. **Tier 3 — Host Memory (`HostSlabPool`, `RES_HOST_BACKED`):**
   - Pinned compressed System RAM pool (`runtime.cu`) with O(1) per-superslab tracking and cross-class super-slab unbinding/recycling.
   - Eviction uses a host-side Clock-Pro + cost-weighted replacement policy (`touch_clockpro`, `ghost_ring`, `pinned_window`) and triple-buffered coalesced PCIe staging (`h2d_stream`, `d2h_stream`, `compute_stream`).
4. **Tier 4 — SSD Storage (`DiskSlabPool`, `RES_DISK_BACKED = 5u`, `disk_pool.hpp`):**
   - Disk-backed swap tier using raw Linux `<linux/io_uring.h>` syscalls (`SYS_io_uring_setup`, `SYS_io_uring_enter`, `SYS_io_uring_register`) with automatic `pread`/`pwrite` fallback when `io_uring_setup` returns `ENOSYS`/`EPERM`.
   - Encodes full 51-bit 32 B-aligned offsets inside 8-byte `VramxPTE` (`word1[0]` tag), spills >85% Host slabs in coalesced `4–8 MiB` batches, and prefetches `NVMe -> Host -> Zone 2` ahead of H2D DMA.
5. **In-VRAM Fast Path (`RES_NATIVE_DIRECT`):**
   - When `enable_native_fast_path == true` and allocations fit within `free_vram - native_headroom_margin_bytes`, `Runtime` defers Zone 1/2/PTE allocation and serves contiguous native GPU pointers directly, transparently demoting to virtualized mode on pressure.

---

## 2. Current Compression Architecture

- **Warp-Private SMEM TLB (`vramx_pte.cuh`):** 16-entry × 16-byte (`256 B/warp`) shared-memory TLB.
- **Inline Warp BDI (`bdi_codec.cuh`, `page_view.cuh`):**
  - Order-preserving 32-bit domain transforms (`BDI_UNSIGNED_U32`, `BDI_SIGNED_I32`, `BDI_FLOAT_F32`).
  - 32-word warp-sampled entropy pre-check (`kWarpSampleMaxBits = 20u`) + `1.40x` gain gate (`kMinBdiGainBursts = 91u`) under `CompressionHint::AUTO`.
  - Per-buffer auto-bypass streak detector promoting incompressible buffers to `UNCOMPRESSED` (`CODEC_RAW_4KB`).
  - Zero-page elision (`RES_ZERO_ELIDED`, `0 B` stored).
- **Gap:** Zone 2, Zone 3, and Zone 4 currently store the same BDI/RAW GPU-compressed 4 KB slabs; there is no modular multi-codec framework (`LZ4`, `Zstandard`), no AI-specific lossy quantization (`INT8`, `FP8`, `NF4`), and no tensor-type-aware policy engine.

---

## 3. PyTorch Integration (`vramx_c_api.h`, `vramx_c_api.cpp`, `python/vramx/__init__.py`)

- **C ABI (`libvramx.so`):** Exports `vramx_runtime_create/destroy/stats`, `vramx_buffer_alloc/free/upload/download`, `vramx_buffer_upload_cuda/download_cuda`, and `vramx_buffer_acquire_native_cuda_ptr/release_native_cuda_ptr` with CUDA primary-context sharing (`use_primary_context = true`).
- **Python Package (`python/vramx/__init__.py`):** Provides `vramx.Runtime`, `vramx.allocate`, `vramx.saved_tensors_hooks`, `vramx.OffloadedSequential`, and `vramx.offload_module`.
- **Gap:** No AI tensor classification (weights vs activations vs gradients vs optimizer states vs KV cache), no optimizer-state offloading, no LLM KV-cache paging/quantization, no YAML configuration system, and no `vramx` CLI monitoring tool.

---

## 4. Experimental 512x512 Shared-Basis Macro-Tile Engine (`pure_vram_1t_engine.cu`, `shared_basis_1t.cuh`)

- Strictly an experimental pool-scale data-path and CUDA Graph throughput demo (`3,814,698` macro-slabs = `1,862.65 MiB` Zone 2, `0.015625 BPW`).
- Reconstructs synthetic rank-8 + heavy-tail matrices cleanly (`CosSim = 1.00000`), but collapses on unstructured Gaussian weights without FAT+STE calibration.

---

## 5. Build, Toolchain & Hardware Assumptions

- **Verified:** `USE_NVRTC=1` (`g++ -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC`) on `CUDA 13` driver + `libnvrtc` (RTX 2050 `sm_86`).
- **Uncompiled Locally:** `nvcc` is not installed on the verification machine; `#else` (`nvcc`) branches are configured in `.github/workflows/build.yml` (`sm_80`, `sm_86`, `sm_89`) awaiting a GitHub Actions runner.
- **Kernel Caveat:** `SYS_io_uring_setup` returns `ENOSYS` (`errno=38`) in this container/kernel environment, so `DiskSlabPool` runs via its `pread`/`pwrite` fallback (`io_uring_active=0`).
- **Available Python Packages:** `torch 2.12.0+cu130`, `numpy 2.5.2`, `lz4 4.4.5`, `zstandard 0.25.0`, `yaml 6.0.3` (`transformers` is not installed).
