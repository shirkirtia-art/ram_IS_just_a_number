# VRAMX-AI System Architecture

**Status Classification:**
- **Implemented and verified:** C++/CUDA 4-tier virtual memory engine (`libvramx`: Zone 1, Zone 2 BDI, Zone 3 Host, Zone 4 NVMe fallback) and Python `UnifiedMemoryController`, multi-codec pipeline, AI training engine (`PagedAdamW`, `ai_saved_tensors_hooks`), and `PagedKVCache` inference engine.
- **Implemented but unverified locally:** `nvcc` (`USE_NVRTC=0`) build path (`.github/workflows/build.yml` CI), `io_uring` raw syscall path (`SYS_io_uring_setup` returns `ENOSYS` in test container; `pread`/`pwrite` fallback verified), Hugging Face `transformers` wrapper (`transformers` not installed locally).
- **Experimental (isolated opt-in):** `SharedBasisMacroSlab` / `pure_vram_1t_engine` (`shared_basis_1t.cuh`), `CodebookVQCompressor`, `LowRankSVDCompressor`, `SharedBasisTileCompressor` (`python/vramx/learned.py`).

## 1. Two-Layer Architecture Overview

VRAMX-AI evolves `libvramx` without rewriting or deleting existing C++/CUDA infrastructure. It couples the hardware-level CUDA page/slab virtualizer with an AI-aware tensor orchestration controller:

```mermaid
flowchart TB
    App["PyTorch Models / Autograd / LLM Decode"] --> API["Python API & CLI (vramx.Runtime, PagedAdamW, PagedKVCache, bin/vramx)"]
    API --> UMC["UnifiedMemoryController (python/vramx/controller.py)"]
    UMC --> Meta["TensorMetadata & Role Classifier (metadata.py)"]
    UMC --> Codec["CodecPolicyEngine (codecs.py + quantization.py)"]
    UMC --> Sched["Eviction & Prefetch Schedulers (scheduler.py)"]
    UMC --> Z1["Zone 1: Hot GPU Tensor / Scratchpad Frames"]
    UMC --> Z2["Zone 2: Compressed GPU Memory (CUDA BDI via libvramx.so / GPU Quantized / Zero-Elided)"]
    UMC --> Z3["Zone 3: Host RAM (LZ4 / Zstandard / Quantized Blobs + CRC32)"]
    UMC --> Z4["Zone 4: SSD Storage (Zone4DiskStore + C DiskSlabPool)"]
    API --> CLib["libvramx.so C ABI & CUDA NVRTC Runtime (vramx_c_api.cpp, runtime.cu)"]
    CLib --> C_Z2["C++ SuperSlab Pool & Warp BDI (bdi_codec.cuh, slab_alloc.cuh)"]
    CLib --> C_Z3["Pinned HostSlabPool & Triple-Buffered DMA (runtime.cu)"]
    CLib --> C_Z4["DiskSlabPool NVMe Swap (disk_pool.hpp)"]
```

## 2. Four-Tier Memory Hierarchy

| Tier | Purpose | Storage Formats | Compression / Quantization | Eviction Target |
| :--- | :--- | :--- | :--- | :--- |
| **Zone 1 (`ZONE1_HOT_GPU`)** | Active working tensors, recent KV cache tokens, hot scratchpad | Native GPU `torch.Tensor` (`RAW`) or C `RES_NATIVE_DIRECT` | None (zero decompression overhead on access) | Zone 2 |
| **Zone 2 (`ZONE2_COMPRESSED_GPU`)** | Compressed GPU-resident pages & warm weights/KV blocks | Hardware `libvramx` BDI 256 KiB super-slabs, `ZERO_PAGE`, or GPU `QuantizedTensor` | GPU Warp BDI (`U32`/`I32`/`F32`), `ZERO_PAGE`, opt-in `INT8`/`FP8`/`NF4` | Zone 3 |
| **Zone 3 (`ZONE3_HOST_RAM`)** | Pinned / paged CPU RAM overflow for activations, optimizer states, cold KV | `CompressedBlob` (`VXAC` v1 + optional CRC32) or C `HostSlabPool` | `ZERO_PAGE`, `LZ4`, `ZSTD`, `RAW`, opt-in `INT8`/`FP8`/`NF4` | Zone 4 |
| **Zone 4 (`ZONE4_SSD`)** | NVMe disk-backed storage for cold extents above `min_ssd_bytes` | `Zone4DiskStore` (`VXZ4` extent-recycled frames + CRC32) & C `DiskSlabPool` | `ZSTD` / `RAW` (`min_ssd_bytes` write-amp gate) | Capacity limit / error |

## 3. Data Flow & Pressure Cascade

1. **Placement (`put_tensor`):** Small/hot tensors start in `ZONE1_HOT_GPU` when budget allows or directly in `preferred_tier` (e.g., saved activations and optimizer states default to `ZONE3_HOST_RAM`).
2. **Dynamic Eviction (`_enforce_tier_budget`):** Exceeding any tier's configured budget triggers victim selection via the configured `EvictionPolicy` (`clock_pro`, `lru`, `lfu`, `arc`, `workload_aware`), respecting pinned objects and cascading cold victims (`Z1 -> Z2 -> Z3 -> Z4`).
3. **Write-Amplification Gate:** Objects smaller than `min_ssd_bytes` (default `16 KiB` in `UnifiedMemoryController`) stay in Zone 3 rather than generating small SSD random writes.
4. **Promotion & Prefetch (`get_tensor`, `prefetch`):** Repeatedly hot objects can promote back to Zone 1 (`promote_to_zone1=True`), while transition prediction (`PrefetchScheduler`) stages upcoming layers or tensors onto a dedicated CUDA stream (`self._prefetch_stream`).

## 4. Separation of Verified Runtime vs Experimental Research

The C++/CUDA `SharedBasisMacroSlab` and `pure_vram_1t_engine` (`shared_basis_1t.cuh`, `vramx_ckpt.hpp`) demonstrate virtualized tile-table addressing and macro-slab page indexing over synthetic tile pools. They are explicitly isolated from the deterministic VRAMX-AI memory engine. Experimental learned weight compression is isolated inside `python/vramx/learned.py` behind `enable_experimental=True` and evaluated empirically on genuinely trained PyTorch weights in `tools/eval_learned_compression.py`.
