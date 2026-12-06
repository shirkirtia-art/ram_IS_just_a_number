# `libvramx` v3.1 — Pure-VRAM 1T & FAT Transformer Inference Runtime

`libvramx` is a C++/CUDA virtual memory and pure-VRAM execution runtime for NVIDIA GPUs (`sm_86` Ampere verified) supporting three integrated layers:
1. **v2.0 / v2.1 Out-of-Core Compressed Runtime:** Expands `4 GB` VRAM working sets (`2.0`–`12.0 GiB`) via whole-4 KB-page warp BDI compression, direct SMEM-to-Zone-2 commits, and double-buffered host spillover without Unified Memory page-fault storms.
2. **v3.0-pure-vram-1t Zero-Host-RAM Engine:** Executes a **1-trillion-parameter (`10^12`)** virtual sparse MoE footprint strictly inside `~1.66 GiB` of GPU VRAM (`0 B` System RAM, `0 B` SSD, `0` Zone 1 frames) using a **Shared-Basis 1-Bit Dictionary + Sparse FP16 Outlier** codec (`CODEC_LOWRANK_1BIT = 3`), fused on-chip SRAM GEMV/GEMM, BDI KV compression, `M=4` speculative verification, and captured CUDA Graphs.
3. **v3.1-fat-inference Real Weights & End-to-End Transformer Forward Pass:** Adds an offline PyTorch Factorization-Aware Training (FAT) & Straight-Through Estimator (STE) exporter ([tools/fat_export.py](tools/fat_export.py)), the 16-byte-aligned `.vramx1t` binary checkpoint format ([vramx_ckpt.hpp](vramx_ckpt.hpp)), and a full autoregressive pure-VRAM Transformer forward pass (RMSNorm, RoPE, `BDI_FLOAT_F32` Zone 2 KV cache, online causal attention, Top-K SwiGLU MoE FFN, INT8 embedding/LM head) with `< 1e-5` PyTorch logit parity.

---

## Architecture Overview (v2.1, v3.0 & v3.1)

For detailed design derivations, see [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) and [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md).

- **Whole-4 KB Page Granularity & 8-Byte Union `VramxPTE` (`vramx_pte.cuh`):**
  Maps virtual pages across four residency states (`RES_ZERO_ELIDED`, `RES_VRAM_COMPRESSED`, `RES_ZONE1_ACTIVE`, `RES_HOST_BACKED`) and codecs (`CODEC_RAW_4KB`, `CODEC_BDI_PACKED`, `CODEC_DELTA_XOR`, `CODEC_LOWRANK_1BIT`), addressing up to `64 PiB` of pinned host slabs via 51-bit union encoding when host spillover is enabled.
- **Warp-Private Tagged SMEM TLB (`WarpTlbEntry`):**
  16-entry × 16-byte (`256 B/warp`) warp-private Shared Memory TLB (`slot = vpage_id & 15`, `tag = vpage_id >> 4`) updated via uniform 16-byte `uint4` writes for Ampere Independent Thread Scheduling safety.
- **256 KiB Super-Slab Zone 2 Allocator (`slab_alloc.cuh`):**
  Manages compressed Zone 2 VRAM slabs across 12 quantized burst size classes (`{4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128}` × 32 B = `128 B` to `4,096 B`) using a 2-level bitmap (`SLAB_UNBOUND` / `SLAB_ACTIVE` / `SLAB_DRAINING` CAS transitions) and epoch-tagged `DeferredFreeQueue` reclamation.
- **Order-Preserving Warp BDI Codec (`bdi_codec.cuh`):**
  Converts `uint32_t`, `int32_t` (`^ 0x80000000u`), and `float` (IEEE-754 monotonic transform) elements into unsigned deltas across 32 chunks of 128 B, snaps chunk widths to `{0, 1, 2, 4, 8, 16, 32}` bits for 32-bit-aligned pack/unpack, elides all-zero pages (`0 B` allocated), and falls back to `CODEC_RAW_4KB` above `96` bursts (`3,072 B`).
- **v2.1 Key Enhancements:**
  1. **Direct SMEM-to-Zone-2 Commit (`page_view<T>::commit_smem_page`):** Compresses a 4 KB Shared Memory output tile straight into a Zone 2 slab (`ACCESS_WRITE_ZONE2_DIRECT`), bypassing Zone 1 checkout/flush completely.
  2. **4-Warp Parallel Radix Scatter:** Processes each 256-page super-tile across 4 warps (`128` threads) using per-warp 256-bin Shared Memory sub-counts and exclusive warp prefix sums.
  3. **Zone 1 Checkout & Double-Buffered Host Spillover (`runtime.hpp`, `runtime.cu`):** Checks out `ACCESS_READ_WRITE` / `ACCESS_WRITE_DISCARD` pages into uncompressed Zone 1 frames for native atomics/stores, and spills cold Zone 2 pages to `HostSlabPool` when `host_pool_bytes > 0`.
- **v3.0-pure-vram-1t Engine (`shared_basis_1t.cuh`, `pure_vram_1t_engine.cu`):**
  1. **Shared-Basis 1-Bit + Sparse Outlier Codec (`CODEC_LOWRANK_1BIT`):** Decomposes tiles as $W^{(\ell, e)} = \text{diag}(h^{(\ell, e)}) \left(\sum_{k=1}^{r} \lambda_k^{(\ell, e)}\, b^{(U)}_{i_k} (b^{(V)}_{j_k})^\top\right) \text{diag}(g^{(\ell, e)}) + S_{\text{sparse}}^{(\ell, e)}$ over pinned `8.80 MiB` 1-bit dictionaries (`576,716` vector pairs) and compact `512 B` `SharedBasisTileSlab` slabs (`0.01396 BPW`, `10^12` params in `1,655.69 MiB`).
  2. **Fused On-Chip SRAM GEMV (`shared_basis_gemv_64x64_warp`):** Evaluates `M=1` and `M=4` candidate tokens directly in Shared Memory & warp shuffles with portable inline PTX FP16 math (`cvt.f32.f16` / `cvt.rn.f16.f32`, NVRTC & `nvcc` compatible without `<cuda_fp16.h>`) and zero global VRAM matrix expansion.
  3. **Captured CUDA Graph + Speculative Verification + BDI KV Cache:** Captures draft routing, 64 MoE layers, `BDI_FLOAT_F32` `commit_smem_page` KV writes, and `M=4` verification into a single 67-node CUDA Graph (`CUgraphExec` / `cudaGraphExec_t`) with `0 B` System RAM.
- **v3.1-fat-inference Pipeline ([vramx_ckpt.hpp](vramx_ckpt.hpp), [tools/fat_export.py](tools/fat_export.py), [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu)):**
  1. **PyTorch FAT + STE Exporter (`tools/fat_export.py`):** Learns a global orthogonal 1-bit `SharedBinaryDictionary` ($B_U, B_V \in \{-1, +1\}$) via Straight-Through Estimator (STE), trains transformer layers with FAT subspace regularization, performs Hessian-weighted greedy basis pursuit (`rank <= 16`) + top-`32` FP16 sparse outlier extraction per `64 × 64` tile, INT8-quantizes embeddings/LM head, and writes `.vramx1t` checkpoints + float32 reference logits.
  2. **Pure-VRAM Transformer Forward Pass (`--generate` / `--cuda-graph`):** Loads `.vramx1t` tiles straight into Zone 2 VRAM via `store_shared_basis_tile_and_alloc`, executes RMSNorm, RoPE + `commit_smem_page(..., BDI_FLOAT_F32)` KV writes, online softmax attention (`acquire_read`), Top-K MoE router + SwiGLU FFN via `shared_basis_gemv_64x64_warp<1u>`, and INT8 LM-head argmax with `0 B` Host RAM and `0` Zone 1 frames.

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

# Build and run the v3.0-pure-vram-1t 1-trillion-parameter pure-VRAM CUDA Graph benchmark
make 1t-vram-bench

# v3.1: Train/export a PyTorch FAT+STE checkpoint & run CUDA Graph inference with logit parity check
python3 tools/fat_export.py --fat-steps 120 --dict-ste-steps 30 --out /tmp/vramx/demo_fat.vramx1t --ref-logits /tmp/vramx/ref_logits.bin
build/pure_vram_1t_engine --ckpt /tmp/vramx/demo_fat.vramx1t --generate --prompt "libvramx pure vram:" --max-new-tokens 32 --ref-logits /tmp/vramx/ref_logits.bin --cuda-graph

# Override compiler mode or output directory explicitly
make USE_NVRTC=1 BIN_DIR=/tmp/vramx 1t-vram-bench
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

### v3.0 Pure-VRAM 1-Trillion-Parameter Engine (`make 1t-vram-bench`)

Configuration: `Zone2=9830 super-slabs (2457.50 MiB), Zone1=0 frames (0 B), HostPool=0 B, Staging=0 B`. Allocates `3,390,848` live Zone 2 slabs (`1,655.69 MiB` + `8.80 MiB` shared binary basis dictionaries = **0.01396 BPW**, representing `1,000,001,765,376` virtual parameters with `801.75 MiB` Zone 2 headroom remaining).

- **Fused SRAM GEMV (`M=1` & `M=4`) vs Dense Reference:** `max_abs_err = 6.555e-08` (`< 1e-2`), `M1-vs-M4 = 0.000e+00`.
- **Direct SMEM→Zone2 `BDI_FLOAT_F32` KV Cache:** `4,096` pages (`16.0 MiB → 6.00 MiB`, **2.67x**), `0` Zone 1 ops, `0` bit diffs.
- **Captured CUDA Graph Parity:** `67` kernel nodes, `Tok0 M1-vs-M4 diff = 0.000e+00`, `Graph-vs-Eager diff = 0.000e+00`.

| Execution Mode | ms/step | Accept | tok/s | Virt TFLOP/s | Zone2 MiB | Host MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Eager CPU Loop (`67` launches, `M=1`)** | 0.591 | 1.00x | 1691.4 | 0.057 | 1664.2 | 0.0 |
| **CUDA Graph (`M=1` Decode)** | 0.547 | 1.00x | 1827.6 | 0.061 | 1664.2 | 0.0 |
| **CUDA Graph (`M=4` Spec Verify)** | 0.777 | 2.73x | **3517.2** | 0.173 | 1664.2 | 0.0 |

`Graph speedup vs Eager (M=1): 1.08x | Speculative M=4 tok/s speedup vs M=1 Graph: 1.92x`

### v3.1 FAT Transformer Inference & PyTorch Parity (`tools/fat_export.py` + `pure_vram_1t_engine --generate`)

- **FAT + STE Calibration (`L=4, D=128, H=4, E=8, K=2, num_basis=4096, 448 slabs`):** Trains with cosine cross-entropy loss (`5.9469 -> 1.0116`) and FAT subspace loss (`0.910085 -> 0.174215`), exporting a `363.3 KiB` `.vramx1t` checkpoint (`CosSim = 0.55906`, `HessianRelMSE = 0.44556`, `QuantTop1 == OrigTop1 == 110`).
- **Eager & Captured CUDA Graph Decode:** Zero Zone 1 (`0 B`), zero Host RAM (`0.0 B`), `1.50 MiB` Zone 2 live slabs + BDI KV cache, `max_abs_err = 1.311e-06` (`< 1e-2`) against PyTorch quantized reference logits (`Top1 Got=110 Ref=110`), ~`585 tok/s` under CUDA Graph capture on RTX 2050.

---

## Repository Files

| File | Description |
| :--- | :--- |
| [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) | Finalized v2.0 architecture specification & hardware mapping |
| [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md) | v3.0-pure-vram-1t & v3.1-fat-inference architecture, `.vramx1t` format & metrics |
| [Makefile](Makefile) | Auto-detecting `nvcc` / `g++ -DVRAMX_USE_NVRTC` build system |
| [README.md](README.md) | Architecture summary, build guide, API reference & v2.1/v3.0/v3.1 report |
| [vramx_pte.cuh](vramx_pte.cuh) | 8-byte union `VramxPTE`, burst quantization & warp-private SMEM TLB |
| [slab_alloc.cuh](slab_alloc.cuh) | 256 KiB super-slab Zone 2 allocator & epoch `DeferredFreeQueue` |
| [bdi_codec.cuh](bdi_codec.cuh) | Order-preserving `U32`/`I32`/`F32` warp BDI compressor & decompressor |
| [page_view.cuh](page_view.cuh) | `vramx::page_view<T>` read, Zone 1 write & `commit_smem_page` helpers |
| [shared_basis_1t.cuh](shared_basis_1t.cuh) | Shared-Basis 1-bit dictionary + outlier slab codec & `shared_basis_gemv_64x64_warp` |
| [vramx_ckpt.hpp](vramx_ckpt.hpp) | 16-byte-aligned `.vramx1t` binary checkpoint reader/writer (`VramxCkptHeader`) |
| [tools/fat_export.py](tools/fat_export.py) | Offline PyTorch FAT+STE subspace trainer, Hessian outlier exporter & reference check |
| [runtime_kernels.cuh](runtime_kernels.cuh) | Checkout, flush, eviction-pack, prefetch-commit & epoch-reclaim GPU kernels |
| [runtime.hpp](runtime.hpp) | Public C++ host API (`Runtime`, `buffer<T>`, `TileTask`, `TileSpan`) |
| [runtime.cu](runtime.cu) | Host runtime, `HostSlabPool`, Zone 1/2 LRU scheduler & async DMA pipeline |
| [test_phase1.cu](test_phase1.cu) | Phase 1 unit tests (PTE union, SMEM TLB, Zone 2 allocator, deferred free) |
| [test_phase2.cu](test_phase2.cu) | Phase 2 unit tests & read/compress microbenchmarks |
| [test_phase3.cu](test_phase3.cu) | Phase 3 integration & oversubscribed host-spillover verification tests |
| [bench_suite.cu](bench_suite.cu) | Phase 4 workload benchmarks vs `cudaMalloc`, `UM-Def` & `UM-Pref` |
| [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu) | v3.0 1T benchmark & v3.1 pure-VRAM Transformer inference engine |
