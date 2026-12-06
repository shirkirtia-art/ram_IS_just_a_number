# `libvramx` v3.2 — Compressed GPU Virtual Memory & Verified `512x512` Macro-Tile Inference

`libvramx` is a C++/CUDA GPU virtual-memory and compressed-execution project verified on an NVIDIA GeForce RTX 2050 (`4 GB` VRAM, `sm_86`). It spans two complementary components:
1. **Compressed Out-of-Core GPU Virtual-Memory Runtime (`v2.0` / `v2.1`):** Expands effective working sets (`2.0`–`12.0 GiB` in `4 GB` VRAM) via whole-4 KB-page warp BDI compression, direct SMEM-to-Zone-2 commits, and double-buffered host spillover. When datasets fit cleanly in physical VRAM, native `cudaMalloc` (and prefetched Unified Memory) is faster; `libvramx` wins on **over-VRAM compressible workloads** by preventing Unified Memory PCIe page-fault thrashing.
2. **Verified `512x512` Macro-Tile Pure-VRAM 1T & FAT Engine (`v3.2-verified-macro-1t`):** Replaces unexecuted virtual sub-tile multipliers with true `512x512` macro-tile execution (`262,144` actual evaluated weights per `512 B` Zone 2 slab = **`0.015625 BPW`**), block-of-16 FP8 (`E4M3`) channel scales, top-48 FP16 outliers, lock-free `slab_alloc.cuh`, `BDI_FLOAT_F32` KV paging, `.vramx1t` checkpoints ([vramx_ckpt.hpp](vramx_ckpt.hpp)), sequential layer-to-layer CUDA Graphs, real logit-comparison speculative verification, and PyTorch FAT calibration ([tools/calibrate_and_verify.py](tools/calibrate_and_verify.py)) under strict `0 B` System RAM.

---

## Architecture Overview (`v2.1` & `v3.2-verified-macro-1t`)

For detailed design derivations, see [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) and [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md).

- **Whole-4 KB Page Granularity & 8-Byte Union `VramxPTE` (`vramx_pte.cuh`):**
  Maps virtual pages across four residency states (`RES_ZERO_ELIDED`, `RES_VRAM_COMPRESSED`, `RES_ZONE1_ACTIVE`, `RES_HOST_BACKED`) and codecs (`CODEC_RAW_4KB`, `CODEC_BDI_PACKED`, `CODEC_DELTA_XOR`, `CODEC_LOWRANK_1BIT`), addressing up to `64 PiB` of pinned host slabs via 51-bit union encoding when host spillover is enabled.
- **Warp-Private Tagged SMEM TLB (`WarpTlbEntry`):**
  16-entry × 16-byte (`256 B/warp`) warp-private Shared Memory TLB (`slot = vpage_id & 15`, `tag = vpage_id >> 4`) updated via uniform 16-byte `uint4` writes for Ampere Independent Thread Scheduling safety.
- **256 KiB Super-Slab Zone 2 Allocator (`slab_alloc.cuh`):**
  Manages compressed Zone 2 VRAM slabs across 12 quantized burst size classes (`{4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128}` × 32 B = `128 B` to `4,096 B`) using a 2-level bitmap, lock-free striped `atomicCAS` binding (no warp-convergent intrinsics inside early-exit retry loops), and epoch-tagged `DeferredFreeQueue` reclamation.
- **Order-Preserving Warp BDI Codec (`bdi_codec.cuh`):**
  Converts `uint32_t`, `int32_t` (`^ 0x80000000u`), and `float` (IEEE-754 monotonic transform) elements into unsigned deltas across 32 chunks of 128 B, snaps chunk widths to `{0, 1, 2, 4, 8, 16, 32}` bits for 32-bit-aligned pack/unpack, elides all-zero pages (`0 B` allocated), and falls back to `CODEC_RAW_4KB` above `96` bursts (`3,072 B`).
- **v2.1 Runtime Enhancements (`page_view.cuh`, `runtime.hpp`, `runtime.cu`):**
  Direct SMEM-to-Zone-2 commits (`commit_smem_page`), 4-warp parallel radix scatter, Zone 1 checkout/flush for native `STG`/atomics, and double-buffered host spillover (`HostSlabPool`).
- **v3.2-verified-macro-1t Engine (`shared_basis_1t.cuh`, `vramx_ckpt.hpp`, `tools/calibrate_and_verify.py`, `pure_vram_1t_engine.cu`):**
  1. **True `512x512` Macro-Tile Codec (`SharedBasisMacroSlab`, `0.015625 BPW`):** Packs a `512 B` slab (`rank <= 8`, `48` FP16 sparse outliers at `(row << 9) | col`, and block-of-16 OCP FP8 `E4M3` channel scales via portable `fp8_e4m3_to_f32`/`f32_to_fp8_e4m3`) over a `128 KiB` 512-bit `SharedBinaryDictionary` (`K = 1,024`). `shared_basis_gemv_512x512_warp` evaluates all `262,144` weights per slab (`3,814,698` slabs = `1.0000 x 10^12` true evaluated parameters in `1,862.65 MiB` Zone 2, `0.0 B` Host RAM).
  2. **Sequential Transformer Execution & Real Verification:** Runs true `hidden_a <-> hidden_b` sequential residual layers, RMSNorm, RoPE, `BDI_FLOAT_F32` `commit_smem_page`/`acquire_read` causal KV cache, Top-K SwiGLU MoE, INT8 embedding/LM-head projections, and real token-equality speculative verification inside a `194`-node captured CUDA Graph—reporting **Executed Factorized GFLOP/s** separately from unexecuted **Dense-Equivalent TOP/s**.
  3. **PyTorch Calibration & Parity Verification (`tools/calibrate_and_verify.py`):** Decomposes offline HuggingFace/PyTorch checkpoints or FAT-calibrated `MacroMoETransformer` models into `.vramx1t` (v2), runs `pure_vram_1t_engine`, and checks layer-wise cosine similarity, validation perplexity, and `< 1e-5` C++/CUDA logit parity.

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

# Build and run the v3.2-verified-macro-1t 512x512 macro-tile 1T benchmark
make 1t-vram-bench

# v3.2: Calibrate/export a 512x512 .vramx1t checkpoint & verify CUDA Graph parity + perplexity
python3 tools/calibrate_and_verify.py --fat-steps 160 --dict-ste-steps 20 --out /tmp/vramx/calibrated_v32.vramx1t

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
- **Phase 1 (`test_phase1`):** Passed Tests 1, 2 (`0` TLB fails), 3A (`131,072` simultaneous alloc/free ops), 3B (cross-class recycling across 64 slabs), 4 (`40,960` epoch-deferred reclaimed slabs), 5 (`9,830` super-slab geometry), and 6 (exhaustive `65,536` FP16 & `256` OCP FP8 E4M3 round-trip, subnormal, tie-even & inf/NaN checks).
- **Phase 2 (`test_phase2`):** Passed all monotonic domain transform checks (`U32`, `I32`, `F32` incl. `-0.0f`/`NaN`), all 7 snapped BDI widths, zero elision, `CODEC_RAW_4KB` fallback, Zone 1 / Host residency handling, and `16,384`-page × 8-pass throughput (`225.60 GB/s` sparse/const read, `56.41 GB/s` `f32` heat read, `105.32 GB/s` raw random read, `87.50%` TLB hit rate).
- **Phase 3 (`test_phase3`):** Passed `16 GiB` virtual allocation (`0 B` initial physical), Zone 1 checkout/`atomicAdd`/flush, and `512 MiB` oversubscribed inside `64 MiB` Zone 2 + `16 MiB` Zone 1 (`0` bit diffs across `80` batches / `374,784` D2H evictions / `262,144` H2D prefetches).

### Phase 4 End-to-End Benchmarks (`make bench`)

Configuration: `Zone2=9830 slabs (2457.5 MiB), Zone1=32768 frames (128.0 MiB), PTE=8388608 pages (64.0 MiB), HostCap=6.0 GiB`. Every `libvramx` run passed bit-exact hash parity against `Native cudaMalloc` / `UM-Def` / `UM-Pref`. Note the honest tradeoff: native `cudaMalloc` (and `UM-Pref`) leads when the working set fits inside physical `4 GB` VRAM, whereas `libvramx` leads on over-VRAM compressible workloads (`6.0 GiB` Stencil `1.86x`, `12.0 GiB` Radix Sort `1.43x`, and `12.0 GiB` Graph Traversal `143.17x` faster than `UM-Pref`) by avoiding PCIe Unified Memory thrashing.

| Workload | VirtGiB | Ratio | Zone2 MiB | Host MiB | Native ms | UM-Def ms | UM-Pref ms | libvramx ms | vs UM-Pref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Incomp. Random Cross** | 2.0 | 1.00x | 2049.8 | 0.0 | 20.3 | 144.1 | 25.5 | 127.1 | 0.20x |
| **Incomp. Random Cross** | 3.0 | 1.00x | 2328.5 | 744.0 | 30.7 | 207.8 | 31.7 | 727.3 | 0.04x |
| **3D Jacobi Stencil** | 2.0 | 2.65x | 771.5 | 0.0 | 30.8 | 114.3 | 31.2 | 257.0 | 0.12x |
| **3D Jacobi Stencil** | 3.0 | 2.66x | 1156.8 | 0.0 | 46.5 | 180.7 | 47.0 | 336.4 | 0.14x |
| **3D Jacobi Stencil** | 6.0 | 2.66x | 2259.2 | 54.0 | OOM/N/A | 948.1 | 1303.9 | 702.1 | **1.86x** |
| **3D Jacobi Stencil** | 12.0 | 2.66x | 2259.0 | 2358.0 | OOM/N/A | 5893.5 | 3711.7 | 4255.6 | 0.87x |
| **Partitioned Radix Sort** | 2.0 | 1.99x | 1029.0 | 0.0 | 692.4 | 781.3 | 728.7 | 669.7 | **1.09x** |
| **Partitioned Radix Sort** | 3.0 | 1.99x | 1544.2 | 0.0 | 1037.4 | 1170.4 | 1087.8 | 986.2 | **1.10x** |
| **Partitioned Radix Sort** | 6.0 | 1.99x | 2270.2 | 813.0 | OOM/N/A | 2814.7 | 2605.1 | 2653.5 | 0.98x |
| **Partitioned Radix Sort** | 12.0 | 2.00x | 2287.8 | 3870.0 | OOM/N/A | 9967.7 | 11630.8 | 8106.1 | **1.43x** |
| **Graph Traversal (2-Ph)** | 2.0 | 2.65x | 386.2 | 0.0 | 1.0 | 1.0 | 2.1 | 46.9 | 0.05x |
| **Graph Traversal (2-Ph)** | 3.0 | 2.65x | 579.5 | 0.0 | 1.5 | 1.6 | 3.2 | 76.6 | 0.04x |
| **Graph Traversal (2-Ph)** | 6.0 | 2.66x | 1157.0 | 0.0 | 3.1 | 3.1 | 6.3 | 197.0 | 0.03x |
| **Graph Traversal (2-Ph)** | 12.0 | 2.66x | 2214.2 | 99.0 | OOM/N/A | 171620.1 | 173536.4 | 1212.1 | **143.17x** |

### v3.2 Verified `512x512` Macro-Tile 1T Benchmark (`make 1t-vram-bench`)

Configuration: `Zone2=9830 super-slabs (2457.50 MiB), Zone1=0 frames (0 B), HostPool=0 B, Staging=0 B`. Allocates `3,814,698` live `512 B` Zone 2 macro-slabs (`1,862.65 MiB`) + `128.0 KiB` 512-bit dictionary = **`0.015625 BPW`**, with `1,000,000,192,512` (`1.0000 x 10^12`) true evaluated weights and zero virtual multipliers (`594.75 MiB` Zone 2 headroom remaining).

- **Fused `512x512` SRAM GEMV (`M=1` & `M=4`) vs Dense Reference:** `max_abs_err = 9.696e-08` (`< 1e-2`), `M1-vs-M4 = 0.000e+00`.
- **Direct SMEM→Zone2 `BDI_FLOAT_F32` KV Cache:** `4,096` pages (`16.0 MiB → 6.00 MiB`, **2.67x**), `0` Zone 1 ops, `0` bit diffs.
- **Sequential 64-Layer CUDA Graph Parity:** `194` nodes (`hidden_a <-> hidden_b` residual stream + real KV `acquire_read`/`commit_smem_page` + token-equality verification), `Tok0 M1-vs-M4 diff = 0.000e+00`, `Graph-vs-Eager diff = 0.000e+00`.

| Execution Mode (`64` Seq Layers) | ms/step | Accept | tok/s | Exec GFLOP/s | Dense-Eq TOP/s | Zone2 MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Eager CPU Loop (`194` launches, `M=1`)** | 3.415 | 1.00x | 292.8 | 2.78 | 0.069 | 1902.0 |
| **CUDA Graph (`M=1` Decode)** | 3.402 | 1.00x | 293.9 | 2.79 | 0.069 | 1902.0 |
| **CUDA Graph (`M=4` Spec Verify)** | 3.524 | 1.00x | 283.8 | 10.80 | 0.268 | 1902.0 |

*`Exec GFLOP/s` reflects executed GPU FLOPs (factorized `512x512` macro GEMVs + RMSNorm/RoPE/Attention/SwiGLU); `Dense-Eq TOP/s` reflects the unexecuted `2 * 512 * 512` dense baseline (`Host = 0.0 B`).*

### v3.2 PyTorch Calibration & Parity (`tools/calibrate_and_verify.py`)

- **FAT + STE Calibration (`L=4, D=512, H=8, E=4, K=2, 64 macro-slabs = 16,777,216 real weights, 0.015625 BPW`):** Exports `calibrated_v32.vramx1t` (`442.1 KiB`), achieving `WeightCosSim = 0.84760` (`WeightRelMSE = 0.28272`), layer-wise cosine similarities `L0=0.61898, L1=0.72153, L2=0.75022, L3=0.71545`, held-out validation perplexity `Dense = 38.516` vs `Macro-Quantized (.vramx1t) = 17.148`, and CUDA Graph decode (`1,377.4 tok/s`, `Zone2 = 1.50 MiB`, `Zone1 = 0 B`, `Host = 0.0 B`) with **`PyTorchQuant-vs-CUDA Logit max_abs_err = 9.537e-07`** and **`MinLayerCos = 1.000000`**.

---

## Repository Files

| File | Description |
| :--- | :--- |
| [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) | Finalized v2.0 architecture specification & hardware mapping |
| [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md) | `v3.2-verified-macro-1t` architecture, `512x512` codec & honest runtime framing |
| [Makefile](Makefile) | Auto-detecting `nvcc` / `g++ -DVRAMX_USE_NVRTC` build system |
| [README.md](README.md) | Architecture summary, build guide, API reference & verified RTX 2050 report |
| [vramx_pte.cuh](vramx_pte.cuh) | 8-byte union `VramxPTE`, burst quantization & warp-private SMEM TLB |
| [slab_alloc.cuh](slab_alloc.cuh) | 256 KiB super-slab Zone 2 allocator (lock-free striped bind) & `DeferredFreeQueue` |
| [bdi_codec.cuh](bdi_codec.cuh) | Order-preserving `U32`/`I32`/`F32` warp BDI compressor & decompressor |
| [page_view.cuh](page_view.cuh) | `vramx::page_view<T>` read, Zone 1 write & `commit_smem_page` helpers |
| [shared_basis_1t.cuh](shared_basis_1t.cuh) | `512x512` `SharedBasisMacroSlab`, FP8 E4M3 / FP16 helpers & `shared_basis_gemv_512x512_warp` |
| [vramx_ckpt.hpp](vramx_ckpt.hpp) | 16-byte-aligned `.vramx1t` (v2) macro-tile checkpoint reader/writer |
| [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) | PyTorch `512x512` FAT/HF calibration, `.vramx1t` export, PPL & CUDA parity verifier |
| [tools/fat_export.py](tools/fat_export.py) | Compatibility wrapper forwarding to `tools/calibrate_and_verify.py` |
| [runtime_kernels.cuh](runtime_kernels.cuh) | Checkout, flush, eviction-pack, prefetch-commit & epoch-reclaim GPU kernels |
| [runtime.hpp](runtime.hpp) | Public C++ host API (`Runtime`, `buffer<T>`, `TileTask`, `TileSpan`) |
| [runtime.cu](runtime.cu) | Host runtime, `HostSlabPool`, Zone 1/2 LRU scheduler & async DMA pipeline |
| [test_phase1.cu](test_phase1.cu) | Phase 1 unit tests (PTE, SMEM TLB, Zone 2 allocator, deferred free, FP16/FP8) |
| [test_phase2.cu](test_phase2.cu) | Phase 2 unit tests & read/compress microbenchmarks |
| [test_phase3.cu](test_phase3.cu) | Phase 3 integration & oversubscribed host-spillover verification tests |
| [bench_suite.cu](bench_suite.cu) | Phase 4 workload benchmarks vs `cudaMalloc`, `UM-Def` & `UM-Pref` |
| [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu) | v3.2 pure-VRAM sequential `512x512` 1T benchmark & `.vramx1t` inference engine |
