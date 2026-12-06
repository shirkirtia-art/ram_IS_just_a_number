# `libvramx` v3.3 — Compressed GPU Virtual Memory & Honest Macro-Tile Baseline

`libvramx` is a C++/CUDA GPU virtual-memory runtime and compressed execution suite verified on an NVIDIA GeForce RTX 2050 (`4 GB` VRAM, `sm_86`):

1. **Primary Verified Contribution — Compressed Out-of-Core GPU Virtual Memory (`v2.1` / `v3.x`):**
   Expands effective working sets (`2.0`–`12.0 GiB` in `4 GB` VRAM) via whole-4 KB-page warp BDI compression, direct SMEM-to-Zone-2 commits, decoupled `copy_stream` eviction/headroom management (`runtime.cu`), and double-buffered host spillover. When data fits cleanly inside `4 GB` VRAM or is incompressible, native `cudaMalloc` (and `UM-Pref`) is faster; `libvramx` leads across **all tested over-VRAM (`>= 6.0 GiB`) compressible workloads** by preventing Unified Memory PCIe thrashing (up to **`153.25x`** over `UM-Pref` on `12.0 GiB` Graph Traversal and **`2.13x`** on `12.0 GiB` Radix Sort).
2. **Pool-Scale `512x512` Macro-Tile Data-Path Demo & Honest Baselines (`v3.3-honest-baseline`):**
   Evaluates `SharedBasisMacroSlab` (`512 B` per `512x512` tile = `0.015625 BPW` = `3,814,698` slabs / `1.0000e12` logical params in `1,862.65 MiB` Zone 2, routing `449` active slabs = `117.7M` logical weights / `224.5 KiB` per token under `Host = 0.0 B`) directly against a **matched `1,862.62 MiB` plain 4-bit (`0.50 B/w` = `3.906B` weights) baseline**, a converged FP32 baseline on a strict leak-free train/val split, and a zero-retrain **`--post-hoc-hf`** safetensors decomposition pipeline ([tools/calibrate_and_verify.py](tools/calibrate_and_verify.py)).

---

## Architecture Overview

For deep implementation details, see [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) and [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md).

- **Whole-4 KB Page & 8-Byte Union `VramxPTE` (`vramx_pte.cuh`):**
  Maps pages across `RES_ZERO_ELIDED`, `RES_VRAM_COMPRESSED`, `RES_ZONE1_ACTIVE`, and `RES_HOST_BACKED` (`51-bit` `64 PiB` host offset) with `CODEC_RAW_4KB`, `CODEC_BDI_PACKED`, `CODEC_DELTA_XOR`, and `CODEC_LOWRANK_1BIT`.
- **Warp-Private SMEM TLB (`WarpTlbEntry`):**
  16-entry × 16-byte (`256 B/warp`) warp-private SMEM TLB updated via `uint4` writes for Ampere Independent Thread Scheduling safety.
- **Lock-Free 256 KiB Super-Slab Zone 2 Allocator (`slab_alloc.cuh`):**
  12 quantized size classes (`128 B` to `4,096 B`), 2-level bitmap, striped `atomicCAS` binding, and epoch-tagged `DeferredFreeQueue` reclamation.
- **Decoupled Async Eviction & Prefetch (`runtime.cu`, `runtime_kernels.cuh`):**
  Separates copy-stream cold eviction (`d_evict_df_queues` + `reclaim_evict_deferred_on_copy`) from `compute_stream` deferred frees so `ensure_zone2_headroom` never forces full `sync_compute()` / `sync_copy()` serialization under memory pressure.
- **True `512x512` Macro-Tile Codec & Plain 4-Bit Baseline (`shared_basis_1t.cuh`, `pure_vram_1t_engine.cu`):**
  `SharedBasisMacroSlab` (`512 B`, rank `<= 8`, `48` FP16 outliers, OCP FP8 `E4M3` block-of-16 scales over `128 KiB` 512-bit dictionary) alongside `plain_int4_gemv_512x512_cta` (`131,072 B`/tile = `0.50 B/w`) and sequential `194`-node CUDA Graph KV attention (`BDI_FLOAT_F32`).
- **Leak-Free Calibrator & Post-Hoc HF Exporter (`tools/calibrate_and_verify.py`, `vramx_ckpt.hpp`):**
  Enforces `2,048 B` disjoint train/val shards (`256 B` guard bands, zero 64-byte shingle overlap), collects Hessians solely from `train_seqs`, compares converged dense FP32 vs post-hoc macro vs FAT+STE vs equal-bytes/full 4-bit baselines, and streams `--post-hoc-hf` checkpoints cleanly inside `4 GB` VRAM.

---

## Build & Run

```bash
# Inspect detected toolchain (nvcc or VRAMX_USE_NVRTC fallback)
make info

# Run Phase 1, 2, and 3 unit & oversubscribed runtime tests
make test

# Run full Phase 4 RTX 2050 benchmark suite (2.0 GiB - 12.0 GiB vs Native / UM-Def / UM-Pref)
make bench

# Run v3.3 pool-scale 1T data-path demo & Step D equal-bytes plain 4-bit comparison
make 1t-vram-bench

# Standalone equal-bytes CUDA comparison only
/tmp/vramx/pure_vram_1t_engine --equal-bytes

# Converged Dense baseline vs Post-Hoc Macro vs FAT+STE vs Plain 4-Bit + CUDA parity
python3 tools/calibrate_and_verify.py --dense-steps 500 --fat-steps 200 --out /tmp/vramx/calibrated_v33.vramx1t

# Zero-retrain post-hoc decomposition of a local HuggingFace Llama/SmolLM2/Qwen2 safetensors model
python3 tools/calibrate_and_verify.py --post-hoc-hf /path/to/SmolLM2-135M --out /tmp/vramx/hf_posthoc.vramx1t
```

> **Note:** On the verification host (RTX 2050, `sm_86`), `nvcc` is not installed; all compiled checks verified the `VRAMX_USE_NVRTC` (`g++ -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC`) path with zero host or NVRTC warnings.

---

## Verified RTX 2050 Results (`sm_86`, `VRAMX_USE_NVRTC`)

### Unit Tests (`make test`)
- **Phase 1 (`test_phase1`):** Passed Tests 1–6 (PTE union packing, SMEM TLB `0` fails, `131,072` alloc/free ops, cross-class slab recycling, epoch reclamation, `9,830`-slab geometry, exhaustive `65,536` FP16 & `256` OCP FP8 E4M3 checks).
- **Phase 2 (`test_phase2`):** Passed domain transforms, all 7 BDI widths, zero elision, `RAW` fallback, and 8-pass throughput checks (`219.74 GB/s` sparse/const, `56.42 GB/s` `f32` heat, `105.19 GB/s` raw noise, `87.50%` TLB hit).
- **Phase 3 (`test_phase3`):** Passed `16 GiB` virtual alloc and `512 MiB` oversubscribed inside `64 MiB` Zone 2 + `16 MiB` Zone 1 (`0` bit diffs across `80` batches / `376,832` D2H evictions / `262,144` H2D prefetches).

### Primary Runtime Benchmarks (`make bench`, `Zone2=2457.5 MiB, Zone1=128.0 MiB, HostCap=6.0 GiB`)

Every `libvramx` row verified bit-exact hash parity against `Native cudaMalloc` / `UM-Def` / `UM-Pref`. Native `cudaMalloc` (and `UM-Pref`) leads on in-VRAM (`<= 3 GiB`) and incompressible datasets; after decoupling `ensure_zone2_headroom` from `sync_compute()`/`sync_copy()`, `libvramx` outperforms `UM-Pref` across **every tested over-VRAM (`>= 6.0 GiB`) compressible benchmark** (`6.0 GiB` Stencil **`1.90x`**, `12.0 GiB` Stencil **`1.01x`**, `6.0 GiB` Radix **`1.13x`**, `12.0 GiB` Radix **`2.13x`**, and `12.0 GiB` Graph Traversal **`153.25x`**).

| Workload | VirtGiB | Ratio | Zone2 MiB | Host MiB | Native ms | UM-Def ms | UM-Pref ms | libvramx ms | vs UM-Pref |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Incomp. Random Cross** | 2.0 | 1.00x | 2049.5 | 0.0 | 20.4 | 147.3 | 21.2 | 123.9 | 0.17x |
| **Incomp. Random Cross** | 3.0 | 1.00x | 2329.0 | 744.0 | 30.7 | 222.9 | 31.5 | 708.8 | 0.04x |
| **3D Jacobi Stencil** | 2.0 | 2.65x | 771.5 | 0.0 | 30.8 | 117.7 | 31.2 | 260.9 | 0.12x |
| **3D Jacobi Stencil** | 3.0 | 2.66x | 1157.0 | 0.0 | 46.5 | 173.2 | 47.0 | 336.2 | 0.14x |
| **3D Jacobi Stencil** | 6.0 | 2.66x | 2253.2 | 60.0 | OOM/N/A | 911.8 | 1350.4 | 712.3 | **1.90x** |
| **3D Jacobi Stencil** | 12.0 | 2.66x | 2256.2 | 2361.0 | OOM/N/A | 6274.7 | 3565.2 | 3546.0 | **1.01x** |
| **Partitioned Radix Sort** | 2.0 | 1.99x | 1029.0 | 0.0 | 692.3 | 778.3 | 729.5 | 667.1 | **1.09x** |
| **Partitioned Radix Sort** | 3.0 | 1.99x | 1545.8 | 0.0 | 1037.4 | 1171.4 | 1090.8 | 1004.3 | **1.09x** |
| **Partitioned Radix Sort** | 6.0 | 1.99x | 2271.8 | 813.0 | OOM/N/A | 2805.7 | 2591.2 | 2286.2 | **1.13x** |
| **Partitioned Radix Sort** | 12.0 | 2.00x | 2288.2 | 3870.0 | OOM/N/A | 10117.9 | 11732.0 | 5515.6 | **2.13x** |
| **Graph Traversal (2-Ph)** | 2.0 | 2.65x | 386.2 | 0.0 | 1.0 | 1.1 | 2.2 | 47.8 | 0.05x |
| **Graph Traversal (2-Ph)** | 3.0 | 2.65x | 578.8 | 0.0 | 1.6 | 1.6 | 3.4 | 80.2 | 0.04x |
| **Graph Traversal (2-Ph)** | 6.0 | 2.66x | 1157.0 | 0.0 | 3.1 | 3.1 | 6.8 | 227.2 | 0.03x |
| **Graph Traversal (2-Ph)** | 12.0 | 2.66x | 2211.8 | 102.0 | OOM/N/A | 171758.7 | 173827.0 | 1134.3 | **153.25x** |

### Pool-Scale Macro-Tile Data-Path Demo & Equal-Bytes Plain 4-Bit (`make 1t-vram-bench`)

- **Pool-Scale Allocation & Parity:** `3,814,698` macro-slabs (`1,862.65 MiB` payload = `1.0000 x 10^12` logical params @ `0.015625 BPW`; `449` active slabs = `117.7M` logical weights / `224.5 KiB` read per token; `Host = 0.0 B`). `512x512` SRAM GEMV parity `max_abs_err = 9.696e-08`, `BDI_FLOAT_F32` KV cache `2.67x` (`0` diffs), `194`-node CUDA Graph parity `0.000e+00`.
- **Latency-Bound Throughput (`64` Seq Layers):** `Eager M=1` `3.399 ms/step` (`294.2 tok/s`, `2.80 Exec GFLOP/s`), `CUDA Graph M=1` `3.390 ms/step` (`295.0 tok/s`, `2.80 Exec GFLOP/s`), `CUDA Graph M=4` `3.513 ms/step` (`284.6 tok/s`, `10.83 Exec GFLOP/s`, only `+3.6%` overhead because execution is dominated by sequential kernel launch latency rather than compute saturation).

| Equal-Bytes Pool Comparison (~`1,862.6 MiB` VRAM, `0 B` Host) | Pool MiB | Pool Params | Active / Tok | M=1 ms/step | M=4 ms/step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SharedBasisMacroSlab (`64` layers, `449` slabs)** | 1862.65 | 1.0000e12 L | 224.5 KiB | 3.390 | 3.513 |
| **Plain 4-Bit Equal Active Bytes (`2` tiles, `0.50 B/w`)** | 1862.62 | 3.906B Q4 | 256.0 KiB | 0.224 | 0.837 |
| **Plain 4-Bit Equal 64-Layer Topology (`449` tiles)** | 1862.62 | 3.906B Q4 | 56.13 MiB | 40.367 | 145.543 |

| Identical `512x512` Matrix Reconstruction Error | Target | Method | Bytes / Tile | CosSim | RelMSE | GEMV OutErr |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Structured Rank-8 + Heavy Tail** | `SharedBasisMacroSlab` (`0.0156 BPW`) | 512 B | 1.00000 | 0.000000 | 0.000000 |
| **Structured Rank-8 + Heavy Tail** | Plain 4-Bit Equal-Bytes (`32x31`) | 512 B | 0.08051 | 0.993519 | 0.971915 |
| **Structured Rank-8 + Heavy Tail** | Plain 4-Bit Full-Tile (`256x` bytes) | 131,072 B | 0.98122 | 0.038794 | 0.202911 |
| **Dense Gaussian `N(0, 0.02^2)`** | `SharedBasisMacroSlab` (Post-Hoc) | 512 B | 0.05895 | 0.996525 | 0.996868 |
| **Dense Gaussian `N(0, 0.02^2)`** | Plain 4-Bit Equal-Bytes (`32x31`) | 512 B | 0.06593 | 0.995655 | 0.995726 |
| **Dense Gaussian `N(0, 0.02^2)`** | Plain 4-Bit Full-Tile (`256x` bytes) | 131,072 B | 0.97957 | 0.042111 | 0.206055 |

### Converged Calibration, Post-Hoc Comparison & Parity (`tools/calibrate_and_verify.py`)

- **Strict Disjoint Train/Val (`52` train chunks / `6,018` seqs, `13` val chunks / `805` seqs, `256 B` guard bands, `32` train-only calib seqs):**
  - Converged Dense FP32 Baseline (`500` steps): **`Val PPL = 11.303`** (`65,536 KiB` linear weights)
  - Plain 4-Bit Full-Tile (`131,072 B/tile`, `256x` more bytes): `WeightCosSim = 0.95369`, `RelMSE = 0.099073`, **`Val PPL = 11.450`** (`8,192 KiB`)
  - FAT+STE `SharedBasisMacroSlab` (`512 B/tile`, `0.015625 BPW`): `WeightCosSim = 0.75679`, `RelMSE = 0.42740`, **`Val PPL = 15.701`** (`32 KiB`, CUDA Graph `1,374.1 tok/s`, **`PyTorchQuant-vs-CUDA max_abs_err = 1.907e-06`**, `MinLayerCos = 1.000000`)
  - Zero-Retrain Post-Hoc `SharedBasisMacroSlab` (`512 B/tile`): `WeightCosSim = 0.06268`, `RelMSE = 0.997317`, **`Val PPL = 221.115`**
  - Plain 4-Bit Equal-Bytes (`512 B/tile`, `32x31` block): `WeightCosSim = 0.07510`, `RelMSE = 0.994370`, **`Val PPL = 245.133`**
- **Post-Hoc HF `--post-hoc-hf` Verification (Offline No-Network Environment):** Verified end-to-end streaming across all 30 layers of a locally generated `134,515,008`-parameter `SmolLM2-135M`-schema `safetensors` + `tokenizer.json` fixture (`hidden 576->1024, ffn 1536, GQA 9/3`, zero retraining: per-layer `Macro RelMSE = 0.9903–0.9954`, `ActCos = 0.670–0.882`, `.vramx1t` CUDA parity `max_abs_err = 2.623e-06`, `MinLayerCos = 1.000000`, `Zone2 = 5.75 MiB | Host = 0.0 B`). Pretrained HuggingFace model weights are not cached locally in the offline sandbox; pass `--post-hoc-hf /path/to/SmolLM2-135M` (or `Qwen2.5-0.5B`) to measure real pretrained weights directly.

---

## Repository Files

| File | Description |
| :--- | :--- |
| [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) | Finalized v2.0 architecture specification & hardware mapping |
| [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md) | `v3.3-honest-baseline` architecture, equal-bytes framing & decoupled headroom design |
| [Makefile](Makefile) | Auto-detecting `nvcc` / `g++ -DVRAMX_USE_NVRTC` build system |
| [README.md](README.md) | Architecture summary, build guide & verified RTX 2050 benchmark tables |
| [vramx_pte.cuh](vramx_pte.cuh) | 8-byte union `VramxPTE`, burst quantization & warp-private SMEM TLB |
| [slab_alloc.cuh](slab_alloc.cuh) | 256 KiB super-slab Zone 2 allocator (lock-free striped bind) & `DeferredFreeQueue` |
| [bdi_codec.cuh](bdi_codec.cuh) | Order-preserving `U32`/`I32`/`F32` warp BDI compressor & decompressor |
| [page_view.cuh](page_view.cuh) | `vramx::page_view<T>` read, Zone 1 write & `commit_smem_page` helpers |
| [shared_basis_1t.cuh](shared_basis_1t.cuh) | `512x512` `SharedBasisMacroSlab`, FP8 E4M3/FP16 helpers & `plain_int4_gemv_512x512_cta` |
| [vramx_ckpt.hpp](vramx_ckpt.hpp) | 16-byte-aligned `.vramx1t` (v2) macro-tile checkpoint reader/writer |
| [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) | Disjoint PyTorch dense/FAT/4-bit comparison, `--post-hoc-hf` exporter & CUDA verifier |
| [tools/fat_export.py](tools/fat_export.py) | Compatibility wrapper forwarding to `tools/calibrate_and_verify.py` |
| [runtime_kernels.cuh](runtime_kernels.cuh) | Checkout, flush, eviction-pack, prefetch-commit & epoch-reclaim GPU kernels |
| [runtime.hpp](runtime.hpp) | Public C++ host API (`Runtime`, `buffer<T>`, `TileTask`, `TileSpan`) |
| [runtime.cu](runtime.cu) | Host runtime, `HostSlabPool`, decoupled `d_evict_df_queues` headroom reclaim & async DMA |
| [test_phase1.cu](test_phase1.cu) | Phase 1 unit tests (PTE, SMEM TLB, Zone 2 allocator, deferred free, FP16/FP8) |
| [test_phase2.cu](test_phase2.cu) | Phase 2 unit tests & read/compress microbenchmarks |
| [test_phase3.cu](test_phase3.cu) | Phase 3 integration & oversubscribed host-spillover verification tests |
| [bench_suite.cu](bench_suite.cu) | Phase 4 workload benchmarks vs `cudaMalloc`, `UM-Def` & `UM-Pref` |
| [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu) | v3.3 pool-scale 1T data-path demo, equal-bytes Q4 baseline & `.vramx1t` inference engine |
