# `ram_IS_just_a_number` (`libvramx`)

Open-source CUDA **compressed virtual-memory & slab-paging runtime (`libvramx`)** plus an experimental **512x512 shared-basis macro-tile data-path prototype**, built and verified on a **4 GB NVIDIA GeForce RTX 2050 (`sm_86`)** using runtime `NVRTC` compilation (`-DVRAMX_USE_NVRTC`).

> **Scope & Honesty Note:** On the verification machine, `nvcc` is not installed (`CUDA 13` driver + `libnvrtc` only), so every build and benchmark below executed through the `USE_NVRTC=1` (`g++ -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC`) path; `#else` `nvcc` branches are checked statically and configured in [.github/workflows/build.yml](.github/workflows/build.yml) across `sm_80`/`sm_86`/`sm_89`, where `USE_NVRTC=0` compilation awaits a GitHub Actions runner ([Issue #4](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/4)). When data fits in VRAM (`<= 3 GiB`) or has high entropy (random/dense already-quantized weights), native `cudaMalloc` is faster and lossless compression gives zero capacity gain. `libvramx` shows its strength on **over-VRAM (`>= 6.0 GiB` on a 4 GB GPU) compressible workloads** where it prevents Unified Memory PCIe page-fault thrashing.

---

## 1. Verified Core Contribution: `libvramx` Compressed Virtual VRAM Runtime

`libvramx` (`vramx::Runtime`, `vramx::buffer<T>`, `vramx::page_view<T>`) dynamically discovers GPU topology via `DeviceCapabilities` (`cuDeviceGetAttribute`) at `Runtime::init()` (`compute_auto_config`) and partitions physical GPU memory explicitly into a **Zone 1** uncompressed mutation scratchpad (`147.1 MiB` resolved on RTX 2050) and a **Zone 2** compressed super-slab pool (`2,572.0 MiB` = `10,288` slabs resolved on RTX 2050), backed asynchronously by a pinned `HostSlabPool` (`RES_HOST_BACKED`):

- **In-VRAM Native Fast Path & Seamless Pressure Demotion (`RES_NATIVE_DIRECT`):** When `RuntimeConfig::enable_native_fast_path == true` (default) and active allocations fit inside `free_vram - native_headroom_margin_bytes` (`256 MiB` default), `Runtime` defers Zone 1/2/PTE allocation, serves contiguous native GPU pointers (`is_native_direct = true`) directly through `page_view<T>`, and bypasses batching/staging in `Runtime::submit()`. Exceeding the native VRAM budget (or passing `CompressionHint::FORCE_COMPRESSED`) automatically demotes native buffers into virtualized Zone 2/Host slabs with `0` bit diffs.
- **Whole-4 KB Page & 8-Byte Union `VramxPTE` (`vramx_pte.cuh`):** Translates virtual 4 KB pages across `RES_ZERO_ELIDED` (`0 B` stored for all-zero pages), `RES_VRAM_COMPRESSED` (32-byte burst-aligned Zone 2 offsets), `RES_ZONE1_ACTIVE`, `RES_HOST_BACKED` (`51-bit` compressed host slab index), and host-tracked `RES_NATIVE_DIRECT`.
- **Warp-Private SMEM TLB (`WarpTlbEntry`):** 16-entry × 16-byte (`256 B/warp`) shared-memory TLB updated via 16-byte `uint4` writes under Ampere Independent Thread Scheduling (`87.50%` measured hit rate in Phase 2).
- **Lock-Free 256 KiB Super-Slab Allocator & Epoch Reclamation (`slab_alloc.cuh`):** Manages `12` burst size classes (`128 B` to `4,096 B`) via 2-level bitmaps, striped `atomicCAS` binding, and epoch-tagged `DeferredFreeQueue` recycling (`131,072` concurrent ops with `0` failures).
- **Adaptive Inline Warp BDI + Zero-Page Elision (`bdi_codec.cuh`, `page_view.cuh`):** Order-preserving `U32`/`I32`/`F32` min-subtracted delta bit-packing achieves **`2.67x–10.67x`** on structured/sparse pages, applies a 32-word warp-sampled entropy pre-check (`> 20` bits -> early abort), enforces a `1.40x` (`<= 91`-burst) gain gate under `CompressionHint::AUTO`, promotes buffers to `UNCOMPRESSED` after probe detection (`probe_done`, zero steady-state probe overhead), and falls back cleanly to `CODEC_RAW_4KB` (`1.00x`, direct `T*` bypass, `30.15 GB/s` write / `105.45 GB/s` read on random noise).
- **Decoupled Eviction, Clock-Pro & Triple-Buffered Coalesced PCIe Staging (`runtime.cu`, `runtime_kernels.cuh`):**
  - **64 KB / 256 KB Contiguous Extent Batching (`ExtentHint`):** Preserves the 4 KB `VramxPTE` & 256 KiB super-slab ABI while coalescing sequential contiguous spans (`EXTENT_64KB` >= 64 MiB, `EXTENT_256KB` >= 256 MiB under `AUTO`, explicit `ExtentHint::PAGE_4KB` for sparse graph traversal) via `vramx_checkout_extents_to_zone1_kernel` and `vramx_flush_extents_to_zone2_kernel`.
  - **Clock-Pro + Cost-Weighted Host Eviction:** Tracks batch recency, saturating 8-bit frequency, dirty flush count, compressed burst size, and a bounded `ghost_ring` (`clockpro_hot_promotions` on ghost re-faults) while protecting active 3-batch pipeline windows (`pinned_window > 0`).
  - **Triple-Buffered Async Streams (`h2d_stream` + `d2h_stream` + `compute_stream`, `2` Async Copy Engines):** Overlaps `prefetch_h2d(b+2) || compute(b) || evict_d2h(b-1)` using 8 MiB/slot coalesced staging rings and per-slot `d_evict_df_queues`.
- **Hardening, Multi-GPU Auto-Sizing & Transactional PTE Rollback (`v3.6-hardening`):**
  - **Hardware-Aware Auto-Configuration (`DeviceCapabilities`):** Queries `sm_major`/`sm_minor`, `total_vram_bytes`/`free_vram_bytes`, `sm_count`, `async_engine_count`, and per-block/opt-in shared memory via `cuDeviceGetAttribute` + `cuMemGetInfo`, computing `Zone 2`, `Zone 1`, PTE table, and `HostSlabPool` budgets without hardcoded RTX 2050 constants (verified across simulated `8 GB`, `24 GB`, and `80 GB` profiles), plus opt-in `set_kernel_max_dynamic_smem`.
  - **Transactional PTE State Machine & Rollback:** Guards active Zone 2->Host evictions with `RES_EVICTING`, exposes non-throwing `VramxStatus` APIs (`try_submit`, `try_flush_zone1`, `try_evict_cold_vram_to_host`), rolls back staged PTE transitions (`rollback_pte_state`) cleanly on Zone 2 OOM, Host OOM, or DMA failure (`544` fault-injection rollbacks recovered with `0` bit diffs), and adds GitHub Actions CI in [.github/workflows/build.yml](.github/workflows/build.yml).

### Architecture & Execution Flowchart

```mermaid
flowchart TB
    subgraph Host["Triple-Buffered Paging & Clock-Pro Pipeline (runtime.cu)"]
        direction LR
        S["Runtime::submit(tasks)"] --> P["Coalesce ExtentSpans & Partition Batches"]
        P --> H2D["h2d_stream: coalesced 8 MiB prefetch b+2 (host -> Zone 2)"]
        P --> CMP["compute_stream: checkout extents -> Zone 1 & launch batch b"]
        P --> D2H["d2h_stream: Clock-Pro cold eviction -> HostSlabPool + reclaim"]
        H2D -->|"h2d_done[cur]"| CMP
        CMP -->|"compute_done[prev]"| D2H
    end

    subgraph Dev["Device Warp Read Path (page_view::acquire_read)"]
        direction TB
        TLB["warp_tlb_lookup: 16-entry WarpTlbEntry SMEM TLB"] -->|"hit / uint4 miss fill"| PTE["Check VramxPTE::residency()"]
        PTE -->|"RES_ZONE1_ACTIVE"| Z1["Direct global ptr: zone1_ptr"]
        PTE -->|"RES_ZERO_ELIDED"| Z0["warp_zero_4kb_smem (0 B Zone 2)"]
        PTE -->|"RES_VRAM_COMPRESSED"| COD["Check VramxPTE::codec()"]
        COD -->|"CODEC_RAW_4KB"| RAW["Direct global ptr: zone2_ptr"]
        COD -->|"CODEC_BDI_PACKED"| BDI["decompress_bdi_page -> 4 KB SMEM scratch"]
        PTE -->|"RES_HOST_BACKED"| ERR["Error ok=false (must prefetch first)"]
    end

    CMP --> TLB
```

### Verified Phase 4 RTX 2050 Benchmarks (`make bench`: `v3.6-hardening`)

Measured on RTX 2050 (`sm_86`, `3678.4/3770.6 MiB` free/total VRAM, `2` async copy engines, `DeviceCapabilities`-resolved `Zone2=2572.0 MiB` (`10,288` slabs), `Zone1=147.1 MiB` (`37,666` frames), `PTE=64.0 MiB`, `HostCap=6.0 GiB`). Every `libvramx` run verified bit-exact hash parity (`0` diffs) against `Native cudaMalloc`, default `cudaMallocManaged` (`UM-Def`), and advised/prefetched `cudaMallocManaged` (`UM-Pref`):

| Workload | Path | VirtGiB | Ratio | Nat/Z2 MiB | Host MiB | Native ms | UM-Def ms | UM-Pref ms | libvramx ms | vs UM-Pref |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Incomp. Random Cross** | `NAT` | 2.0 | 1.00x | 2048.0 | 0.0 | **20.4** | 151.1 | 21.1 | **21.9** | **0.97x** |
| **Incomp. Random Cross** | `NAT` | 3.0 | 1.00x | 3072.0 | 0.0 | **30.7** | 222.3 | 31.6 | **32.7** | **0.97x** |
| **3D Jacobi Stencil** | `NAT` | 2.0 | 1.00x | 2048.0 | 0.0 | **30.8** | 118.2 | 31.2 | **30.8** | **1.01x** |
| **3D Jacobi Stencil** | `NAT` | 3.0 | 1.00x | 3072.0 | 0.0 | **46.5** | 171.4 | 46.9 | **46.6** | **1.01x** |
| **3D Jacobi Stencil** | `VIRT` | 6.0 | 2.65x | 2293.2 | 21.0 | OOM/N/A | 966.1 | 1308.0 | **595.0** | **2.20x** *(win)* |
| **3D Jacobi Stencil** | `VIRT` | 12.0 | 2.62x | 2250.2 | 2443.8 | OOM/N/A | 5625.5 | 3284.3 | **3281.0** | **1.00x** *(parity)* |
| **Partitioned Radix Sort** | `NAT` | 2.0 | 1.00x | 2048.0 | 0.0 | 692.7 | 779.7 | 725.9 | **556.7** | **1.30x** *(win)* |
| **Partitioned Radix Sort** | `NAT` | 3.0 | 1.00x | 3072.0 | 0.0 | 1037.7 | 1175.0 | 1090.1 | **813.0** | **1.34x** *(win)* |
| **Partitioned Radix Sort** | `VIRT` | 6.0 | 1.88x | 2265.8 | 1004.2 | OOM/N/A | 2819.3 | 2591.6 | **2114.2** | **1.23x** *(win)* |
| **Partitioned Radix Sort** | `VIRT` | 12.0 | 1.94x | 2263.2 | 4085.6 | OOM/N/A | 9785.3 | 11259.3 | **4850.6** | **2.32x** *(win)* |
| **Graph Traversal (2-Ph)** | `NAT` | 2.0 | 1.00x | 1024.0 | 0.0 | **1.0** | **1.0** | 2.1 | **1.2** | **1.80x** *(win)* |
| **Graph Traversal (2-Ph)** | `NAT` | 3.0 | 1.00x | 1536.0 | 0.0 | **1.5** | 1.6 | 3.2 | **1.7** | **1.90x** *(win)* |
| **Graph Traversal (2-Ph)** | `NAT` | 6.0 | 1.00x | 3072.0 | 0.0 | **3.1** | **3.1** | 6.6 | **3.2** | **2.04x** *(win)* |
| **Graph Traversal (2-Ph)** | `VIRT` | 12.0 | 2.65x | 2248.2 | 72.0 | OOM/N/A | 173169.9 | 175330.0 | **749.8** | **233.83x** *(win)* |

> **Coalesced PCIe & Telemetry (`v3.6-hardening`):** Across `12.0 GiB` over-VRAM sweeps, coalesced DMA averaged **`2975.4–3794.1 KB/op`** (`1.75–1.81 GB/s` sustained bidirectional PCIe throughput). Unit stress tests verify live `DeviceCapabilities` auto-config alongside simulated `8G`/`24G`/`80G` profiles (`Test 5a`), `544` injected Zone 2 OOM / Host OOM / DMA fault rollbacks (`Test 5bc`), and tight `48 MiB` Zone 2 + `8 MiB` Zone 1 contention (`Test 5d`) with `0` PTE conflicts and `0` bit diffs.

**Takeaway:**
- When working sets fit in VRAM (`NAT`), `RES_NATIVE_DIRECT` matches `Native` within `~0–7%` (`Incomp. Random Cross` `21.9 / 32.7 ms` vs `20.4 / 30.7 ms` Native, `3D Jacobi Stencil` `30.8 / 46.6 ms` vs `30.8 / 46.5 ms` Native, `Graph Traversal` `1.2–3.2 ms` vs `1.0–3.1 ms` Native).
- On `Partitioned Radix Sort` `NAT` (`2.0–3.0 GiB`), the **`1.30x–1.34x`** speedup vs `UM-Pref` (`556.7 / 813.0 ms` vs Native `692.7 / 1037.7 ms`) reflects the partitioned 4-warp scatter algorithm running directly on native buffers rather than a virtualization speedup.
- Above VRAM (`6–12 GiB`), `DeviceCapabilities` auto-sizing + extent batching + Clock-Pro + triple-buffered PCIe reach **`1.00x` (`12 GiB` Jacobi)** to **`233.83x` (`12 GiB` Graph Traversal: `749.8 ms` vs `175,330.0 ms` `UM-Pref`)** while holding `0` bit diffs under transactional fault injection.

---

## 2. Experimental Research Track: `v3.3` `512x512` Shared-Basis Macro-Tile Engine

> **Experimental Status (`pure_vram_1t_engine.cu`):** The `1T` component is strictly a **pool-scale data-path & CUDA Graph throughput demo**—**NOT** a trained 1-trillion-parameter reasoning model. Do not interpret logical indexable slots as equivalent to 1T pretrained dense knowledge.

### Information Budget & Execution Profile
- **Physical Footprint vs. Logical Address Space:** Allocates `3,814,698` `SharedBasisMacroSlab` entries × `512 B` = **`1,862.65 MiB` (`~15.6 Gbit`)** in Zone 2 (`host_pool_bytes = 0 B`, `zone1_frames = 0`). That raw bit budget equals a **`~3.9B` 4-bit model**, indexed via shared `128 KiB` 512-bit binary dictionaries ($B_U, B_V$), rank `<= 8` factors, FP8 E4M3 block-of-16 channel scales, and `48` sparse FP16 outliers (`0.015625 BPW` across `262,144` weights/slab = `1.0000 x 10^12` logical entries).
- **Per-Token Execution & Latency Regime (`64` sequential layers):** Each decode step evaluates `449` active slabs (`117.7M` logical weights / `224.5 KiB` read) across `194` CUDA Graph nodes at **`~2.8 Exec GFLOP/s` (`M=1`, `3.39 ms/step`)** and **`~10.8 Exec GFLOP/s` (`M=4`, `3.51 ms/step`)**—dominated by sequential small-GEMV kernel launch latency rather than compute saturation.
- **Equal-Bytes Matrix Microbenchmark (`--equal-bytes`):** On synthetic rank-8 + heavy-tail matrices, `SharedBasisMacroSlab` (`512 B/tile`) reconstructs cleanly (`CosSim = 1.00000`, `RelMSE = 0.000000`), whereas on unstructured Gaussian matrices `N(0, 0.02^2)` without training both `MacroSlab` (`CosSim = 0.05895`, `RelMSE = 0.996525`) and `512 B` 4-bit sub-blocks (`CosSim = 0.06593`) collapse; full-tile 4-bit (`131,072 B/tile`, `256x` more bytes) preserves Gaussian weights (`CosSim = 0.97957`, `RelMSE = 0.042111`).

### Calibration & Post-Hoc Decomposition Reality (`tools/calibrate_and_verify.py`)

Evaluated on a strict non-overlapping train/validation corpus split (`2,048 B` shards, `256 B` guard bands, zero 64-byte substring overlap, train-only Hessians):
- **Small-Scale Calibrated Run (`4`-layer, `D=512`, `E=4`, `K=2`, `500` dense steps + `200` FAT steps):**
  - Converged Dense FP32 baseline: **`Val PPL = 10.410`**
  - Plain 4-Bit Full-Tile (`131,072 B/tile`, `256x` bytes): **`Val PPL = 10.485`** (`CosSim = 0.95461`)
  - `FAT+STE SharedBasisMacroSlab` (`512 B/tile`, `0.015625 BPW`): **`Val PPL = 15.438`** (`WeightCosSim = 0.77142`, CUDA Graph `1,367.8 tok/s`, parity `max_abs_err = 1.907e-06`)
  - Zero-Retrain Post-Hoc `SharedBasisMacroSlab` (`512 B/tile`): **`Val PPL = 514.232`** (`WeightCosSim = 0.06172`, `RelMSE = 0.997579`) — collapses without calibration/training.
  - Plain 4-Bit Equal-Bytes (`512 B/tile`, `32x31` block): **`Val PPL = 262.075`** (`WeightCosSim = 0.07515`, `RelMSE = 0.994362`)
- **30-Layer GQA `--post-hoc-hf` Pipeline Fixture Note:** Verified layer-streaming across all 30 layers of an **offline random-weight `SmolLM2-135M`-schema `safetensors` + `tokenizer.json` fixture** (`hidden 576->1024, ffn 1536, GQA 9/3`), confirming pure-VRAM `.vramx1t` CUDA numerical parity (`max_abs_err = 2.623e-06`, `MinLayerCos = 1.000000`, `Zone2 = 5.75 MiB`, `Host = 0.0 B`). Because the fixture used random initialized weights rather than real pretrained weights, that check verified pipeline/numerical correctness rather than real-model perplexity. Real pretrained checkpoint testing is tracked in [Issue #2](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/2).

---

## 3. Open Problems & Roadmap

1. **[Issue #1 — True Equal-Bytes Shootout](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/1):** Benchmark `FAT+STE SharedBasisMacroSlab` directly against narrower converged dense 4-bit models matching the exact linear-layer and total checkpoint byte budgets.
2. **[Issue #2 — Real Pretrained Checkpoint Eval](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/2):** Run `--post-hoc-hf` and lightweight recovery on cached `SmolLM2-135M` / `Qwen2.5-0.5B` weights over held-out English prose.
3. **[Issue #3 — Tier-3 NVMe Slab Paging (`io_uring`)](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/3):** Extend `HostSlabPool` across VRAM ↔ System RAM ↔ NVMe SSD asynchronously.
4. **[Issue #4 — `nvcc` Build Path & CI](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/4):** Compile and verify `#else` (`nvcc`) branches and automate build checks.
5. **[Issue #5 — Compute-for-VRAM Scaling](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/5):** Explore looped/recursive weight-tied blocks trading SRAM compute depth for static weight storage.
6. **[Issue #6 — In-VRAM & High-Entropy Fast Paths](https://github.com/shirkirtia-art/ram_IS_just_a_number/issues/6):** Reduce lookup/fallback latency on `2–3 GiB` working sets and `CODEC_RAW_4KB` buffers.

---

## 4. Build & Run

```bash
# Inspect detected toolchain and binary output directory (./build by default, or /tmp/vramx if source is read-only)
make info

# Build and run Phase 1, 2, and 3 unit & oversubscribed spillover tests
make clean && make test

# Run Phase 4 RTX 2050 benchmarks (2.0 GiB - 12.0 GiB vs Native / UM-Def / UM-Pref)
make bench

# Run forced-virtualized incompressible random check (disables RES_NATIVE_DIRECT fast path)
./build/bench_suite --incomp-virt-only

# Run experimental pool-scale 512x512 macro-tile data-path & --equal-bytes comparison
make 1t-vram-bench

# Run equal-bytes comparison standalone
./build/pure_vram_1t_engine --equal-bytes

# Run disjoint Dense vs Post-Hoc vs FAT+STE calibration & C++/CUDA parity check
python3 tools/calibrate_and_verify.py --dense-steps 500 --fat-steps 200

# Run post-hoc HF streaming check on a local safetensors directory
python3 tools/calibrate_and_verify.py --post-hoc-hf /path/to/SmolLM2-135M --out ./build/hf_posthoc.vramx1t
```

---

## 5. Repository Structure

| File | Description |
| :--- | :--- |
| [LICENSE](LICENSE) | MIT License |
| [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) | `libvramx` v2.0 compressed virtual VRAM architecture specification |
| [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md) | `v3.3` decoupled headroom reclaim & macro-tile framing |
| [RTX_2050_VRAM_Notes.md](RTX_2050_VRAM_Notes.md) | RTX 2050 4 GB GDDR6 channel/bank/row-buffer hardware notes |
| [Makefile](Makefile) | Auto-detecting `nvcc` (`USE_NVRTC=0`) / `g++ -DVRAMX_USE_NVRTC` (`USE_NVRTC=1`) build rules |
| [.github/workflows/build.yml](.github/workflows/build.yml) | GitHub Actions matrix for `USE_NVRTC=1` and `USE_NVRTC=0` (`sm_80`/`sm_86`/`sm_89`); awaits runner |
| [vramx_pte.cuh](vramx_pte.cuh) | 8-byte union `VramxPTE`, burst quantization & warp-private SMEM TLB |
| [slab_alloc.cuh](slab_alloc.cuh) | 256 KiB super-slab Zone 2 allocator & `DeferredFreeQueue` |
| [bdi_codec.cuh](bdi_codec.cuh) | Order-preserving `U32`/`I32`/`F32` warp BDI compressor & decompressor |
| [page_view.cuh](page_view.cuh) | `vramx::page_view<T>` read, Zone 1 write & `commit_smem_page` helpers |
| [shared_basis_1t.cuh](shared_basis_1t.cuh) | `512x512` `SharedBasisMacroSlab`, FP8/FP16 helpers & `plain_int4_gemv_512x512_cta` |
| [vramx_ckpt.hpp](vramx_ckpt.hpp) | Aligned `.vramx1t` checkpoint format reader/writer |
| [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) | Disjoint PyTorch dense/FAT/4-bit verifier & `--post-hoc-hf` exporter |
| [tools/fat_export.py](tools/fat_export.py) | Compatibility wrapper forwarding to [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) |
| [runtime_kernels.cuh](runtime_kernels.cuh) | Checkout, flush, eviction-pack, prefetch-commit & epoch-reclaim GPU kernels |
| [runtime.hpp](runtime.hpp) | Public C++ host API (`Runtime`, `DeviceCapabilities`, `VramxStatus`, `buffer<T>`, `TileTask`) |
| [runtime.cu](runtime.cu) | Host runtime, `DeviceCapabilities` auto-config, transactional PTE rollback & async DMA |
| [test_phase1.cu](test_phase1.cu) | Phase 1 unit tests (PTE, SMEM TLB, Zone 2 allocator, deferred free, FP16/FP8) |
| [test_phase2.cu](test_phase2.cu) | Phase 2 unit tests & read/compress microbenchmarks |
| [test_phase3.cu](test_phase3.cu) | Phase 3 integration, Clock-Pro, multi-GPU auto-config & fault-injection stress tests |
| [bench_suite.cu](bench_suite.cu) | Phase 4 workload benchmarks vs `cudaMalloc`, `UM-Def` & `UM-Pref` |
| [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu) | Experimental `v3.3` pool-scale macro-tile demo, `--equal-bytes` & `.vramx1t` inference |
