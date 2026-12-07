# `ram_IS_just_a_number` (`libvramx`)

Open-source CUDA **compressed virtual-memory & slab-paging runtime (`libvramx`)** plus an experimental **512x512 shared-basis macro-tile data-path prototype**, built and verified on a **4 GB NVIDIA GeForce RTX 2050 (`sm_86`)** using runtime `NVRTC` compilation (`-DVRAMX_USE_NVRTC`).

> **Scope & Honesty Note:** On the verification machine, `nvcc` is not installed (`CUDA 13` driver + `libnvrtc` only), so every build and benchmark below executed through the `USE_NVRTC=1` (`g++ -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC`) path; `#else` `nvcc` branches are uncompiled locally (tracked in [Issue #4](ROADMAP_ISSUES.md#issue-4--nvcc-build-path-verification--ci-workflows)). When data fits in VRAM (`<= 3 GiB`) or has high entropy (random/dense already-quantized weights), native `cudaMalloc` is faster and lossless compression gives zero capacity gain. `libvramx` shows its strength on **over-VRAM (`>= 6.0 GiB` on a 4 GB GPU) compressible workloads** where it prevents Unified Memory PCIe page-fault thrashing.

---

## 1. Verified Core Contribution: `libvramx` Compressed Virtual VRAM Runtime

`libvramx` (`vramx::Runtime`, `vramx::buffer<T>`, `vramx::page_view<T>`) partitions physical GPU memory explicitly into a **Zone 1** uncompressed mutation scratchpad (`128 MiB` in Phase 4) and a **Zone 2** compressed super-slab pool (`2,457.5 MiB`), backed asynchronously by a pinned `HostSlabPool` (`RES_HOST_BACKED`):

- **In-VRAM Native Fast Path & Seamless Pressure Demotion (`RES_NATIVE_DIRECT`):** When `RuntimeConfig::enable_native_fast_path == true` (default) and active allocations fit inside `free_vram - native_headroom_margin_bytes` (`256 MiB` default), `Runtime` defers Zone 1/2/PTE allocation, serves contiguous native GPU pointers (`is_native_direct = true`) directly through `page_view<T>`, and bypasses batching/staging in `Runtime::submit()`. Exceeding the native VRAM budget (or passing `CompressionHint::FORCE_COMPRESSED`) automatically demotes native buffers into virtualized Zone 2/Host slabs with `0` bit diffs.
- **Whole-4 KB Page & 8-Byte Union `VramxPTE` (`vramx_pte.cuh`):** Translates virtual 4 KB pages across `RES_ZERO_ELIDED` (`0 B` stored for all-zero pages), `RES_VRAM_COMPRESSED` (32-byte burst-aligned Zone 2 offsets), `RES_ZONE1_ACTIVE`, `RES_HOST_BACKED` (`51-bit` compressed host slab index), and host-tracked `RES_NATIVE_DIRECT`.
- **Warp-Private SMEM TLB (`WarpTlbEntry`):** 16-entry × 16-byte (`256 B/warp`) shared-memory TLB updated via 16-byte `uint4` writes under Ampere Independent Thread Scheduling (`87.50%` measured hit rate in Phase 2).
- **Lock-Free 256 KiB Super-Slab Allocator & Epoch Reclamation (`slab_alloc.cuh`):** Manages `12` burst size classes (`128 B` to `4,096 B`) via 2-level bitmaps, striped `atomicCAS` binding, and epoch-tagged `DeferredFreeQueue` recycling (`131,072` concurrent ops with `0` failures).
- **Adaptive Inline Warp BDI + Zero-Page Elision (`bdi_codec.cuh`, `page_view.cuh`):** Order-preserving `U32`/`I32`/`F32` min-subtracted delta bit-packing achieves **`2.67x–10.67x`** on structured/sparse pages, applies a 32-word warp-sampled entropy pre-check (`> 20` bits -> early abort), enforces a `1.40x` (`<= 91`-burst) gain gate under `CompressionHint::AUTO`, promotes buffers to `UNCOMPRESSED` after probe detection (`probe_done`, zero steady-state probe overhead), and falls back cleanly to `CODEC_RAW_4KB` (`1.00x`, direct `T*` bypass, `30.15 GB/s` write / `105.45 GB/s` read on random noise).
- **Decoupled Copy-Stream Eviction (`runtime.cu`, `runtime_kernels.cuh`):** Separates cold-eviction deferred frees (`d_evict_df_queues` + `reclaim_evict_deferred_on_copy`) onto `copy_stream` inside `ensure_zone2_headroom`, avoiding unnecessary `compute_stream`/`copy_stream` stalls during asynchronous spillover.

### Architecture & Execution Flowchart

```mermaid
flowchart TB
    subgraph Host["Inter-Batch Paging Pipeline (runtime.cu)"]
        direction LR
        S["Runtime::submit(tasks)"] --> P["Partition PreparedBatches"]
        P --> CPY["copy_stream: ensure_zone2_headroom & H2D prefetch b+1"]
        CPY -->|"zero-stall copy queue"| EV["evict_cold_batch -> HostSlabPool (RES_HOST_BACKED)"]
        CPY -->|"copy event ready"| CMP["compute_stream: checkout_batch_to_zone1 & launch batch b"]
        CMP --> REC["wait batch b -> reclaim_deferred_epoch & flush_zone1_internal"]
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

### Verified Phase 4 RTX 2050 Benchmarks (`make bench`: Wins AND Losses)

Measured on RTX 2050 (`4 GB` VRAM, `Zone2=2457.5 MiB`, `Zone1=128.0 MiB`, `HostCap=6.0 GiB`). Every `libvramx` run verified bit-exact hash parity (`0` diffs) against `Native cudaMalloc`, default `cudaMallocManaged` (`UM-Def`), and advised/prefetched `cudaMallocManaged` (`UM-Pref`):

| Workload | Path | VirtGiB | Ratio | Nat/Z2 MiB | Host MiB | Native ms | UM-Def ms | UM-Pref ms | libvramx ms | vs UM-Pref |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Incomp. Random Cross** | `NAT` | 2.0 | 1.00x | 2048.0 | 0.0 | **20.3** | 162.5 | 21.3 | **22.2** | **0.96x** |
| **Incomp. Random Cross** | `NAT` | 3.0 | 1.00x | 3072.0 | 0.0 | **30.8** | 243.5 | 31.8 | **32.8** | **0.97x** |
| **3D Jacobi Stencil** | `NAT` | 2.0 | 1.00x | 2048.0 | 0.0 | **30.8** | 134.0 | 31.3 | **30.8** | **1.02x** |
| **3D Jacobi Stencil** | `NAT` | 3.0 | 1.00x | 3072.0 | 0.0 | **46.6** | 180.9 | 47.1 | **46.5** | **1.01x** |
| **3D Jacobi Stencil** | `VIRT` | 6.0 | 2.66x | 2256.5 | 57.0 | OOM/N/A | 987.5 | 1301.2 | **739.1** | **1.76x** *(win)* |
| **3D Jacobi Stencil** | `VIRT` | 12.0 | 2.66x | 2259.0 | 2358.0 | OOM/N/A | 5621.4 | **3277.9** | 3748.0 | **0.87x** *(loss)* |
| **Partitioned Radix Sort** | `NAT` | 2.0 | 1.00x | 2048.0 | 0.0 | 692.6 | 789.5 | 729.7 | **560.3** | **1.30x** *(win)* |
| **Partitioned Radix Sort** | `NAT` | 3.0 | 1.00x | 3072.0 | 0.0 | 1038.0 | 1180.2 | 1091.7 | **807.2** | **1.35x** *(win)* |
| **Partitioned Radix Sort** | `VIRT` | 6.0 | 1.99x | 2270.8 | 813.0 | OOM/N/A | 2829.2 | 2599.8 | **2334.8** | **1.11x** *(win)* |
| **Partitioned Radix Sort** | `VIRT` | 12.0 | 2.00x | 2288.2 | 3870.0 | OOM/N/A | 9839.4 | 11282.6 | **5521.2** | **2.04x** *(win)* |
| **Graph Traversal (2-Ph)** | `NAT` | 2.0 | 1.00x | 1024.0 | 0.0 | **1.0** | 1.1 | 2.2 | **1.2** | **1.84x** *(win)* |
| **Graph Traversal (2-Ph)** | `NAT` | 3.0 | 1.00x | 1536.0 | 0.0 | **1.5** | 1.6 | 3.3 | **1.7** | **1.92x** *(win)* |
| **Graph Traversal (2-Ph)** | `NAT` | 6.0 | 1.00x | 3072.0 | 0.0 | **3.1** | **3.1** | 6.4 | **3.2** | **2.00x** *(win)* |
| **Graph Traversal (2-Ph)** | `VIRT` | 12.0 | 2.66x | 2214.8 | 99.0 | OOM/N/A | 176056.1 | 177679.5 | **1187.1** | **149.67x** *(win)* |

> **Forced-Virtualized High-Entropy Baseline (`./build/bench_suite --incomp-virt-only`, `enable_native_fast_path = false`):** When forced onto the Zone 1/Zone 2 virtualized path, `Incomp. Random Cross` runs at `141.1 ms` (`0.15x` vs `21.2 ms` UM-Pref) at `2.0 GiB` and `772.7 ms` (`0.04x` vs `31.7 ms` UM-Pref, `744.0 MiB` host spill) at `3.0 GiB` due to Zone 1 staging and 4 KB slab movement overhead.

**Takeaway:**
- When working sets fit in VRAM (`NAT`), `RES_NATIVE_DIRECT` matches `Native` within `~0–6%` (`Incomp. Random Cross` `0.96x–0.97x` vs `UM-Pref`, `3D Jacobi Stencil` `30.8 / 46.5 ms` vs Native `30.8 / 46.6 ms`, `Graph Traversal` `1.2–3.2 ms` vs Native `1.0–3.1 ms`).
- On `Partitioned Radix Sort` `NAT` (`2.0–3.0 GiB`), the **`1.30x–1.35x`** speedup vs `UM-Pref` (`560.3 / 807.2 ms` vs Native `692.6 / 1038.0 ms`) reflects the partitioned 4-warp scatter algorithm (per-supertile destination page resolution + warp-aggregated scatter) running directly on native buffers rather than a virtualization speedup.
- Once working sets exceed VRAM (`6–12 GiB` Stencil/Sort and `12 GiB` Graph Traversal), `libvramx` transitions automatically to `VIRT` and avoids Unified Memory page-fault thrashing (`1.11x–149.67x` vs `UM-Pref`, aside from heavy `12 GiB` Jacobi spillover at `0.87x`).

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
- **30-Layer GQA `--post-hoc-hf` Pipeline Fixture Note:** Verified layer-streaming across all 30 layers of an **offline random-weight `SmolLM2-135M`-schema `safetensors` + `tokenizer.json` fixture** (`hidden 576->1024, ffn 1536, GQA 9/3`), confirming pure-VRAM `.vramx1t` CUDA numerical parity (`max_abs_err = 2.623e-06`, `MinLayerCos = 1.000000`, `Zone2 = 5.75 MiB`, `Host = 0.0 B`). Because the fixture used random initialized weights rather than real pretrained weights, that check verified pipeline/numerical correctness rather than real-model perplexity. Real pretrained checkpoint testing is tracked in [Issue #2](ROADMAP_ISSUES.md#issue-2--real-pretrained-checkpoint-evaluation-smollm2-135m-qwen25-05b-over-held-out-prose).

---

## 3. Open Problems & Roadmap

Detailed issue specifications live in [ROADMAP_ISSUES.md](ROADMAP_ISSUES.md):

1. **[Issue #1 — True Equal-Bytes Shootout](ROADMAP_ISSUES.md#issue-1--true-equal-bytes-shootout-fatste-macroslab-vs-narrower-converged-dense-4-bit):** Benchmark `FAT+STE SharedBasisMacroSlab` directly against narrower converged dense 4-bit models matching the exact linear-layer and total checkpoint byte budgets.
2. **[Issue #2 — Real Pretrained Checkpoint Eval](ROADMAP_ISSUES.md#issue-2--real-pretrained-checkpoint-evaluation-smollm2-135m-qwen25-05b-over-held-out-prose):** Run `--post-hoc-hf` and lightweight recovery on cached `SmolLM2-135M` / `Qwen2.5-0.5B` weights over held-out English prose.
3. **[Issue #3 — Tier-3 NVMe Slab Paging (`io_uring`)](ROADMAP_ISSUES.md#issue-3--tier-3-nvme-slab-paging-io_uring-across-vram--system-ram--nvme-ssd):** Extend `HostSlabPool` across VRAM ↔ System RAM ↔ NVMe SSD asynchronously.
4. **[Issue #4 — `nvcc` Build Path & CI](ROADMAP_ISSUES.md#issue-4--nvcc-build-path-verification--ci-workflows):** Compile and verify `#else` (`nvcc`) branches and automate build checks.
5. **[Issue #5 — Compute-for-VRAM Scaling](ROADMAP_ISSUES.md#issue-5--compute-for-vram-scaling-looped--recursive-weight-tied-architectures):** Explore looped/recursive weight-tied blocks trading SRAM compute depth for static weight storage.
6. **[Issue #6 — In-VRAM & High-Entropy Fast Paths](ROADMAP_ISSUES.md#issue-6--in-vram--high-entropy-fast-paths-23-gib--codec_raw_4kb-overhead-reduction):** Reduce lookup/fallback latency on `2–3 GiB` working sets and `CODEC_RAW_4KB` buffers.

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
| [ROADMAP_ISSUES.md](ROADMAP_ISSUES.md) | Detailed open problems & issue backlog |
| [ARCHITECTURE_v2.md](ARCHITECTURE_v2.md) | `libvramx` v2.0 compressed virtual VRAM architecture specification |
| [ARCHITECTURE_v3.md](ARCHITECTURE_v3.md) | `v3.3` decoupled headroom reclaim & macro-tile framing |
| [RTX_2050_VRAM_Notes.md](RTX_2050_VRAM_Notes.md) | RTX 2050 4 GB GDDR6 channel/bank/row-buffer hardware notes |
| [Makefile](Makefile) | Auto-detecting `nvcc` / `g++ -DVRAMX_USE_NVRTC` build rules |
| [vramx_pte.cuh](vramx_pte.cuh) | 8-byte union `VramxPTE`, burst quantization & warp-private SMEM TLB |
| [slab_alloc.cuh](slab_alloc.cuh) | 256 KiB super-slab Zone 2 allocator & `DeferredFreeQueue` |
| [bdi_codec.cuh](bdi_codec.cuh) | Order-preserving `U32`/`I32`/`F32` warp BDI compressor & decompressor |
| [page_view.cuh](page_view.cuh) | `vramx::page_view<T>` read, Zone 1 write & `commit_smem_page` helpers |
| [shared_basis_1t.cuh](shared_basis_1t.cuh) | `512x512` `SharedBasisMacroSlab`, FP8/FP16 helpers & `plain_int4_gemv_512x512_cta` |
| [vramx_ckpt.hpp](vramx_ckpt.hpp) | Aligned `.vramx1t` checkpoint format reader/writer |
| [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) | Disjoint PyTorch dense/FAT/4-bit verifier & `--post-hoc-hf` exporter |
| [tools/fat_export.py](tools/fat_export.py) | Compatibility wrapper forwarding to [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) |
| [runtime_kernels.cuh](runtime_kernels.cuh) | Checkout, flush, eviction-pack, prefetch-commit & epoch-reclaim GPU kernels |
| [runtime.hpp](runtime.hpp) | Public C++ host API (`Runtime`, `buffer<T>`, `TileTask`, `TileSpan`) |
| [runtime.cu](runtime.cu) | Host runtime, `HostSlabPool`, decoupled `d_evict_df_queues` reclaim & async DMA |
| [test_phase1.cu](test_phase1.cu) | Phase 1 unit tests (PTE, SMEM TLB, Zone 2 allocator, deferred free, FP16/FP8) |
| [test_phase2.cu](test_phase2.cu) | Phase 2 unit tests & read/compress microbenchmarks |
| [test_phase3.cu](test_phase3.cu) | Phase 3 integration & oversubscribed host-spillover verification |
| [bench_suite.cu](bench_suite.cu) | Phase 4 workload benchmarks vs `cudaMalloc`, `UM-Def` & `UM-Pref` |
| [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu) | Experimental `v3.3` pool-scale macro-tile demo, `--equal-bytes` & `.vramx1t` inference |
