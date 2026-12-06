# Roadmap & Open Problems (`ram_IS_just_a_number`)

This document tracks open research questions and engineering tasks following the verified `v3.3-honest-baseline` release of `libvramx`. Each section is formatted for direct creation as a GitHub Issue.

---

## Issue #1 — True Equal-Bytes Shootout (`FAT+STE MacroSlab` vs. Narrower Converged Dense 4-Bit)

**Labels:** `benchmark`, `quantization`, `good first problem`

### Context
In `v3.3-honest-baseline`, the equal-bytes comparator in [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py) compared `SharedBasisMacroSlab` (`512 B` per `512x512` tile = `0.015625 BPW`) against two extremes:
1. Zeroing ~99.6% of each `512x512` matrix (`32x31` 4-bit sub-block inside `512 B`), which artificially handicaps a 4-bit baseline at fixed width (`D=512`), and
2. `Q4-Full` (`131,072 B/tile`, `256x` larger weight bytes).

A fair equal-bytes baseline requires training **narrower dense 4-bit transformers (`Dense-Q4-EqBytes`)** to convergence on the exact same disjoint train/validation split, matching:
- Exact linear-layer byte budget (`<= macro_linear_bytes`, e.g. `32,768 B`), and
- Exact total `.vramx1t` checkpoint byte budget (`<= macro_total_ckpt_bytes` including the `128 KiB` dictionary, embeddings, LM head, and norms).

### Acceptance Criteria
- Add arbitrary-width symmetric per-row 4-bit CUDA Graph decode benchmarking (`Q, K, V, O, SwiGLU`) in [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu) to measure native `tok/s` for narrower dense 4-bit models directly on GPU.
- Train narrower dense 4-bit models (PTQ + QAT) to convergence on the identical disjoint split in [tools/calibrate_and_verify.py](tools/calibrate_and_verify.py).
- Report `Linear Bytes`, `Total Ckpt Bytes`, `Val PPL`, `Macro Delta PPL`, and `CUDA Graph tok/s` side by side without smoothing over unfavorable results.

---

## Issue #2 — Real Pretrained Checkpoint Evaluation (`SmolLM2-135M`, `Qwen2.5-0.5B`) Over Held-Out Prose

**Labels:** `evaluation`, `quantization`, `research`

### Context
The `--post-hoc-hf` validation in `v3.3-honest-baseline` was executed offline against a synthetic random-weight `SmolLM2-135M`-schema `safetensors` + `tokenizer.json` fixture, which verified numerical runtime parity (`max_abs_err = 2.623e-06`, `MinLayerCos = 1.000000`) and 4 GB streaming execution, **not** pretrained language modeling perplexity.

### Acceptance Criteria
- Run `--post-hoc-hf` against real cached pretrained weights (`HuggingFaceTB/SmolLM2-135M`, `Qwen/Qwen2.5-0.5B`) on clean held-out natural-language prose (no source-code overlap).
- Measure real pretrained `Dense FP32` vs. `Per-Row Q4-Full` vs. `Zero-Retrain MacroSlab (0.0156 BPW)` perplexity, per-layer `CosSim` / `RelMSE`, and activation cosine similarity.
- Evaluate whether lightweight layer-wise calibration recovery (optimizing only serialized `lambda`, FP8 `h/g` channel scales, sparse outlier values, and dictionary STE on frozen backbones) meaningfully recovers pretrained perplexity at `0.015625 BPW`, and publish raw perplexity outcomes even if recovery still collapses.

---

## Issue #3 — Tier-3 NVMe Slab Paging (`io_uring`) Across VRAM ↔ System RAM ↔ NVMe SSD

**Labels:** `systems`, `runtime`, `enhancement`

### Context
Currently, `vramx::Runtime` (`runtime.cu`, `runtime.hpp`) implements 3 storage tiers:
1. Active uncompressed scratchpad frames (`Zone 1`, `RES_ZONE1_ACTIVE`),
2. Compressed `256 KiB` super-slabs in GDDR6 (`Zone 2`, `RES_VRAM_COMPRESSED`), and
3. Compressed pinned System RAM (`HostSlabPool`, `RES_HOST_BACKED`), capped by available host RAM (`host_pool_bytes`).

When compressed working sets exceed `Zone 2 + HostSlabPool`, allocations fail instead of streaming out to fast PCIe NVMe storage.

### Acceptance Criteria
- Extend the `VramxPTE` / `HostSlabPool` metadata and `Runtime` eviction path in [runtime.cu](runtime.cu) to support asynchronous `io_uring` slab spillover between pinned System RAM staging slots and an NVMe swap file/block device.
- Preserve TDR/watchdog-safe asynchronous prefetching: GPU compute kernels must never stall or spin-wait on host/NVMe I/O.
- Benchmark `24–64 GiB` compressible workloads against OS `mmap` / `cudaMallocManaged` + CPU swap.

---

## Issue #4 — `nvcc` Build Path Verification & CI Workflows

**Labels:** `build`, `ci`, `help wanted`

### Context
On the development/test machine (`NVIDIA GeForce RTX 2050`, `sm_86`), `nvcc` was not installed, so [Makefile](Makefile) compiled all binaries and tests exclusively via the `USE_NVRTC=1` path (`g++ -O2 -std=c++17 -Wall -Wextra -DVRAMX_USE_NVRTC`, compiling device `.cu` sources dynamically via `libnvrtc` + `cuModuleLoadDataEx`). The `#else` (`nvcc`) branches across [test_phase1.cu](test_phase1.cu), [test_phase2.cu](test_phase2.cu), [test_phase3.cu](test_phase3.cu), [bench_suite.cu](bench_suite.cu), [pure_vram_1t_engine.cu](pure_vram_1t_engine.cu), and [runtime.cu](runtime.cu) have **not** been compiled locally.

### Acceptance Criteria
- Compile and test `make USE_NVRTC=0 test bench 1t-vram-bench` with a standard CUDA Toolkit (`nvcc` 12.x / 13.x) across `sm_80` / `sm_86` / `sm_89`.
- Fix any `#else` (`nvcc` kernel-launch or host-header) compilation warnings or ABI discrepancies vs. the `NVRTC` path.
- Add GitHub Actions build checks (syntax/compile checks with `--dry-run` or self-hosted GPU runner support).

---

## Issue #5 — Compute-for-VRAM Scaling (Looped & Recursive Weight-Tied Architectures)

**Labels:** `research`, `architecture`, `open problem`

### Context
Extreme static factorization (`0.015625 BPW` via fixed rank-8 binary outer products + 48 outliers) sacrifices weight representational capacity to minimize VRAM footprint. Conversely, recursive / looped transformers (universal transformers, depth-recurrent blocks, shared expert basis with non-linear MLP adapters) trade extra **on-chip SRAM / tensor-core FLOPs** for fewer distinct static weight slabs.

### Acceptance Criteria
- Prototype a looped / layer-shared block variant inside `pure_vram_1t_engine` and `tools/calibrate_and_verify.py` where higher-bitwidth (`2–4 BPW`) compact weights fit entirely inside Zone 2 VRAM while reusing blocks across virtual depth.
- Measure perplexity vs. active VRAM bytes vs. CUDA Graph `tok/s` against non-looped equal-bytes dense 4-bit baselines.

---

## Issue #6 — In-VRAM & High-Entropy Fast Paths (`2–3 GiB` & `CODEC_RAW_4KB` Overhead Reduction)

**Labels:** `performance`, `optimization`, `systems`

### Context
In Phase 4 benchmarks ([bench_suite.cu](bench_suite.cu)) on the RTX 2050, `libvramx` underperforms native `cudaMalloc` and `UM-Pref` whenever the working set fits inside physical 4 GB VRAM (`<= 3 GiB`) or is incompressible (`1.00x` entropy, `0.04x–0.17x` relative speedup on `2–3 GiB` Random Crossover and `0.03x–0.14x` on `2–6 GiB` in-VRAM Graph Traversal / Jacobi Stencil). Overhead comes from warp-level TLB lookups, BDI scan-and-abort before `CODEC_RAW_4KB` fallback, and explicit Zone 1 checkouts.

### Acceptance Criteria
- Profile `vramx::page_view<T>`, `checkout_write_pages`, and `bdi_compress_page` under Nsight Compute (`ncu`) to isolate per-page latency contributors on `2–3 GiB` working sets.
- Add fast bypass paths when buffers are hinted read-only / uncompressed (`CODEC_RAW_4KB` direct contiguous mapping without per-page BDI entropy checks) or entirely resident in physical VRAM.
- Re-benchmark `2.0–3.0 GiB` Stencil, Graph Traversal, and Incompressible Random Crossover to narrow the gap against native `cudaMalloc`.
