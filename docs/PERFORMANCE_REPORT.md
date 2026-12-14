# VRAMX-AI 3.0 — Reproducible Performance & Profiling Report

**Verified Code Commit:** `30f9990` (`feature/vramx-ai`, `source_tree_sha256: 83a1168ad7ecb071...`)  
**Hardware / Driver:** NVIDIA GeForce RTX 2050 (`sm_86`, `3,770.6 MiB`), Driver `595.112.07`, CUDA `13.0`, PyTorch `2.12.0+cu130`, Python `3.12.3`  
**Methodology:** Warm-up iteration followed by multiple measured repetitions (`5` steady-state reps in `bench_vramx_ai.py`, `3` in HF eval) reporting `median`, `p95`, and `std`, separating cold-start from steady-state behavior.

## 1. Five-Way AI Training & Inference Benchmarks (`benchmarks/vramx_ai_results.json`)

### AI Training (`10`-Layer MLP, `H=768`, `B=64`, `22.62 MiB` weights, `1` cold + `5` steady reps)

| Configuration | Cold Step0 (ms) | Steady Median (ms) | Steady p95 / std (ms) | Peak VRAM (MiB) | Host Offload (MiB) | Max Param Diff vs Native |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A. Native PyTorch` | — | `6.24` | — | `176.43` | `0.00` | `0.0` |
| `B. Existing libvramx` | — | `13.47` | — | `199.05` | `0.00` | `2.90e-06` |
| `C. libvramx + Adaptive Lossless` | — | **`29.86`** | `54.38` / `9.84` | `199.05` | `45.2` | `4.00e-07` |
| `D. libvramx + AI Quantization` (`int8` act + `fp8` opt) | `41.88` | **`24.87`** | `31.07` / `2.54` | `160.74` | `11.3` (`4.00x`) | `2.28e-02` |
| **`E. Complete VRAMX-AI`** (`lossless_default`) | `33.39` | **`31.10`** | `32.52` / `0.83` | **`156.26`** | `45.2` | **`4.00e-07`** |

Baseline `2.0` -> Latest `3.0` delta: `training::C` (`93.28 -> 29.86 ms`, `-68.0%`), `training::E` (`90.85 -> 31.10 ms`, `-65.8%`).

### Short-Context GQA Decode Probe (`6L`, `6Q/2KV`, `H=384`, `256` prompt + `32` decode, `1` warmup + `5` reps)

| Configuration | FT Med / p95 (ms) | Decode Med (tok/s) | Decode p95 / std | KV Phys / Log (MiB) | Ratio | Peak VRAM (MiB) | Output CosSim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A. Native PyTorch` | `3.09` / `3.13` | `892.1` | `919.3` / `76.8` | `1.688` / `1.688` | `1.00x` | `60.54` | `1.00000` |
| `B. Existing libvramx` | `4.46` / `4.53` | `416.2` | `422.5` / `10.5` | `1.688` / `1.688` | `1.00x` | `60.60` | `1.00000` |
| `C. libvramx + Adaptive Lossless` | `18.08` / `21.38` | **`449.1`** | `461.3` / `20.6` | `1.688` / `1.688` | `1.00x` | `61.73` | `1.00000` |
| `D. libvramx + AI Quantization` (`FP8`) | `31.70` / `33.64` | **`212.5`** | `215.7` / `12.1` | **`0.563`** / `1.688` | **`3.00x`** | `61.34` | `0.999973` |
| `E. Complete VRAMX-AI` (`FP8`) | `27.68` / `38.86` | **`256.3`** | `264.2` / `4.1` | **`0.563`** / `1.688` | **`3.00x`** | `61.34` | `0.999973` |

## 2. Explicit Memory Clarity: Logical KV vs GPU KV vs Total Peak VRAM (`12,288` Tokens)

On the `12,288`-token GQA workload (`batch=4`, `8` layers, `4` KV heads, `head_dim=128`, **`768.0 MiB` logical FP16 KV footprint**):

- **Peak Total PyTorch VRAM vs Native Contiguous PyTorch:** `784.25 MiB` (Native) vs **`176.27 MiB`** (VRAMX-AI) -> **`4.45x` peak VRAM reduction** (`zone1=64.0 MiB`, `zone2=64.0 MiB`, `zone3_host=288.0 MiB`, `zone4_ssd=0.0 MiB`, elapsed `501.9 ms`).
- **GPU-Resident KV Compression Ratio:** `768.00 MiB` logical KV vs `128.00 MiB` GPU-resident KV (`zone1 + zone2`) -> **`6.00x` GPU-resident KV reduction**.
- **Revision-to-Revision Peak VRAM Change (`vramx_ai_2_0_baseline` -> `3.0`):** `182.38 MiB` -> `176.27 MiB` = **`-3.35%`** VRAM delta (`1,004.82 -> 501.90 ms` = **`-50.05%`** elapsed time).

*(Notice we report the `4.45x` reduction against Native Contiguous PyTorch separately from the `-3.35%` VRAMX revision delta, and never conflate `6.00x` logical KV offload with total process VRAM savings.)*

## 3. Extended `8,192`–`12,288` Token KV Scaling & MQA/GQA/MHA Matrix (`study2_kv_scheduler.json`)

| Context / Shape | Mode | Native / VRAMX (ms) | Phys / Log KV (MiB) | SSD Spill (KiB W / R) | KL / Attn CosSim | Gen Token Match |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `8,192` tokens (`6Q/2KV`) | `lossless_ssd` | `176.19` / `588.25` | `15.25` / `16.06` (`1.05x`) | `9,984.2` / `226,101.7` | `0.0` KL (`125.75` PPL) | **`16/16`** |
| `8,192` tokens (`6Q/2KV`) | `fp8_mixed` | `176.19` / `395.30` | `4.38` / `16.06` (**`3.67x`**) | `0.0` / `0.0` *(fit Z3)* | `0.0` KL (`125.75` PPL) | **`16/16`** |
| `12,288` tokens (`6Q/2KV`) | `lossless_ssd` | `370.23` / `1,280.73` | `22.68` / `24.06` (`1.06x`) | `17,591.4` / `468,818.5` | `0.0` KL (`117.95` PPL) | **`16/16`** |
| `12,288` tokens (`6Q/2KV`) | `fp8_mixed` | `370.23` / `1,053.24` | `6.53` / `24.06` (**`3.69x`**) | `1,824.3` / `37,689.7` | `0.0` KL (`117.95` PPL) | **`16/16`** |
| `MQA_b1_hd64` (`8Q/1KV`) | `lossless` / `fp8` | — | `0.125` / `0.078` | `0.0` | `1.00000` / `0.99974` cos | `VERIFIED` |
| `GQA_b4_hd128` (`16Q/4KV`) | `lossless` / `fp8` | — | `4.000` / `2.750` | `0.0` | `1.00000` / `0.99973` cos | `VERIFIED` |
| `MHA_b2_hd64` (`8Q/8KV`) | `lossless` / `fp8` | — | `2.000` / `1.250` | `0.0` | `1.00000` / `0.99975` cos | `VERIFIED` |

## 4. Micro-Profiler & `torch.profiler` Breakdown (`benchmarks/profile_optimized.json`)

- **Pinned Host Roundtrip (`3 MiB` FP32):** `0.9653 ms` vs Pageable `6.0256 ms` (**`6.24x` speedup**; `Z3 -> Z1` `32 MiB` sustained at `6.08 GB/s`).
- **`analyze_tensor()` Cost (`3 MiB`):** `0.1368 ms` (cache hit bypass eliminates overhead on repeated shapes).
- **`torch.profiler` (2 steps, 512-dim MLP):** `self_cpu_total_ms = 208.65 ms`, `self_cuda_total_ms = 76.92 ms`; top CPU ops: `aten::addmm` (`40.86 ms`), `cudaLaunchKernel` (`23.49 ms`, `146` calls), `PagedAdamW.step` (`16.55 ms`).
