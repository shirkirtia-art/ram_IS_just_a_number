# VRAMX-AI Empirical Benchmarks & Methodology

All numbers below were measured directly on **NVIDIA GeForce RTX 2050** (`sm_86`, `3,770.6 MiB` total VRAM), PyTorch `2.12.0+cu130`, CUDA 13.0 NVRTC (`USE_NVRTC=1`) using `benchmarks/bench_vramx_ai.py`, `tools/eval_learned_compression.py`, `tools/verify_pytorch_vramx.py`, and `make test`. No numbers are projected or fabricated.

## 1. Adaptive Compression Codecs (`benchmarks/vramx_ai_results.json`)

| Dataset | Codec Selected | Orig MiB | Comp MiB | Ratio | Enc (GB/s) | Dec (GB/s) | RMSE | Cosine Sim |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero_act_fp16` | `ZERO_PAGE` | 8.00 | 0.00 | 8,388,608.00x | 5.858 | 14.362 | 0.0 | 0.000000 |
| `seq_int32` | `ZSTD` | 16.00 | 0.01 | 2,924.90x | 0.934 | 1.057 | 0.0 | 1.000000 |
| `sparse90_grad` | `ZSTD` | 16.00 | 3.67 | 4.36x | 0.237 | 0.539 | 0.0 | 1.000000 |
| `weight_fp16` (strict lossless) | `RAW` | 8.00 | 8.00 | 1.00x | 1.297 | 1.830 | 0.0 | 1.000000 |
| `weight_fp16_fp8` (opt-in) | `FP8_QUANT` | 8.00 | 4.25 | 1.88x | 1.406 | 2.215 | 0.000501 | 0.999686 |
| `weight_fp16_int8` (opt-in) | `INT8_QUANT` | 8.00 | 4.25 | 1.88x | 1.328 | 2.142 | 0.000119 | 0.999982 |
| `weight_fp16_nf4` (opt-in) | `NF4_QUANT` | 8.00 | 2.12 | 3.76x | 0.311 | 1.718 | 0.001840 | 0.995768 |
| `random_u8` | `RAW` | 4.00 | 4.00 | 1.00x | 1.398 | 2.181 | 0.0 | 1.000000 |
| `seq_int32` (`libvramx` GPU BDI) | `CUDA_BDI_Z2` | 32.00 | *(Z2 slab)* | *(see `test_phase2`)* | 7.755 | 14.166 | 0.0 | 1.000000 |

In `test_phase2` (`16,384` x `4 KiB` pages), CUDA GPU BDI measured `10.67x` (`223.86 GB/s` read) on constant/sparse mix, `5.33x` (`53.83 GB/s`) on signed int32 grids, `2.67x` (`54.08 GB/s`) on FP32 grids, and `1.00x` (`83.55 GB/s`) on adversarial random noise.

## 2. Four-Tier Transfers & Prefetch Overlap (`32.0 MiB` FP32 tensor)

| Operation | Latency (ms) | Effective Bandwidth (GB/s) |
| :--- | ---: | ---: |
| Zone 1 GPU -> Zone 3 Host (`ZSTD`/`LZ4` + D2H) | 20.29 | 1.540 |
| Zone 3 Host -> Zone 1 GPU (decompress + H2D) | 16.24 | 1.924 |
| Zone 1 GPU -> Zone 4 SSD (`Zone4DiskStore` `pwrite` + CRC32) | 95.69 | 0.327 |
| Zone 4 SSD -> Zone 1 GPU (`pread` + CRC32 + H2D) | 85.23 | 0.367 |

Streaming `8 x 8 MiB` cold Zone 3 tensors interleaved with `1024 x 1024` GEMMs:
- **Without lookahead prefetch:** `51.71 ms`
- **With async prefetch stream (`PrefetchScheduler`):** `28.74 ms` (**1.80x speedup**, `50%` lookahead hit rate including initial cold miss)

## 3. Eviction Scheduler Comparison (`16`-slot cache, `12` hot KV/activations + `8x8` streaming `TEMP_BUFFER` scans)

| Policy | Overall Hit % | Hot Working Set Hit % | Evictions | Ghost Promotions |
| :--- | ---: | ---: | ---: | ---: |
| `workload_aware` | **52.5%** | **87.5%** | **60** | 0 |
| `clock_pro` | 45.0% | 75.0% | 72 | 24 |
| `arc` | 40.0% | 66.7% | 80 | 40 |
| `lru` | 0.0% | 0.0% | 144 | 168 |
| `lfu` | 0.0% | 0.0% | 144 | 168 |

## 4. AI Training 5-Way Comparison (`10`-layer MLP, `H=768`, `B=64`, `steps=5`, `22.62 MiB` params)

| Configuration | Peak VRAM (MiB) | Host Offload (MiB) | Comp Ratio | Step (ms) | Steps/s | Loss Diff | Max Param Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Native PyTorch** | 176.43 | 0.00 | 1.00x | 28.26 | 35.38 | 0.0 | 0.0 |
| **B. Existing `libvramx`** | 199.05 | 0.00 | 1.00x | 15.35 | 65.14 | 0.0 | 1.90e-06 |
| **C. `libvramx` + Adaptive Lossless** | 199.05 | 45.25 | 1.00x | 132.13 | 7.57 | 0.0 | 1.50e-06 |
| **D. `libvramx` + AI Quantization (lossy)** | 160.81 | 12.02 | 3.76x | 76.24 | 13.12 | 6.30e-03 | **0.410139** |
| **E. Complete VRAMX-AI** | **156.26** | 45.25 | 1.00x | 134.54 | 7.43 | 0.0 | 1.50e-06 |

- **Interpretation:** On a small `22.62 MiB` model fitting inside 4 GB VRAM, host optimizer streaming + per-tensor transfer costs `~4.7x` step time vs resident native AdamW, while shrinking optimizer+activation peak VRAM below native (`156.26` vs `176.43 MiB`). Quantizing BOTH activations (`FP8`) and optimizer moments (`INT8`) in **D** cuts host traffic (`12.02 MiB` vs `45.25 MiB`) at the cost of `0.41` parameter drift over 5 steps—motivating strict lossless defaults (`lossless_default=True`). On **over-VRAM workloads (`~6.0 GiB` saved activations, `tools/verify_pytorch_vramx.py`)**, Native PyTorch hits `torch.OutOfMemoryError`, while `vramx.OffloadedSequential` finishes at `1,168.3 MiB` peak PyTorch VRAM (`0.00e+00` grad error, `7,722.5 MiB` NVMe spill).

## 5. LLM Inference 5-Way & 12k-Token Long-Context Scaling

### Short Decode Probe (`6` GQA layers, `6Q/2KV`, `H=384`, `256` prompt + `32` decode = `288` tokens)
| Configuration | First-Token (ms) | Decode (tok/s) | Physical / Logical KV (MiB) | KV Ratio | Output Cos Sim |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **A. Native PyTorch** | 15.81 | 621.8 | 1.688 / 1.688 | 1.00x | 1.000000 |
| **B. Existing `libvramx`** | 5.44 | 384.8 | 1.688 / 1.688 | 1.00x | 1.000000 |
| **C. `libvramx` + Adaptive Lossless** | 27.45 | 160.6 | 1.688 / 1.688 | 1.00x | 1.000000 |
| **D. `libvramx` + AI Quantization (`FP8`)** | 54.62 | 76.5 | **0.586 / 1.688** | **2.88x** | 0.999972 |
| **E. Complete VRAMX-AI (`FP8` warm/cold)** | 52.36 | 76.6 | **0.586 / 1.688** | **2.88x** | 0.999972 |

### 12,288-Token Multi-Layer GQA KV Scaling (`batch=4`, `8` layers, `4` KV heads, `D=128`, `768.0 MiB` logical FP16 KV)
- **Contiguous Native PyTorch Peak VRAM:** `784.25 MiB`
- **VRAMX-AI `PagedKVCache` Peak VRAM:** **`182.38 MiB`** (**`4.30x` VRAM reduction**; Zone 1 = `64.0 MiB`, Zone 2 FP8 = `68.0 MiB`, Zone 3 Host = `306.0 MiB`, elapsed `1,201.69 ms`)

## 6. [EXPERIMENTAL] Learned Weight Compression (`tools/eval_learned_compression.py`)

Evaluated on a genuinely trained `4`-layer Causal Transformer (`1,853,568` params; `360` GPU training steps moved validation perplexity `151.78 -> 20.22` and next-token accuracy `0.65% -> 53.03%`):

| Method | Ratio vs FP32 | Comp MiB | Weight RMSE | Weight CosSim | Val PPL | Val Acc % | Eval tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_fp32` | 1.00x | 7.031 | 0.000000 | 1.000000 | 20.224 | 53.03% | 242,310 |
| `int8_per_block` | 3.76x | 1.868 | 0.000879 | 0.999986 | 20.246 | 53.03% | 315,249 |
| `fp8_e4m3` | 4.00x | 1.758 | 0.004077 | 0.999651 | 20.042 | 52.78% | 314,672 |
| `nf4_grouped` | 7.53x | 0.934 | 0.014068 | 0.995930 | 20.088 | 51.96% | 244,432 |
| `codebook_vq_4bit` `[EXP]` | 15.95x | 0.441 | 0.050249 | 0.948319 | 20.261 | 42.50% | 161,565 |
| `low_rank_svd_25pct` `[EXP]` | 5.94x | 1.184 | 0.102433 | 0.753200 | 304.453 | 7.34% | 192,983 |
| `shared_basis_tile` `[EXP]` | 21.23x | 0.331 | 0.126627 | 0.413757 | 144.843 | 1.96% | 195,002 |

Post-hoc uncalibrated SVD (`25%` rank) and `SharedBasisTile` (`32` tiles) severely degrade perplexity on trained dense Transformer matrices, whereas deterministic `INT8`/`FP8`/`NF4` preserve validation perplexity cleanly.

## 7. VRAMX-AI 3.0 Reference & Memory Comparison Clarification

Latest clean-HEAD (`30f9990`) multi-repetition (`1` warmup + `5` steady reps), real Hugging Face (`SmolLM2-135M`, `Qwen2.5-0.5B`), `8K/12K` MQA/GQA/MHA KV matrix, checkpoint-resume, and leak-soak benchmarks are documented in [`docs/PERFORMANCE_REPORT.md`](file:///home/ciphyrtech/RAM/docs/PERFORMANCE_REPORT.md) and [`docs/PERFORMANCE_REGRESSION_REPORT.md`](file:///home/ciphyrtech/RAM/docs/PERFORMANCE_REGRESSION_REPORT.md).

Specifically for the `12,288`-token KV scaling benchmark (`768.0 MiB` logical FP16 KV):
- **`4.45x`** denotes peak VRAM reduction vs **Native Contiguous PyTorch** (`784.25 MiB` -> `176.27 MiB`).
- **`-3.35%`** denotes the revision-to-revision peak VRAM reduction from `vramx_ai_2_0_baseline` (`182.38 MiB` -> `176.27 MiB`), while elapsed time dropped `-50.05%` (`1,004.82 -> 501.90 ms`).
- **`6.00x`** denotes GPU-resident KV compression/tiering (`768.00 MiB` logical KV -> `128.00 MiB` across Zone 1 + Zone 2).
