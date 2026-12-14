# VRAMX-AI 2.0 — Scheduler, Stress & Regression Report

## 1. Multi-Workload Eviction Scheduler Evaluation (`benchmarks/study2_kv_scheduler.json`)

Evaluated `CLOCK_PRO`, `LRU`, `LFU`, `ARC`, and `WORKLOAD_AWARE` across 6 traces (`cap=24` blocks, `64 KiB/block`):

| Workload | Winner (`Hit %`) | `CLOCK_PRO` | `LRU` | `LFU` | `ARC` | `WORKLOAD_AWARE` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `1_sequential_scan` | Tie (`0.0%`, pure streaming) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` *(highest sched CPU: `2.77 ms`)* |
| `2_zipf_random` | **`LFU` (`48.0%`)** / `WA` (`47.7%`) | `46.7%` | `45.0%` | **`48.0%`** | `46.0%` | `47.7%` |
| `3_hot_set_plus_scan` | **`WORKLOAD_AWARE` (`50.0%`)** | `42.9%` | `0.0%` | `0.0%` | `40.2%` | **`50.0%`** (`12.5 MiB` vs `26.5 MiB`) |
| `4_transformer_training` | **`LRU` (`38.3%`)** / `ARC` (`35.6%`) | `19.7%` | **`38.3%`** | `25.4%` | `35.6%` | `32.6%` |
| `5_llm_inference` | **`LRU` / `WORKLOAD_AWARE` (`67.5%`)** | `61.4%` | **`67.5%`** | `51.2%` | `65.7%` | **`67.5%`** |
| `6_mixed_train_infer` | **`WORKLOAD_AWARE` (`34.7%`)** | `26.3%` | `18.8%` | `24.6%` | `23.5%` | **`34.7%`** (`41.6 MiB` vs `52.1 MiB`) |

**Takeaway:** `WORKLOAD_AWARE` cuts migration volume substantially under scan pollution and mixed workloads, whereas `LRU`/`ARC` wins clean LIFO Transformer training activation reuse—proving configurable policy selection is superior to hardcoding one algorithm.

## 2. Sustained 4-Tier Stress & Fault Recovery ([`tests/stress_four_tiers.py`](file:///home/ciphyrtech/RAM/tests/stress_four_tiers.py))

All 3 stress suites passed cleanly in `0.20s` alongside full C++/CUDA `make test` (`test_phase1`–`test_phase3`):
- **Bidirectional Multi-Tier Stress (`test_01`):** `48` mixed-dtype (`FP32`, `BF16`, `I32`, `Zero`) tensors rippled across `Z1 -> Z2 -> Z3 -> Z4` and reverse (`Z4 -> Z3`, `Z3 -> Z2`, `Z2 -> Z1` promote) with **`0` bit errors**, `< 2.0x` SSD write amplification, `0` leaked records, and clean swap unlinking.
- **Concurrent Worker Stress (`test_02`):** `4` parallel threads running `Put`, `Update`, `Get`, and `Free` simultaneously under `1–4 MiB` tier caps (`40/40` operations exact, `0` deadlocks/corruption).
- **Fault & OOM Recovery (`test_03`):** Enforced clean `MemoryError` on Zone 4 disk exhaustion with full prior-entry preservation & post-free recovery, `RuntimeError` on truncated/corrupt CRC headers, `ValueError` on invalid `VXAC` codec version `99`, and recovery after invalid `cuda:99` device errors.

## 3. Automated Performance Regression Suite ([`benchmarks/regression_runner.py`](file:///home/ciphyrtech/RAM/benchmarks/regression_runner.py))

Machine-readable comparisons are tracked between [`benchmarks/vramx_ai_2_0_baseline.json`](file:///home/ciphyrtech/RAM/benchmarks/vramx_ai_2_0_baseline.json) and [`benchmarks/vramx_ai_results.json`](file:///home/ciphyrtech/RAM/benchmarks/vramx_ai_results.json) -> [`benchmarks/regression_report.json`](file:///home/ciphyrtech/RAM/benchmarks/regression_report.json) (non-zero exit code on `>10%` latency/VRAM or `>1e-4` lossless parity regressions):

| Area | Baseline (`daf4543`) | Latest (`VRAMX-AI 2.0`) | Delta | Numerical Check |
| :--- | ---: | ---: | ---: | :--- |
| `training::C. Adaptive Lossless` | `93.28 ms` (`199.05 MiB`) | `42.90 ms` (`199.05 MiB`) | **`-54.01%` latency** | `max_param_diff = 1.5e-06` |
| `training::E. Complete VRAMX-AI` | `90.85 ms` (`156.26 MiB`) | `29.71 ms` (`156.26 MiB`) | **`-67.30%` latency** | `max_param_diff = 1.5e-06` |
| `inference::C. Adaptive Lossless` | `156.1 tok/s` (`27.28 ms` FT) | `438.0 tok/s` (`19.38 ms` FT) | **`+180.59% tok/s`** | `out_cos = 1.00000` |
| `inference::D. AI Quantization` | `75.9 tok/s` (`50.68 ms` FT) | `247.8 tok/s` (`30.71 ms` FT) | **`+226.48% tok/s`** | `out_cos = 0.99997` (`3.00x` KV) |
| `inference::E. Complete VRAMX-AI` | `71.5 tok/s` (`55.88 ms` FT) | `242.0 tok/s` (`29.41 ms` FT) | **`+238.46% tok/s`** | `out_cos = 0.99997` (`3.00x` KV) |
| `kv_12k_scaling` | `1,004.82 ms` (`182.38 MiB`) | `496.25 ms` (`176.27 MiB`) | **`-50.61%` time**, **`-3.35%` VRAM** | `4.45x` peak reduction |

Run regression checks anytime via:
```bash
PYTHONPATH=python python3 benchmarks/regression_runner.py --run-bench
```
**Latest Status:** **`PASS`** (`0` regressions detected).
