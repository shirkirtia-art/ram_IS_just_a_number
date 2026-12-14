# VRAMX-AI 3.0 — Scheduler, Stress & Regression Report

**Verified Code Commit:** `30f9990` (`feature/vramx-ai`, `git_dirty_code: false`)  
**Source Tree SHA-256:** `83a1168ad7ecb071a213ddc2178d4f5f56d0986acfa8455e78eafb98f4142740`  
**Regression Command:** `PYTHONPATH=python python3 benchmarks/regression_runner.py --run-all --require-clean`  
**Exit Code / Status:** **`0`** / **`PASS`** (`0` missing or `NOT_TESTED` checks, `0` regressions)

## 1. Strict Completeness, Provenance & Quality Gates ([`benchmarks/regression_runner.py`](file:///home/ciphyrtech/RAM/benchmarks/regression_runner.py))

The regression harness enforces hard failures (`FAIL_MISSING_CHECK`, exit `2`) on missing benchmarks, missing configs/contexts, `NaN`/`Inf` metrics, dirty code trees under `--require-clean`, or unexecuted checks (explicitly recorded as `NOT_TESTED`), plus codec-specific tolerances (`strict_lossless`, `fp8_e4m3`, `int8_per_block`, `nf4_grouped`, with `experimental_learned` isolated).

### Summary of Verified Regression Checks (`benchmarks/regression_report.json`)

| Check Area | Baseline (`2.0`) | Latest (`30f9990`) | Delta / Reduction | Numerical & Integrity Gate | Status |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `training::C` *(Lossless)* | `93.28 ms` (`199.05 MiB`) | **`29.86 ms`** (`199.05 MiB`) | **`-67.99%` step ms** | `max_param_diff = 4e-07`, `loss_diff = 0.0` | **PASS** |
| `training::E` *(Complete)* | `90.85 ms` (`156.26 MiB`) | **`31.10 ms`** (`156.26 MiB`) | **`-65.77%` step ms** | `max_param_diff = 4e-07`, `loss_diff = 0.0` | **PASS** |
| `inference::C` *(Lossless)* | `156.1 tok/s` (`27.28 ms` FT) | **`449.1 tok/s`** (`18.08 ms` FT) | **`+187.7% tok/s`** | `kv_rmse = 0.0`, `out_cos = 1.00000` | **PASS** |
| `inference::D` *(AI Quant)* | `75.9 tok/s` (`50.68 ms` FT) | **`212.5 tok/s`** (`31.70 ms` FT) | **`+180.0% tok/s`** | `out_cos = 0.999973` (`3.00x` KV) | **PASS** |
| `inference::E` *(Complete)* | `71.5 tok/s` (`55.88 ms` FT) | **`256.3 tok/s`** (`27.68 ms` FT) | **`+258.5% tok/s`** | `out_cos = 0.999973` (`3.00x` KV) | **PASS** |
| `kv_12k_scaling` *(768 MiB KV)* | `1,004.82 ms` (`182.38 MiB`) | **`501.90 ms`** (**`176.27 MiB`**) | **`-50.05%` time**, **`-3.35%` vs 2.0** | **`4.45x` vs Native (`784.25 MiB`)**; **`6.00x` GPU KV** (`768 -> 128 MiB`) | **PASS** |
| `hf_model::SmolLM2-135M` | *Unverified in 2.0* | **Verified (`LlamaForCausalLM`)** | — | `24/24`, `16/16`, `24/24` MT, `KL = 0.0`, `ckpt_diff = 0.0` | **PASS** |
| `hf_model::Qwen2.5-0.5B` | *Unverified in 2.0* | **Verified (`Qwen2ForCausalLM`)** | — | `24/24`, `16/16`, `24/24` MT, `KL = 0.0`, `ckpt_diff = 0.0` | **PASS** |
| `pytorch::ResNet` & `phase9_resnet_fix` | `1.19e-4` step0 diff | **`0.0` / `0.0`** | Resolved stride + `lerp_` | `step0_grad_rel_l2 = 0.0`, `max_param_diff = 0.0` | **PASS** |
| `training_ckpt_resume` *(40s x 2 seed)* | *Not tested* | **Verified (`SafeTensors`)** | — | `resume_loss_diff = 0.0`, `resume_param_diff = 0.0` | **PASS** |
| `hf_training_ckpt_resume` *(`SmolLM2-135M`)* | *Not tested* | **`905.34` vs `1,175.08 MiB`** | **`-269.74 MiB` VRAM** | `max_loss_resume_diff = 0.0`, `max_weight_resume_diff = 0.0` | **PASS** |
| `reliability_leaks_and_ssd_wear` | `3/3` stress | **`0.000 MiB` GPU leak** | `0` FD leaks | `0` dangling swaps, `0.462` SSD write amp | **PASS** |

## 2. Explicit Memory Comparison Clarification (`12k` KV Scaling)

- **Revision Delta (`vramx_ai_2_0_baseline` -> `3.0`):** `182.38 MiB -> 176.27 MiB` = **`-3.35%`** total PyTorch peak VRAM reduction (`-50.05%` elapsed time).
- **Vs Native Contiguous PyTorch (`784.25 MiB` -> `176.27 MiB`):** **`4.45x`** total peak VRAM reduction across the `12,288`-token batch-4 run.
- **Logical KV vs GPU-Resident KV (`768.00 MiB` -> `128.00 MiB`):** **`6.00x`** reduction in GPU-resident KV (`zone1=64.0 MiB + zone2=64.0 MiB`, overflowing `288.0 MiB` FP8/LZ4-tiered KV to `zone3_host_mib`).

Verify report provenance anytime without re-running suites:
```bash
PYTHONPATH=python python3 benchmarks/regression_runner.py --verify-report
```
