# VRAMX-AI 3.0 — Numerical Accuracy, ResNet Root Cause & Lifecycle Validation

**Verified Code Commit:** `30f9990` (`feature/vramx-ai`)  
**Sources:** [`benchmarks/study1_policy_quality.json`](file:///home/ciphyrtech/RAM/benchmarks/study1_policy_quality.json), [`benchmarks/study4_training_lifecycle.json`](file:///home/ciphyrtech/RAM/benchmarks/study4_training_lifecycle.json)

## 1. Phase 9 Root-Cause Resolution: `PurePyTorchResNet` Numerical Difference

In VRAMX-AI 2.0, `PurePyTorchResNet` exhibited `step0_grad_rel_l2 = 1.19e-4` and 3-step `max_param_diff = 2.98e-3` despite exact `0.0` unpacked tensor equality. Controlled experiments in [`tools/eval_training_lifecycle.py`](file:///home/ciphyrtech/RAM/tools/eval_training_lifecycle.py) isolated **two distinct root causes**:

1. **Non-Contiguous Layout / Stride Loss (`1.305e-4` Step-0 Gradient Diff):**
   - `torch.autograd` saves Linear transposed weights (`head.weight.t()`, shape `(256, 10)`, stride `(1, 256)`) in the backward graph.
   - `controller._store_in_tier()` called `tensor.detach().contiguous()`, converting stride `(1, 256)` -> `(10, 1)`. That flipped cuBLAS GEMM transpose mode in the top `Linear` backward pass, shifting FP32 FMA order by `1.305e-4` and cascading through all convolutional/BatchNorm layers.
   - **Fix:** `metadata.is_safe_strided_layout()` + `codecs.restore_tensor_stride()` (`torch.empty_strided`) preserve dense non-contiguous strides across all 4 tiers.
2. **AdamW First-Moment Formula Difference (`~5.8e-4..2.98e-3` Over 3 Steps):**
   - `PagedAdamW` previously used `exp_avg.mul_(beta1).add_(grad, alpha=1-beta1)`, whereas PyTorch `_single_tensor_adam` uses `exp_avg.lerp_(grad, 1-beta1)`. Dividing by `sqrt(v) + 1e-8` magnified 1-ULP rounding over 3 steps.
   - **Fix:** `PagedAdamW` now matches `_single_tensor_adam` (`lerp_` and `**0.5`).

| Controlled Experiment (`PurePyTorchResNet`, `3` steps) | cuDNN Det. | Native `foreach` | Preserve Stride | Step-0 Grad Rel L2 | Step-3 Max Param Diff | Step-3 Loss Diff | Verdict |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| `1_reproduced_legacy_no_stride_restore` | `True` | `False` | `False` | `1.305e-04` | `3.424e-03` | `9.872e-05` | Reproduced 2.0 bug |
| **`2_fixed_stride_vs_native_single_tensor`** | `True` | `False` | `True` | **`0.0`** | **`0.0`** | **`0.0`** | **VERIFIED EXACT** |
| `3_fixed_stride_vs_native_foreach_true` | `True` | `True` | `True` | **`0.0`** | `2.415e-03` | `9.164e-06` | Multi-tensor fused rounding only |
| `4_fixed_stride_cudnn_nondeterministic` | `False` | `True` | `True` | `2.700e-08` | `2.957e-03` | `2.106e-05` | Backend nondeterminism |

## 2. Full 40-Step x 2-Seed Lifecycle & Checkpoint Save/Reload/Resume (`study4_training_lifecycle.json`)

Evaluated with `grad_accum=2`, `clip_grad_norm_(1.0)`, and `CosineAnnealingLR` across seeds `11` and `29` (saving at step `20` via `SafeTensors` + `PagedAdamW.state_dict()` -> full `Runtime`/`Controller` teardown -> reload -> resume `20..40`):

| Variant | Step-0 Grad Rel L2 | Max Loss Curve Diff | Max Param Diff | `exp_avg` State Diff | Logit KL vs Native | Val PPL Mean | Resume Loss/Param Diff | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `native_fp32_ref` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `1.6333` | — | **REFERENCE** |
| **`vramx_lossless`** | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | **`1.6333`** | — | **VERIFIED** |
| **`vramx_lossless_ckpt_resume`** | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | **`0.0`** | **`1.6333`** | **`0.0` / `0.0`** | **VERIFIED** |
| `vramx_opt_fp8` (`FP8_E4M3`) | `0.0` | `0.00567` | `0.7565` | `0.00211` | `2.48e-04` | `1.6256` | — | **PASS_FP8_GATE** |
| `vramx_act_fp8_opt_fp8` | `0.01954` | `0.00509` | `0.4044` | `0.00210` | `1.20e-04` | `1.6267` | — | **PASS_FP8_GATE** |
| `vramx_opt_int8_experimental` | `0.0` | **`0.70858`** | **`9.1353`** | `0.01076` | `0.03334` | `1.6552` | — | **FAIL / EXPERIMENTAL** |

### Real Pretrained `HuggingFaceTB/SmolLM2-135M` (`bfloat16`) Training + SafeTensors Resume (`study4`)

- **Native `AdamW` Peak VRAM:** `1,175.08 MiB`
- **VRAMX `PagedAdamW` + `ai_saved_tensors_hooks` Peak VRAM:** **`905.34 MiB`** (**`269.74 MiB` VRAM saved**)
- **Save at Step 3 (`773.25 MiB` SafeTensors + optimizer + scheduler + RNG) -> Reload -> Resume Steps 3..5:**
  - Uninterrupted Losses: `[2.4367, 2.33043, 2.24305, 2.1618, 2.1362, 2.11709]`
  - Resumed Losses: `[2.4367, 2.33043, 2.24305, 2.1618, 2.1362, 2.11709]`
  - **`max_loss_resume_diff = 0.0`**, **`max_weight_resume_diff = 0.0`** (**VERIFIED**).

## 3. Separate Codec Quality Gates (`regression_runner.py`)

VRAMX-AI 3.0 refuses to apply one blanket threshold across codecs:

| Codec Regime | Production Allowed | Step-0 Grad L2 | Loss Diff | Logit KL | PPL Rel Delta | Weight/Out Cos | Gen Parity |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`strict_lossless`** (Default) | Yes | `<= 1e-6` | `<= 1e-5` | `<= 1e-5` | `<= 0.1%` | `>= 0.99999` | `100%` |
| **`fp8_e4m3`** (Opt-in) | Yes (Opt-in) | Checked via cos | Tracked | `<= 0.05` (train), `<= 0.01` (KV) | `<= 3%` / `<= 2%` | `>= 0.995` | `>= 95%` |
| **`int8_per_block`** (Opt-in Act/KV/W) | Yes (Opt-in, **NOT** Opt States) | `>= 0.999` cos | Tracked | `<= 0.05` / `<= 0.01` | `<= 3%` / `<= 2%` | `>= 0.995` | `>= 95%` |
| **`nf4_grouped`** (Weight-Only) | Yes (Opt-in) | — | — | Tracked | `<= 2%` | `>= 0.99` | — |
| **`experimental_learned`** (`VQ`, `SVD`, `SharedBasis`) | **No (`EXPERIMENTAL`)** | Excluded | Excluded | Fails accuracy on SVD/SharedBasis | Excluded | Excluded | Excluded |
