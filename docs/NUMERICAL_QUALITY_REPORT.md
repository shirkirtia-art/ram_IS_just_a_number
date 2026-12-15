# VRAMX-AI 2.0 — Multi-Seed Numerical Quality Report

Evaluated independently in [`tools/eval_codec_policy_and_quality.py`](file:///home/ciphyrtech/RAM/tools/eval_codec_policy_and_quality.py) (`benchmarks/study1_policy_quality.json`) on a **4-layer CausalLM Transformer (`d_model=128`, `n_heads=4`, sequence length `64`)** trained across **3 seeds (`42, 123, 777`) for 120 optimizer steps** (`lr=1.5e-3`).

> [!IMPORTANT]
> Cosine similarity alone is insufficient for training validation. Every configuration below was gated on Step-0 gradient relative L2 error, full 120-step loss curve deviation, final validation perplexity (`PPL`), next-token accuracy, output logit `KL(native || variant)`, and maximum parameter deviation. Lossless storage (`lossless_default=True`) remains the default.

## 1. Multi-Seed Training Quality Matrix (120 Steps x 3 Seeds)

| Configuration Variant | Step-0 Grad Rel L2 | Step-0 Grad Cos | Max Loss Curve Diff | Val PPL | Val Acc % | Logit KL vs Native | Logit Max Diff | Max Param Diff | Gate Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `native_fp32_ref` | `0.000000` | `1.000000` | `0.000000` | `6.198` | `53.11%` | `0.000000` | `0.0000` | `0.000000` | **REFERENCE** |
| `vramx_lossless` | `0.000000` | `1.000000` | `0.000000` | `6.198` | `53.11%` | `0.000000` | `0.0000` | `0.000509` | **PASS_EXACT** |
| `act_int8_only` (`INT8_PER_BLOCK`) | `0.004677` | `0.999989` | `0.001189` | `6.196` | `53.23%` | `0.000424` | `0.3265` | `0.089127` | **PASS_QUALITY_GATE** |
| `act_fp8_only` (`FP8_E4M3`) | `0.028125` | `0.999604` | `0.009568` | `6.174` | `53.16%` | `0.006603` | `1.4058` | `0.081042` | **PASS_QUALITY_GATE** |
| `opt_fp8_only` (`FP8_E4M3` states) | `0.000000` | `1.000000` | `0.017499` | `6.262` | `53.14%` | `0.003123` | `0.8489` | `0.090236` | **PASS_QUALITY_GATE** |
| `opt_int8_only` (`INT8_PER_BLOCK` states) | `0.000000` | `1.000000` | `0.025653` | `6.210` | `53.10%` | **`0.077705`** | `6.2656` | `5.243593` | **FAIL_DRIFT** |
| `combined_fp8_act_int8_opt` *(old D)* | `0.028125` | `0.999604` | **`0.239116`** | `6.239` | `52.57%` | **`0.127055`** | **`8.8146`** | **`19.478573`** | **FAIL_DRIFT** |
| **`combined_int8_act_fp8_opt`** *(fixed D)* | `0.004677` | `0.999989` | `0.016181` | `6.274` | `52.99%` | **`0.003346`** | `0.7957` | **`0.109008`** | **PASS_QUALITY_GATE** |

## 2. Key Scientific Findings

1. **Why Uniform `INT8` Fails on AdamW Second Moments (`v = exp_avg_sq`):**
   - Squared gradients span `6+` orders of magnitude (`1e-12` to `1e-3`). Uniform symmetric `INT8` underflows/clamps tiny entries in `sqrt(v)`, warping AdamW denominators (`KL = 0.0777`, `max_param_diff = 5.24`) and destabilizing training (`KL = 0.1271`, `param_diff = 19.48` when stacked with `FP8` activations).
2. **Role-Matched Opt-In Policies (`FP8` for Optimizer, `INT8` for Activations):**
   - `FP8_E4M3`'s 4 exponent bits preserve dynamic range across `exp_avg_sq`, slashing optimizer state `KL` **25x** (`0.00312` vs `0.07771`).
   - Meanwhile, `INT8_PER_BLOCK` beats `FP8_E4M3` by **15.6x lower KL** on saved activations (`0.00042` vs `0.00660`). Combining `INT8` activations + `FP8` optimizer states (`combined_int8_act_fp8_opt`) shrinks KL by **38.0x** (`0.00335`) and parameter drift by **178.7x** (`0.109` vs `19.48`), cutting 5-step training benchmark `D` drift from `0.410` to `0.022`.
3. **120-Step Lossless FMA Floating-Point Note:** `vramx_lossless` produced `0.000000` Step-0 gradient diff, `0.000000` loss-curve diff, and `0.000000` KL divergence vs PyTorch `torch.optim.AdamW`, with `5.09e-4` parameter rounding divergence between scalar-step `PagedAdamW` updates and PyTorch's fused multi-tensor AdamW kernel over `120` updates.

## 3. Weight-Only Post-Training Quantization (`CausalLMNet`, seed=42)

| Weight Codec | Val PPL *(ref 6.198)* | Val Acc % *(ref 53.11%)* | Logit KL | Logit Max Diff |
| :--- | ---: | ---: | ---: | ---: |
| `int8_per_block` (`group_size=64`) | `6.069` | `53.03%` | `0.000125` | `0.1464` |
| `fp8_e4m3` | `6.082` | `53.66%` | `0.002996` | `0.6598` |
| `nf4_grouped` (`group_size=64`) | `6.160` | `52.98%` | `0.034988` | `2.0966` |

Explicit quality thresholds established: `lossless` requires `grad_rel_l2_step0 < 1e-6`, `max_loss_curve_diff < 1e-4`, `KL < 1e-5`; opt-in lossy modes require `KL <= 0.05` and relative `PPL` growth `<= 3.0%`.
