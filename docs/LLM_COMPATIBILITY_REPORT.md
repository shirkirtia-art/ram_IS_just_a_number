# VRAMX-AI 2.0 — LLM Inference, KV Cache & Model Compatibility Report

Sources: [`tools/eval_kv_and_schedulers.py`](file:///home/ciphyrtech/RAM/tools/eval_kv_and_schedulers.py) (`benchmarks/study2_kv_scheduler.json`) and [`tools/eval_model_compatibility.py`](file:///home/ciphyrtech/RAM/tools/eval_model_compatibility.py) (`benchmarks/study3_model_compat.json`).

## 1. Progressive Long-Context KV Cache Validation (`256` -> `4,096` Tokens)

Evaluated on a trained 4-layer GQA CausalLM (`hidden=192`, `6Q/2KV`, `recent=128`, `warm=256`, `block_size=64`) with continuous context chunking, tiered migration (`Zone 1 -> Zone 2 -> Zone 3 -> Zone 4`), and 24-token greedy decoding:

| Context | Mode | Native / VRAMX (ms) | KV Phys / Native (MiB) | Ratio | KV RMSE | Logit KL | Nat / VRAMX PPL | Greedy Token Match |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `256` | `lossless_z2_z3` | `34.25` / `29.08` | `0.625` / `0.625` | `1.00x` | `0.00000` | `0.000000` | `2.813` / `2.813` | `24/24` |
| `256` | `fp8_warm_cold` | `34.25` / `14.93` | `0.344` / `0.625` | `1.82x` | `0.02666` | `0.000022` | `2.813` / `2.818` | `24/24` |
| `512` | `fp8_warm_cold` | `2.94` / `19.22` | `0.469` / `1.125` | `2.40x` | `0.02953` | `0.000010` | `2.973` / `2.976` | `24/24` |
| `1024` | `fp8_warm_cold` | `6.19` / `51.05` | `0.719` / `2.125` | `2.95x` | `0.03111` | `0.000007` | `2.655` / `2.654` | `24/24` |
| `2048` | `fp8_warm_cold` | `15.65` / `112.13` | `1.220` / `4.125` | `3.38x` | `0.03190` | `0.000004` | `3.233` / `3.231` | `24/24` |
| `4096` | `lossless_z2_z3` | `48.48` / `192.12` | `8.125` / `8.125` | `1.00x` | `0.00000` | `0.000000` | `2.577` / `2.577` | `24/24` |
| **`4096`** | **`fp8_warm_cold`** | `48.48` / `270.55` | **`2.221`** / `8.125` | **`3.66x`** | `0.03233` | **`0.000002`** | `2.577` / `2.575` | **`24/24`** |
| `4096` | `int8_warm_cold` | `48.48` / `681.51` | `2.342` / `8.125` | `3.47x` | `0.00700` | `0.000000` | `2.577` / `2.576` | `24/24` |
| `4096` | `fp8_z4_ssd` (`1M` Z3) | `48.48` / `490.05` | `2.319` (`969.1 KiB` SSD) | `3.50x` | `0.03874` | `0.000003` | `2.577` / `2.577` | `24/24` |

- **Recent vs Warm/Cold Fidelity:** Retaining the latest `128` tokens uncompressed in Zone 1 keeps autoregressive generation stability at **`24/24` exact matches across all context lengths up to `4,096` (`KL <= 2.2e-5`)**, even when `236` cold blocks reside off-GPU in `FP8_E4M3` or `Zone 4 SSD`.
- **Retrieval Overhead & Prefetch Behavior:** With coalesced Zone 2/3 FP8 runs (`_dequant_fp8_run`), batched H2D+GPU dequantization runs `2.5x` faster than unbatched `INT8` at `4096` tokens (`270.55 ms` vs `681.51 ms`), while `layer_ahead_prefetch` measured `21.78 ms` vs `22.98 ms` (`8` decode steps at `1024` tokens). Notice the batched fast path in `get_kv` reads coalesced pinned blocks directly (bypassing single-block `_prefetched_ready` lookups).

## 2. Ecosystem & Model Compatibility Status (`study3_model_compat.json`)

| Target Package / Architecture | Status | Measured Results / Exact Diagnostic |
| :--- | :--- | :--- |
| Hugging Face `transformers` (`AutoModelForCausalLM` / `DynamicCache`) | **UNVERIFIED LOCALLY** | `transformers` and `safetensors` are not installed in this environment |
| `torchvision` (`0.x` wheel installed) | **BROKEN ENVIRONMENT ABI** | `import torchvision` raises `RuntimeError: operator torchvision::nms does not exist` against PyTorch `2.12.0+cu130` |
| `PyTorch OffloadedCausalDecoder` (`4L GQA`, `3.02M` params) | **VERIFIED** | Forward, autograd, `PagedAdamW`, `730.2 tok/s` KV decode, checkpoint `.pt` restore passed |
| `nn.TransformerEncoder` (`4L MHA`, `3.23M` params, `dropout=0`) | **VERIFIED** | `step0_grad_rel_l2 = 1.2e-7`, `loss_diff = 0.0`, `max_param_diff = 1.34e-4`, `ckpt_diff = 0.0` |
| `PurePyTorchResNet` (`Conv+BN+Skip`, `2.41M` params) | **WARN_DRIFT** *(verified numeric integrity)* | Saved-tensor unpack error is `0.0`, yet cloning saved strided views / `Linear.weight.t()` alters cuBLAS/cuDNN reduction order (`step0_grad_rel_l2 = 1.19e-4`, 3-step AdamW `max_param_diff = 2.98e-3`, `loss_diff = 7.4e-6`, `ckpt_diff = 0.0`) |

**Recommendation:** General third-party Hugging Face `transformers` checkpoints must **not** be claimed as verified until run in a container with matching `transformers` and `safetensors` installed.
