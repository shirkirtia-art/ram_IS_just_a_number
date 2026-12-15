# VRAMX-AI 3.0 — Real-World Model Compatibility Report

**Verified Code Commit:** `30f9990` (`feature/vramx-ai`, `source_tree_sha256: 83a1168ad7ecb071...`)  
**Evaluation Script:** [`tools/eval_hf_real_models.py`](file:///home/ciphyrtech/RAM/tools/eval_hf_real_models.py) -> [`benchmarks/study3_model_compat.json`](file:///home/ciphyrtech/RAM/benchmarks/study3_model_compat.json)  
**Hardware / Software:** NVIDIA GeForce RTX 2050 (`sm_86`, `3,770.6 MiB`), Driver `595.112.07`, CUDA `13.0`, PyTorch `2.12.0+cu130`, `transformers 5.27.1`, `safetensors 0.8.0`

## 1. Ecosystem Dependency Matrix

| Package | Version | Status | Notes |
| :--- | :--- | :--- | :--- |
| `transformers` | `5.27.1` | **VERIFIED** | `AutoModelForCausalLM`, `AutoTokenizer`, `DynamicCache`, `CacheLayerMixin` |
| `safetensors` | `0.8.0` | **VERIFIED** | Tied-weight `save_model` / `load_model` verified cleanly |
| `huggingface_hub` / `tokenizers` | `2.7.0` / `0.23.3` | **VERIFIED** | Local Hub cache & offline resolution |
| `torchvision` | `0.29.1` | **UNSUPPORTED (ABI Mismatch)** | Local wheel requires `torch >= 2.14.0`; guarded automatically by `vramx.integrations.huggingface` |

## 2. Real Pretrained Hugging Face `AutoModelForCausalLM` Matrix

All comparisons use identical inputs, `float16` precision, greedy decoding (`do_sample=False`), and `VramxDynamicCache` (`recent_tokens=32`, `warm_tokens=128`, `block_size=16`, `zone1=256 MiB`, `zone2=512 MiB`). Across `long_ids = 512` tokens, blocks cascade across `Zone 1` (`48–60` blocks), `Zone 2` (`192–240` blocks), and `Zone 3 Host` (`528–660` blocks).

### A. `HuggingFaceTB/SmolLM2-135M` (`LlamaForCausalLM`, `134.52M` params, `float16`) — **VERIFIED**

| Mode | Param Match | Short/Long Logit CosSim | Short/Long KL | Short/Long/MultiTurn Gen Parity | FT (ms, med/p95) | Decode (tok/s, med/p95) | Peak VRAM (MiB) | Long KV Phys/Log (MiB) | SafeTensors Ckpt Diff |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Native `DynamicCache`** | Ref | `1.0` | `0.0` | Ref | `13.52` / `14.20` | `79.30` / `82.70` | `336.09` | — | — |
| **VRAMX `lossless_z2_z3`** | `True` | `1.0` / `1.0` | `0.0` / `0.0` | **`24/24` · `16/16` · `24/24`** | `16.44` / `17.32` | `74.70` / `75.04` | `329.60` | `11.58` / `11.58` (`1.00x`) | `0.0` |
| **VRAMX `optin_fp8_kv`** | `True` | `1.0` / `1.0` | `0.0` / `0.0` | `22/24` · `16/16` · `22/24` | `16.47` / `17.15` | `67.03` / `69.42` | `328.56` | **`6.31` / `11.58` (`1.83x`)** | `—` |
| **VRAMX `lossless_weight_offload`** | `True` | `1.0` / `1.0` | `0.0` / `0.0` | **`24/24` · `16/16` · `24/24`** | `89.93` / `89.99` | `10.64` / `10.75` | **`133.43`** *(`-60.3%`)* | `11.58` / `11.58` | `—` |

Post-cleanup allocation delta after `adapter.close()`: `+0.006 MiB`.

### B. `Qwen/Qwen2.5-0.5B` (`Qwen2ForCausalLM`, `494.03M` params, `float16`) — **VERIFIED**

| Mode | Param Match | Short/Long Logit CosSim | Short/Long KL | Short/Long/MultiTurn Gen Parity | FT (ms, med/p95) | Decode (tok/s, med/p95) | Peak VRAM (MiB) | Long KV Phys/Log (MiB) | SafeTensors Ckpt Diff |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **Native `DynamicCache`** | Ref | `1.0` | `0.0` | Ref | `14.95` / `15.04` | `84.49` / `84.57` | `1,140.36` | — | — |
| **VRAMX `lossless_z2_z3`** | `True` | `1.0` / `1.0` | `0.0` / `0.0` | **`24/24` · `16/16` · `24/24`** | `15.83` / `16.54` | `82.11` / `82.18` | `1,136.02` | `6.18` / `6.18` (`1.00x`) | `0.0` |
| **VRAMX `optin_fp8_kv`** | `True` | `1.0` / `1.0` | `0.0` / `0.0` | **`24/24` · `16/16` · `24/24`** | `15.38` / `15.94` | `82.30` / `82.33` | `1,135.46` | **`3.37` / `6.18` (`1.83x`)** | `—` |
| **VRAMX `lossless_weight_offload`** | `True` | `1.0` / `1.0` | `0.0` / `0.0` | **`24/24` · `16/16` · `24/24`** | `227.67` / `229.36` | `4.48` / `4.49` | **`474.62`** *(`-58.4%`)* | `6.18` / `6.18` | `—` |

Post-cleanup allocation delta after `adapter.close()`: `+0.006 MiB`.

> [!NOTE]
> `lossless_weight_offload` cuts total peak GPU VRAM by `58.4%` (`1,140.36 -> 474.62 MiB` on `Qwen2.5-0.5B`) while maintaining `100%` exact generated-token parity (`24/24`, `16/16`, `24/24`), at the cost of per-token PCIe layer streaming (`4.48 tok/s` vs `82.11 tok/s` resident).

## 3. Native PyTorch Architecture Compatibility

| Architecture | Params | Step-0 Grad Rel L2 | Max Param Diff | Ckpt Restore Diff | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `PurePyTorchResNet` (`Conv2d + BatchNorm2d + Skip`) | `2.41M` | **`0.0`** *(fixed)* | **`0.0`** | `0.0` | **VERIFIED** |
| `nn.TransformerEncoder` (`4L MHA`, `dropout=0`) | `3.23M` | **`0.0`** | **`0.0`** | `0.0` | **VERIFIED** |
| `OffloadedCausalDecoder` (`4L GQA`) | `3.02M` | Verified | `0.0` | `0.0` | **VERIFIED** (`916.4 tok/s` decode) |

## 4. Not Tested / Unsupported Configurations

- **3+B / 7+B HF Models:** `NOT TESTED` locally due to `3,770.6 MiB` physical VRAM + download size bounds; `weight_offload=True` supports layer streaming, pending validation on larger hosts.
- **Multi-GPU Tensor/Pipeline Parallel Models (`device_count >= 2`):** `NOT TESTED` (single RTX 2050 present).
- **`AutoModelForVision2Seq` / Multimodal:** `UNSUPPORTED` in this environment due to broken `torchvision 0.29.1` C++ ABI.
