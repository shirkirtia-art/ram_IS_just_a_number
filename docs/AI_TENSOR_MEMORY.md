# AI-Aware Tensor Memory & Classification

## 1. Tensor Roles (`python/vramx/metadata.py`)

`TensorRole` classifies tensors across nine categories so placement, eviction priority, and precision policies align with training and inference semantics:

| Role | Typical Lifetime & Reuse | Default Precision Policy | Preferred Offload Behavior |
| :--- | :--- | :--- | :--- |
| `WEIGHT` | Read-heavy, static during inference | Lossless by default; opt-in `NF4`/`FP8`/`INT8` | Resident in Zone 1/2; host overflow if idle |
| `EMBEDDING` | Sparse row lookup | Lossless by default | Retained above scratch buffers |
| `ACTIVATION` | Write once in forward, read once in backward | Lossless by default; opt-in `FP8` | Streamed off-GPU to Zone 3 during deep forward |
| `ATTENTION` | Layer-local Q/K/V intermediates | Lossless or short-lived scratchpad | Eligible for immediate release |
| `GRADIENT` | Sparse or reduced per step | Lossless accumulation recommended | Kept in Zone 1/2 until `optimizer.step()` |
| `OPTIMIZER_STATE` | Read/written once per parameter update | Lossless FP32 default; opt-in `INT8_PER_BLOCK` | Offloaded to Zone 3 (`PagedAdamW`) |
| `KV_CACHE` | Append-only prefix reused every decode step | Recent=high precision; warm/cold=opt-in `FP8`/`INT8` | Tiered across Zone 1 -> Zone 2 -> Zone 3 -> Zone 4 |
| `TEMP_BUFFER` | Transient workspace | Lossless `RAW` | Highest eviction priority (`_ROLE_RETENTION_WEIGHT=0.4`) |
| `GENERIC` | Unclassified user buffer | Lossless strict | Size/entropy driven |

### Heuristic Classification
`infer_role_from_name(name)` inspects tensor/parameter names (for example `exp_avg`/`momentum` -> `OPTIMIZER_STATE`, `k_cache`/`past_key` -> `KV_CACHE`, `embed`/`lm_head` -> `EMBEDDING`, `.weight` -> `WEIGHT`) and returns a matching `TensorRole`.

## 2. Optional Precision & Quantization Primitives (`python/vramx/quantization.py`)

All quantization codecs operate on explicit opt-in via `PrecisionPolicy`:
- **`INT8_SYMMETRIC` / `INT8_PER_BLOCK`:** Symmetric int8 mapping (`[-127, 127]`) with FP32 per-tensor or per-block (`group_size=64`) scaling factors (`QuantMetadata`).
- **`FP8_E4M3`:** OCP `torch.float8_e4m3fn` cast with absmax clamping (`448.0`) and per-tensor/per-block scale reconstruction.
- **`NF4_GROUPED`:** 16-level Information-Theoretically Optimal 4-bit NormalFloat codebook normalized per group (`group_size=64` by default) and packed 2 nibbles per `uint8` plus FP16 group scales.

Every quantized blob serializes a `QuantMetadata` descriptor (`method`, `orig_shape`, `orig_dtype`, `numel`, `group_size`, `padded_numel`) inside `CompressedBlob` and `Zone4DiskStore` headers so decompression reconstructs original shapes and dtypes cleanly without global global-state assumptions.
