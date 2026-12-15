# VRAMX-AI API & Configuration Reference

## 1. `vramx.Runtime` (`python/vramx/__init__.py`)

Backward-compatible C++/CUDA virtual memory runtime extended with VRAMX-AI orchestration helpers:

- **`Runtime(..., mode="adaptive", ai_config=None)`:** Modes: `"adaptive"`, `"lossless"`, `"native_fast"`. Retains PyTorch primary CUDA context cleanly by default (`use_primary_context=True`).
- **`rt.device_info() -> dict`:** Live GPU properties (`name`, `compute_capability`, `total_vram_bytes`, `free_vram_bytes`, `multi_processor_count`).
- **`rt.enable_ai_optimization(config=None) -> UnifiedMemoryController`:** Initializes the 4-tier `UnifiedMemoryController` with budgets scaled dynamically from observed GPU memory (or explicit `VramxAIConfig`).
- **`rt.configure_training(activation_offloading=True, optimizer_offloading=True, mixed_precision=False, allow_lossy_activations=False)`:** Updates active training offload settings; raises `ValueError` if `allow_lossy_activations=True` while `mode="lossless"`.
- **`rt.configure_inference(kv_cache_compression=True, adaptive_prefetching=True, recent_kv_tokens=32, warm_kv_tokens=128, kv_precision=None)`:** Configures tiered KV parameters; rejects lossy precision strings when `mode="lossless"`.
- **`rt.create_optimizer(params, lr=1e-3, ..., quantize_states=False) -> PagedAdamW`**
- **`rt.create_kv_cache(num_layers, block_size=16) -> PagedKVCache`**
- **`rt.ai_saved_tensors_hooks(min_bytes=4096)`**
- **`rt.ai_stats() -> dict`:** Combined hardware C runtime counters + 4-tier `UnifiedMemoryController` telemetry.
- Existing preserved v3.7 APIs: `allocate`, `saved_tensors_hooks`, `OffloadedSequential`, `offload_module`, `VramxBuffer`.

## 2. Core Python Submodules

| Module | Key Public Types & Functions |
| :--- | :--- |
| `vramx.metadata` | `TensorRole`, `MemoryTier`, `PrecisionPolicy`, `TensorMetadata`, `infer_role_from_name`, `default_metadata_for_role` |
| `vramx.quantization` | `QuantMetadata`, `QuantizedTensor`, `quantize_int8`, `dequantize_int8`, `quantize_fp8`, `dequantize_fp8`, `quantize_nf4`, `dequantize_nf4`, `measure_reconstruction_error` |
| `vramx.codecs` | `CodecId`, `DataStats`, `CompressedBlob`, `CodecTelemetry`, `CodecPolicyEngine`, `analyze_tensor` |
| `vramx.scheduler` | `EvictionPolicy`, `TrackedObjectState`, `EvictionScheduler`, `PrefetchScheduler` |
| `vramx.controller` | `Zone4DiskStore`, `TensorRecord`, `UnifiedMemoryController` |
| `vramx.training` | `PagedAdamW`, `ai_saved_tensors_hooks`, `TrainingTelemetry` |
| `vramx.kv_cache` | `KVBlockRef`, `PagedKVCache` |
| `vramx.inference` | `OffloadedCausalAttentionBlock`, `LLMInferenceEngine` |
| `vramx.config` | `VramxAIConfig`, `ZoneConfig` (`from_yaml`, `to_yaml`) |
| `vramx.learned` `[EXPERIMENTAL]` | `CodebookVQCompressor`, `LowRankSVDCompressor`, `SharedBasisTileCompressor` (requires `enable_experimental=True`) |

## 3. YAML Configuration Schema (`vramx_ai`)

```yaml
vramx_ai:
  mode: adaptive
  memory:
    zone1:
      enabled: true
      budget_mb: 512
    zone2:
      enabled: true
      compression: adaptive
      budget_mb: 1536
    zone3:
      enabled: true
      compression: adaptive
      budget_mb: 4096
    zone4:
      enabled: true
      compression: zstd
      budget_mb: 16384
    eviction_policy: workload_aware
  ai:
    training:
      activation_offloading: true
      optimizer_offloading: true
      mixed_precision: false
    inference:
      kv_cache_compression: true
      adaptive_prefetching: true
      recent_kv_tokens: 32
      warm_kv_tokens: 128
  quantization:
    enabled: false
    default_precision: fp16
    group_size: 64
  safety:
    lossless_default: true
    verify_integrity: true
  monitoring:
    enabled: true
```

## 4. CLI Reference (`./bin/vramx`)

```bash
PYTHONPATH=python ./bin/vramx info
PYTHONPATH=python ./bin/vramx memory
PYTHONPATH=python ./bin/vramx compression [--allow-lossy]
PYTHONPATH=python ./bin/vramx benchmark [--ai-training | --llm-inference]
```
Pass `--config <path.yaml>` or `--json` on any command.
