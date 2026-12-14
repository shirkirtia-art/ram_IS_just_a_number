# LLM Inference Memory Engine

## 1. Architecture & Component Overview

VRAMX-AI separates inference state management from training graphs in `python/vramx/inference.py` and `python/vramx/kv_cache.py`:

- **`OffloadedCausalAttentionBlock`:** Grouped-Query Attention (GQA) + SiLU FFN decoder block delegating key/value history directly to `PagedKVCache` and calling PyTorch `scaled_dot_product_attention` with exact prefix-aware causal masking (`q_len == 1`, `q_len == kv_len`, and chunked prefill `1 < q_len < kv_len`).
- **`LLMInferenceEngine`:** Orchestrates decoder layers over a shared `PagedKVCache` and `UnifiedMemoryController`, exposing `generate_step(hidden)` and `benchmark_decode(prompt_hidden, decode_steps)` telemetry (first-token latency, decode `tokens/sec`, tier breakdown, and controller stats).
- **Zero-Replacement Principle:** Established PyTorch SDPA math is preserved rather than replaced with custom unverified attention kernels; VRAM savings come from block-paged tiered K/V storage, age-based quantization, and async prefetching.

## 2. Usage via `vramx.Runtime`

```python
import torch
import vramx

with vramx.Runtime(mode="adaptive") as rt:
    rt.enable_ai_optimization()
    rt.configure_inference(
        kv_cache_compression=True,
        adaptive_prefetching=True,
        recent_kv_tokens=32,
        warm_kv_tokens=128,
        kv_precision="fp8_e4m3",
    )
    kv_cache = rt.create_kv_cache(num_layers=6, block_size=16)
```

## 3. Compatibility & Ecosystem Status

- **Verified:** Standalone PyTorch `OffloadedCausalAttentionBlock` and `PagedKVCache` across prefill + multi-step decode (exact causal output parity vs dense prefix forward when `allow_lossy_warm_cold=False`).
- **Pending Environment Verification:** Direct Hugging Face `transformers` (`DynamicCache` / model adapter) integration — the `transformers` Python package is not installed in the test environment, so direct third-party HF checkpoint loops remain unverified here.
