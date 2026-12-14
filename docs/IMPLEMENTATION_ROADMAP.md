# VRAMX-AI Implementation Roadmap

This roadmap tracks the incremental evolution of `libvramx` (`v3.7-nvme-pytorch`) into **VRAMX-AI** on branch `feature/vramx-ai`, preserving all existing C++/CUDA/PyTorch APIs and regression tests.

- **Milestone 1 (Phase 0 — Forensics & Safety): [COMPLETED & VERIFIED]**
  - Branch `feature/vramx-ai` created from `main` (`38d02a2`).
  - Architecture audit, feature matrix, technical debt, and roadmap created in `docs/`.
- **Milestone 2 (Phase 2 — Modular Codec Engine & Adaptive Lossless): [COMPLETED & VERIFIED]**
  - Implemented `CodecPolicyEngine` (`python/vramx/codecs.py`) supporting `ZERO_PAGE`, `BDI` (delegated via `libvramx.so`), `LZ4`, `ZSTD`, and `RAW` with entropy/zero probing, decision caching, no-expansion guard, and CRC32 checks.
- **Milestone 3 (Phase 1 & 2 — Zone 3 / Zone 4 Compression Integration): [COMPLETED & VERIFIED]**
  - Implemented `UnifiedMemoryController` (`python/vramx/controller.py`) managing `Zone 1`–`Zone 4`, `Zone4DiskStore` (extent recycling + CRC32 + `min_ssd_bytes` write-amp gate), pressure cascades, and async prefetch streams.
- **Milestone 4 (Phase 3 — AI Tensor Classification & Tensor-Aware Quantization): [COMPLETED & VERIFIED]**
  - Implemented `TensorRole` (9 roles), `PrecisionPolicy`, `TensorMetadata` (`python/vramx/metadata.py`) and explicit opt-in `INT8`/`FP8`/`NF4` quantization (`python/vramx/quantization.py`).
- **Milestone 5 (Phase 4 — AI Training Memory Engine): [COMPLETED & VERIFIED]**
  - Implemented `ai_saved_tensors_hooks`, `PagedAdamW`, and `TrainingTelemetry` (`python/vramx/training.py`); verified grad accumulation, `retain_graph`, autocast, and `< 1e-6` param parity.
- **Milestone 6 (Phase 5 — LLM Inference & KV Cache Optimization): [COMPLETED & VERIFIED]**
  - Implemented `PagedKVCache`, `OffloadedCausalAttentionBlock`, and `LLMInferenceEngine` (`python/vramx/kv_cache.py`, `python/vramx/inference.py`); verified causal equivalence, FP8 warm/cold quantization, and `4.30x` VRAM savings at `12,288` tokens (`768 MiB` logical -> `182.38 MiB` peak VRAM). Note Hugging Face `transformers` integration remains unverified locally because `transformers` is not installed.
- **Milestone 7 (Phase 6 — Advanced Memory Scheduler): [COMPLETED & VERIFIED]**
  - Implemented `EvictionScheduler` (`clock_pro`, `lru`, `lfu`, `arc`, `workload_aware`) and `PrefetchScheduler` (`python/vramx/scheduler.py`), achieving `87.5%` hot-set hit rate vs `0%` on LRU/LFU and `1.80x` async prefetch overlap speedup.
- **Milestone 8 (Phase 7 — Experimental Learned Compression Research): [COMPLETED & EVALUATED]**
  - Built gated experimental compressors (`python/vramx/learned.py`) and benchmarked Dense vs `INT8`/`FP8`/`NF4` vs `CodebookVQ` vs `LowRankSVD` vs `SharedBasisTile` on a genuinely trained `1.85M`-param Transformer (`tools/eval_learned_compression.py`).
- **Milestone 9 (Phase 8–12 — Benchmarking, Testing, Config, CLI & Docs): [COMPLETED & VERIFIED]**
  - Implemented `VramxAIConfig` YAML schema (`config.py`), `Runtime` AI configuration APIs (`__init__.py`), CLI (`bin/vramx` / `cli.py`), full unit suite (`tests/test_vramx_ai.py`), benchmark suite (`benchmarks/bench_vramx_ai.py`), and all 10 Phase 12 documentation guides under `docs/`.
