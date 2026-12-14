# VRAMX-AI Implementation Roadmap

This roadmap tracks the incremental evolution of `libvramx` (`v3.7-nvme-pytorch`) into **VRAMX-AI** on branch `feature/vramx-ai`, preserving all existing C++/CUDA/PyTorch APIs and tests.

- **Milestone 1 (Phase 0 — Forensics & Safety): [COMPLETED]**
  - Branch `feature/vramx-ai` created from `main` (`38d02a2`).
  - Baseline architecture audit, feature classification, technical debt, and roadmap documented in `docs/`.
- **Milestone 2 (Phase 2 — Modular Codec Engine & Adaptive Lossless):**
  - Define a modular codec interface (`python/vramx/codecs.py`) supporting `ZERO_PAGE`, `BDI` (via `libvramx`), `LZ4`, `ZSTD`, and `RAW` fallback.
  - Implement data-entropy / zero-ratio / value-distribution analysis and an adaptive codec policy engine (`choose_codec`) with cached decisions, metadata/version headers, and decompression integrity validation.
- **Milestone 3 (Phase 1 & 2 — Zone 3 / Zone 4 Compression Integration):**
  - Integrate `LZ4` and `Zstandard` compression into Tier-3/Tier-4 Python/host-staging workflows with benchmarked compression-ratio and latency gating.
- **Milestone 4 (Phase 3 — AI Tensor Classification & Tensor-Aware Quantization):**
  - Introduce `TensorRole` (`WEIGHT`, `ACTIVATION`, `GRADIENT`, `OPTIMIZER_STATE`, `KV_CACHE`, `TEMP_BUFFER`, `EMBEDDING`) and `TensorMetadata`.
  - Implement optional, explicitly configured `INT8`, `FP8` (simulated/cast), and `NF4` group-wise quantization with per-tensor/per-block scaling and exact-reconstruction guards.
- **Milestone 5 (Phase 4 — AI Training Memory Engine):**
  - Extend `python/vramx` with `PagedAdamW` / optimizer-state offloading, gradient storage policies, and deterministic autograd/training-step verification.
- **Milestone 6 (Phase 5 — LLM Inference & KV Cache Optimization):**
  - Build `KVCacheManager` with recent-token high precision, warm `INT8`/`FP8` quantization, cold host/SSD offloading, and attention-mask/position metadata preservation.
- **Milestone 7 (Phase 6 — Advanced Memory Scheduler):**
  - Add configurable eviction/prefetch policy (`ClockPro`, `LRU`, `LFU`, `ARC`, workload-aware) and benchmarked async prefetching.
- **Milestone 8 (Phase 7 — Experimental Learned Compression Research):**
  - Keep `SharedBasisMacroSlab` / `pure_vram_1t_engine` isolated as experimental and evaluate learned quantization/low-rank compression on real trained weights.
- **Milestone 9 (Phase 8–12 — Benchmarking, Testing, Config, CLI & Docs):**
  - YAML configuration (`vramx_ai` schema), `vramx` CLI (`info`, `memory`, `compression`, `benchmark`), comprehensive test/benchmark suites, and full `docs/` suite.
