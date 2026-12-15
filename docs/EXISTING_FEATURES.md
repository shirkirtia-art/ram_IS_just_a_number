# Existing Features Classification

Every feature below is classified strictly based on direct source inspection and execution on `feature/vramx-ai`.

| Feature | Location | Status | Notes |
| :--- | :--- | :--- | :--- |
| 8-byte union `VramxPTE`, 16-entry SMEM TLB & 256 KiB Zone 2 super-slab allocator | `vramx_pte.cuh`, `slab_alloc.cuh` | **Implemented and verified** | `test_phase1` (`131,072` ops, `0` failures) |
| Warp BDI (`U32`/`I32`/`F32`), zero-page elision, 32-word entropy gate & `1.40x` gain gate | `bdi_codec.cuh`, `page_view.cuh` | **Implemented and verified** | `2.67x–10.67x` structured, `1.00x` `RAW_4KB` fallback (`test_phase2`) |
| `RES_NATIVE_DIRECT`, 64/256 KB extents, Clock-Pro eviction, triple-buffered PCIe, `DeviceCapabilities`, PTE rollback | `runtime.cu`, `runtime.hpp`, `runtime_kernels.cuh` | **Implemented and verified** | All tests in `test_phase3` passed (`0` bit diffs) |
| Tier-4 NVMe `DiskSlabPool` (`pread`/`pwrite` fallback) | `disk_pool.hpp`, `runtime.cu` | **Implemented and verified** | `test_phase3` Test 6 & `tools/verify_pytorch_vramx.py` |
| Tier-4 NVMe `DiskSlabPool` (`io_uring` raw syscall path) | `disk_pool.hpp` | **Implemented but unverified** | `SYS_io_uring_setup` returns `ENOSYS` in test container |
| `nvcc` (`USE_NVRTC=0`) build path & `.github/workflows/build.yml` | `Makefile`, `.github/workflows/build.yml` | **Implemented but unverified** | `nvcc` not installed locally; statically audited |
| `libvramx.so` C ABI & original PyTorch hooks (`allocate`, `saved_tensors_hooks`, `OffloadedSequential`, `offload_module`) | `vramx_c_api.*`, `python/vramx/__init__.py` | **Implemented and verified** | Preserved 100% compatible; verified with PyTorch 2.12 (`~6.0 GiB` backprop) |
| Modular Adaptive Multi-Codec Engine (`ZERO_PAGE`, `BDI`, `LZ4`, `ZSTD`, `INT8`, `FP8`, `NF4`, `RAW`, decision cache, CRC32) | `python/vramx/codecs.py`, `python/vramx/quantization.py` | **Implemented and verified** | `tests/test_vramx_ai.py` & `benchmarks/bench_vramx_ai.py` |
| AI Tensor Metadata & Classifier (`TensorRole`, `PrecisionPolicy`, `TensorMetadata`, `infer_role_from_name`) | `python/vramx/metadata.py` | **Implemented and verified** | Strictly enforces `lossless_required` default |
| `UnifiedMemoryController`, Zone 4 `Zone4DiskStore` (sparse extent reuse + CRC32) & Multi-Policy Scheduler (`clock_pro`, `lru`, `lfu`, `arc`, `workload_aware`) | `python/vramx/controller.py`, `python/vramx/scheduler.py` | **Implemented and verified** | `tests/test_vramx_ai.py` (`4`-tier cascade, pin, prefetch, corruption check) |
| AI Training Engine (`PagedAdamW`, `ai_saved_tensors_hooks`, `TrainingTelemetry`) | `python/vramx/training.py` | **Implemented and verified** | Grad accumulation, `retain_graph`, autocast, `max_param_diff < 1e-6` |
| LLM Inference & Paged KV Engine (`PagedKVCache`, `OffloadedCausalAttentionBlock`, `LLMInferenceEngine`) | `python/vramx/kv_cache.py`, `python/vramx/inference.py` | **Implemented and verified** | Causal parity + `4.30x` VRAM reduction on `12k` tokens (`bench_vramx_ai.py`) |
| Hugging Face `transformers` model/cache adapter | — | **Proposed / Pending env** | `transformers` package not installed in environment |
| YAML Config (`VramxAIConfig`), `Runtime` AI APIs (`mode`, `enable_ai_optimization`, `configure_training`, `configure_inference`, `ai_stats`), CLI (`bin/vramx`) | `python/vramx/config.py`, `python/vramx/__init__.py`, `python/vramx/cli.py`, `bin/vramx` | **Implemented and verified** | `tests/test_vramx_ai.py` & live CLI runs |
| `[EXPERIMENTAL]` Learned Weight Evaluation (`CodebookVQCompressor`, `LowRankSVDCompressor`, `SharedBasisTileCompressor`) | `python/vramx/learned.py`, `tools/eval_learned_compression.py` | **Experimental (verified)** | Behind `enable_experimental=True`; evaluated on trained `TinyCausalLM` |
| `512x512` `SharedBasisMacroSlab`, `pure_vram_1t_engine`, `.vramx1t` checkpoint format (`vramx_ckpt.hpp`) | `shared_basis_1t.cuh`, `pure_vram_1t_engine.cu`, `vramx_ckpt.hpp` | **Experimental** | Pool-scale data-path & CUDA Graph demo, not a trained 1T LLM |
| `CODEC_DELTA_XOR` (`VramxCodec::CODEC_DELTA_XOR = 2u`) | `vramx_pte.cuh`, `page_view.cuh` | **Proposed but not implemented** | Declared enum only; non-BDI Zone 2 falls back to `RAW` |
