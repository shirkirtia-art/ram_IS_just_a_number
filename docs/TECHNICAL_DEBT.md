# Technical Debt & Architectural Limitations

1. **Single-Codec Lock-In Across C++ Tiers (`runtime.cu`):** *(Mitigated in Python `UnifiedMemoryController`, open in C++ core)*
   - C++ Zone 2, Zone 3 (`HostSlabPool`), and Zone 4 (`DiskSlabPool`) store GPU-produced BDI/RAW 4 KB slabs. Python `UnifiedMemoryController` adds `LZ4`/`ZSTD`/quantized codecs for Zone 3/Zone 4, while C++-only workloads still use GPU BDI/RAW.
2. **Optional Lossy / Quantization-Aware Storage:** *(Implemented in Python `quantization.py` / `codecs.py`, open in C++ CUDA kernels)*
   - Python supports opt-in `INT8`, `FP8`, and `NF4` quantization with per-tensor/per-block scaling; C++ Zone 2 (`bdi_codec.cuh`) remains strictly lossless BDI/ZERO/RAW.
3. **AI Tensor Classification:** *(Implemented in Python `metadata.py` / `controller.py`)*
   - Python classifies weights, activations, gradients, optimizer states, KV cache, attention, embeddings, and temp buffers; C++ `Runtime` operates on raw typed/untimed byte buffers (`BdiDomain` + `CompressionHint` + `ExtentHint`).
4. **PyTorch Training & Inference Integration Scope:** *(Extended in Python `training.py`, `kv_cache.py`, `inference.py`)*
   - Optimizer offloading (`PagedAdamW`) and `PagedKVCache` + `OffloadedCausalAttentionBlock` are now implemented and verified; Hugging Face `transformers` direct integration remains unverified locally because `transformers` is not installed.
5. **Unverified Build & Kernel Paths:** *(Open)*
   - `nvcc` (`USE_NVRTC=0`) is not installed locally; only `USE_NVRTC=1` has been compiled and executed.
   - `SYS_io_uring_setup` returns `ENOSYS` in the test container, leaving the `io_uring` path unverified on bare metal (`pread`/`pwrite` fallback verified).
6. **YAML Configuration & `vramx` CLI:** *(Implemented in Python `config.py` & `cli.py` / `bin/vramx`)*
7. **Monolithic `runtime.cu`:** *(Open)*
   - `runtime.cu` combines CUDA driver/NVRTC helpers, `HostSlabPool`, Clock-Pro eviction, triple-buffered DMA, and linear ingest/materialize orchestration in one file.
8. **Unused `CODEC_DELTA_XOR` Stub:** *(Open)*
   - `VramxCodec::CODEC_DELTA_XOR = 2u` is reserved in `vramx_pte.cuh` and referenced in docs, but has no encoder/decoder in `bdi_codec.cuh` or `page_view.cuh`.
