# Technical Debt & Architectural Limitations

1. **Single-Codec Lock-In Across Tiers:**
   - Zone 2, Zone 3 (`HostSlabPool`), and Zone 4 (`DiskSlabPool`) all store the exact same GPU-produced BDI/RAW 4 KB slabs. Host RAM and NVMe SSD cannot leverage CPU-efficient codecs (`LZ4`, `Zstandard`) or larger-block compression when beneficial.
2. **No Lossy / Quantization-Aware Storage:**
   - Only lossless BDI (`U32`/`I32`/`F32`), zero-page elision, and `RAW_4KB` exist. There is no optional `INT8`, `FP8`, or `NF4` quantization with per-tensor/per-block scaling metadata.
3. **No AI Tensor Classification:**
   - `libvramx` treats all buffers uniformly (`BdiDomain` + `CompressionHint` + `ExtentHint`). It does not distinguish model weights, activations, gradients, optimizer states, KV cache, or temporary buffers.
4. **Limited PyTorch Training & Inference Scope:**
   - `python/vramx/__init__.py` supports activation offloading (`saved_tensors_hooks`, `OffloadedSequential`, `offload_module`), but lacks optimizer-state offloading, paged/quantized KV-cache management, and Hugging Face / Transformer attention integration.
5. **Unverified Build & Kernel Paths:**
   - `nvcc` (`USE_NVRTC=0`) is not installed locally; only `USE_NVRTC=1` has been compiled and executed.
   - `SYS_io_uring_setup` returns `ENOSYS` in the test container, leaving the `io_uring` path unverified on bare metal.
6. **Observability & Configuration:**
   - No YAML configuration loader and no `vramx` CLI (`vramx info`, `vramx memory`, `vramx compression`, `vramx benchmark`).
7. **Monolithic `runtime.cu`:**
   - `runtime.cu` (~3,900+ lines) combines CUDA driver/NVRTC helpers, `HostSlabPool`, Clock-Pro eviction, triple-buffered DMA, and linear ingest/materialize orchestration in one file.
8. **Unused `CODEC_DELTA_XOR` Stub:**
   - `VramxCodec::CODEC_DELTA_XOR = 2u` is reserved in `vramx_pte.cuh` and referenced in docs, but has no encoder/decoder in `bdi_codec.cuh` or `page_view.cuh`.
