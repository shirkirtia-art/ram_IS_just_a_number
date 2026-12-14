# Known Limitations & Honest Verification Boundaries

1. **Small-Workload CPU Codec & Offload Latency:**
   - Python-side `LZ4`/`ZSTD`/`CRC32` compression and per-parameter `PagedAdamW` staging add host/PCIe latency on small models that already fit inside VRAM (`134.54 ms` vs `28.26 ms` native on `22.62 MiB` MLP weights; `76.6 tok/s` vs `621.8 tok/s` on `288`-token short KV decode). Offloading pays off strictly when model/activation/context footprints approach or exceed physical VRAM (verified at `~6.0 GiB` backprop and `12,288`-token KV scaling).
2. **`transformers` Package Not Installed Locally:**
   - Hugging Face `transformers` (`DynamicCache`, pretrained LLM checkpoint loops) is absent in the test environment; `OffloadedCausalAttentionBlock`, `PagedKVCache`, and `LLMInferenceEngine` are verified with native PyTorch tensors and a locally trained `TinyCausalLM`, not live Hugging Face model weights.
3. **`nvcc` (`USE_NVRTC=0`) Build Path Locally Unverified:**
   - All C++/CUDA tests and `libvramx.so` compiled and passed with `USE_NVRTC=1` (`g++` + `libnvrtc.so.13`). Because `nvcc` is not installed in the container, `USE_NVRTC=0` compilation (`sm_80`, `sm_86`, `sm_89`) is configured in `.github/workflows/build.yml` and statically audited, pending a CI runner with CUDA Toolkit.
4. **Linux `io_uring` `ENOSYS` in Container Kernel:**
   - `SYS_io_uring_setup` returns `ENOSYS` in this container environment (`io_uring_active=False`), so C++ `DiskSlabPool` (`disk_pool.hpp`) automatically uses its verified POSIX `pread`/`pwrite` fallback.
5. **Opt-In Quantization Sensitivity:**
   - Enabling lossy quantization on BOTH saved activations (`FP8`) AND AdamW first/second moments (`INT8`) introduces measurable parameter divergence (`max_param_diff=0.410` over 5 steps in `bench_vramx_ai.py`). Strict lossless mode (`lossless_default=True`) should remain enabled during precision-sensitive training unless explicitly evaluated.
6. **Experimental Learned Compression Accuracy:**
   - Post-hoc `LowRankSVDCompressor` (`rank_ratio=0.25`) and `SharedBasisTileCompressor` (`32` tiles) degrade perplexity sharply (`304.45` and `144.84` vs `20.22` dense baseline) when applied without quantization-aware/basis-aware fine-tuning. `pure_vram_1t_engine` demonstrates synthetic macro-tile addressing and is **not** a trained 1T language model.
7. **Stubbed `CODEC_DELTA_XOR` Enum:**
   - `VramxCodec::CODEC_DELTA_XOR = 2u` remains unimplemented in C++ `bdi_codec.cuh` (`page_view.cuh` rejects unknown Zone 2 codecs); Python Zone 3/4 uses `LZ4`/`ZSTD`/`ZERO_PAGE`/`RAW` instead.
