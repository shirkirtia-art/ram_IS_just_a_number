# Known Limitations & Honest Verification Boundaries (VRAMX-AI 3.0)

1. **Multi-GPU Hardware (`device_count >= 2`) — `NOT TESTED`:**
   - The verification host contains one physical GPU (`NVIDIA GeForce RTX 2050`, `3,770.6 MiB`). Per-device CUDA stream indexing and `@unittest.skipUnless(device_count >= 2)` cross-device tests are implemented in [`python/vramx/controller.py`](file:///home/ciphyrtech/RAM/python/vramx/controller.py) and [`tests/test_multi_gpu_and_capacities.py`](file:///home/ciphyrtech/RAM/tests/test_multi_gpu_and_capacities.py), and remain **unverified** on multi-GPU servers.
2. **Broken Host `torchvision` Wheel — `UNSUPPORTED`:**
   - Installed `torchvision 0.29.1` (requiring `torch >= 2.14.0`) raises `RuntimeError: operator torchvision::nms does not exist` against PyTorch `2.12.0+cu130`. `vramx.integrations.huggingface` isolates this automatically so text CausalLMs load cleanly without system package changes, while vision/multimodal models remain unsupported until `torchvision` is aligned.
3. **`transformers 5.27.1` Offline Training Hub-Kernels Hook:**
   - Calling `.train()` on a `transformers 5.x` model attempts to query `huggingface.co/kernels-community` unless `use_kernels=False` is set. `VramxHFAdapter` and `load_causal_lm` disable Hub kernel downloads by default (`use_kernels=False`, `disable_hub_kernels=True`) so air-gapped training works reliably.
4. **Weight-Offloaded Decoding Latency (`weight_offload=True`):**
   - Streaming every decoder layer's weights over PCIe per token reduces total GPU VRAM sharply (`1,140.36 -> 474.62 MiB` on `Qwen2.5-0.5B`), but limits decode throughput to PCIe transfer rates (`4.48 tok/s` vs `82.11 tok/s` GPU-resident weights). Use `weight_offload=True` only when weights exceed physical VRAM.
5. **Small-Workload Host Offload Latency:**
   - Models and caches that easily fit in VRAM (`22.62 MiB` MLP or `1.69 MiB` KV cache) run faster natively (`6.24 ms` vs `31.10 ms` per step). Offloading yields net gains when activations/weights/KV approach or exceed VRAM (`SmolLM2-135M` training saves `269.74 MiB`; `12,288`-token KV shrinks peak VRAM `4.45x`; `~6.0 GiB` over-VRAM backprop succeeds where Native PyTorch OOMs).
6. **`nvcc` (`USE_NVRTC=0`) & Linux `io_uring` Paths — `NOT TESTED` Locally:**
   - `nvcc` is not installed locally (configured in `.github/workflows/build.yml`; `USE_NVRTC=1` passes all C++/CUDA suites), and `SYS_io_uring_setup` returns `ENOSYS` in this kernel (POSIX `pread`/`pwrite` fallback passes cleanly).
7. **Unacceptable Lossy Regimes (`EXPERIMENTAL` / Do Not Enable in Prod):**
   - `INT8` optimizer state quantization (`vramx_opt_int8_experimental`) diverges over 40 steps (`max_param_diff = 9.135`, `max_loss_curve_diff = 0.709`). Use strict lossless defaults (`lossless_default=True`) or opt-in `FP8_E4M3` only when validated.
   - `LowRankSVDCompressor` and `SharedBasisTileCompressor` degrade CausalLM perplexity severely without basis-aware fine-tuning, and `pure_vram_1t_engine` is an experimental addressing prototype rather than a trained 1T LLM.
8. **Host `glibc` Malloc Arena Retention on First HF Load:**
   - Initial import/loading of `transformers` and Hugging Face tokenizers increases baseline RSS (`~531 -> 1,729 MiB`), after which repeated model load/generate/close cycles remain stable (`1,956 -> 1,889 -> 1,906 MiB` RSS; `0.000 MiB` CUDA alloc delta).
9. **Stubbed `CODEC_DELTA_XOR` Enum:**
   - `VramxCodec::CODEC_DELTA_XOR = 2u` in C++ remains unimplemented (`page_view.cuh` rejects unknown Zone 2 codecs); Zone 3/4 Python compression uses `LZ4`, `ZSTD`, `ZERO_PAGE`, and `RAW`.
