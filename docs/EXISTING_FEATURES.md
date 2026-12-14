# Existing Features Classification

Every feature below is classified strictly based on direct source inspection and execution on `main` (`v3.7-nvme-pytorch`).

| Feature | Location | Status | Notes |
| :--- | :--- | :--- | :--- |
| 8-byte union `VramxPTE` & 16-entry SMEM TLB | `vramx_pte.cuh` | **Implemented and verified** | `test_phase1` (`87.50%` TLB hit rate in `test_phase2`) |
| Lock-free 256 KiB Zone 2 super-slab allocator & `DeferredFreeQueue` | `slab_alloc.cuh` | **Implemented and verified** | `131,072` concurrent ops, `0` failures (`test_phase1`) |
| Warp BDI (`U32`/`I32`/`F32`), zero-page elision, 32-word entropy gate & `1.40x` gain gate | `bdi_codec.cuh`, `page_view.cuh` | **Implemented and verified** | `2.67x–10.67x` structured, `1.00x` `RAW_4KB` fallback (`test_phase2`) |
| `RES_NATIVE_DIRECT` fast path & seamless VRAM-pressure demotion | `runtime.cu`, `runtime.hpp` | **Implemented and verified** | `1.00x–1.01x` native parity on `2–3 GiB` (`test_phase3`, `bench_suite`) |
| 64 KB / 256 KB contiguous extent batching (`ExtentHint`) | `runtime.cu`, `runtime_kernels.cuh` | **Implemented and verified** | `test_phase3` Test 4b |
| Clock-Pro + cost-weighted Zone 2 -> Host eviction | `runtime.cu` | **Implemented and verified** | `test_phase3` Test 4a |
| Triple-buffered async PCIe staging (`h2d_stream`, `d2h_stream`, `compute_stream`) | `runtime.cu` | **Implemented and verified** | `bench_suite` (`2` async copy engines, `1.71–1.77 GB/s`) |
| `DeviceCapabilities` multi-GPU auto-sizing & simulated `8G`/`24G`/`80G` profiles | `runtime.cu`, `runtime.hpp` | **Implemented and verified** | `test_phase3` Test 5a |
| Transactional PTE rollback & fault-injection hooks | `runtime.cu`, `test_phase3.cu` | **Implemented and verified** | `test_phase3` Test 5bc, Test 5d, Test 6 |
| `HostSlabPool` O(1) cross-class super-slab recycling | `runtime.cu` | **Implemented and verified** | `test_phase3` Test 6 |
| Tier-4 NVMe `DiskSlabPool` (`pread`/`pwrite` fallback path) | `disk_pool.hpp`, `runtime.cu` | **Implemented and verified** | `7,718.3 ms` on `20.0 GiB` Jacobi, `0` bit diffs |
| Tier-4 NVMe `DiskSlabPool` (`io_uring` raw syscall path) | `disk_pool.hpp` | **Implemented but unverified** | `SYS_io_uring_setup` returns `ENOSYS` in test container |
| `nvcc` (`USE_NVRTC=0`) build path & `.github/workflows/build.yml` | `Makefile`, `.github/workflows/build.yml` | **Implemented but unverified** | `nvcc` not installed locally; statically audited |
| `libvramx.so` C ABI (`vramx_c_api.h/.cpp`) | `vramx_c_api.h`, `vramx_c_api.cpp` | **Implemented and verified** | Built via `make shared`, exercised by PyTorch |
| PyTorch `Runtime`, `allocate`, `saved_tensors_hooks`, `OffloadedSequential`, `offload_module` | `python/vramx/__init__.py`, `tools/verify_pytorch_vramx.py` | **Implemented and verified** | `~6.0 GiB` backprop at `1,168.3 MiB` peak VRAM, `0.00e+00` grad diff |
| `512x512` `SharedBasisMacroSlab`, `pure_vram_1t_engine`, `.vramx1t` checkpoint format (`vramx_ckpt.hpp`) | `shared_basis_1t.cuh`, `pure_vram_1t_engine.cu`, `vramx_ckpt.hpp` | **Experimental** | Pool-scale data-path & CUDA Graph demo, not a trained 1T LLM |
| FAT+STE calibration, Q4 equal-bytes benchmark, `--post-hoc-hf` exporter | `tools/calibrate_and_verify.py`, `tools/fat_export.py` | **Experimental** | Verified on calibrated synthetic & random-weight `SmolLM2-135M` fixture; real pretrained checkpoint eval open (Issue #2) |
| `CODEC_DELTA_XOR` sequential delta + XOR packing enum (`VramxCodec::CODEC_DELTA_XOR = 2u`) | `vramx_pte.cuh`, `page_view.cuh` | **Proposed but not implemented** | Declared in `VramxCodec` enum; `page_view.cuh` rejects non-`RAW`/`BDI` Zone 2 codecs |
| Modular multi-codec framework (`LZ4`, `Zstandard`, `INT8`/`FP8`/`NF4`) | — | **Proposed but not implemented** | Target of Milestone 2–4 |
| AI tensor classification (weights/activations/grads/optimizer/KV cache) | — | **Proposed but not implemented** | Target of Milestone 4 |
| Optimizer-state offloading & LLM KV-cache paging/quantization | — | **Proposed but not implemented** | Target of Milestone 5–6 |
| YAML config system & `vramx` CLI monitoring tool | — | **Proposed but not implemented** | Target of Milestone 9 / Phase 10–11 |
