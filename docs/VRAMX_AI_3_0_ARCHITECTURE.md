# VRAMX-AI 3.0 — System Architecture

## Verification Status Key

| Component / Capability | Status | Scope & Notes |
| :--- | :--- | :--- |
| 4-Tier Memory Controller (`Zone 1..4`, pinned `HostSlabPool`, `Zone4DiskStore` / `DiskSlabPool`) | **VERIFIED** | Hardware verified on RTX 2050 (`sm_86`, CUDA `13.0`, PyTorch `2.12.0+cu130`) |
| Contiguous & Non-Contiguous Stride Preservation (`orig_stride` / `restore_tensor_stride`) | **VERIFIED** | Fixes cuBLAS layout shifts (`PurePyTorchResNet` `0.0` Step-0 grad rel L2) |
| Transactional Tier Transitions & Interrupted SSD Rollback | **VERIFIED** | Atomic stage-before-free + extent reclaim on `EIO`/`ENOSPC`/CRC errors |
| Hugging Face `AutoModelForCausalLM` + `VramxDynamicCache` + `SafeTensors` | **VERIFIED** | Tested on `HuggingFaceTB/SmolLM2-135M` (`LlamaForCausalLM`) & `Qwen/Qwen2.5-0.5B` (`Qwen2ForCausalLM`) |
| `PagedAdamW` Checkpointing (`state_dict`/`load_state_dict`) & Training Resume | **VERIFIED** | `0.0` loss/weight resume diff on `SmolLM2-135M` & 40-step x 2-seed CausalLM |
| CPU-Only Execution Fallback | **VERIFIED** | `test_cpu_fallback_and_device_accounting` passed end-to-end on `cpu` |
| Multi-GPU Cross-Device (`>= 2` GPUs) | **NOT TESTED** | Single RTX 2050 host; tests gated with `@unittest.skipUnless(device_count >= 2)` |
| `nvcc` (`USE_NVRTC=0`) Compilation Path | **NOT TESTED** | `nvcc` not installed locally (`USE_NVRTC=1` verified; CI configured in `.github/workflows/build.yml`) |
| Linux `io_uring` Raw Syscall Path (`DiskSlabPool`) | **NOT TESTED** | `SYS_io_uring_setup` returns `ENOSYS` in kernel container; POSIX `pread`/`pwrite` fallback verified |
| `torchvision` Vision Transforms Integration | **UNSUPPORTED (ENV ABI)** | Local `torchvision 0.29.1` expects `torch >= 2.14.0` (`nms` error); guarded cleanly inside `huggingface.py` |
| Learned Weight Compression (`CodebookVQ`, `LowRankSVD`, `SharedBasisTile`) & `pure_vram_1t_engine` | **EXPERIMENTAL** | Isolated behind `enable_experimental=True`; synthetic/uncalibrated modes unfit for drop-in inference |

## 1. Architecture Overview

VRAMX-AI 3.0 preserves the dual-layer design of `libvramx` (C++/CUDA NVRTC runtime, 256 KiB super-slabs, warp-private BDI codecs, `libvramx.so` C ABI) beneath the Python `UnifiedMemoryController` and Hugging Face / PyTorch orchestration layer (`python/vramx/integrations/huggingface.py`):

```mermaid
flowchart TB
    HF["Hugging Face AutoModelForCausalLM / PyTorch Module"] --> Adapter["VramxHFAdapter & training.py (ai_saved_tensors_hooks, PagedAdamW)"]
    HF --> KV["VramxDynamicCache (Cache / CacheLayerMixin) -> PagedKVCache"]
    Adapter --> UMC["UnifiedMemoryController (per-device streams, transactional move_to_tier, orig_stride)"]
    KV --> UMC
    UMC --> Codec["CodecPolicyEngine (ZERO_PAGE, BDI, LZ4, ZSTD, opt-in FP8/INT8/NF4, RAW fallback)"]
    UMC --> Sched["EvictionScheduler (WORKLOAD_AWARE, CLOCK_PRO, LRU, LFU, ARC) + PrefetchScheduler"]
    UMC --> Z1["Zone 1: Hot GPU Tensor / Scratchpad"]
    UMC --> Z2["Zone 2: Compressed GPU (BDI / GPU FP8 / INT8 / NF4)"]
    UMC --> Z3["Zone 3: Reusable Pinned Host Pool + VXAC Blobs"]
    UMC --> Z4["Zone 4: Zone4DiskStore (VXZ4 CRC32 + atomic rollback) / C DiskSlabPool"]
```

## 2. Key 3.0 Architectural Upgrades

1. **Exact Layout & Stride Preservation (`metadata.py`, `codecs.py`, `controller.py`):**
   - `is_safe_strided_layout()` and `restore_tensor_stride()` record and restore dense non-contiguous layouts (such as transposed `Linear.weight.t()` `(N, K)` stride `(1, N)`) via `torch.empty_strided`, eliminating cuBLAS GEMM layout drift on backward passes.
2. **Hugging Face `transformers 5.x` + `SafeTensors` Adapter (`python/vramx/integrations/huggingface.py`):**
   - `VramxDynamicLayer(CacheLayerMixin)` and `VramxDynamicCache(Cache)` implement the full `Cache` contract (`update`, `get_seq_length`, `get_mask_sizes`, `crop`, `batch_repeat_interleave`, `batch_select_indices`, `reorder_cache`, `reset`), working directly with `model.generate()` and multi-turn KV reuse without patching model attention code.
   - `VramxHFAdapter` supports native passthrough (`enabled=False`), KV tiering, activation offloading, optional decoder-layer weight offloading (`weight_offload=True`), broken-`torchvision` ABI isolation, `use_kernels=False` offline safety in `transformers 5.27.1`, and `safetensors.torch.save_model`/`load_model` tied-weight checkpoints.
3. **Complete Optimizer Checkpointing (`PagedAdamW` in `training.py`):**
   - `PagedAdamW` matches PyTorch `_single_tensor_adam` update ordering (`exp_avg.lerp_(grad, 1 - beta1)`) and overrides `state_dict()`/`load_state_dict()` to materialize and restore offloaded `exp_avg`/`exp_avg_sq` tensors across Zone 3/4.
4. **Transactional Tier & Disk Recovery (`controller.py`):**
   - `move_to_tier()` and `update_tensor()` allocate/write the destination tier before releasing the source payload, while `Zone4DiskStore.write_blob()` rolls back tentatively claimed file offsets on `OSError`/`ENOSPC`.
5. **Per-Device Stream Routing (`controller.py`):**
   - `_get_prefetch_stream(dev)` and `_get_d2h_stream(dev)` lazily index CUDA streams per device index instead of pinning all tensors to `cuda:0`, and `get_tensor(..., device=...)` honors device conversion even on prefetched cache hits.
