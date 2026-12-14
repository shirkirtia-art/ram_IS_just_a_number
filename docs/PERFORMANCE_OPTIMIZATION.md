# VRAMX-AI 2.0 — Performance Profiling & Optimization Report

## 1. Root-Cause Profiling (`tools/profile_vramx_ai.py`)

Profiling the pre-optimization `feature/vramx-ai` codebase (`daf4543`) on the `10`-layer MLP (`H=768`, `B=64`) and `6`-layer GQA LLM (`256+16` tokens) identified exact time sinks:

| Profile Component | Baseline (`daf4543`) | Optimized (`VRAMX-AI 2.0`) | Root Cause Fixed |
| :--- | ---: | ---: | :--- |
| Training `step_wall_ms` (instrumented) | `144.27 ms` | **`42.14 ms`** (**3.42x**) | Decision cache ordering, pooled pinned DMA, `update_tensor`, small-param threshold |
| Training `step_ms` (uninstrumented `Complete`) | `90.85 ms` (`134.54 ms` initial) | **`29.71 ms`** (**3.06x**) | Eliminated `codec_compress` (`90.39 ms -> 0 ms`) + syncs on dense FP32 states |
| Optimizer `opt_step_total_ms` | `80.90 ms` (`44` puts/gets) | **`10.06 ms`** (**8.04x**) | `PagedAdamW` persistent `update_tensor`, `min_offload_bytes=16384`, lookahead prefetch |
| `get_activation_ms` + `get_optimizer_state_ms` | `40.25 ms` | **`4.79 ms`** (**8.40x**) | Async pinned `copy_(..., non_blocking=True)` + LIFO backward prefetch |
| KV `decode_16_steps_ms` (instrumented) | `230.14 ms` (`69.5 tok/s`) | **`76.07 ms`** (**`210.3 tok/s`**) | Batched GPU Z2 & pinned Z3 `_dequant_fp8_run`, O(1) incremental rebalance |
| KV `ctrl_materialize` calls / ms | `3,110` / `145.53 ms` | **`104` / `4.97 ms`** (**29.3x**) | Eliminated GPU->CPU->GPU Zone 2 bounce & coalesced block reads |

### Transfer Primitives (`3.0 MiB` FP32 `med_3mb_fp32`)
- Uncached `analyze_tensor()`: `0.1331 ms` (`0.3582 ms` on `48 KiB` due to CUDA D2H sync).
- Pageable roundtrip (`.cpu().numpy().tobytes()` + CRC32 + `np.frombuffer().copy().to(cuda)`): **`4.7301 ms`**
- Pre-allocated `PinnedHostPool` non-blocking roundtrip: **`0.9644 ms`** (**`4.90x` faster**)

## 2. Implemented Optimizations & Tradeoffs

1. **Cache-First Decision Routing (`python/vramx/codecs.py`):**
   - Checked `(role, dtype, shape, tier, lossless_required, precision_policy, is_recent_token, pressure_bucket)` **before** calling `analyze_tensor()`, cutting steady-state decision latency from `0.3671 ms` -> `0.00114 ms` (**`322.6x`**). Fixed async-stream caching-allocator race hazards via explicit `src.record_stream(self._d2h_stream)` / `out.record_stream(cur_st)`.
2. **Stream-Safe `PinnedHostPool` + Async DMA (`python/vramx/controller.py`):**
   - Replaced per-step pageable byte allocations with size-bucketed page-locked `pin_memory=True` buffers synchronized cleanly via CUDA `Event`s (`d2h_event`, `h2d_event`), capturing `caller_st` outside `with torch.cuda.stream(self._d2h_stream):` so D2H waits strictly on producer kernels.
3. **Eliminated GPU-CPU-GPU Bounces (`python/vramx/controller.py`):**
   - `ZONE2_COMPRESSED_GPU` quantization (`FP8`/`INT8`/`NF4`) runs directly on CUDA tensors (`rec.gpu_quant`).
   - `ZONE3 -> ZONE4_SSD` eviction reads directly from CPU `rec.pinned_host` / `rec.host_blob` instead of pulling evicted data back onto GPU before disk write.
4. **In-Place Optimizer State Reuse & Selective Offload (`python/vramx/training.py`):**
   - Added `UnifiedMemoryController.update_tensor()` to overwrite existing Zone 3 pinned `m`/`v` slabs in place with lookahead prefetch of `param[i+1]`, and kept tiny bias/norm tensors `< 16 KiB` (`min_offload_bytes=16384`) on GPU.
5. **Coalesced Multi-Block KV Dequantization (`python/vramx/kv_cache.py`):**
   - Rebalanced layers from newest to oldest breaking early at already-settled Zone 3/4 cold boundaries, and stacked contiguous Zone 2/Zone 3 `FP8_E4M3` and Zone 3 `RAW` runs into single H2D/kernel dispatches (`_dequant_fp8_run`), jumping Zone 3/Zone 2 KV inference from `71.5 -> 242.0 tok/s` (`FP8`) and `156.1 -> 438.0 tok/s` (`Lossless`).

## 3. Adaptive Compression Cost-Model Evaluation (`benchmarks/study1_policy_quality.json`)

| Dataset (`16 MiB` except `rand_u8` `4 MiB`) | Cost Model (Low P) | Cost Model (High P=`0.85`) | Forced `ZSTD` | Forced `LZ4` | Zone 4 SSD |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dense_fp32_opt` | `RAW` (`1.00x`, `15.37 ms`) | `RAW` (`1.00x`, **`5.40 ms`**) | `RAW` fallback (`63.23 ms`) | `RAW` fallback (`48.65 ms`) | `ZSTD` (`1.08x`, `73.84 ms`) |
| `semi_sparse_grad_60` | `RAW` (`1.00x`, **`5.48 ms`**) | **`LZ4` (`1.53x`, `92.33 ms`)** | `ZSTD` (`1.92x`, `115.17 ms`) | `LZ4` (`1.53x`, `84.65 ms`) | `ZSTD` (`1.92x`, `98.94 ms`) |
| `sparse_grad_90` | `LZ4` (`2.69x`, `44.26 ms`) | `LZ4` (`2.69x`, `44.61 ms`) | `ZSTD` (`4.36x`, `80.85 ms`) | `LZ4` (`2.69x`, `44.26 ms`) | `ZSTD` (`4.36x`, `81.48 ms`) |
| `structured_int32` | `LZ4` (`226.77x`, `20.52 ms`) | `LZ4` (`226.77x`, `21.88 ms`) | `ZSTD` (`2924.9x`, `24.57 ms`) | `LZ4` (`226.77x`, `19.48 ms`) | `ZSTD` (`2924.9x`, `29.75 ms`) |
| `incomp_rand_u8` | `RAW` (`1.00x`, `4.47 ms`) | `RAW` (`1.00x`, **`1.49 ms`**) | `RAW` (`9.45 ms`) | `RAW` (`6.10 ms`) | `RAW` (`1.00x`, `5.40 ms`) |

**No-Expansion Threshold Sweep** on marginal `1.148x` float data (`1024x1024`): thresholds `0.98` and `0.90` retain `ZSTD` (`10.17 ms` / `10.10 ms`, saving `12.9%` RAM), while `0.85` / `0.75` reject CPU compression to `RAW` (`8.31 ms` / `8.05 ms`). Therefore keeping `0.90` for Host under pressure and `0.98` for slow SSD while using `CodecCostModel` latency gating at low Host pressure is empirically sound.
