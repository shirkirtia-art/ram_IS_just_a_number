# `libvramx` v3.3 — Compressed GPU Virtual Memory & Macro-Tile Data-Path Framing

## 1. Honest Scope, Primary Contribution & Hardware Constraints

`libvramx` targets a **4 GB NVIDIA RTX 2050 (`sm_86`)** (compiled and verified via `NVRTC`, `-DVRAMX_USE_NVRTC`) and strictly separates two layers:

1. **Primary Verified Contribution — Compressed GPU Virtual-Memory Runtime (`v2.1` / `v3.x`):**
   Whole-4 KB-page warp BDI compression, direct SMEM-to-Zone-2 commits (`commit_smem_page`), and double-buffered host spillover extend effective working sets to `2.0–12.0 GiB` on a `4 GB` GPU. Native `cudaMalloc` (and prefetched Unified Memory) wins whenever data fits inside physical `4 GB` VRAM (`<= 3 GiB`) or is incompressible (`0.04x–0.17x` on random noise); `libvramx` leads across **tested over-VRAM (`>= 6.0 GiB`) compressible workloads** by preventing Unified Memory PCIe page-fault thrashing (`153.25x` over `UM-Pref` on `12.0 GiB` Graph Traversal, `2.13x` on `12.0 GiB` Radix Sort, `1.90x` on `6.0 GiB` 3D Jacobi Stencil, `1.01x` on `12.0 GiB` 3D Jacobi Stencil).
   - **Decoupled Headroom & Overlapped Prefetch (`v3.3`, `runtime.cu`):** `evict_cold_batch` uses a dedicated copy-stream `d_evict_df_queues` and `reclaim_evict_deferred_on_copy` inside `ensure_zone2_headroom`, avoiding full `sync_compute()` / `sync_copy()` serialization unless cold eviction yields zero candidates and a specific batch `compute_done` event must settle (cutting `12.0 GiB` Radix Sort latency from `8.11 s` to `5.52 s` and `12.0 GiB` Jacobi Stencil from `4.26 s` to `3.55 s`).
2. **Experimental Research Track — Pool-Scale `512x512` Macro-Tile Data-Path Demo (`v3.3-honest-baseline`):**
   Allocates a `3,814,698`-slab pool (`1,862.65 MiB` physical Zone 2 payload = **`15.6 Gbit` stored entropy / bit budget equivalent to a `~3.9B` 4-bit model**, representing `1.0000 x 10^12` logical entries at `0.015625 BPW` = `512 B` per `512x512` matrix) with strict `host_pool_bytes = 0 B`, `staging_bytes = 0 B`, and `zone1_frames = 0`. Per decoded token, `64` sequential layers route `449` active slabs (**`117.7M` active logical weights / `224.5 KiB` read per token**) inside a `194`-node CUDA Graph. This is a **data-path & throughput prototype, not a trained 1T LLM**.
   - **Latency-Bound Regime:** On the RTX 2050, `~2.8 Exec GFLOP/s` (`M=1`, `3.39 ms/step`) and `~10.8 Exec GFLOP/s` (`M=4`, `3.51 ms/step`, `+3.6%` step overhead) reflect **kernel-launch / sequential dependency latency** across `194` graph nodes rather than compute-saturated execution.

---

## 2. True `512x512` Macro-Tile Codec & Equal-Bytes Plain 4-Bit Comparison (`shared_basis_1t.cuh`)

Each `512x512` tile $W \in \mathbb{R}^{512 \times 512}$ (`262,144` entries) is approximated over a `128 KiB` 512-bit `SharedBinaryDictionary` ($B_U, B_V \in \{-1, +1\}^{512 \times 1024}$) using `SharedBasisMacroSlab` (`416 B` payload quantized to `16` bursts = **`512 B` = `0.015625 BPW`**):
- `16 B` header (`magic = 0x53423532u`, `rank <= 8`, `num_outliers <= 48`, reserved),
- `48 B` basis indices & mixing scalars (`u_idx[8]`, `v_idx[8]`, `lambda_fp16[8]`),
- `64 B` block-of-16 OCP FP8 `E4M3FN` channel scales (`h_scale_fp8[32]`, `g_scale_fp8[32]`),
- `288 B` sparse FP16 residual (`out_rc[48]` `(row << 9) | col`, `out_val_fp16[48]`).

### 2.1 Equal-Bytes Tradeoff (`512 B/tile` MacroSlab vs. `0.50 B/w` Plain 4-Bit)

Under the **exact same `1,862.6 MiB` VRAM byte budget (`0 B` Host RAM)**:
- **Structured `SharedBasisMacroSlab` (`0.015625 BPW`):** holds `3,814,698` tiles (`1.0000 x 10^12` logical params), reading `224.5 KiB/tok` across `449` tiles (`3.390 ms` at `M=1` / `3.513 ms` at `M=4`). It achieves `RelMSE = 0.000000` on structured low-rank + heavy-tail weights, **whereas post-hoc without FAT on dense unstructured Gaussian `N(0, 0.02^2)` weights it retains only `CosSim = 0.05895` (`RelMSE = 0.9965`)**.
- **Plain 4-Bit (`4.0 BPW` / `0.50 B/w`, `plain_int4_gemv_512x512_cta`):** holds `14,901` tiles (**`3.906B` weights**) in `1,862.62 MiB`. At an equal `512 B/tile` budget (`32x31` block), 4-bit also degrades (`CosSim = 0.066..0.081`); at `256x` larger per-tile bytes (`131,072 B/tile`), full 4-bit preserves dense Gaussian matrices (`CosSim = 0.97957`, `RelMSE = 0.0421`), requiring `56.13 MiB/tok` and `40.37 ms` (`M=1`) / `145.54 ms` (`M=4`) for a `449`-tile 64-layer topology (`0.224 ms` / `0.837 ms` for equal `256 KiB` active bytes across `2` tiles).

---

## 3. Disjoint Calibration, Post-Hoc HF Streaming & Parity (`tools/calibrate_and_verify.py`)

1. **Leak-Free Train/Validation Protocol:** Corpus files are sliced into `2,048`-byte chunks separated by `256`-byte guard bands, partitioned strictly `80% train / 20% val` (`global_blk_idx % 5 == 0`), deduplicated against 64-byte substring overlap, with Hessian calibration sampled exclusively from `train_seqs`.
2. **Converged Dense Baseline Comparison:** Dense FP32 trains cleanly (`fat_mix = 0.0`, cosine LR) to `Val PPL = 10.410`, outperforming quantized variants honestly (`Post-Hoc Macro 0.0156 BPW = 514.232`, `Q4 Equal-Bytes 512 B = 262.075`, `FAT+STE Macro = 15.438`, `Q4 Full-Tile 128 KiB = 10.485`).
3. **Zero-Retrain `--post-hoc-hf` Mode:** Streams single or sharded `.safetensors` HF Llama/SmolLM2/Qwen2 checkpoints layer-by-layer onto `4 GB` VRAM (padded cleanly to `512` multiples, GQA/tied embeddings, optional `tokenizer.json`, exact `0.0` FP8 scales on padding blocks), reporting per-layer reconstruction metrics and C++/CUDA parity (`max_abs_err <= 2.6e-6`, `MinLayerCos = 1.000000`).
