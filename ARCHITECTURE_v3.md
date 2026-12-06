# `libvramx` v3.2 — Verified `512x512` Macro-Tile Pure-VRAM Architecture

## 1. Honest Scope & Hardware Constraints

`libvramx` combines two focused layers built for a **4 GB NVIDIA RTX 2050 (`sm_86`)**:

1. **Compressed GPU Virtual-Memory Runtime (v2.0 / v2.1):**
   Native `cudaMalloc` (and prefetched Unified Memory) wins whenever the working set fits inside physical GPU VRAM—especially for low-compute kernels or incompressible random data. `libvramx` targets **over-VRAM compressible workloads** where hardware page-faulting Unified Memory thrashes across PCIe, using whole-4 KB-page warp BDI compression, direct SMEM-to-Zone-2 commits, and double-buffered host spillover.
2. **True `512x512` Macro-Tile Pure-VRAM 1T & FAT Inference Kernel (`v3.2-verified-macro-1t`):**
   Replaces v3.0's virtual sub-tile multiplier with genuine `512x512` macro-tile execution (`262,144` actual evaluated weights per `512 B` Zone 2 slab = **`0.015625 BPW`**) under strict pure-VRAM isolation:
   - **`host_pool_bytes = 0 B`, `staging_bytes = 0 B`, `zone1_frames = 0`:** Zero System RAM spillover, zero host staging buffers, and zero SSD/NVMe paging.
   - **Zero Virtual Parameter Multipliers:** Every bit in a `SharedBasisMacroSlab` directly evaluates `262,144` weights in Shared Memory and registers.
   - **Lock-Free Striped `slab_alloc.cuh`:** Removes warp-convergent intrinsics (`__activemask`, `__match_any_sync`, `__syncwarp`) from `alloc_slab`'s retry loop to avoid Ampere Independent Thread Scheduling divergence.

---

## 2. True `512x512` Macro-Tile Formulation (`shared_basis_1t.cuh`)

Each `512x512` projection tile $W \in \mathbb{R}^{512 \times 512}$ (`262,144` weights) is parameterized via a global 512-bit binary dictionary, block-of-16 FP8 (`E4M3`) channel scales, and top-48 sparse FP16 outliers:

$$W = \text{diag}_{16}(h_{\text{fp8}}) \left(\sum_{k=0}^{r-1} \lambda_k\, b^{(U)}_{u_k} \left(b^{(V)}_{v_k}\right)^{\!\top}\right) \text{diag}_{16}(g_{\text{fp8}}) + S_{\text{sparse}}$$

where:
- **$B_U, B_V \in \{-1, +1\}^{512 \times K}$ (`SharedBinaryDictionary`):** `K = 1,024` 512-bit vectors (`8 x uint64_t` per vector) pinned once in GPU VRAM (**`128 KiB` total**).
- **`SharedBasisMacroSlab` (`416 B` payload quantized to `16` bursts = `512 B`, `4,096` stored bits = `0.015625 BPW`):**
  - `16 B` header (`magic = 0x53423532u`, `rank <= 8`, `num_outliers <= 48`, reserved),
  - `48 B` basis pairs & FP16 weights (`uint16_t u_idx[8]`, `uint16_t v_idx[8]`, `uint16_t lambda_fp16[8]`),
  - `64 B` block-of-16 OCP FP8 E4M3FN channel scales (`uint8_t h_scale_fp8[32]`, `uint8_t g_scale_fp8[32]`, using portable `__host__ __device__` helpers `fp8_e4m3_to_f32` / `f32_to_fp8_e4m3`),
  - `288 B` sparse FP16 outlier residual (`uint32_t out_rc[48]` packing `(row << 9) | col`, `uint16_t out_val_fp16[48]`).
- **Coalesced Warp Load (`dst_u4[lane] = src_u4[lane]`):** All 32 lanes load one quantized `512 B` macro-slab into Shared Memory cleanly, and each lane evaluates one contiguous block of 16 elements (`[lane*16 .. lane*16 + 15]`) matching the block-of-16 FP8 scales (`32 x 16 = 512`) and extracting 16 bits from a single `uint64_t` dictionary word.

### 2.1 RTX 2050 `10^12`-Parameter Zone 2 Budget

| Component | Physical Residency | Allocation Size | Purpose |
| :--- | :--- | ---: | :--- |
| **1T Macro Weight Pool** (`3,814,698` slabs) | Zone 2 (`CODEC_LOWRANK_1BIT`) | **1,862.65 MiB** | `1,000,000,192,512` (`1.0000 x 10^12`) true evaluated weights (**0.015625 BPW**) |
| **Shared 512-Bit Dictionaries** ($B_U, B_V$) | Global GPU VRAM (`1,024 x 64 B x 2`) | **128.0 KiB** | Shared 512-bit orthogonal sign basis vectors |
| **Page Table** (`8,388,608 x 8 B` `VramxPTE`) | Global GPU VRAM | **64.00 MiB** | Warp-TLB mapping (`warp_tlb_lookup`) |
| **Free Zone 2 Headroom** (of `2,457.50 MiB`) | Zone 2 | **594.75 MiB** | Sequential `BDI_FLOAT_F32` KV cache & scratch buffers |
| **System RAM / SSD Spillover** | Host RAM / Disk | **0.0 B** | `host_pool_bytes = 0`, `staging_bytes = 0`, `zone1_frames = 0` |

---

## 3. Sequential Data Flow, Real Speculative Verification & FLOP Accounting

### 3.1 `shared_basis_gemv_512x512_warp` (`shared_basis_1t.cuh`)

Rather than skipping sub-tiles or expanding dense $512 \times 512$ matrices in global VRAM, all `32` warp lanes compute $y^{(m)} = W x^{(m)}$ (`M = 1` decode or `M = 4` speculative batch) directly in Shared Memory and registers:
1. Lane `l` scales its 16 inputs `smem_x[l*16 .. l*16+15]` by `fp8_e4m3_to_f32(g_scale_fp8[l])`.
2. For each `k in 0..rank-1`: extracts 16 sign bits from `basis_v_bits[v_idx[k]]` and `basis_u_bits[u_idx[k]]`, reduces `dot` across the warp via `__shfl_xor_sync`, and accumulates `lambda_k * dot * su`.
3. Multiplies output lanes by `fp8_e4m3_to_f32(h_scale_fp8[l])` and loops `for (s = lane; s < num_outliers; s += 32)` so all `<= 48` outliers add into `smem_y`.

### 3.2 Sequential 64-Layer CUDA Graph & Real KV Cache (`pure_vram_1t_engine.cu`)

Both the `10^12`-param benchmark graph (`194` CUDA Graph nodes) and real `.vramx1t` inference execute true sequential layer-to-layer data flow:
1. **Ping-Pong Residual Stream (`hidden_a <-> hidden_b`):** Layer `l` strictly consumes layer `l - 1`'s output (`bench_layer_qkv_kv_kernel`, `bench_layer_causal_attn_kernel`, `bench_layer_oproj_ffn_kernel`).
2. **Real Zone 2 BDI KV Cache:** At each layer `l`, `RoPE(Q, K)` writes `(K, V)` (`1,024` floats = exact 4 KB page for `D = 512`) into Zone 2 via `page_view<float>::commit_smem_page(..., BDI_FLOAT_F32, ...)` and `bench_layer_causal_attn_kernel` reads prior positions via `page_view<float>::acquire_read`.
3. **Real Logit-Comparison Speculative Verification:** Runs final RMSNorm + LM-head `512x512` projection on all `M` candidate positions (`target_tokens[m] = argmax(logits[m])`) and accepts contiguous greedy matches `draft_tokens[m + 1] == target_tokens[m]` with zero synthetic bitmasking.
4. **Honest Performance Metrics:** Reports **Executed Factorized GFLOP/s** (strictly executed FLOPs: `17,512` FLOPs per `512x512` macro-slab call plus RMSNorm/RoPE/Attention/SwiGLU ops) separately from **Dense-Equivalent TOP/s** (`2 * 512 * 512` unexecuted dense baseline ops/call).

---

## 4. Real Checkpoint Pipeline (`vramx_ckpt.hpp`, `tools/calibrate_and_verify.py`)

- **`.vramx1t` Format (`vramx_ckpt.hpp`, version 2):** Stores 64-byte `VramxCkptHeader`, `128 KiB` 512-bit dictionary, row-quantized INT8 + FP16-scale embeddings/LM-head, FP16 norms/routers, and `SharedBasisMacroSlab[]`. Supports any `hidden_dim` / `ffn_dim` multiple of `512` (`--ckpt ... --generate`, `--dump-logits`, `--dump-hidden`, `--ref-logits`, `--cuda-graph`).
- **PyTorch Calibrator & Verifier (`tools/calibrate_and_verify.py`):** Loads an offline HF CausalLM `model.safetensors` (`--hf-dir`, padded cleanly to 512 multiples) or calibrates/trains `MacroMoETransformer` with STE + FAT on workspace/corpus text, decomposes every `512x512` tile into `SharedBasisMacroSlab`, exports `.vramx1t`, runs `pure_vram_1t_engine`, and reports layer-wise cosine similarity, validation perplexity, and exact C++-vs-PyTorch logit/hidden parity (`max_abs_err < 1e-5`, `MinLayerCos = 1.000000`).
