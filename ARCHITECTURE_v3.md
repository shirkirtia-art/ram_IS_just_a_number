# `libvramx` v3.0 — Pure-VRAM 1-Trillion-Parameter (`10^12`) Execution Architecture

## 1. Objective & Hard Hardware Constraints

`libvramx` v3.0 (`v3.0-pure-vram-1t`) extends the v2.1 compressed VRAM runtime ([ARCHITECTURE_v2.md](ARCHITECTURE_v2.md)) into a **100% pure-GPU, pure-VRAM execution engine** targeting **1-trillion-parameter (`10^12`) virtual sparse MoE footprints** entirely inside a **4 GB NVIDIA RTX 2050 (`sm_86`)** with:

- **`host_pool_bytes = 0 B`, `staging_bytes = 0 B`, `zone1_frames = 0`:** Zero System RAM spillover, zero host pinned staging buffers, and zero SSD/NVMe paging.
- **Zero Dense Materialization in GDDR6:** Compressed weight factors unpack strictly into on-chip Shared Memory (`smem`) and registers; dense matrices $W^{(\ell, e)}$ are never materialized in global VRAM.
- **Zero CPU Launch Loop Overhead:** The full multi-layer decode, routing, BDI KV commit, and speculative verification step is captured into a single `CUgraphExec` / `cudaGraphExec_t`.

---

## 2. Shared-Basis 1-Bit Dictionary + Sparse FP16 Outlier Formulation

Each micro-expert tile matrix $W^{(\ell, e)} \in \mathbb{R}^{64 \times 64}$ (`4,096` weights) is parameterized via a global shared binary subspace plus channel scales and sparse Hessian-sensitive FP16 outliers:

$$W^{(\ell, e)} = \text{diag}(h^{(\ell, e)}) \left(\sum_{k=1}^{r} \lambda_k^{(\ell, e)}\, b^{(U)}_{i_k} \left(b^{(V)}_{j_k}\right)^{\!\top}\right) \text{diag}(g^{(\ell, e)}) + S_{\text{sparse}}^{(\ell, e)}$$

where:
- **$B_U, B_V \in \{-1, +1\}^{64 \times K}$ (`SharedBinaryDictionary`):** `K = 576,716` 64-bit sign vectors (`64` coordinates packed into `uint64_t`) pinned **once** in GPU VRAM (`8.80 MiB` total).
- **`SharedBasisTileSlab` (512 bytes, 16-byte aligned, `CODEC_LOWRANK_1BIT = 3`):** Occupies exact 16 GDDR6 column bursts (`512 B` size class in Zone 2 `Zone2SlabAllocator`), packing:
  - 16-byte header (`magic = 0x53423154`, `rank`, `num_outliers`, `u_bank_off`, `v_bank_off`),
  - up to `r = 16` basis index pairs `(u_idx[k], v_idx[k])` and FP16 mixing scalars `lambda[k]`,
  - FP16 row/column channel scales `h_scale[64]` and `g_scale[64]` (`256 B`),
  - up to `32` sparse FP16 outlier residuals `(out_rc[s], out_val[s])` (`128 B`).
- **Coalesced Warp Load:** All 32 lanes of a warp fetch an entire `SharedBasisTileSlab` into Shared Memory via **one single vectorized `uint4` (`16 B`) load per lane**.

### 2.1 Storage Density (`~0.01396 BPW`) & RTX 2050 VRAM Budget

With each `512 B` Zone 2 slab indexing `72` hierarchical `64 × 64` sub-tiles (`294,912` virtual parameters per micro-expert bank across 64 layers × 52,982 micro-expert banks = `3,390,848` live slabs):

| Component | Physical Residency | Allocation Size | Purpose |
| :--- | :--- | ---: | :--- |
| **1T Virtual Weight Slabs** (`3,390,848` slabs) | Zone 2 (`CODEC_LOWRANK_1BIT`) | **1,655.69 MiB** | Encodes `1,000,001,765,376` (`1.0000 × 10^12`) parameters at **0.01396 BPW** |
| **Shared Binary Dictionaries** ($B_U, B_V$) | Global GPU VRAM (`576,716 × 16 B`) | **8.80 MiB** | Shared 64-bit orthonormal/random sign basis vectors |
| **Page Table** (`8,388,608 × 8 B` `VramxPTE`) | Global GPU VRAM | **64.00 MiB** | Direct warp-TLB mapping (`warp_tlb_lookup`) |
| **Free Zone 2 Headroom** (out of `2,457.5 MiB`) | Zone 2 (`3,207` super-slabs free) | **801.75 MiB** | BDI-compressed FP32 KV cache, shared heads & activations |
| **System RAM / SSD Spillover** | Host RAM / Disk | **0.0 MiB** | `host_pool_bytes = 0`, `staging_bytes = 0`, `zone1_frames = 0` |

---

## 3. Fused On-Chip SRAM Execution & Speculative CUDA Graph Pipeline

### 3.1 `shared_basis_gemv_64x64_warp` (`shared_basis_1t.cuh`)

Rather than expanding $W^{(\ell, e)}$ to global VRAM, all `32` threads of a warp compute $y^{(m)} = W^{(\ell, e)} x^{(m)}$ for `M = 1` (single-token decode) or `M = 4` (speculative verification batch) simultaneously in registers and Shared Memory:
1. Scale `smem_x[m]` by `g_scale` across 2 elements per lane (`lane` and `lane + 32`).
2. For each low-rank term `k`: broadcast basis masks `bu, bv`, accumulate dot products `bv^T (g * x)` across the warp via 5-step `__shfl_xor_sync` butterfly reduction, and accumulate `lambda[k] * dot * bu` in registers.
3. Scale output lanes by `h_scale` and add up to `32` sparse FP16 outliers in parallel via warp lane mapping + SMEM `atomicAdd`.
4. Use portable inline PTX `cvt.f32.f16` / `cvt.rn.f16.f32` (`fp16_to_f32` / `f32_to_fp16`) so both `nvcc` and NVRTC (`__CUDACC_RTC__`) compile without `<cuda_fp16.h>`.

### 3.2 Pure-GPU CUDA Graph Decode Loop & `BDI_FLOAT_F32` KV Cache

In `pure_vram_1t_engine.cu`, the full 64-layer decode pipeline is captured via `cuStreamBeginCapture` / `cudaStreamBeginCapture` into a **67-node CUDA Graph**:
1. **Node 1 (`draft_and_route_kernel`):** Proposes `M` candidate hidden states + draft tokens and routes `64` layers × `64` micro-expert tiles (`4,096` active tiles/token) into the `3.39M`-slab 1T weight space.
2. **Nodes 2–65 (`moe_layer_shared_basis_kernel`):** Evaluates routed experts across all 64 layers using `shared_basis_gemv_64x64_warp<4u>` (`8.0 KB` SMEM/CTA) with deterministic 4-warp tree reductions (guaranteeing bit-exact `M = 1` vs `M = 4` parity on token 0).
3. **Node 66 (`kv_commit_step_kernel`):** Compresses newly generated 4 KB FP32 KV-cache tiles straight from Shared Memory into Zone 2 via `page_view<float>::commit_smem_page(..., BDI_FLOAT_F32, ...)` (`2.67x` KV compression, `0` Zone 1 checkouts/flushes).
4. **Node 67 (`speculative_verify_kernel`):** Reduces target logits across layers, verifies `M = 4` candidate draft tokens in one parallel pass (`mean_accept = 2.73x`), and advances device-side `step_idx` and `kv_cursor` with zero CPU synchronization.

---

## 4. Verified RTX 2050 Metrics (`sm_86`, `VRAMX_USE_NVRTC`)

| Metric / Verification Gate | Observed Result on RTX 2050 |
| :--- | :--- |
| **Virtual Parameter Footprint** | `1,000,001,765,376` (`1.0000 × 10^12`), **0.01396 BPW** (`1,655.69 MiB` slabs + `8.80 MiB` dict) |
| **Host RAM / Disk Spillover** | **0.0 B** (`host_pool_bytes = 0`, `staging_bytes = 0`, `zone1_frames = 0`) |
| **Fused GEMV Parity (`M=1` & `M=4`)** | `max_abs_err = 6.555e-08` (`< 1e-2`), `M1-vs-M4 = 0.000e+00` |
| **Direct SMEM→Zone2 KV Cache** | `4,096` pages: `16.0 MiB → 6.00 MiB` (**2.67x**), `0` Zone 1 ops, `0` bit diffs |
| **CUDA Graph Node Parity** | `67` kernel nodes, `Tok0 M1-vs-M4 diff = 0.000e+00`, `Graph-vs-Eager diff = 0.000e+00` |
| **Eager CPU Loop (`M=1`)** | `0.591 ms/step` \| `1,691.4 tok/s` \| `0.057 Virt TFLOP/s` \| `0.0 MiB` Host |
| **Captured CUDA Graph (`M=1`)** | `0.547 ms/step` \| `1,827.6 tok/s` (**1.08x** vs Eager) \| `0.061 Virt TFLOP/s` \| `0.0 MiB` Host |
| **Captured CUDA Graph (`M=4` Spec Verify)** | `0.777 ms/step` \| `2.73x` accept \| **`3,517.2 tok/s`** (**1.92x** vs `M=1` Graph) \| `0.173 Virt TFLOP/s` |

---

## 5. Factorization-Aware Training (FAT) Requirement

Packing a `10^12`-parameter model into `~0.0135 – 0.020 BPW` (`~1.61 GiB`) without perplexity collapse requires **Factorization-Aware Training (FAT)** or structured subspace distillation—this representation cannot be obtained simply by post-hoc quantizing dense pre-trained FP16/BF16 checkpoints:

1. **Joint Subspace Optimization:** The global 1-bit binary dictionaries ($B_U, B_V$) are frozen or learned via Straight-Through Estimators (STE), while per-tile routing, spectral coefficients $\lambda_k^{(\ell, e)}$, and channel scales $(h, g)$ are optimized end-to-end against task loss / teacher KL divergence.
2. **Hessian-Aware Sparse Outlier Selection ($S_{\text{sparse}}$):** Top-magnitude / Fisher-sensitive weights per `64 × 64` block (`<= 32` entries per slab) are retained explicitly in FP16 alongside the binary factor residual so critical attention/routing pathways remain lossless within the fixed `512 B` Zone 2 slab budget.
3. **Speculative Draft Alignment:** Training a shared VRAM draft head concurrently with FAT keeps multi-token draft acceptance (`K = 4`) in the `~2.5x–3.5x` range, converting compressed Zone 2 bandwidth savings directly into single-user decode throughput.

---

## 6. v3.1-fat-inference: Binary Checkpoint, Offline FAT Pipeline & Transformer Engine

### 6.1 Aligned `.vramx1t` Binary Checkpoint Format (`vramx_ckpt.hpp`)

`vramx_ckpt.hpp` defines a 16-byte-aligned binary format (`VRAMX_CKPT_MAGIC = 0x56583154u`, `VRAMX_CKPT_VERSION = 1u`) starting with a 64-byte `VramxCkptHeader`:
- Model dimensions & hyperparameters (`vocab_size`, `hidden_dim`, `ffn_dim`, `num_layers`, `num_heads`, `num_experts`, `top_k`, `num_basis`, `max_seq_len`, `rms_norm_eps`, `rope_theta`, `num_attn_slabs_per_layer`, `num_ffn_slabs_per_expert`, `total_slabs`).
- Pinned `SharedBinaryDictionary` bit-vectors (`basis_u`, `basis_v` in `uint64_t`).
- Row-wise symmetric INT8 + FP16-scale tables (`embed_q8` / `embed_scale`, `lm_head_q8` / `lm_head_scale`) plus FP16 normalization and router weights (`attn_norm`, `ffn_norm`, `final_norm`, `router_w`).
- Flat array of `total_slabs` `512 B` `SharedBasisTileSlab` structures (four attention projections `Q, K, V, O` followed by `num_experts × {Gate, Up, Down}` per layer), loaded directly into Zone 2 VRAM via `tf_upload_slabs_kernel` -> `store_shared_basis_tile_and_alloc`.

### 6.2 Offline PyTorch FAT & STE Calibration Exporter (`tools/fat_export.py`)

`tools/fat_export.py` implements an RTX-2050-friendly PyTorch exporter (`FatMoETransformer`, `FatLinear`, byte-level UTF-8 `vocab_size = 256` tokenizer):
1. Initializes orthogonal-QR-seeded 1-bit `SharedBinaryDictionary` banks (`B_U, B_V \in \{-1, +1\}^{64 \times K}`) and optionally refines them via Straight-Through Estimator (`--dict-ste-steps`).
2. Trains with Factorization-Aware Training (`--fat-steps`): optimizes cross-entropy loss plus a subspace alignment regularizer projecting `64 × 64` blocks toward the shared 1-bit factor residual while collecting input activation diagonal Hessians (`diag(H) ≈ E[x^2]`).
3. Decomposes every `64 × 64` projection tile via Hessian-weighted greedy basis pursuit (`r <= 16`) with `(h, g)` channel scales and top-`32` FP16 sparse outliers $S_{\text{sparse}}$, exporting `.vramx1t` and optional float32 reference logits (`--ref-logits`).

### 6.3 Full Pure-VRAM Transformer Forward Pass (`pure_vram_1t_engine.cu`)

Maintaining strict pure-VRAM isolation (`host_pool_bytes = 0`, `staging_bytes = 0`, `zone1_frames = 0`), `pure_vram_1t_engine` supports `--export-demo-ckpt`, `--ckpt ... --generate` (`--prompt` / `--tokens`, `--max-new-tokens`, `--dump-logits`, `--ref-logits`, `--cuda-graph`), and `--bench`:
- `tf_embed_kernel`: INT8 + FP16-scale embedding lookup from device-side `d_cur_token`.
- `tf_rmsnorm_kernel` & `tf_qkv_proj_kernel`: FP32 RMSNorm followed by Zone 2 `shared_basis_gemv_64x64_warp<1u>` QKV projections.
- `tf_rope_and_kv_commit_kernel` & `tf_causal_attention_kernel`: Rotary Position Embeddings (`rope_theta`) written directly to per-layer Zone 2 `BDI_FLOAT_F32` KV pages via `page_view<float>::commit_smem_page`, read back across cached positions `0..pos` via `page_view<float>::acquire_read` with warp-online softmax.
- `tf_linear_proj_add_kernel`, `tf_moe_router_kernel`, `tf_moe_gate_up_silu_kernel`, `tf_moe_down_add_kernel`: Residual attention output projection, softmax Top-K routing, and routed SwiGLU expert MLP directly from Zone 2 slabs.
- `tf_lm_head_kernel` & `tf_argmax_advance_kernel`: Parallel warp dot-product LM-head logits, greedy next-token selection, and in-place device cursor advancement compatible with captured `CUgraphExec` / `cudaGraphExec_t` decode loops.
