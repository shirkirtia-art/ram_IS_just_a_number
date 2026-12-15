# VRAMX-AI Adaptive Multi-Codec Compression Engine

## 1. Supported Codec Matrix

| Codec ID | Name | Lossless? | Execution Path | Best-Fit Workloads |
| :--- | :--- | :--- | :--- | :--- |
| `0` (`ZERO_PAGE`) | Zero-page / zero-tensor elision | Exact | GPU + Host + SSD (metadata only) | ReLU masks, zero-initialized optimizer states, sparse zero blocks |
| `1` (`BDI`) | Base-Delta-Immediate | Exact | GPU CUDA Warp kernels (`bdi_codec.cuh`) | Structured `U32`/`I32`/`F32` arrays, contiguous Zone 2 slabs (`>= 1.40x` gain gate) |
| `2` (`LZ4`) | LZ4 Block (`lz4.block`) | Exact | CPU staging (`ZONE3_HOST_RAM`) | Medium-entropy activations & KV blocks needing low-latency encode/decode |
| `3` (`ZSTD`) | Zstandard (`zstandard`) | Exact | CPU & SSD staging (`ZONE3`/`ZONE4`) | Larger (`>= 256 KiB`) or compressible SSD pages (`<= 7.4 bpb` entropy) |
| `4` (`INT8_QUANT`) | Symmetric INT8 (per-tensor/block) | Opt-in Lossy | PyTorch CUDA + Host (`quantization.py`) | Optimizer states (`m`/`v`), warm activations, weights |
| `5` (`FP8_QUANT`) | OCP E4M3FN (`torch.float8_e4m3fn`) | Opt-in Lossy | PyTorch CUDA + Host (`quantization.py`) | Warm/cold KV cache blocks, weights, activations |
| `6` (`NF4_QUANT`) | 4-bit NormalFloat (`group_size=64`) | Opt-in Lossy | PyTorch CUDA + Host (`quantization.py`) | Large model weights (`>= 64 KiB`, packed 2 nibbles/byte + FP16 group scales) |
| `7` (`RAW`) | Uncompressed passthrough | Exact | All tiers | High-entropy random data, small tensors (`< min_compress_bytes`), expansion fallback |

> [!IMPORTANT]
> **Strict Correctness Default:** `TensorMetadata.lossless_required` defaults to `True`, and `PrecisionPolicy.LOSSLESS_STRICT` blocks all lossy codecs regardless of role or memory pressure. Non-floating dtypes (`bool`, `int32`, `int64`, `uint8`) always force lossless paths even if lossy policies are requested.

## 2. Two-Level Entropy & Gain Gating

### GPU Hardware Gate (`bdi_codec.cuh`)
- **32-Word Warp Entropy Sample:** Before committing a full 1,024-word BDI scan over a 4 KiB page, warp lanes `0..31` inspect evenly spaced words (`words[lane * 32u]`). If the sampled value range already exceeds 20 bits (`kWarpSampleMaxBits = 20u`), the kernel aborts BDI immediately and emits `CODEC_RAW_4KB`.
- **`1.40x` Gain Gate:** Full BDI packing must shrink the 4 KiB page to `<= 91` bursts (`<= 2,912 B`); otherwise the page stores `CODEC_RAW_4KB` so subsequent kernel reads bypass SMEM decompression via global direct pointers.
- **Auto-Bypass Streak Detector:** If `>= 90%` of the first 256 pages in a flush fall back to `RAW`, `runtime.cu` promotes the buffer to `CompressionHint::UNCOMPRESSED`.

### Python `CodecPolicyEngine` Gate (`python/vramx/codecs.py`)
1. **Small-Tensor Bypass:** Tensors `< min_compress_bytes` (`4096 B`) or residing in `ZONE1_HOT_GPU` choose `RAW` without analysis overhead.
2. **Sampled Data Statistics (`analyze_tensor`):** Estimates Shannon byte entropy (`byte_entropy_bpb` in `[0.0, 8.0]`) and `zero_ratio` over a strided 16 KiB byte sample (avoiding full-tensor histogram passes on large allocations).
3. **Zero-Elision Check:** Exact zero tensors (`zero_ratio >= zero_threshold` verified on elements) become `ZERO_PAGE`.
4. **Decision Caching:** Caches `(role, dtype, shape, tier, lossless_required, precision_policy, is_recent_token)` decisions (`telemetry.cache_hits`) so repeated identically shaped forward/backward activations or KV blocks skip redundant heuristic selection.
5. **No-Expansion Invariant:** If LZ4/Zstd output is `>= 98%` of `original_bytes`, `CodecPolicyEngine` discards the compressed output, increments `telemetry.expansion_prevented`, and emits `CODEC_RAW`.
6. **CRC32 Integrity Verification:** Every non-zero `CompressedBlob` stores header/codec metadata (`VRAMX_CODEC_VERSION = 1`), quantization metadata (`QuantMetadata`), and CRC32 checksums verified on `decompress()`.

## 3. Experimental Learned Codecs (`python/vramx/learned.py`)
Separated behind `enable_experimental=True`:
- `CodebookVQCompressor` (k-means 2D sub-vector 4-bit codebook)
- `LowRankSVDCompressor` (truncated SVD FP16 factor pair)
- `SharedBasisTileCompressor` (macro-tile normalized cosine basis bank + FP16 per-tile affine transform)

These are research prototypes evaluated on trained Transformer weights in `tools/eval_learned_compression.py` and are **not** used automatically by default runtime policies.
