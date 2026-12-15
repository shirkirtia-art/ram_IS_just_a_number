# Paged KV Cache Optimization

## 1. Token-Age Tiered Policy (`python/vramx/kv_cache.py`)

`PagedKVCache` partitions each transformer layer's sequence history into fixed `block_size` token blocks (`KVBlockRef`, e.g., `16` or `256` tokens) plus one active partial tail tensor on GPU. On every `append(layer_idx, key, value)`:

```mermaid
flowchart LR
    Recent["Recent Tokens (age < recent_tokens)\nTier: ZONE1_HOT_GPU | Policy: LOSSLESS"] --> Warm["Warm Tokens (age < recent + warm)\nTier: ZONE2_COMPRESSED_GPU | Policy: Lossless BDI or Opt-In FP8/INT8"]
    Warm --> Cold["Cold Tokens (older context)\nTier: ZONE3_HOST_RAM / ZONE4_SSD | Policy: LZ4/Zstd or Opt-In FP8/INT8"]
```

1. **Recent Window Retention:** Tokens within `recent_tokens` remain uncompressed in `ZONE1_HOT_GPU` (`is_recent_token=True`). Even under opt-in lossy modes, `CodecPolicyEngine._select_uncached` enforces lossless handling for `is_recent_token=True`.
2. **Warm Window Compression:** As sequence length grows, blocks exiting the recent window demote to `ZONE2_COMPRESSED_GPU`. Under strict lossless mode they store in hardware BDI (`vramx_runtime`) or GPU raw; under explicit `allow_lossy_warm_cold=True` they quantize to GPU `FP8_E4M3` or `INT8_PER_BLOCK`.
3. **Cold Window Host/SSD Spill:** Blocks older than `recent_tokens + warm_tokens` demote to `ZONE3_HOST_RAM` (compressed via `LZ4`/`ZSTD` or quantized) and cascade automatically to `ZONE4_SSD` if Zone 3 budget fills.
4. **Layer-Ahead Async Prefetch:** When `get_kv(layer_idx)` gathers layer `l`, it schedules asynchronous H2D prefetch for cold Zone 3/4 blocks of layer `l + 1` via `self._prefetch_stream`.

## 2. Structural Invariants

- Sequence token bounds (`token_start`, `token_end`), sequence length (`seq_len_per_layer`), and attention causality are preserved across tier migrations.
- Tail tokens smaller than `block_size` stay contiguous on GPU to prevent frequent re-blocking overhead on single-token decode steps.
