"""LLM KV Cache Manager: token-age tiered residency, quantization & cold offloading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .controller import UnifiedMemoryController
from .metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole


@dataclass
class KVBlockRef:
    layer_idx: int
    block_idx: int
    token_start: int
    token_end: int
    k_tid: int
    v_tid: int
    tier: MemoryTier
    is_recent: bool


class PagedKVCache:
    """Paged KV cache partitioning sequence blocks across hot GPU, warm quantized/Z2, and cold Host/SSD tiers.

    Preserves exact sequence positions, attention mask alignment, and layer indexing.
    """

    def __init__(
        self,
        num_layers: int,
        controller: UnifiedMemoryController,
        *,
        block_size: int = 16,
        recent_tokens: int = 32,
        warm_tokens: int = 128,
        kv_quant_policy: PrecisionPolicy = PrecisionPolicy.LOSSLESS_STRICT,
        allow_lossy_warm_cold: bool = False,
        device: str = "cuda:0",
    ) -> None:
        self.num_layers = int(num_layers)
        self.controller = controller
        self.block_size = int(block_size)
        self.recent_tokens = int(recent_tokens)
        self.warm_tokens = int(warm_tokens)
        self.kv_quant_policy = kv_quant_policy
        self.allow_lossy_warm_cold = bool(allow_lossy_warm_cold)
        self.device = device

        # Per layer: list of committed full blocks + one open partial tail buffer in Zone 1
        self._blocks: List[List[KVBlockRef]] = [[] for _ in range(self.num_layers)]
        self._tail_k: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._tail_v: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.seq_len_per_layer: List[int] = [0] * self.num_layers

    @property
    def seq_len(self) -> int:
        return self.seq_len_per_layer[0] if self.seq_len_per_layer else 0

    def append(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append `(B, H, T_new, D)` K/V tensors for `layer_idx` and rebalance old blocks across tiers."""
        if key.dim() != 4 or value.shape != key.shape:
            raise ValueError(f"Expected identical 4D (B, H, T, D) shapes, got {key.shape} and {value.shape}")

        tk = self._tail_k[layer_idx]
        tv = self._tail_v[layer_idx]
        cat_k = torch.cat([tk, key.detach()], dim=2) if tk is not None else key.detach()
        cat_v = torch.cat([tv, value.detach()], dim=2) if tv is not None else value.detach()

        cur_base_pos = self.seq_len_per_layer[layer_idx] - (tk.shape[2] if tk is not None else 0)
        new_seq_len = cur_base_pos + int(cat_k.shape[2])
        self.seq_len_per_layer[layer_idx] = new_seq_len

        offset = 0
        while cat_k.shape[2] - offset >= self.block_size:
            b_idx = len(self._blocks[layer_idx])
            tok_start = b_idx * self.block_size
            tok_end = tok_start + self.block_size
            blk_k = cat_k[:, :, offset : offset + self.block_size, :].contiguous()
            blk_v = cat_v[:, :, offset : offset + self.block_size, :].contiguous()

            k_meta = TensorMetadata(
                role=TensorRole.KV_CACHE,
                lossless_required=True,
                precision_policy=PrecisionPolicy.LOSSLESS_STRICT,
                dtype_str=str(blk_k.dtype).replace("torch.", ""),
                shape=tuple(int(s) for s in blk_k.shape),
                layer_idx=layer_idx,
                is_recent_token=True,
            )
            v_meta = TensorMetadata(
                role=TensorRole.KV_CACHE,
                lossless_required=True,
                precision_policy=PrecisionPolicy.LOSSLESS_STRICT,
                dtype_str=str(blk_v.dtype).replace("torch.", ""),
                shape=tuple(int(s) for s in blk_v.shape),
                layer_idx=layer_idx,
                is_recent_token=True,
            )
            k_tid = self.controller.put_tensor(
                blk_k, metadata=k_meta, preferred_tier=MemoryTier.ZONE1_HOT_GPU
            )
            v_tid = self.controller.put_tensor(
                blk_v, metadata=v_meta, preferred_tier=MemoryTier.ZONE1_HOT_GPU
            )
            self._blocks[layer_idx].append(
                KVBlockRef(
                    layer_idx=layer_idx,
                    block_idx=b_idx,
                    token_start=tok_start,
                    token_end=tok_end,
                    k_tid=k_tid,
                    v_tid=v_tid,
                    tier=MemoryTier.ZONE1_HOT_GPU,
                    is_recent=True,
                )
            )
            offset += self.block_size

        if offset < cat_k.shape[2]:
            self._tail_k[layer_idx] = cat_k[:, :, offset:, :].contiguous()
            self._tail_v[layer_idx] = cat_v[:, :, offset:, :].contiguous()
        else:
            self._tail_k[layer_idx] = None
            self._tail_v[layer_idx] = None

        self._rebalance_layer_blocks(layer_idx, new_seq_len)
        return self.get_kv(layer_idx)

    def _rebalance_layer_blocks(self, layer_idx: int, total_tokens: int) -> None:
        for blk in self._blocks[layer_idx]:
            age = total_tokens - blk.token_end
            if age < self.recent_tokens:
                target = MemoryTier.ZONE1_HOT_GPU
                is_recent = True
            elif age < self.recent_tokens + self.warm_tokens:
                target = MemoryTier.ZONE2_COMPRESSED_GPU
                is_recent = False
            else:
                target = MemoryTier.ZONE3_HOST_RAM
                is_recent = False

            if blk.tier != target:
                # Enable warm/cold lossy quantization if explicitly permitted
                for tid in (blk.k_tid, blk.v_tid):
                    rec = self.controller._records[tid]
                    rec.metadata.is_recent_token = is_recent
                    if self.allow_lossy_warm_cold and not is_recent:
                        rec.metadata.lossless_required = False
                        rec.metadata.precision_policy = self.kv_quant_policy
                self.controller.move_to_tier(blk.k_tid, target)
                self.controller.move_to_tier(blk.v_tid, target)
                blk.tier = target
                blk.is_recent = is_recent

    def prefetch_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        for blk in self._blocks[layer_idx]:
            if blk.tier in (MemoryTier.ZONE3_HOST_RAM, MemoryTier.ZONE4_SSD):
                self.controller.prefetch(blk.k_tid)
                self.controller.prefetch(blk.v_tid)

    def get_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for blk in self._blocks[layer_idx]:
            ks.append(self.controller.get_tensor(blk.k_tid, device=self.device))
            vs.append(self.controller.get_tensor(blk.v_tid, device=self.device))
        if self._tail_k[layer_idx] is not None:
            tk = self._tail_k[layer_idx]
            tv = self._tail_v[layer_idx]
            assert tk is not None and tv is not None
            ks.append(tk if str(tk.device) == self.device else tk.to(self.device))
            vs.append(tv if str(tv.device) == self.device else tv.to(self.device))
        # Async prefetch next decoder layer ahead of attention execution
        if layer_idx + 1 < self.num_layers:
            self.prefetch_layer(layer_idx + 1)
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def tier_breakdown(self) -> Dict[str, int]:
        counts: Dict[str, int] = {t.value: 0 for t in MemoryTier}
        for layer_blks in self._blocks:
            for blk in layer_blks:
                counts[blk.tier.value] += 1
        return counts

    def close(self) -> None:
        for layer_blks in self._blocks:
            for blk in layer_blks:
                self.controller.free_tensor(blk.k_tid)
                self.controller.free_tensor(blk.v_tid)
            layer_blks.clear()
        self._tail_k = [None] * self.num_layers
        self._tail_v = [None] * self.num_layers
        self.seq_len_per_layer = [0] * self.num_layers
