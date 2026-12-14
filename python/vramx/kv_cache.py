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
        # Traverse newest -> oldest; once settled cold blocks already sit in Zone 3/4, older blocks need no scan
        for blk in reversed(self._blocks[layer_idx]):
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
                if blk.tier == MemoryTier.ZONE4_SSD and target == MemoryTier.ZONE3_HOST_RAM:
                    # Keep Zone 4 cold blocks compressed on SSD until read rather than pulling back up to Host
                    break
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
            elif target == MemoryTier.ZONE3_HOST_RAM:
                break

    def prefetch_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        for blk in self._blocks[layer_idx]:
            if blk.tier in (MemoryTier.ZONE3_HOST_RAM, MemoryTier.ZONE4_SSD):
                self.controller.prefetch(blk.k_tid)
                self.controller.prefetch(blk.v_tid)

    @staticmethod
    def _dequant_fp8_run(
        run_k_q: List[torch.Tensor],
        run_k_s: List[torch.Tensor],
        run_v_q: List[torch.Tensor],
        run_v_s: List[torch.Tensor],
        b_sh: Tuple[int, ...],
        dt: torch.dtype,
        target_device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(run_k_q)
        kq = torch.stack(run_k_q, dim=0)
        ks_s = torch.cat(run_k_s, dim=0)
        vq = torch.stack(run_v_q, dim=0)
        vs_s = torch.cat(run_v_s, dim=0)
        if target_device is not None and str(kq.device) != target_device:
            kq = kq.to(target_device)
            ks_s = ks_s.to(target_device)
            vq = vq.to(target_device)
            vs_s = vs_s.to(target_device)
        k_deq = (kq.view(torch.float8_e4m3fn).float() * ks_s).permute(1, 2, 0, 3, 4).reshape(b_sh[0], b_sh[1], n * b_sh[2], b_sh[3]).to(dt)
        v_deq = (vq.view(torch.float8_e4m3fn).float() * vs_s).permute(1, 2, 0, 3, 4).reshape(b_sh[0], b_sh[1], n * b_sh[2], b_sh[3]).to(dt)
        return k_deq, v_deq

    def get_kv(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        blocks = self._blocks[layer_idx]
        recs = self.controller._records
        n_blk = len(blocks)
        idx = 0
        while idx < n_blk:
            blk = blocks[idx]
            k_rec = recs.get(blk.k_tid)
            v_rec = recs.get(blk.v_tid)
            # Vectorized batched GPU dequantization for contiguous FP8 Zone 2 warm runs
            if (
                k_rec is not None
                and v_rec is not None
                and k_rec.tier == MemoryTier.ZONE2_COMPRESSED_GPU
                and k_rec.gpu_quant is not None
                and v_rec.gpu_quant is not None
                and k_rec.gpu_quant.meta.method == "fp8_e4m3"
                and v_rec.gpu_quant.meta.method == "fp8_e4m3"
            ):
                run_k_q: List[torch.Tensor] = []
                run_k_s: List[torch.Tensor] = []
                run_v_q: List[torch.Tensor] = []
                run_v_s: List[torch.Tensor] = []
                out_dt = k_rec.gpu_tensor.dtype if k_rec.gpu_tensor is not None else None
                b_sh = k_rec.shape
                while idx < n_blk:
                    cur = blocks[idx]
                    kr = recs.get(cur.k_tid)
                    vr = recs.get(cur.v_tid)
                    if (
                        kr is None
                        or vr is None
                        or kr.tier != MemoryTier.ZONE2_COMPRESSED_GPU
                        or kr.gpu_quant is None
                        or vr.gpu_quant is None
                        or kr.gpu_quant.meta.method != "fp8_e4m3"
                        or vr.gpu_quant.meta.method != "fp8_e4m3"
                        or kr.shape != b_sh
                    ):
                        break
                    self.controller.scheduler.record_access(cur.k_tid)
                    self.controller.scheduler.record_access(cur.v_tid)
                    run_k_q.append(kr.gpu_quant.qdata.view(b_sh))
                    run_k_s.append(kr.gpu_quant.scales.reshape(1, 1, 1, 1, 1))
                    run_v_q.append(vr.gpu_quant.qdata.view(b_sh))
                    run_v_s.append(vr.gpu_quant.scales.reshape(1, 1, 1, 1, 1))
                    idx += 1

                from .quantization import _str_to_dtype

                dt = out_dt or _str_to_dtype(k_rec.dtype_str)
                k_deq, v_deq = self._dequant_fp8_run(run_k_q, run_k_s, run_v_q, run_v_s, b_sh, dt)
                ks.append(k_deq)
                vs.append(v_deq)
                continue

            # Vectorized batched H2D + GPU dequantization for contiguous Zone 3 pinned FP8 cold runs
            if (
                k_rec is not None
                and v_rec is not None
                and k_rec.tier == MemoryTier.ZONE3_HOST_RAM
                and k_rec.pinned_quant_meta is not None
                and v_rec.pinned_quant_meta is not None
                and k_rec.pinned_quant_meta.method == "fp8_e4m3"
                and v_rec.pinned_quant_meta.method == "fp8_e4m3"
                and k_rec.pinned_host is not None
                and v_rec.pinned_host is not None
                and k_rec.pinned_scales is not None
                and v_rec.pinned_scales is not None
            ):
                run_k_q = []
                run_k_s = []
                run_v_q = []
                run_v_s = []
                b_sh = k_rec.shape
                while idx < n_blk:
                    cur = blocks[idx]
                    kr = recs.get(cur.k_tid)
                    vr = recs.get(cur.v_tid)
                    if (
                        kr is None
                        or vr is None
                        or kr.tier != MemoryTier.ZONE3_HOST_RAM
                        or kr.pinned_quant_meta is None
                        or vr.pinned_quant_meta is None
                        or kr.pinned_quant_meta.method != "fp8_e4m3"
                        or vr.pinned_quant_meta.method != "fp8_e4m3"
                        or kr.pinned_host is None
                        or vr.pinned_host is None
                        or kr.pinned_scales is None
                        or vr.pinned_scales is None
                        or kr.shape != b_sh
                    ):
                        break
                    if kr.d2h_event is not None and torch.cuda.is_available():
                        kr.d2h_event.synchronize()
                    if vr.d2h_event is not None and torch.cuda.is_available():
                        vr.d2h_event.synchronize()
                    self.controller.scheduler.record_access(cur.k_tid)
                    self.controller.scheduler.record_access(cur.v_tid)
                    run_k_q.append(kr.pinned_host.view(b_sh))
                    run_k_s.append(kr.pinned_scales.reshape(1, 1, 1, 1, 1))
                    run_v_q.append(vr.pinned_host.view(b_sh))
                    run_v_s.append(vr.pinned_scales.reshape(1, 1, 1, 1, 1))
                    self.controller.h2d_bytes += kr.physical_bytes + vr.physical_bytes
                    idx += 1

                from .quantization import _str_to_dtype

                dt = _str_to_dtype(k_rec.dtype_str)
                k_deq, v_deq = self._dequant_fp8_run(run_k_q, run_k_s, run_v_q, run_v_s, b_sh, dt, target_device=self.device)
                ks.append(k_deq)
                vs.append(v_deq)
                continue

            # Batched H2D transfer for contiguous lossless Zone 3 pinned RAW runs
            if (
                k_rec is not None
                and v_rec is not None
                and k_rec.tier == MemoryTier.ZONE3_HOST_RAM
                and k_rec.pinned_quant_meta is None
                and v_rec.pinned_quant_meta is None
                and k_rec.pinned_host is not None
                and v_rec.pinned_host is not None
            ):
                run_k_raw: List[torch.Tensor] = []
                run_v_raw: List[torch.Tensor] = []
                while idx < n_blk:
                    cur = blocks[idx]
                    kr = recs.get(cur.k_tid)
                    vr = recs.get(cur.v_tid)
                    if (
                        kr is None
                        or vr is None
                        or kr.tier != MemoryTier.ZONE3_HOST_RAM
                        or kr.pinned_quant_meta is not None
                        or vr.pinned_quant_meta is not None
                        or kr.pinned_host is None
                        or vr.pinned_host is None
                    ):
                        break
                    if kr.d2h_event is not None and torch.cuda.is_available():
                        kr.d2h_event.synchronize()
                    if vr.d2h_event is not None and torch.cuda.is_available():
                        vr.d2h_event.synchronize()
                    self.controller.scheduler.record_access(cur.k_tid)
                    self.controller.scheduler.record_access(cur.v_tid)
                    run_k_raw.append(kr.pinned_host)
                    run_v_raw.append(vr.pinned_host)
                    self.controller.h2d_bytes += kr.logical_bytes + vr.logical_bytes
                    idx += 1
                ks.append(torch.cat(run_k_raw, dim=2).to(self.device))
                vs.append(torch.cat(run_v_raw, dim=2).to(self.device))
                continue

            # Direct fast path for uncompressed Zone 1 / Zone 2 GPU tensors
            if (
                k_rec is not None
                and v_rec is not None
                and k_rec.gpu_tensor is not None
                and v_rec.gpu_tensor is not None
                and str(k_rec.gpu_tensor.device) == self.device
                and str(v_rec.gpu_tensor.device) == self.device
            ):
                self.controller.scheduler.record_access(blk.k_tid)
                self.controller.scheduler.record_access(blk.v_tid)
                ks.append(k_rec.gpu_tensor)
                vs.append(v_rec.gpu_tensor)
                idx += 1
                continue

            ks.append(self.controller.get_tensor(blk.k_tid, device=self.device))
            vs.append(self.controller.get_tensor(blk.v_tid, device=self.device))
            idx += 1

        if self._tail_k[layer_idx] is not None:
            tk = self._tail_k[layer_idx]
            tv = self._tail_v[layer_idx]
            assert tk is not None and tv is not None
            ks.append(tk if str(tk.device) == self.device else tk.to(self.device))
            vs.append(tv if str(tv.device) == self.device else tv.to(self.device))
        if not ks:
            empty_dt = torch.float16
            return (
                torch.empty((0, 1, 0, 1), dtype=empty_dt, device=self.device),
                torch.empty((0, 1, 0, 1), dtype=empty_dt, device=self.device),
            )
        # Async prefetch next decoder layer ahead of attention execution
        if layer_idx + 1 < self.num_layers:
            self.prefetch_layer(layer_idx + 1)
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def ensure_layer(self, layer_idx: int) -> None:
        while self.num_layers <= layer_idx:
            self._blocks.append([])
            self._tail_k.append(None)
            self._tail_v.append(None)
            self.seq_len_per_layer.append(0)
            self.num_layers += 1

    def reset_layer(self, layer_idx: int) -> None:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        for blk in self._blocks[layer_idx]:
            self.controller.free_tensor(blk.k_tid)
            self.controller.free_tensor(blk.v_tid)
        self._blocks[layer_idx].clear()
        self._tail_k[layer_idx] = None
        self._tail_v[layer_idx] = None
        self.seq_len_per_layer[layer_idx] = 0

    def replace_layer(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        self.ensure_layer(layer_idx)
        self.reset_layer(layer_idx)
        if key.numel() > 0 and key.shape[2] > 0:
            self.append(layer_idx, key, value)

    def crop_layer(self, layer_idx: int, tokens_to_remove: int) -> None:
        if tokens_to_remove == 0 or layer_idx >= self.num_layers:
            return
        cur_len = self.seq_len_per_layer[layer_idx]
        if cur_len == 0:
            return
        keep_len = max(0, cur_len - abs(int(tokens_to_remove)))
        if keep_len == 0:
            self.reset_layer(layer_idx)
            return
        k_full, v_full = self.get_kv(layer_idx)
        self.replace_layer(layer_idx, k_full[:, :, :keep_len, :], v_full[:, :, :keep_len, :])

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
