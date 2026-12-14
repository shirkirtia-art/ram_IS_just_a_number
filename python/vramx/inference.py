"""LLM Inference Memory Engine built on PagedKVCache and UnifiedMemoryController."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .controller import UnifiedMemoryController
from .kv_cache import PagedKVCache
from .metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole


class OffloadedCausalAttentionBlock(nn.Module):
    """Causal attention + MLP decoder block backed by PagedKVCache."""

    def __init__(
        self,
        layer_idx: int,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        ffn_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.ffn_dim = int(ffn_dim or hidden_dim * 4)

        self.norm1 = nn.LayerNorm(self.hidden_dim)
        self.q_proj = nn.Linear(self.hidden_dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_dim, bias=False)

        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.w_up = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)
        self.w_down = nn.Linear(self.ffn_dim, self.hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[PagedKVCache] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_full, v_full = kv_cache.append(self.layer_idx, k, v)
        else:
            k_full, v_full = k, v

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k_full = k_full.repeat_interleave(rep, dim=1)
            v_full = v_full.repeat_interleave(rep, dim=1)

        kv_len = k_full.shape[2]
        if q_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
        elif q_len == kv_len:
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        else:
            prefix = kv_len - q_len
            mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=x.device).tril(diagonal=prefix)
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_dim)
        x = x + self.o_proj(attn_out)
        x = x + self.w_down(F.silu(self.w_up(self.norm2(x))))
        return x


class LLMInferenceEngine:
    """Manages layer execution and PagedKVCache residency across long-context decoding."""

    def __init__(
        self,
        layers: nn.ModuleList,
        controller: UnifiedMemoryController,
        *,
        block_size: int = 16,
        recent_tokens: int = 32,
        warm_tokens: int = 128,
        kv_quant_policy: PrecisionPolicy = PrecisionPolicy.LOSSLESS_STRICT,
        allow_lossy_kv: bool = False,
        device: str = "cuda:0",
    ) -> None:
        self.layers = layers
        self.controller = controller
        self.device = device
        self.kv_cache = PagedKVCache(
            len(layers),
            controller,
            block_size=block_size,
            recent_tokens=recent_tokens,
            warm_tokens=warm_tokens,
            kv_quant_policy=kv_quant_policy,
            allow_lossy_warm_cold=allow_lossy_kv,
            device=device,
        )

    @torch.no_grad()
    def generate_step(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden
        for idx, layer in enumerate(self.layers):
            h = layer(h, kv_cache=self.kv_cache)
        return h

    @torch.no_grad()
    def benchmark_decode(self, prompt_hidden: torch.Tensor, decode_steps: int) -> Dict[str, Any]:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.generate_step(prompt_hidden)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        first_token_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        cur = out[:, -1:, :]
        for _ in range(decode_steps):
            cur = self.generate_step(cur)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0
        tok_s = float(decode_steps) / max(1e-6, decode_ms / 1000.0)
        return {
            "prompt_tokens": int(prompt_hidden.shape[1]),
            "decode_steps": int(decode_steps),
            "total_context_tokens": int(self.kv_cache.seq_len),
            "first_token_ms": first_token_ms,
            "decode_ms": decode_ms,
            "tokens_per_sec": tok_s,
            "kv_tier_breakdown": self.kv_cache.tier_breakdown(),
            "controller_stats": self.controller.stats(),
        }
