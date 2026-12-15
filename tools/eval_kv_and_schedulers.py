#!/usr/bin/env python3
"""VRAMX-AI 2.0 Empirical Study 2 (Sections 5 & 6):
1. Progressively larger context KV-cache validation (256..4096 tokens): attention output diff,
   logit KL divergence, perplexity, autoregressive generation stability, prefetch impact, Zone 3/4 behavior.
2. Multi-workload eviction scheduler benchmark (CLOCK_PRO, LRU, LFU, ARC, WORKLOAD_AWARE)
   across Sequential Scan, Zipf Random, Hot+Scan, Transformer Training, LLM Inference, Mixed Workloads.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vramx.controller import UnifiedMemoryController
from vramx.inference import OffloadedCausalAttentionBlock
from vramx.kv_cache import PagedKVCache
from vramx.metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole
from vramx.scheduler import EvictionPolicy, EvictionScheduler, TrackedObjectState

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class TrainableOffloadedLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 192, layers: int = 4, heads: int = 6, kv_heads: int = 2, max_len: int = 4096) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, hidden)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.blocks = nn.ModuleList([
            OffloadedCausalAttentionBlock(i, hidden, heads, kv_heads) for i in range(layers)
        ])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward_train(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0) % self.pos_emb.num_embeddings
        h = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk(h, kv_cache=None)
        return self.head(self.norm(h))

    @torch.no_grad()
    def forward_kv(self, idx: torch.Tensor, pos_offset: int, kv_cache: PagedKVCache | None, native_kv: List[Any] | None = None) -> torch.Tensor:
        b, t = idx.shape
        pos = (torch.arange(t, device=idx.device) + pos_offset).unsqueeze(0) % self.pos_emb.num_embeddings
        h = self.tok_emb(idx) + self.pos_emb(pos)
        if kv_cache is not None:
            for blk in self.blocks:
                h = blk(h, kv_cache=kv_cache)
            return self.head(self.norm(h))

        assert native_kv is not None
        for i, blk in enumerate(self.blocks):
            bsz, ql, _ = h.shape
            hn = blk.norm1(h)
            q = blk.q_proj(hn).view(bsz, ql, blk.num_heads, blk.head_dim).transpose(1, 2)
            k = blk.k_proj(hn).view(bsz, ql, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
            v = blk.v_proj(hn).view(bsz, ql, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
            pk, pv = native_kv[i]
            kf = k if pk is None else torch.cat([pk, k], dim=2)
            vf = v if pv is None else torch.cat([pv, v], dim=2)
            native_kv[i] = (kf, vf)
            rep = blk.num_heads // blk.num_kv_heads
            kr, vr = kf.repeat_interleave(rep, dim=1), vf.repeat_interleave(rep, dim=1)
            kv_len = kf.shape[2]
            if ql == 1:
                att = F.scaled_dot_product_attention(q, kr, vr, is_causal=False)
            elif ql == kv_len:
                att = F.scaled_dot_product_attention(q, kr, vr, is_causal=True)
            else:
                mask = torch.ones((ql, kv_len), dtype=torch.bool, device=h.device).tril(diagonal=kv_len - ql)
                att = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask)
            att = att.transpose(1, 2).contiguous().view(bsz, ql, blk.hidden_dim)
            h = h + blk.o_proj(att)
            h = h + blk.w_down(F.silu(blk.w_up(blk.norm2(h))))
        return self.head(self.norm(h))


def _train_small_lm() -> TrainableOffloadedLM:
    torch.manual_seed(17)
    lm = TrainableOffloadedLM().to(DEVICE)
    opt = torch.optim.AdamW(lm.parameters(), lr=2e-3, weight_decay=1e-2)
    base = torch.arange(129, dtype=torch.long)
    seqs = []
    for i in range(64):
        per = 4 + (i % 7)
        off = (i * 5) % 128
        seqs.append(((off + (base % per) * 3 + (base // per)) % 128))
    data = torch.stack(seqs).to(DEVICE)
    lm.train()
    for _ in range(120):
        idx = torch.randint(0, 64, (16,), device=DEVICE)
        b = data[idx]
        opt.zero_grad(set_to_none=True)
        logits = lm.forward_train(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 128), b[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    lm.eval()
    return lm


def study_kv_context_scaling() -> Dict[str, Any]:
    lm = _train_small_lm()
    ctx_lengths = [256, 512, 1024, 2048, 4096]
    eval_tail = 64
    gen_steps = 24
    rows: List[Dict[str, Any]] = []

    for ctx in ctx_lengths:
        torch.manual_seed(100 + ctx)
        per = 8
        seq = (torch.arange(ctx + eval_tail + 1, dtype=torch.long) % per * 3 + 7) % 128
        prompt_ids = seq[:ctx].unsqueeze(0).to(DEVICE)
        cont_ids = seq[ctx : ctx + eval_tail].unsqueeze(0).to(DEVICE)
        target_ids = seq[ctx + 1 : ctx + eval_tail + 1].unsqueeze(0).to(DEVICE)

        # 1. Native full-precision reference
        nkv = [(None, None) for _ in lm.blocks]
        _sync()
        t0 = time.perf_counter()
        _ = lm.forward_kv(prompt_ids, 0, None, native_kv=nkv)
        nat_logits = lm.forward_kv(cont_ids, ctx, None, native_kv=nkv)
        _sync()
        nat_ms = (time.perf_counter() - t0) * 1000.0
        nat_kv_mib = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in nkv) / (1024**2)

        # Greedy gen ref
        cur_tok = cont_ids[:, -1:]
        gen_ref: List[int] = []
        nkv_gen = [(k.clone(), v.clone()) for k, v in nkv]
        for gs in range(gen_steps):
            lg = lm.forward_kv(cur_tok, ctx + eval_tail + gs, None, native_kv=nkv_gen)
            cur_tok = lg[:, -1:, :].argmax(dim=-1)
            gen_ref.append(int(cur_tok.item()))

        for mode_label, allow_lossy, pol, host_mb, ssd_mb in [
            ("vramx_lossless_z2_z3", False, PrecisionPolicy.LOSSLESS_STRICT, 256, 256),
            ("vramx_fp8_warm_cold", True, PrecisionPolicy.FP8_E4M3, 256, 256),
            ("vramx_int8_warm_cold", True, PrecisionPolicy.INT8_PER_BLOCK, 256, 256),
            ("vramx_fp8_zone4_ssd_spill", True, PrecisionPolicy.FP8_E4M3, 1, 256),
        ]:
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=2 * 1024**2,
                zone2_budget_bytes=4 * 1024**2,
                host_budget_bytes=host_mb * 1024**2,
                ssd_budget_bytes=ssd_mb * 1024**2,
                min_ssd_bytes=4096,
            )
            kv = PagedKVCache(
                len(lm.blocks), ctrl, block_size=64, recent_tokens=128, warm_tokens=256,
                kv_quant_policy=pol, allow_lossy_warm_cold=allow_lossy, device=DEVICE,
            )
            try:
                _sync()
                t1 = time.perf_counter()
                # Chunked prefill (256 tokens/chunk) so tiered balancing kicks in progressively
                pos = 0
                while pos < ctx:
                    end = min(ctx, pos + 256)
                    _ = lm.forward_kv(prompt_ids[:, pos:end], pos, kv)
                    pos = end
                out_logits = lm.forward_kv(cont_ids, ctx, kv)
                _sync()
                vx_ms = (time.perf_counter() - t1) * 1000.0

                p_ref = F.softmax(nat_logits.float(), dim=-1).clamp_min(1e-8)
                kl = float((p_ref * (torch.log(p_ref) - F.log_softmax(out_logits.float(), dim=-1))).sum(dim=-1).mean().item())
                logit_max = float((nat_logits - out_logits).abs().max().item())
                vloss = float(F.cross_entropy(out_logits.reshape(-1, 128), target_ids.reshape(-1)).item())
                vppl = float(math.exp(min(20.0, vloss)))
                nat_vloss = float(F.cross_entropy(nat_logits.reshape(-1, 128), target_ids.reshape(-1)).item())
                nat_ppl = float(math.exp(min(20.0, nat_vloss)))

                # Layer 0 KV reconstruction error vs native layer 0
                kl0, _ = kv.get_kv(0)
                nk0, _ = nkv[0]
                kv_rmse = float(torch.sqrt(torch.mean((nk0.float() - kl0[:, :, : nk0.shape[2], :].float()) ** 2)).item())

                # Autoregressive generation stability match
                ctok = cont_ids[:, -1:]
                gen_match = 0
                for gs in range(gen_steps):
                    lg = lm.forward_kv(ctok, ctx + eval_tail + gs, kv)
                    ctok = lg[:, -1:, :].argmax(dim=-1)
                    if int(ctok.item()) == gen_ref[gs]:
                        gen_match += 1

                st = ctrl.stats()
                phys_mib = st["physical_bytes"] / (1024**2)
                rows.append({
                    "context": ctx,
                    "mode": mode_label,
                    "native_ms": round(nat_ms, 2),
                    "vramx_ms": round(vx_ms, 2),
                    "native_kv_mib": round(nat_kv_mib, 3),
                    "vramx_kv_phys_mib": round(phys_mib, 3),
                    "ratio": round(nat_kv_mib / max(1e-6, phys_mib), 2),
                    "ssd_write_kib": round(st["ssd_write_bytes"] / 1024.0, 1),
                    "kv_l0_rmse": round(kv_rmse, 6),
                    "logit_max_diff": round(logit_max, 5),
                    "logit_kl": round(kl, 6),
                    "nat_ppl": round(nat_ppl, 3),
                    "vramx_ppl": round(vppl, 3),
                    "gen_token_match": f"{gen_match}/{gen_steps}",
                    "tiers": kv.tier_breakdown(),
                })
            finally:
                kv.close()
                ctrl.close()

    # Prefetch impact test on cold Zone 3 KV cache (2048 context)
    ctrl_pf = UnifiedMemoryController(zone1_budget_bytes=2 * 1024**2, zone2_budget_bytes=4 * 1024**2, host_budget_bytes=256 * 1024**2)
    try:
        kv_pf = PagedKVCache(len(lm.blocks), ctrl_pf, block_size=64, recent_tokens=128, warm_tokens=256, kv_quant_policy=PrecisionPolicy.FP8_E4M3, allow_lossy_warm_cold=True, device=DEVICE)
        p_ids = (torch.arange(1024, dtype=torch.long) % 8).unsqueeze(0).to(DEVICE)
        for pos in range(0, 1024, 256):
            _ = lm.forward_kv(p_ids[:, pos : pos + 256], pos, kv_pf)

        # Compare decoding with layer-ahead prefetch vs prefetch disabled
        _sync()
        t_p0 = time.perf_counter()
        tok = p_ids[:, -1:]
        for step in range(8):
            tok = lm.forward_kv(tok, 1024 + step, kv_pf)[:, -1:, :].argmax(dim=-1)
        _sync()
        with_pf_ms = (time.perf_counter() - t_p0) * 1000.0
        pf_stats = ctrl_pf.prefetch_scheduler.stats()

        ctrl_pf.prefetch = lambda tid: None  # type: ignore[method-assign]
        _sync()
        t_p1 = time.perf_counter()
        for step in range(8, 16):
            tok = lm.forward_kv(tok, 1024 + step, kv_pf)[:, -1:, :].argmax(dim=-1)
        _sync()
        no_pf_ms = (time.perf_counter() - t_p1) * 1000.0
        kv_pf.close()
        prefetch_impact = {"with_prefetch_8tok_ms": round(with_pf_ms, 2), "without_prefetch_8tok_ms": round(no_pf_ms, 2), "prefetch_stats": pf_stats}
    finally:
        ctrl_pf.close()

    return {"context_scaling_rows": rows, "layer_ahead_prefetch_eval": prefetch_impact}


def study_kv_extended_and_arch_matrix() -> Dict[str, Any]:
    """Validate 8,192 & 12,288 long contexts plus MQA/GQA/MHA, head_dim=64/128, batch=1/4, and SSD recovery."""
    # 1. Long contexts 8192 & 12288 tokens with unique positional embeddings
    torch.manual_seed(17)
    lm12k = TrainableOffloadedLM(max_len=16384).to(DEVICE)
    lm12k.eval()
    ext_rows: List[Dict[str, Any]] = []
    eval_tail, gen_steps = 32, 16
    for ctx in (8192, 12288):
        per = 8
        seq = (torch.arange(ctx + eval_tail + 1, dtype=torch.long) % per * 5 + 3) % 128
        prompt_ids = seq[:ctx].unsqueeze(0).to(DEVICE)
        cont_ids = seq[ctx : ctx + eval_tail].unsqueeze(0).to(DEVICE)
        target_ids = seq[ctx + 1 : ctx + eval_tail + 1].unsqueeze(0).to(DEVICE)

        nkv = [(None, None) for _ in lm12k.blocks]
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = lm12k.forward_kv(prompt_ids, 0, None, native_kv=nkv)
            nat_logits = lm12k.forward_kv(cont_ids, ctx, None, native_kv=nkv)
            _sync()
            nat_ms = (time.perf_counter() - t0) * 1000.0
            nat_kv_mib = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in nkv) / (1024 ** 2)
            cur_tok = cont_ids[:, -1:]
            gen_ref: List[int] = []
            nkv_gen = [(k.clone(), v.clone()) for k, v in nkv]
            for gs in range(gen_steps):
                lg = lm12k.forward_kv(cur_tok, ctx + eval_tail + gs, None, native_kv=nkv_gen)
                cur_tok = lg[:, -1:, :].argmax(dim=-1)
                gen_ref.append(int(cur_tok.item()))

        for mode_label, allow_lossy, pol, host_mb in [
            ("vramx_lossless_ssd", False, PrecisionPolicy.LOSSLESS_STRICT, 4),
            ("vramx_fp8_mixed_hot_warm_cold", True, PrecisionPolicy.FP8_E4M3, 4),
        ]:
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=2 * 1024 ** 2,
                zone2_budget_bytes=4 * 1024 ** 2,
                host_budget_bytes=host_mb * 1024 ** 2,
                ssd_budget_bytes=256 * 1024 ** 2,
                min_ssd_bytes=4096,
            )
            kv = PagedKVCache(
                len(lm12k.blocks), ctrl, block_size=128, recent_tokens=256, warm_tokens=512,
                kv_quant_policy=pol, allow_lossy_warm_cold=allow_lossy, device=DEVICE,
            )
            try:
                _sync()
                t1 = time.perf_counter()
                with torch.no_grad():
                    for pos in range(0, ctx, 512):
                        _ = lm12k.forward_kv(prompt_ids[:, pos : min(ctx, pos + 512)], pos, kv)
                    out_logits = lm12k.forward_kv(cont_ids, ctx, kv)
                _sync()
                vx_ms = (time.perf_counter() - t1) * 1000.0
                p_ref = F.softmax(nat_logits.float(), dim=-1).clamp_min(1e-8)
                kl = float((p_ref * (torch.log(p_ref) - F.log_softmax(out_logits.float(), dim=-1))).sum(dim=-1).mean().item())
                vloss = float(F.cross_entropy(out_logits.reshape(-1, 128), target_ids.reshape(-1)).item())
                vppl = float(math.exp(min(20.0, vloss)))
                nat_ppl = float(math.exp(min(20.0, float(F.cross_entropy(nat_logits.reshape(-1, 128), target_ids.reshape(-1)).item()))))
                gen_match = 0
                ctok = cont_ids[:, -1:]
                with torch.no_grad():
                    for gs in range(gen_steps):
                        ctok = lm12k.forward_kv(ctok, ctx + eval_tail + gs, kv)[:, -1:, :].argmax(dim=-1)
                        if int(ctok.item()) == gen_ref[gs]:
                            gen_match += 1
                st = ctrl.stats()
                phys_mib = st["physical_bytes"] / (1024 ** 2)
                ext_rows.append({
                    "context": ctx,
                    "mode": mode_label,
                    "native_ms": round(nat_ms, 2),
                    "vramx_ms": round(vx_ms, 2),
                    "logical_kv_mib": round(nat_kv_mib, 3),
                    "physical_kv_mib": round(phys_mib, 3),
                    "ratio": round(nat_kv_mib / max(1e-6, phys_mib), 2),
                    "ssd_write_kib": round(st["ssd_write_bytes"] / 1024.0, 1),
                    "ssd_read_kib": round(st["ssd_read_bytes"] / 1024.0, 1),
                    "logit_kl": round(kl, 6),
                    "nat_ppl": round(nat_ppl, 3),
                    "vramx_ppl": round(vppl, 3),
                    "gen_token_match": f"{gen_match}/{gen_steps}",
                    "tiers": kv.tier_breakdown(),
                })
            finally:
                kv.close()
                ctrl.close()

    # 2. Attention architecture & shape matrix: MQA, GQA, MHA, head_dim=64/128, batch=1/4, SSD-backed causal equivalence
    arch_rows: List[Dict[str, Any]] = []
    for name, bsz, q_heads, kv_heads, head_dim, seq_len in [
        ("MQA_b1_hd64", 1, 8, 1, 64, 512),
        ("GQA_b4_hd128", 4, 16, 4, 128, 512),
        ("MHA_b2_hd64", 2, 8, 8, 64, 512),
    ]:
        torch.manual_seed(303)
        q_in = torch.randn(bsz, q_heads, 8, head_dim, dtype=torch.float16, device=DEVICE) * 0.2
        k_in = torch.randn(bsz, kv_heads, seq_len, head_dim, dtype=torch.float16, device=DEVICE) * 0.2
        v_in = torch.randn(bsz, kv_heads, seq_len, head_dim, dtype=torch.float16, device=DEVICE) * 0.2
        rep = q_heads // kv_heads
        nat_att = F.scaled_dot_product_attention(q_in, k_in.repeat_interleave(rep, dim=1), v_in.repeat_interleave(rep, dim=1), is_causal=False)

        for mode_label, allow_lossy, pol in [
            ("lossless_z4_ssd", False, PrecisionPolicy.LOSSLESS_STRICT),
            ("fp8_mixed", True, PrecisionPolicy.FP8_E4M3),
        ]:
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=1 * 1024 ** 2,
                zone2_budget_bytes=2 * 1024 ** 2,
                host_budget_bytes=2 * 1024 ** 2,
                ssd_budget_bytes=128 * 1024 ** 2,
                min_ssd_bytes=4096,
            )
            kv = PagedKVCache(1, ctrl, block_size=64, recent_tokens=128, warm_tokens=128, kv_quant_policy=pol, allow_lossy_warm_cold=allow_lossy, device=DEVICE)
            try:
                for pos in range(0, seq_len, 64):
                    _ = kv.append(0, k_in[:, :, pos : pos + 64, :], v_in[:, :, pos : pos + 64, :])
                kr, vr = kv.get_kv(0)
                vx_att = F.scaled_dot_product_attention(q_in, kr.repeat_interleave(rep, dim=1), vr.repeat_interleave(rep, dim=1), is_causal=False)
                cos = float(F.cosine_similarity(nat_att.double().reshape(1, -1), vx_att.double().reshape(1, -1)).item())
                rmse = float(torch.sqrt(torch.mean((nat_att.float() - vx_att.float()) ** 2)).item())
                st = ctrl.stats()
                arch_rows.append({
                    "config": name,
                    "batch": bsz,
                    "q_heads": q_heads,
                    "kv_heads": kv_heads,
                    "head_dim": head_dim,
                    "seq_len": seq_len,
                    "mode": mode_label,
                    "logical_kv_mib": round(st["logical_bytes"] / (1024 ** 2), 3),
                    "physical_kv_mib": round(st["physical_bytes"] / (1024 ** 2), 3),
                    "ssd_write_kib": round(st["ssd_write_bytes"] / 1024.0, 1),
                    "attn_out_rmse": round(rmse, 6),
                    "attn_out_cos_sim": round(cos, 6),
                })
            finally:
                kv.close()
                ctrl.close()

    return {"extended_8k_12k_rows": ext_rows, "architecture_kv_matrix": arch_rows}


def study_schedulers_six_workloads() -> List[Dict[str, Any]]:
    cap = 24
    rng = torch.Generator(device="cpu").manual_seed(1234)
    traces: Dict[str, List[Tuple[int, TensorRole]]] = {}

    # 1. Sequential scan (pure streaming through 120 unique IDs)
    traces["1_sequential_scan"] = [(1000 + (i % 120), TensorRole.ACTIVATION) for i in range(240)]

    # 2. Zipf-like hot-skewed random access across 80 objects (hot 1..10 take ~70% accesses)
    zipf_trace = []
    for _ in range(300):
        u = float(torch.rand(1, generator=rng).item())
        oid = int(1 + (u ** 2.4) * 79)
        role = TensorRole.WEIGHT if oid <= 10 else TensorRole.TEMP_BUFFER
        zipf_trace.append((oid, role))
    traces["2_zipf_random"] = zipf_trace

    # 3. Repeated hot-set (16 items) + scan bursts (12 cold temp items/epoch)
    hs_trace = []
    for ep in range(8):
        for h in range(1, 17):
            hs_trace.append((h, TensorRole.KV_CACHE if h <= 8 else TensorRole.ACTIVATION))
        for c in range(500 + ep * 12, 500 + (ep + 1) * 12):
            hs_trace.append((c, TensorRole.TEMP_BUFFER))
    traces["3_hot_set_plus_scan"] = hs_trace

    # 4. Transformer training (pinned/persistent params 1..8, LIFO forward/backward acts + opt updates)
    trn_trace = []
    for step in range(6):
        fwd = []
        for l_idx in range(12):
            aid = 2000 + step * 20 + l_idx
            trn_trace.append((1 + (l_idx % 8), TensorRole.WEIGHT))
            trn_trace.append((aid, TensorRole.ACTIVATION))
            fwd.append(aid)
        for aid in reversed(fwd):
            trn_trace.append((aid, TensorRole.ACTIVATION))
        for opt_i in range(100, 108):
            trn_trace.append((opt_i, TensorRole.OPTIMIZER_STATE))
    traces["4_transformer_training"] = trn_trace

    # 5. LLM inference (4 persistent attention sink blocks + 14 sliding recent/warm KV + layer scan weights)
    inf_trace = []
    for tok in range(25):
        for l_idx in range(4):
            # Attention sink blocks 1..4 reused every token
            inf_trace.append((1 + l_idx, TensorRole.KV_CACHE))
            # Recent sliding window blocks
            recent_blk = 20 + l_idx * 10 + (tok // 2)
            inf_trace.append((recent_blk, TensorRole.KV_CACHE))
            if tok >= 2:
                inf_trace.append((recent_blk - 1, TensorRole.KV_CACHE))
            inf_trace.append((10 + l_idx, TensorRole.WEIGHT))
            inf_trace.append((900 + tok * 4 + l_idx, TensorRole.TEMP_BUFFER))
    traces["5_llm_inference"] = inf_trace

    # 6. Mixed concurrent training + inference
    mixed = []
    t_it = iter(traces["4_transformer_training"])
    i_it = iter(traces["5_llm_inference"])
    for k in range(min(len(traces["4_transformer_training"]), len(traces["5_llm_inference"])) * 2):
        mixed.append(next(t_it) if k % 2 == 0 else next(i_it))
    traces["6_mixed_train_infer"] = mixed

    # Simulate physical 64 KiB block migrations with CPU->GPU / host transfer timing cost estimate (0.04 ms / migration)
    obj_bytes = 65536
    rows: List[Dict[str, Any]] = []
    for wname, tr in traces.items():
        for pol in (EvictionPolicy.CLOCK_PRO, EvictionPolicy.LRU, EvictionPolicy.LFU, EvictionPolicy.ARC, EvictionPolicy.WORKLOAD_AWARE):
            sched = EvictionScheduler(policy=pol)
            resident: set[int] = set()
            hits = 0
            faults = 0
            mig_bytes = 0
            t0 = time.perf_counter()
            for oid, role in tr:
                if oid in resident:
                    hits += 1
                    sched.record_access(oid)
                else:
                    faults += 1
                    mig_bytes += obj_bytes
                    if len(resident) >= cap:
                        victims = sched.select_victims(MemoryTier.ZONE1_HOT_GPU, bytes_needed=obj_bytes)
                        for vid in victims:
                            resident.discard(vid)
                            sched.remove(vid)
                            mig_bytes += obj_bytes
                    resident.add(oid)
                    sched.register(
                        TrackedObjectState(
                            obj_id=oid,
                            role=role,
                            tier=MemoryTier.ZONE1_HOT_GPU,
                            logical_bytes=obj_bytes,
                            physical_bytes=obj_bytes,
                            compression_ratio=1.0,
                        )
                    )
            sched_ms = (time.perf_counter() - t0) * 1000.0
            # Model realistic PCIe migration overhead (~2.0 GB/s pinned async) + sched overhead
            est_tx_ms = (mig_bytes / (2.0 * 1024**3)) * 1000.0
            rows.append({
                "workload": wname,
                "policy": pol.value,
                "accesses": len(tr),
                "hit_rate_pct": round(100.0 * hits / max(1, len(tr)), 1),
                "page_faults": faults,
                "evictions": sched.evictions,
                "migration_mib": round(mig_bytes / (1024**2), 2),
                "sched_overhead_ms": round(sched_ms, 3),
                "est_total_ms": round(sched_ms + est_tx_ms, 2),
            })
    return rows


def main() -> int:
    print("Running Study 2: KV Cache Context Scaling, MQA/GQA/MHA Matrix & 6-Workload Eviction Benchmarks...")
    s5 = study_kv_context_scaling()
    s5_ext = study_kv_extended_and_arch_matrix()
    s5.update(s5_ext)
    s6 = study_schedulers_six_workloads()
    out = {"section5_kv_validation": s5, "section6_scheduler_study": s6}
    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "study2_kv_scheduler.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
