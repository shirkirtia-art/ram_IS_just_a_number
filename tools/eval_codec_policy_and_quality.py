#!/usr/bin/env python3
"""VRAMX-AI 2.0 Empirical Study 1 (Sections 3 & 4):
1. End-to-end Codec Cost-Model & no-expansion threshold sweep (0.98 vs 0.90 vs 0.85 vs 0.75) + decision cache study.
2. Multi-seed, longer-schedule Numerical Quality Validation isolating FP8, INT8, NF4 independently and combined,
   tracking gradient errors, loss curves, validation perplexity, next-token accuracy, logits max-abs-diff & KL divergence.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from vramx.codecs import CodecCostModel, CodecId, CodecPolicyEngine
from vramx.controller import UnifiedMemoryController
from vramx.metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole
from vramx.quantization import (
    dequantize_fp8,
    dequantize_int8,
    dequantize_nf4,
    measure_reconstruction_error,
    quantize_fp8,
    quantize_int8,
    quantize_nf4,
)
from vramx.training import PagedAdamW, ai_saved_tensors_hooks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def study_compression_policy_and_thresholds() -> Dict[str, Any]:
    torch.manual_seed(42)
    shape = (2048, 2048)
    workloads = [
        ("dense_fp32_opt", torch.randn(shape, dtype=torch.float32, device=DEVICE) * 0.01, TensorRole.OPTIMIZER_STATE),
        ("dense_fp16_act", torch.randn(shape, dtype=torch.float16, device=DEVICE), TensorRole.ACTIVATION),
        ("semi_sparse_grad_60", torch.randn(shape, dtype=torch.float32, device=DEVICE) * (torch.rand(shape, device=DEVICE) > 0.60), TensorRole.GRADIENT),
        ("sparse_grad_90", torch.randn(shape, dtype=torch.float32, device=DEVICE) * (torch.rand(shape, device=DEVICE) > 0.90), TensorRole.GRADIENT),
        ("structured_int32", torch.arange(2048, dtype=torch.int32, device=DEVICE).repeat(2048, 1), TensorRole.GENERIC),
        ("incomp_rand_u8", torch.randint(0, 256, shape, dtype=torch.uint8, device=DEVICE), TensorRole.GENERIC),
    ]

    policy_rows: List[Dict[str, Any]] = []
    for name, t, role in workloads:
        meta = TensorMetadata(
            role=role,
            lossless_required=True,
            precision_policy=PrecisionPolicy.LOSSLESS_STRICT,
            dtype_str=str(t.dtype).replace("torch.", ""),
            shape=tuple(t.shape),
        )
        row: Dict[str, Any] = {"dataset": name, "orig_mib": round(t.numel() * t.element_size() / (1024**2), 2)}
        for mode_label, force_c, tier_p, tier_dst in [
            ("cost_model_low_pressure_z3", None, 0.0, MemoryTier.ZONE3_HOST_RAM),
            ("cost_model_high_pressure_z3", None, 0.85, MemoryTier.ZONE3_HOST_RAM),
            ("forced_zstd_z3", CodecId.ZSTD, 0.0, MemoryTier.ZONE3_HOST_RAM),
            ("forced_lz4_z3", CodecId.LZ4, 0.0, MemoryTier.ZONE3_HOST_RAM),
            ("zone4_ssd_zstd", CodecId.ZSTD, 0.0, MemoryTier.ZONE4_SSD),
        ]:
            eng = CodecPolicyEngine(verify_integrity=True, use_decision_cache=False)
            if force_c is None:
                c_sel, _ = eng.choose_codec(t, meta, tier_dst, tier_pressure=tier_p)
            else:
                c_sel = force_c

            # Also time UnifiedMemoryController put+get end-to-end when tier=ZONE3_HOST_RAM
            if mode_label.endswith("_z3"):
                ctrl = UnifiedMemoryController(host_budget_bytes=512 * 1024**2)
                if tier_p > 0.5:
                    ctrl.zone_used[MemoryTier.ZONE3_HOST_RAM] = int(0.85 * ctrl.zone_budgets[MemoryTier.ZONE3_HOST_RAM])
                if force_c is not None:
                    ctrl.codec_engine.choose_codec = lambda *a, **kw: (force_c, None)  # type: ignore[method-assign]
                _sync()
                t0 = time.perf_counter()
                tid = ctrl.put_tensor(t, metadata=meta, preferred_tier=MemoryTier.ZONE3_HOST_RAM)
                recon = ctrl.get_tensor(tid, device=DEVICE)
                _sync()
                rt_ms = (time.perf_counter() - t0) * 1000.0
                phys_b = ctrl._records[tid].physical_bytes
                actual_c = ctrl._records[tid].codec_id.name
                ctrl.free_tensor(tid)
                ctrl.close()
                row[mode_label] = {
                    "codec": actual_c,
                    "ratio": round((t.numel() * t.element_size()) / max(1, phys_b), 2),
                    "rt_ms": round(rt_ms, 2),
                }
            else:
                _sync()
                t0 = time.perf_counter()
                blob = eng.compress(t, meta, tier_dst, force_codec=c_sel, tier_pressure=tier_p)
                _ = eng.decompress(blob, device=DEVICE)
                _sync()
                rt_ms = (time.perf_counter() - t0) * 1000.0
                row[mode_label] = {
                    "codec": blob.codec_id.name,
                    "ratio": round(blob.compression_ratio, 2),
                    "rt_ms": round(rt_ms, 2),
                }
        policy_rows.append(row)

    # Sweep no-expansion fallback threshold [0.98, 0.90, 0.85, 0.75] on marginal compressibility data (1.12x)
    # Build float tensor with ~1.12x Zstd compressibility (quantized step bins mixed with entropy)
    g = torch.Generator(device="cpu").manual_seed(7)
    marginal = (torch.randint(0, 64, (1024, 1024), dtype=torch.int32, generator=g).float() * 0.03125 + torch.randn((1024, 1024), generator=g) * 0.001).to(DEVICE)
    m_meta = TensorMetadata(role=TensorRole.ACTIVATION, lossless_required=True, dtype_str="float32", shape=(1024, 1024))
    thresh_sweep: List[Dict[str, Any]] = []
    for thr in (0.98, 0.90, 0.85, 0.75):
        cm = CodecCostModel(max_store_ratio_ssd=thr, no_expansion_ratio=thr)
        eng = CodecPolicyEngine(cost_model=cm, use_decision_cache=False)
        _sync()
        t0 = time.perf_counter()
        b = eng.compress(marginal, m_meta, MemoryTier.ZONE3_HOST_RAM, force_codec=CodecId.ZSTD)
        _ = eng.decompress(b, device=DEVICE)
        _sync()
        rt_ms = (time.perf_counter() - t0) * 1000.0
        thresh_sweep.append({
            "threshold": thr,
            "resulting_codec": b.codec_id.name,
            "ratio": round(b.compression_ratio, 3),
            "roundtrip_ms": round(rt_ms, 2),
            "expansion_prevented": eng.telemetry.expansion_prevented,
        })

    # Cache hit speedup measurement
    eng_c = CodecPolicyEngine(use_decision_cache=True)
    meta_c = TensorMetadata(role=TensorRole.OPTIMIZER_STATE, lossless_required=True, assume_nonzero=True, dtype_str="float32", shape=(1024, 1024))
    tc = torch.randn(1024, 1024, device=DEVICE)
    _sync()
    t0 = time.perf_counter()
    c1, _ = eng_c.choose_codec(tc, meta_c, MemoryTier.ZONE3_HOST_RAM)
    _sync()
    uncached_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    for _ in range(100):
        eng_c.choose_codec(tc, meta_c, MemoryTier.ZONE3_HOST_RAM)
    cached_ms = (time.perf_counter() - t1) * 1000.0 / 100.0

    return {
        "policy_comparison": policy_rows,
        "threshold_sweep_on_marginal_data": thresh_sweep,
        "decision_cache_latency": {
            "uncached_ms": round(uncached_ms, 4),
            "cached_ms": round(cached_ms, 5),
            "speedup": round(uncached_ms / max(1e-6, cached_ms), 1),
        },
    }


class CausalLMNet(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 128, n_heads: int = 4, n_layers: int = 4, max_len: int = 96) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(t, t, device=idx.device, dtype=torch.bool), diagonal=1)
        for layer in self.layers:
            x = layer(x, src_mask=mask, is_causal=True)
        return self.lm_head(self.norm(x))


def _make_lm_data(vocab: int, seq_len: int, n_seq: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.empty((n_seq, seq_len + 1), dtype=torch.long)
    for i in range(n_seq):
        period = int(torch.randint(4, 12, (1,), generator=g).item())
        offset = int(torch.randint(0, vocab, (1,), generator=g).item())
        stride = int(torch.randint(1, 5, (1,), generator=g).item())
        base = torch.arange(seq_len + 1, dtype=torch.long)
        toks = (offset + (base % period) * stride + (base // period) * 2) % vocab
        noise_m = torch.rand(seq_len + 1, generator=g) < 0.04
        toks = torch.where(noise_m, torch.randint(0, vocab, (seq_len + 1,), generator=g), toks)
        data[i] = toks
    return data.to(DEVICE)


def _kl_divergence(logits_ref: torch.Tensor, logits_q: torch.Tensor) -> float:
    p = F.softmax(logits_ref.float(), dim=-1).clamp_min(1e-8)
    log_p = torch.log(p)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    return float((p * (log_p - log_q)).sum(dim=-1).mean().item())


def study_numerical_quality_multiseed() -> Dict[str, Any]:
    seeds = [42, 123, 777]
    steps = 120
    train_data = _make_lm_data(128, 64, 256, seed=10)
    val_data = _make_lm_data(128, 64, 64, seed=20)

    variants = [
        ("native_fp32_ref", False, PrecisionPolicy.LOSSLESS_STRICT, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("vramx_lossless", False, PrecisionPolicy.LOSSLESS_STRICT, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("act_fp8_only", True, PrecisionPolicy.FP8_E4M3, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("act_int8_only", True, PrecisionPolicy.INT8_PER_BLOCK, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("opt_fp8_only", False, PrecisionPolicy.LOSSLESS_STRICT, True, PrecisionPolicy.FP8_E4M3),
        ("opt_int8_only", False, PrecisionPolicy.LOSSLESS_STRICT, True, PrecisionPolicy.INT8_PER_BLOCK),
        ("combined_fp8_act_int8_opt", True, PrecisionPolicy.FP8_E4M3, True, PrecisionPolicy.INT8_PER_BLOCK),
        ("combined_int8_act_fp8_opt", True, PrecisionPolicy.INT8_PER_BLOCK, True, PrecisionPolicy.FP8_E4M3),
    ]

    summary_rows: List[Dict[str, Any]] = []
    # Pre-run native across seeds to get exact references (grads, loss curve, val logits, params)
    native_refs: Dict[int, Dict[str, Any]] = {}
    for s in seeds:
        torch.manual_seed(s)
        m = CausalLMNet().to(DEVICE)
        init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
        g_order = torch.Generator(device="cpu").manual_seed(s + 999)
        batches = [torch.randint(0, train_data.shape[0], (32,), generator=g_order) for _ in range(steps)]
        loss_curve: List[float] = []
        step0_grads: List[torch.Tensor] = []
        for st in range(steps):
            b = train_data[batches[st]]
            opt.zero_grad(set_to_none=True)
            logits = m(b[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, 128), b[:, 1:].reshape(-1))
            loss.backward()
            if st == 0:
                step0_grads = [p.grad.detach().clone() for p in m.parameters() if p.grad is not None]
            opt.step()
            loss_curve.append(float(loss.item()))
        with torch.no_grad():
            m.eval()
            val_logits = m(val_data[:, :-1])
            val_loss = float(F.cross_entropy(val_logits.reshape(-1, 128), val_data[:, 1:].reshape(-1)).item())
            val_ppl = float(math.exp(min(20.0, val_loss)))
            val_acc = float((val_logits.argmax(dim=-1) == val_data[:, 1:]).float().mean().item())
        native_refs[s] = {
            "init_sd": init_sd,
            "batches": batches,
            "loss_curve": loss_curve,
            "step0_grads": step0_grads,
            "val_logits": val_logits.detach().clone(),
            "val_ppl": val_ppl,
            "val_acc": val_acc,
            "params": [p.detach().clone() for p in m.parameters()],
        }

    for vname, act_lossy, act_pol, opt_q, opt_pol in variants:
        if vname == "native_fp32_ref":
            ppls = [native_refs[s]["val_ppl"] for s in seeds]
            accs = [native_refs[s]["val_acc"] * 100.0 for s in seeds]
            summary_rows.append({
                "variant": vname,
                "seeds": len(seeds),
                "steps": steps,
                "grad_rel_l2_step0": 0.0,
                "grad_cos_step0": 1.0,
                "final_train_loss": round(sum(native_refs[s]["loss_curve"][-1] for s in seeds) / len(seeds), 4),
                "val_ppl_mean": round(sum(ppls) / len(ppls), 3),
                "val_acc_mean_pct": round(sum(accs) / len(accs), 2),
                "logit_kl_vs_native": 0.0,
                "logit_max_abs_diff": 0.0,
                "max_param_diff": 0.0,
                "status": "REFERENCE",
            })
            continue

        grad_l2s, grad_coss, final_losses, loss_curve_diffs, ppls, accs, kls, max_l_diffs, max_p_diffs = [], [], [], [], [], [], [], [], []
        for s in seeds:
            ref = native_refs[s]
            m = CausalLMNet().to(DEVICE)
            m.load_state_dict(ref["init_sd"])
            ctrl = UnifiedMemoryController(host_budget_bytes=512 * 1024**2)
            opt = PagedAdamW(
                m.parameters(), controller=ctrl, lr=1.5e-3, weight_decay=1e-2,
                quantize_states=opt_q, state_precision=opt_pol, min_offload_bytes=16384,
            )
            try:
                last_loss = 0.0
                max_lc_diff = 0.0
                for st in range(steps):
                    b = train_data[ref["batches"][st]]
                    opt.zero_grad(set_to_none=True)
                    with ai_saved_tensors_hooks(ctrl, allow_lossy=act_lossy, precision_policy=act_pol, min_bytes=4096):
                        logits = m(b[:, :-1])
                        loss = F.cross_entropy(logits.reshape(-1, 128), b[:, 1:].reshape(-1))
                        loss.backward()
                    if st == 0:
                        g_vec = torch.cat([p.grad.detach().reshape(-1) for p in m.parameters() if p.grad is not None])
                        rg_vec = torch.cat([g.reshape(-1) for g in ref["step0_grads"]])
                        err = measure_reconstruction_error(rg_vec, g_vec)
                        grad_l2s.append(err["rel_l2_err"])
                        grad_coss.append(err["cosine_sim"])
                    opt.step()
                    last_loss = float(loss.item())
                    max_lc_diff = max(max_lc_diff, abs(last_loss - ref["loss_curve"][st]))

                with torch.no_grad():
                    m.eval()
                    vlogits = m(val_data[:, :-1])
                    vloss = float(F.cross_entropy(vlogits.reshape(-1, 128), val_data[:, 1:].reshape(-1)).item())
                    vppl = float(math.exp(min(20.0, vloss)))
                    vacc = float((vlogits.argmax(dim=-1) == val_data[:, 1:]).float().mean().item())
                    kl = _kl_divergence(ref["val_logits"], vlogits)
                    ldiff = float((ref["val_logits"] - vlogits).abs().max().item())
                    pdiff = max(float((p - rp).abs().max().item()) for p, rp in zip(m.parameters(), ref["params"]))
                final_losses.append(last_loss)
                loss_curve_diffs.append(max_lc_diff)
                ppls.append(vppl)
                accs.append(vacc * 100.0)
                kls.append(kl)
                max_l_diffs.append(ldiff)
                max_p_diffs.append(pdiff)
            finally:
                opt.close()
                ctrl.close()

        mean_kl = sum(kls) / len(kls)
        mean_ppl = sum(ppls) / len(ppls)
        mean_g_l2 = sum(grad_l2s) / len(grad_l2s)
        max_lc = max(loss_curve_diffs)
        ref_ppl = sum(native_refs[s]["val_ppl"] for s in seeds) / len(seeds)
        ppl_rel_delta = (mean_ppl - ref_ppl) / max(1e-6, ref_ppl)
        if not act_lossy and not opt_q:
            verdict = "PASS_EXACT" if (mean_g_l2 < 1e-6 and mean_kl < 1e-5 and max_lc < 1e-4) else "FAIL_PARITY"
        else:
            verdict = "PASS_QUALITY_GATE" if (mean_kl <= 0.05 and ppl_rel_delta <= 0.03) else "FAIL_DRIFT"

        summary_rows.append({
            "variant": vname,
            "seeds": len(seeds),
            "steps": steps,
            "grad_rel_l2_step0": round(mean_g_l2, 6),
            "grad_cos_step0": round(sum(grad_coss) / len(grad_coss), 6),
            "max_loss_curve_diff": round(max_lc, 6),
            "final_train_loss": round(sum(final_losses) / len(final_losses), 4),
            "val_ppl_mean": round(mean_ppl, 3),
            "val_acc_mean_pct": round(sum(accs) / len(accs), 2),
            "logit_kl_vs_native": round(mean_kl, 6),
            "logit_max_abs_diff": round(max(max_l_diffs), 4),
            "max_param_diff": round(max(max_p_diffs), 6),
            "status": verdict,
        })

    # Independent weight-only quantization evaluation on trained reference seed=42
    m_base = CausalLMNet().to(DEVICE)
    m_base.load_state_dict(native_refs[42]["init_sd"])
    # Load trained params from seed 42
    with torch.no_grad():
        for p, rp in zip(m_base.parameters(), native_refs[42]["params"]):
            p.copy_(rp)
    weight_q_rows: List[Dict[str, Any]] = []
    for wmeth in ("fp8_e4m3", "int8_per_block", "nf4_grouped"):
        mq = copy.deepcopy(m_base)
        with torch.no_grad():
            for p in mq.parameters():
                if p.ndim == 2 and p.numel() >= 1024:
                    if wmeth == "fp8_e4m3":
                        p.copy_(dequantize_fp8(quantize_fp8(p)))
                    elif wmeth == "int8_per_block":
                        p.copy_(dequantize_int8(quantize_int8(p, group_size=64)))
                    else:
                        p.copy_(dequantize_nf4(quantize_nf4(p, group_size=64)))
            mq.eval()
            vl = mq(val_data[:, :-1])
            vloss = float(F.cross_entropy(vl.reshape(-1, 128), val_data[:, 1:].reshape(-1)).item())
            kl = _kl_divergence(native_refs[42]["val_logits"], vl)
            ldiff = float((native_refs[42]["val_logits"] - vl).abs().max().item())
            acc = float((vl.argmax(dim=-1) == val_data[:, 1:]).float().mean().item()) * 100.0
        weight_q_rows.append({
            "weight_quant": wmeth,
            "val_ppl": round(math.exp(min(20.0, vloss)), 3),
            "val_acc_pct": round(acc, 2),
            "logit_kl_vs_native": round(kl, 6),
            "logit_max_abs_diff": round(ldiff, 4),
        })

    return {
        "training_quality_matrix": summary_rows,
        "weight_only_quant_eval": weight_q_rows,
        "quality_thresholds": {
            "lossless_max_param_diff": 1e-4,
            "lossy_max_kl_divergence": 0.05,
            "lossy_max_rel_ppl_increase": 0.03,
        },
    }


def main() -> int:
    print("Running Study 1: Codec Cost Model & Multi-Seed Numerical Quality...")
    s3 = study_compression_policy_and_thresholds()
    s4 = study_numerical_quality_multiseed()
    out = {"section3_compression_policy": s3, "section4_numerical_quality": s4}
    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "study1_policy_quality.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
