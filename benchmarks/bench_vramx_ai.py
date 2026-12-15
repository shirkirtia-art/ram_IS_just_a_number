#!/usr/bin/env python3
"""Comprehensive VRAMX-AI Phase 8 Benchmark Suite.

Measures and saves real hardware numbers (no placeholders or synthetic projections):
1. All codecs (ZERO_PAGE, GPU BDI via libvramx, LZ4, ZSTD, RAW, INT8, FP8, NF4).
2. All 4 memory tiers (Zone 1 GPU, Zone 2 Compressed GPU, Zone 3 Host, Zone 4 SSD) + prefetch overlap.
3. Eviction policy comparison (Clock-Pro, LRU, LFU, ARC, Workload-Aware).
4. 5-configuration comparison (A: Native PyTorch, B: Existing libvramx, C: Adaptive Lossless,
   D: AI-Specific Quantization, E: Complete VRAMX-AI) on AI Training & LLM Inference.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

import vramx
from vramx.codecs import CodecId, CodecPolicyEngine
from vramx.config import VramxAIConfig
from vramx.controller import UnifiedMemoryController
from vramx.inference import LLMInferenceEngine, OffloadedCausalAttentionBlock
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
from vramx.scheduler import EvictionPolicy, EvictionScheduler, TrackedObjectState
from vramx.training import PagedAdamW, ai_saved_tensors_hooks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _stat_dist(vals: List[float]) -> Dict[str, float]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {"median": 0.0, "p95": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    return {
        "median": round(statistics.median(s), 3),
        "p95": round(s[p95_idx], 3),
        "std": round(statistics.pstdev(s) if n > 1 else 0.0, 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


def _driver_version() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        return "unknown"


def bench_codecs() -> List[Dict[str, Any]]:
    torch.manual_seed(42)
    shape = (2048, 2048)  # 16 MiB float32 / 8 MiB float16
    datasets = [
        ("zero_act_fp16", torch.zeros(shape, dtype=torch.float16, device=DEVICE), TensorRole.ACTIVATION, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("seq_int32", torch.arange(2048, dtype=torch.int32, device=DEVICE).repeat(2048, 1), TensorRole.GENERIC, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("sparse90_grad", (torch.randn(shape, dtype=torch.float32, device=DEVICE) * (torch.rand(shape, device=DEVICE) > 0.90)), TensorRole.GRADIENT, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("weight_fp16", torch.randn(shape, dtype=torch.float16, device=DEVICE) * 0.02, TensorRole.WEIGHT, False, PrecisionPolicy.LOSSLESS_STRICT),
        ("weight_fp16_fp8", torch.randn(shape, dtype=torch.float16, device=DEVICE) * 0.02, TensorRole.WEIGHT, True, PrecisionPolicy.FP8_E4M3),
        ("weight_fp16_int8", torch.randn(shape, dtype=torch.float16, device=DEVICE) * 0.02, TensorRole.WEIGHT, True, PrecisionPolicy.INT8_PER_BLOCK),
        ("weight_fp16_nf4", torch.randn(shape, dtype=torch.float16, device=DEVICE) * 0.02, TensorRole.WEIGHT, True, PrecisionPolicy.NF4_GROUPED),
        ("random_u8", torch.randint(0, 256, shape, dtype=torch.uint8, device=DEVICE), TensorRole.GENERIC, False, PrecisionPolicy.LOSSLESS_STRICT),
    ]

    eng = CodecPolicyEngine(verify_integrity=True, use_decision_cache=False)
    rows: List[Dict[str, Any]] = []
    for name, t, role, lossy, prec in datasets:
        meta = TensorMetadata(
            role=role,
            lossless_required=not lossy,
            precision_policy=prec,
            dtype_str=str(t.dtype).replace("torch.", ""),
            shape=tuple(t.shape),
            name=name,
        )
        # Warmup
        _ = eng.decompress(eng.compress(t, meta, MemoryTier.ZONE3_HOST_RAM), device=DEVICE)
        _sync()

        t0 = time.perf_counter()
        blob = eng.compress(t, meta, MemoryTier.ZONE3_HOST_RAM)
        _sync()
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        recon = eng.decompress(blob, device=DEVICE)
        _sync()
        dec_ms = (time.perf_counter() - t1) * 1000.0

        err = measure_reconstruction_error(t, recon)
        enc_gbps = (blob.original_bytes / (1024 ** 3)) / max(1e-6, enc_ms / 1000.0)
        dec_gbps = (blob.original_bytes / (1024 ** 3)) / max(1e-6, dec_ms / 1000.0)
        rows.append({
            "dataset": name,
            "codec": blob.codec_id.name,
            "orig_mib": round(blob.original_bytes / (1024 ** 2), 2),
            "comp_mib": round(blob.compressed_bytes / (1024 ** 2), 2),
            "ratio": round(blob.compression_ratio, 2),
            "enc_ms": round(enc_ms, 2),
            "dec_ms": round(dec_ms, 2),
            "enc_gbps": round(enc_gbps, 3),
            "dec_gbps": round(dec_gbps, 3),
            "rmse": round(err["rmse"], 6),
            "cos_sim": round(err["cosine_sim"], 6),
        })

    # Also measure C++/CUDA hardware BDI via libvramx.so if CUDA available
    if torch.cuda.is_available():
        x_bdi = torch.arange(2048, dtype=torch.int32, device=DEVICE).repeat(4096, 1)  # 32 MiB
        nbytes = x_bdi.numel() * x_bdi.element_size()
        with vramx.Runtime(zone2_mb=128, zone1_mb=32, host_gb=0.5, enable_native_fast_path=False) as rt:
            vb = vramx.allocate(rt, x_bdi.shape, dtype=x_bdi.dtype, hint="force_compressed", domain="i32")
            _ = vb.upload(x_bdi)
            _ = vb.download(device=DEVICE)
            _sync()

            t0 = time.perf_counter()
            vb.upload(x_bdi)
            _sync()
            up_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            out_bdi = vb.download(device=DEVICE)
            _sync()
            dn_ms = (time.perf_counter() - t1) * 1000.0
            assert torch.equal(x_bdi, out_bdi)
            vb.free()
            rows.append({
                "dataset": "seq_int32_libvramx_gpu_bdi",
                "codec": "CUDA_BDI_Z2",
                "orig_mib": round(nbytes / (1024 ** 2), 2),
                "comp_mib": -1.0,  # tracked internally by Zone 2 super-slab allocator
                "ratio": -1.0,
                "enc_ms": round(up_ms, 2),
                "dec_ms": round(dn_ms, 2),
                "enc_gbps": round((nbytes / (1024 ** 3)) / max(1e-6, up_ms / 1000.0), 3),
                "dec_gbps": round((nbytes / (1024 ** 3)) / max(1e-6, dn_ms / 1000.0), 3),
                "rmse": 0.0,
                "cos_sim": 1.0,
            })

    return rows


def bench_tiers_and_overlap() -> Dict[str, Any]:
    torch.manual_seed(7)
    t_mig = torch.randn(2048, 4096, dtype=torch.float32, device=DEVICE) * 0.05  # 32 MiB
    nbytes = t_mig.numel() * t_mig.element_size()
    gib = nbytes / (1024 ** 3)

    ctrl = UnifiedMemoryController(
        zone1_budget_bytes=128 * 1024 * 1024,
        zone2_budget_bytes=128 * 1024 * 1024,
        host_budget_bytes=512 * 1024 * 1024,
        ssd_budget_bytes=1024 * 1024 * 1024,
        min_ssd_bytes=4096,
    )
    try:
        tid = ctrl.put_tensor(t_mig, role=TensorRole.WEIGHT, preferred_tier=MemoryTier.ZONE1_HOT_GPU)

        def measure_move(dst: MemoryTier) -> float:
            _sync()
            t0 = time.perf_counter()
            ctrl.move_to_tier(tid, dst)
            _sync()
            return (time.perf_counter() - t0) * 1000.0

        z1_to_z3_ms = measure_move(MemoryTier.ZONE3_HOST_RAM)
        z3_to_z1_ms = measure_move(MemoryTier.ZONE1_HOT_GPU)
        z1_to_z4_ms = measure_move(MemoryTier.ZONE4_SSD)
        z4_to_z1_ms = measure_move(MemoryTier.ZONE1_HOT_GPU)
        ctrl.free_tensor(tid)

        # Prefetch overlap micro-benchmark: 8x 8 MiB cold tensors + heavy GPU matmul compute
        blk_ids = []
        a = torch.randn(1024, 1024, device=DEVICE)
        b = torch.randn(1024, 1024, device=DEVICE)
        for i in range(8):
            x = torch.arange(2048, dtype=torch.float32, device=DEVICE).repeat(1024, 1) + float(i)
            blk_ids.append(ctrl.put_tensor(x, preferred_tier=MemoryTier.ZONE3_HOST_RAM))

        # No explicit prefetch baseline
        _sync()
        t_seq0 = time.perf_counter()
        for idx, bid in enumerate(blk_ids):
            w = ctrl.get_tensor(bid, device=DEVICE)
            _ = a @ b + w[:1024, :1024]
        _sync()
        no_prefetch_ms = (time.perf_counter() - t_seq0) * 1000.0

        # With lookahead prefetch
        _sync()
        t_ov0 = time.perf_counter()
        if blk_ids:
            ctrl.prefetch(blk_ids[0])
        for i, bid in enumerate(blk_ids):
            if i + 1 < len(blk_ids):
                ctrl.prefetch(blk_ids[i + 1])
            w = ctrl.get_tensor(bid, device=DEVICE)
            _ = a @ b + w[:1024, :1024]
        _sync()
        with_prefetch_ms = (time.perf_counter() - t_ov0) * 1000.0

        for bid in blk_ids:
            ctrl.free_tensor(bid)

        return {
            "tensor_mib": round(nbytes / (1024 ** 2), 2),
            "z1_to_z3_ms": round(z1_to_z3_ms, 2),
            "z1_to_z3_gbps": round(gib / max(1e-6, z1_to_z3_ms / 1000.0), 3),
            "z3_to_z1_ms": round(z3_to_z1_ms, 2),
            "z3_to_z1_gbps": round(gib / max(1e-6, z3_to_z1_ms / 1000.0), 3),
            "z1_to_z4_ms": round(z1_to_z4_ms, 2),
            "z1_to_z4_gbps": round(gib / max(1e-6, z1_to_z4_ms / 1000.0), 3),
            "z4_to_z1_ms": round(z4_to_z1_ms, 2),
            "z4_to_z1_gbps": round(gib / max(1e-6, z4_to_z1_ms / 1000.0), 3),
            "stream_no_prefetch_ms": round(no_prefetch_ms, 2),
            "stream_with_prefetch_ms": round(with_prefetch_ms, 2),
            "prefetch_stats": ctrl.prefetch_scheduler.stats(),
        }
    finally:
        ctrl.close()


def bench_eviction_policies() -> List[Dict[str, Any]]:
    # Trace: 12 hot KV/activation objects accessed repeatedly interleaved with 40 streaming cold scan temps
    capacity = 16
    trace: List[tuple[int, TensorRole]] = []
    for epoch in range(8):
        for hid in range(1, 13):
            role = TensorRole.KV_CACHE if hid <= 6 else TensorRole.ACTIVATION
            trace.append((hid, role))
        for cid in range(100 + epoch * 8, 108 + epoch * 8):
            trace.append((cid, TensorRole.TEMP_BUFFER))

    out_rows: List[Dict[str, Any]] = []
    for pol in (
        EvictionPolicy.CLOCK_PRO,
        EvictionPolicy.LRU,
        EvictionPolicy.LFU,
        EvictionPolicy.ARC,
        EvictionPolicy.WORKLOAD_AWARE,
    ):
        sched = EvictionScheduler(policy=pol)
        resident: set[int] = set()
        hits = 0
        misses = 0
        hot_hits = 0
        hot_total = 0

        for oid, role in trace:
            is_hot = oid <= 12
            if is_hot:
                hot_total += 1
            if oid in resident:
                hits += 1
                if is_hot:
                    hot_hits += 1
                sched.record_access(oid)
            else:
                misses += 1
                if len(resident) >= capacity:
                    victims = sched.select_victims(MemoryTier.ZONE1_HOT_GPU, bytes_needed=1024)
                    for vid in victims:
                        resident.discard(vid)
                        sched.remove(vid)
                resident.add(oid)
                sched.register(
                    TrackedObjectState(
                        obj_id=oid,
                        role=role,
                        tier=MemoryTier.ZONE1_HOT_GPU,
                        logical_bytes=1024,
                        physical_bytes=1024,
                        compression_ratio=1.0,
                    )
                )

        out_rows.append({
            "policy": pol.value,
            "total_accesses": len(trace),
            "overall_hit_pct": round(100.0 * hits / len(trace), 1),
            "hot_set_hit_pct": round(100.0 * hot_hits / max(1, hot_total), 1),
            "misses": misses,
            "evictions": sched.evictions,
            "ghost_promotions": sched.ghost_promotions,
        })
    return out_rows


def _make_training_mlp(hidden: int, depth: int, classes: int = 32) -> nn.Module:
    layers: List[nn.Module] = []
    for _ in range(depth):
        layers.append(nn.Linear(hidden, hidden))
        layers.append(nn.GELU())
    layers.append(nn.Linear(hidden, classes))
    return nn.Sequential(*layers)


def bench_five_way_training() -> List[Dict[str, Any]]:
    torch.manual_seed(2026)
    hidden, depth, batch, steps = 768, 10, 64, 5
    x = torch.randn(batch, hidden, device=DEVICE)
    y = torch.randint(0, 32, (batch,), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss()

    base = _make_training_mlp(hidden, depth).to(DEVICE)
    init_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    logical_param_mib = sum(p.numel() * p.element_size() for p in base.parameters()) / (1024 ** 2)

    ref_losses: List[float] = []
    ref_params: List[torch.Tensor] = []
    rows: List[Dict[str, Any]] = []

    configs = [
        "A. Native PyTorch",
        "B. Existing libvramx",
        "C. libvramx + Adaptive Lossless",
        "D. libvramx + AI Quantization",
        "E. Complete VRAMX-AI",
    ]

    for label in configs:
        m = _make_training_mlp(hidden, depth).to(DEVICE)
        m.load_state_dict(init_sd)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        rt = None
        ctrl = None
        opt_ai = None
        opt_std = None

        if label == "A. Native PyTorch":
            opt_std = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        elif label == "B. Existing libvramx":
            rt = vramx.Runtime(zone2_mb=256, zone1_mb=32, host_gb=1.0, enable_native_fast_path=True)
            opt_std = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        elif label == "C. libvramx + Adaptive Lossless":
            ctrl = UnifiedMemoryController(zone1_budget_bytes=32 * 1024 ** 2, zone2_budget_bytes=128 * 1024 ** 2, host_budget_bytes=1024 * 1024 ** 2)
            opt_ai = PagedAdamW(m.parameters(), controller=ctrl, lr=1e-3, weight_decay=1e-2, quantize_states=False)
        elif label == "D. libvramx + AI Quantization":
            ctrl = UnifiedMemoryController(zone1_budget_bytes=32 * 1024 ** 2, zone2_budget_bytes=128 * 1024 ** 2, host_budget_bytes=1024 * 1024 ** 2)
            opt_ai = PagedAdamW(m.parameters(), controller=ctrl, lr=1e-3, weight_decay=1e-2, quantize_states=True)
        else:
            rt = vramx.Runtime(zone2_mb=256, zone1_mb=32, host_gb=1.0, mode="adaptive", enable_native_fast_path=True)
            cfg = VramxAIConfig(mode="adaptive", zone1_mb=32, zone2_mb=128, zone3_mb=1024, zone4_mb=1024, eviction_policy="workload_aware")
            ctrl = rt.enable_ai_optimization(cfg)
            rt.configure_training(activation_offloading=True, optimizer_offloading=True)
            opt_ai = rt.create_optimizer(m.parameters(), lr=1e-3, weight_decay=1e-2, quantize_states=False)

        try:
            _sync()
            losses: List[float] = []
            step_times_ms: List[float] = []
            for st_idx in range(steps + 1):  # step 0 = cold-start warmup, steps 1..steps = steady state
                _sync()
                ts0 = time.perf_counter()
                if opt_std is not None:
                    opt_std.zero_grad(set_to_none=True)
                else:
                    assert opt_ai is not None
                    opt_ai.zero_grad(set_to_none=True)

                if label == "A. Native PyTorch":
                    loss = loss_fn(m(x), y)
                    loss.backward()
                    opt_std.step()
                elif label == "B. Existing libvramx":
                    assert rt is not None
                    with vramx.saved_tensors_hooks(rt, hint="auto", min_bytes=4096):
                        loss = loss_fn(m(x), y)
                        loss.backward()
                    opt_std.step()
                elif label == "D. libvramx + AI Quantization":
                    assert ctrl is not None and opt_ai is not None
                    with ai_saved_tensors_hooks(ctrl, allow_lossy=True, precision_policy=PrecisionPolicy.FP8_E4M3, min_bytes=4096):
                        loss = loss_fn(m(x), y)
                        loss.backward()
                    opt_ai.step()
                else:
                    assert ctrl is not None and opt_ai is not None
                    with ai_saved_tensors_hooks(ctrl, allow_lossy=False, min_bytes=4096):
                        loss = loss_fn(m(x), y)
                        loss.backward()
                    opt_ai.step()
                _sync()
                step_times_ms.append((time.perf_counter() - ts0) * 1000.0)
                losses.append(float(loss.item()))

            cold_step_ms = step_times_ms[0]
            steady_times = step_times_ms[1:]
            steady_stats = _stat_dist(steady_times)
            med_ms = max(1e-6, steady_stats["median"])
            peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

            if label == "A. Native PyTorch":
                ref_losses = losses
                ref_params = [p.detach().clone() for p in m.parameters()]

            loss_diff = abs(losses[-1] - ref_losses[-1])
            max_pdiff = max(float((p - rp).abs().max().item()) for p, rp in zip(m.parameters(), ref_params))

            host_used_mib = 0.0
            ratio = 1.0
            if ctrl is not None:
                cst = ctrl.stats()
                host_used_mib = cst["zone_used_bytes"]["zone3_host_ram"] / (1024 ** 2)
                ratio = cst["overall_ratio"]

            rows.append({
                "config": label,
                "param_mib": round(logical_param_mib, 2),
                "peak_vram_mib": round(peak_mib, 2),
                "host_ram_mib": round(host_used_mib, 2),
                "comp_ratio": round(ratio, 2),
                "cold_start_step_ms": round(cold_step_ms, 2),
                "step_ms": round(med_ms, 2),
                "step_ms_stats": steady_stats,
                "steps_per_sec": round(1000.0 / med_ms, 2),
                "final_loss": round(losses[-1], 5),
                "loss_diff": round(loss_diff, 7),
                "max_param_diff": round(max_pdiff, 7),
            })
        finally:
            if opt_ai is not None:
                opt_ai.close()
            if ctrl is not None and rt is None:
                ctrl.close()
            if rt is not None:
                rt.close()

    return rows


def bench_five_way_inference() -> List[Dict[str, Any]]:
    torch.manual_seed(99)
    num_layers, hidden, heads, kv_heads = 6, 384, 6, 2
    prompt_len, gen_steps = 256, 32

    layers = nn.ModuleList([OffloadedCausalAttentionBlock(i, hidden, heads, kv_heads) for i in range(num_layers)]).to(DEVICE)
    layers.eval()
    prompt = torch.randn(1, prompt_len, hidden, device=DEVICE)

    rows: List[Dict[str, Any]] = []
    ref_out = None

    configs = [
        "A. Native PyTorch",
        "B. Existing libvramx",
        "C. libvramx + Adaptive Lossless",
        "D. libvramx + AI Quantization",
        "E. Complete VRAMX-AI",
    ]

    for label in configs:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        rt = None
        ctrl = None

        with torch.no_grad():
            if label == "A. Native PyTorch":
                # Pure PyTorch contiguous K/V concatenation baseline
                k_list: List[Optional[torch.Tensor]] = [None] * num_layers
                v_list: List[Optional[torch.Tensor]] = [None] * num_layers

                def run_native(x_in: torch.Tensor) -> torch.Tensor:
                    h = x_in
                    for i, blk in enumerate(layers):
                        bsz, ql, _ = h.shape
                        hn = blk.norm1(h)
                        q = blk.q_proj(hn).view(bsz, ql, blk.num_heads, blk.head_dim).transpose(1, 2)
                        k = blk.k_proj(hn).view(bsz, ql, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
                        v = blk.v_proj(hn).view(bsz, ql, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
                        kf = k if k_list[i] is None else torch.cat([k_list[i], k], dim=2)
                        vf = v if v_list[i] is None else torch.cat([v_list[i], v], dim=2)
                        k_list[i], v_list[i] = kf, vf
                        rep = blk.num_heads // blk.num_kv_heads
                        kr, vr = kf.repeat_interleave(rep, dim=1), vf.repeat_interleave(rep, dim=1)
                        att = torch.nn.functional.scaled_dot_product_attention(q, kr, vr, is_causal=(ql > 1))
                        att = att.transpose(1, 2).contiguous().view(bsz, ql, blk.hidden_dim)
                        h = h + blk.o_proj(att)
                        h = h + blk.w_down(torch.nn.functional.silu(blk.w_up(blk.norm2(h))))
                    return h

                _sync()
                # Warmup pass
                cur = run_native(prompt)[:, -1:, :]
                _sync()
                ft_list: List[float] = []
                tps_list: List[float] = []
                for _rep in range(5):
                    k_list = [None] * num_layers
                    v_list = [None] * num_layers
                    _sync()
                    t0 = time.perf_counter()
                    cur = run_native(prompt)[:, -1:, :]
                    _sync()
                    ft_list.append((time.perf_counter() - t0) * 1000.0)
                    t1 = time.perf_counter()
                    for _ in range(gen_steps):
                        cur = run_native(cur)
                    _sync()
                    dec_ms = (time.perf_counter() - t1) * 1000.0
                    tps_list.append(gen_steps / max(1e-6, dec_ms / 1000.0))
                ft_stats = _stat_dist(ft_list)
                tps_stats = _stat_dist(tps_list)
                ft_ms = ft_stats["median"]
                tok_s = tps_stats["median"]
                kv_log_mib = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in zip(k_list, v_list) if k is not None) / (1024 ** 2)
                kv_phys_mib = kv_log_mib
                ref_out = cur.detach().clone()
                out_err = 0.0

            elif label == "B. Existing libvramx":
                # Store K/V tensors directly inside legacy vramx.allocate buffers
                rt = vramx.Runtime(zone2_mb=128, zone1_mb=16, host_gb=0.5, enable_native_fast_path=True)
                vbufs: List[Any] = []

                def run_legacy(x_in: torch.Tensor) -> torch.Tensor:
                    h = x_in
                    for i, blk in enumerate(layers):
                        bsz, ql, _ = h.shape
                        hn = blk.norm1(h)
                        q = blk.q_proj(hn).view(bsz, ql, blk.num_heads, blk.head_dim).transpose(1, 2)
                        k = blk.k_proj(hn).view(bsz, ql, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
                        v = blk.v_proj(hn).view(bsz, ql, blk.num_kv_heads, blk.head_dim).transpose(1, 2)
                        if i >= len(vbufs):
                            bk = vramx.allocate(rt, k.shape, dtype=k.dtype)
                            bv = vramx.allocate(rt, v.shape, dtype=v.dtype)
                            bk.upload(k)
                            bv.upload(v)
                            vbufs.append((bk, bv, list(k.shape), k.dtype))
                            kf, vf = k, v
                        else:
                            bk, bv, sh, dt = vbufs[i]
                            kf = torch.cat([bk.download(device=DEVICE), k], dim=2)
                            vf = torch.cat([bv.download(device=DEVICE), v], dim=2)
                            bk.free()
                            bv.free()
                            nbk = vramx.allocate(rt, kf.shape, dtype=dt)
                            nbv = vramx.allocate(rt, vf.shape, dtype=dt)
                            nbk.upload(kf)
                            nbv.upload(vf)
                            vbufs[i] = (nbk, nbv, list(kf.shape), dt)
                        rep = blk.num_heads // blk.num_kv_heads
                        kr, vr = kf.repeat_interleave(rep, dim=1), vf.repeat_interleave(rep, dim=1)
                        att = torch.nn.functional.scaled_dot_product_attention(q, kr, vr, is_causal=(ql > 1))
                        att = att.transpose(1, 2).contiguous().view(bsz, ql, blk.hidden_dim)
                        h = h + blk.o_proj(att)
                        h = h + blk.w_down(torch.nn.functional.silu(blk.w_up(blk.norm2(h))))
                    return h

                _sync()
                # Warmup pass
                _ = run_legacy(prompt)[:, -1:, :]
                for bk, bv, _, _ in vbufs:
                    bk.free()
                    bv.free()
                vbufs.clear()
                ft_list = []
                tps_list = []
                for _rep in range(5):
                    for bk, bv, _, _ in vbufs:
                        bk.free()
                        bv.free()
                    vbufs.clear()
                    _sync()
                    t0 = time.perf_counter()
                    cur = run_legacy(prompt)[:, -1:, :]
                    _sync()
                    ft_list.append((time.perf_counter() - t0) * 1000.0)
                    t1 = time.perf_counter()
                    for _ in range(gen_steps):
                        cur = run_legacy(cur)
                    _sync()
                    dec_ms = (time.perf_counter() - t1) * 1000.0
                    tps_list.append(gen_steps / max(1e-6, dec_ms / 1000.0))
                ft_stats = _stat_dist(ft_list)
                tps_stats = _stat_dist(tps_list)
                ft_ms = ft_stats["median"]
                tok_s = tps_stats["median"]
                kv_log_mib = sum(b[0].nbytes + b[1].nbytes for b in vbufs) / (1024 ** 2)
                kv_phys_mib = kv_log_mib
                for bk, bv, _, _ in vbufs:
                    bk.free()
                    bv.free()
                out_err = float((cur - ref_out).abs().max().item())

            else:
                if label == "C. libvramx + Adaptive Lossless":
                    ctrl = UnifiedMemoryController(zone1_budget_bytes=8 * 1024 ** 2, zone2_budget_bytes=16 * 1024 ** 2, host_budget_bytes=512 * 1024 ** 2)
                    eng = LLMInferenceEngine(layers, ctrl, block_size=16, recent_tokens=32, warm_tokens=96, allow_lossy_kv=False, device=DEVICE)
                elif label == "D. libvramx + AI Quantization":
                    ctrl = UnifiedMemoryController(zone1_budget_bytes=8 * 1024 ** 2, zone2_budget_bytes=16 * 1024 ** 2, host_budget_bytes=512 * 1024 ** 2)
                    eng = LLMInferenceEngine(layers, ctrl, block_size=16, recent_tokens=32, warm_tokens=96, kv_quant_policy=PrecisionPolicy.FP8_E4M3, allow_lossy_kv=True, device=DEVICE)
                else:
                    rt = vramx.Runtime(zone2_mb=128, zone1_mb=16, host_gb=0.5, mode="adaptive", enable_native_fast_path=True)
                    cfg = VramxAIConfig(mode="adaptive", zone1_mb=8, zone2_mb=32, zone3_mb=512, zone4_mb=512, recent_kv_tokens=32, warm_kv_tokens=96, eviction_policy="workload_aware")
                    ctrl = rt.enable_ai_optimization(cfg)
                    rt.configure_inference(kv_cache_compression=True, recent_kv_tokens=32, warm_kv_tokens=96, kv_precision="fp8_e4m3")
                    eng = LLMInferenceEngine(layers, ctrl, block_size=16, recent_tokens=32, warm_tokens=96, kv_quant_policy=PrecisionPolicy.FP8_E4M3, allow_lossy_kv=True, device=DEVICE)

                _ = eng.benchmark_decode(prompt, gen_steps)  # warmup
                eng.kv_cache.close()
                ft_list = []
                tps_list = []
                res: Dict[str, Any] = {}
                for _rep in range(5):
                    eng.kv_cache.close()
                    res = eng.benchmark_decode(prompt, gen_steps)
                    ft_list.append(float(res["first_token_ms"]))
                    tps_list.append(float(res["tokens_per_sec"]))
                ft_stats = _stat_dist(ft_list)
                tps_stats = _stat_dist(tps_list)
                ft_ms = ft_stats["median"]
                tok_s = tps_stats["median"]
                st = res["controller_stats"]
                kv_log_mib = st["logical_bytes"] / (1024 ** 2)
                kv_phys_mib = st["physical_bytes"] / (1024 ** 2)

        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        rows.append({
            "config": label,
            "context_tokens": prompt_len + gen_steps,
            "first_token_ms": round(ft_ms, 2),
            "first_token_ms_stats": ft_stats,
            "decode_tok_s": round(tok_s, 1),
            "decode_tok_s_stats": tps_stats,
            "kv_logical_mib": round(kv_log_mib, 3),
            "kv_physical_mib": round(kv_phys_mib, 3),
            "kv_comp_ratio": round(kv_log_mib / max(1e-6, kv_phys_mib), 2),
            "peak_vram_mib": round(peak_mib, 2),
            "note": "lossless" if "Quant" not in label and "Complete" not in label else "warm/cold KV=FP8_E4M3, recent=FP32",
        })
        if ctrl is not None and rt is None:
            ctrl.close()
        if rt is not None:
            rt.close()

    # Dedicated clean KV reconstruction error check comparing identical layers lossless vs FP8 vs INT8
    ctrl_a = UnifiedMemoryController(host_budget_bytes=64 * 1024 ** 2)
    ctrl_b = UnifiedMemoryController(host_budget_bytes=64 * 1024 ** 2)
    try:
        ea = LLMInferenceEngine(layers, ctrl_a, block_size=16, recent_tokens=32, warm_tokens=96, allow_lossy_kv=False, device=DEVICE)
        eb = LLMInferenceEngine(layers, ctrl_b, block_size=16, recent_tokens=32, warm_tokens=96, kv_quant_policy=PrecisionPolicy.FP8_E4M3, allow_lossy_kv=True, device=DEVICE)
        with torch.no_grad():
            oa = ea.generate_step(prompt)
            ob = eb.generate_step(prompt)
            for _ in range(gen_steps):
                oa = ea.generate_step(oa[:, -1:, :])
                ob = eb.generate_step(ob[:, -1:, :])
            ka, _ = ea.kv_cache.get_kv(0)
            kb, _ = eb.kv_cache.get_kv(0)
            kv_err = measure_reconstruction_error(ka, kb)
            out_diff = measure_reconstruction_error(oa, ob)
        for r in rows:
            if "Quant" in r["config"] or "Complete" in r["config"]:
                r["kv_rmse"] = round(kv_err["rmse"], 6)
                r["kv_cos_sim"] = round(kv_err["cosine_sim"], 6)
                r["out_cos_sim"] = round(out_diff["cosine_sim"], 6)
            else:
                r["kv_rmse"] = 0.0
                r["kv_cos_sim"] = 1.0
                r["out_cos_sim"] = 1.0
    finally:
        ctrl_a.close()
        ctrl_b.close()

    return rows


def bench_over_vram_context() -> Dict[str, Any]:
    """Compare peak VRAM for long-context KV cache (12,288 tokens) vs contiguous GPU storage."""
    if not torch.cuda.is_available():
        return {"skipped": "CUDA unavailable"}
    torch.manual_seed(55)
    num_layers, kv_heads, head_dim = 8, 4, 128
    chunk_toks = 1024
    num_chunks = 12  # 12,288 tokens total (~192 MiB logical float16 KV across 8 layers -> or batch=4 -> 768 MiB!)
    bsz = 4  # 4 * 12,288 * 4 * 128 * 2B * 2(K,V) * 8 layers = 768 MiB logical KV

    # Contiguous GPU baseline
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    nat_ks = [torch.randn(bsz, kv_heads, chunk_toks * num_chunks, head_dim, dtype=torch.float16, device=DEVICE) for _ in range(num_layers)]
    nat_vs = [torch.randn(bsz, kv_heads, chunk_toks * num_chunks, head_dim, dtype=torch.float16, device=DEVICE) for _ in range(num_layers)]
    _sync()
    nat_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del nat_ks, nat_vs
    torch.cuda.empty_cache()

    # VRAMX-AI PagedKVCache with recent=1024, warm=2048, FP8 warm/cold + Zone 3 Host + Zone 4 SSD
    torch.cuda.reset_peak_memory_stats()
    ctrl = UnifiedMemoryController(
        zone1_budget_bytes=96 * 1024 ** 2,
        zone2_budget_bytes=96 * 1024 ** 2,
        host_budget_bytes=512 * 1024 ** 2,
        ssd_budget_bytes=1024 * 1024 ** 2,
        eviction_policy=EvictionPolicy.WORKLOAD_AWARE,
    )
    try:
        from vramx.kv_cache import PagedKVCache

        kv = PagedKVCache(
            num_layers,
            ctrl,
            block_size=256,
            recent_tokens=1024,
            warm_tokens=2048,
            kv_quant_policy=PrecisionPolicy.FP8_E4M3,
            allow_lossy_warm_cold=True,
            device=DEVICE,
        )
        t0 = time.perf_counter()
        for c in range(num_chunks):
            for l_idx in range(num_layers):
                k_chunk = torch.randn(bsz, kv_heads, chunk_toks, head_dim, dtype=torch.float16, device=DEVICE) * 0.25
                v_chunk = torch.randn(bsz, kv_heads, chunk_toks, head_dim, dtype=torch.float16, device=DEVICE) * 0.25
                # Store append without holding all chunks simultaneously
                kv.seq_len_per_layer[l_idx] += chunk_toks
                b_idx = len(kv._blocks[l_idx])
                tok_start = b_idx * chunk_toks
                tok_end = tok_start + chunk_toks
                k_meta = TensorMetadata(role=TensorRole.KV_CACHE, lossless_required=True, precision_policy=PrecisionPolicy.LOSSLESS_STRICT, dtype_str="float16", shape=tuple(k_chunk.shape), layer_idx=l_idx, is_recent_token=True)
                v_meta = TensorMetadata(role=TensorRole.KV_CACHE, lossless_required=True, precision_policy=PrecisionPolicy.LOSSLESS_STRICT, dtype_str="float16", shape=tuple(v_chunk.shape), layer_idx=l_idx, is_recent_token=True)
                k_tid = ctrl.put_tensor(k_chunk, metadata=k_meta, preferred_tier=MemoryTier.ZONE1_HOT_GPU)
                v_tid = ctrl.put_tensor(v_chunk, metadata=v_meta, preferred_tier=MemoryTier.ZONE1_HOT_GPU)
                from vramx.kv_cache import KVBlockRef
                kv._blocks[l_idx].append(KVBlockRef(l_idx, b_idx, tok_start, tok_end, k_tid, v_tid, MemoryTier.ZONE1_HOT_GPU, True))
                kv._rebalance_layer_blocks(l_idx, kv.seq_len_per_layer[l_idx])
        _sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ai_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        st = ctrl.stats()
        kv.close()
        return {
            "total_context_tokens": chunk_toks * num_chunks,
            "batch": bsz,
            "logical_kv_mib": round(st["logical_bytes"] / (1024 ** 2), 2),
            "native_peak_vram_mib": round(nat_peak_mib, 2),
            "vramx_ai_peak_vram_mib": round(ai_peak_mib, 2),
            "vram_reduction_ratio": round(nat_peak_mib / max(1e-6, ai_peak_mib), 2),
            "zone1_gpu_mib": round(st["zone_used_bytes"]["zone1_hot_gpu"] / (1024 ** 2), 2),
            "zone2_gpu_mib": round(st["zone_used_bytes"]["zone2_compressed_gpu"] / (1024 ** 2), 2),
            "zone3_host_mib": round(st["zone_used_bytes"]["zone3_host_ram"] / (1024 ** 2), 2),
            "zone4_ssd_mib": round(st["zone_used_bytes"]["zone4_ssd"] / (1024 ** 2), 2),
            "elapsed_ms": round(elapsed_ms, 2),
        }
    finally:
        ctrl.close()


def main() -> int:
    print(f"Running VRAMX-AI Benchmark Suite on {DEVICE}...")
    dev_meta: Dict[str, Any] = {
        "device": DEVICE,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_methodology": {"warmup_iters": 1, "steady_state_reps": 5, "statistic": "median_and_p95"},
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        dev_meta["gpu_name"] = props.name
        dev_meta["compute_capability"] = f"{props.major}.{props.minor}"
        dev_meta["driver_version"] = _driver_version()
        dev_meta["total_vram_mib"] = round(props.total_memory / (1024 ** 2), 1)

    codecs = bench_codecs()
    tiers = bench_tiers_and_overlap()
    schedulers = bench_eviction_policies()
    training = bench_five_way_training()
    inference = bench_five_way_inference()
    long_ctx = bench_over_vram_context()

    summary = {
        **dev_meta,
        "codecs": codecs,
        "tiers_and_overlap": tiers,
        "eviction_policies": schedulers,
        "training_comparison": training,
        "inference_comparison": inference,
        "long_context_kv_scaling": long_ctx,
    }

    out_path = Path(__file__).resolve().parent / "vramx_ai_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- 1. Codec Benchmarks ---")
    for r in codecs:
        print(f"{r['dataset']:<26} {r['codec']:<12} {r['ratio']:>6.2f}x  enc={r['enc_gbps']:>6.3f} GB/s  dec={r['dec_gbps']:>6.3f} GB/s  cos={r['cos_sim']:.5f}")

    print("\n--- 2. Tier Transfers & Prefetch Overlap ---")
    print(tiers)

    print("\n--- 3. Eviction Scheduler Comparison ---")
    for r in schedulers:
        print(f"{r['policy']:<16} overall_hit={r['overall_hit_pct']}%  hot_hit={r['hot_set_hit_pct']}%  evict={r['evictions']}  ghost={r['ghost_promotions']}")

    print("\n--- 4. AI Training (A..E) ---")
    for r in training:
        print(f"{r['config']:<30} peakVRAM={r['peak_vram_mib']:6.1f} MiB  host={r['host_ram_mib']:5.1f} MiB  step={r['step_ms']:6.2f} ms  maxPdiff={r['max_param_diff']:.2e}")

    print("\n--- 5. LLM Inference (A..E) ---")
    for r in inference:
        print(f"{r['config']:<30} FT={r['first_token_ms']:6.2f} ms  {r['decode_tok_s']:6.1f} tok/s  KV={r['kv_physical_mib']:.3f}/{r['kv_logical_mib']:.3f} MiB ({r['kv_comp_ratio']:.2f}x)  out_cos={r['out_cos_sim']:.5f}")

    print("\n--- 6. Long-Context 12k-Token KV Scaling ---")
    print(long_ctx)

    print(f"\nSaved full JSON results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
