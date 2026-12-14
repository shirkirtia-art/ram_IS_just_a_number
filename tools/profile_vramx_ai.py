#!/usr/bin/env python3
"""Micro-profiler breaking down VRAMX-AI training, KV inference, compression, and transfer bottlenecks."""

from __future__ import annotations

import json
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

import lz4.block
import torch
import torch.nn as nn
import zstandard as zstd

from vramx.codecs import CodecPolicyEngine, analyze_tensor
from vramx.controller import UnifiedMemoryController
from vramx.inference import LLMInferenceEngine, OffloadedCausalAttentionBlock
from vramx.metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole
from vramx.quantization import dequantize_fp8, quantize_fp8
from vramx.training import PagedAdamW, ai_saved_tensors_hooks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_primitives() -> Dict[str, Any]:
    torch.manual_seed(0)
    results: Dict[str, Any] = {}
    zctx = zstd.ZstdCompressor(level=3)
    zdctx = zstd.ZstdDecompressor()

    for label, shape, dt in [
        ("tiny_4kb_fp32", (1024,), torch.float32),
        ("small_48kb_fp32", (12288,), torch.float32),
        ("med_3mb_fp32", (768, 1024), torch.float32),
        ("kv_block_16t_fp16", (1, 2, 16, 64), torch.float16),
    ]:
        t = torch.randn(shape, dtype=dt, device=DEVICE) * 0.1
        nbytes = t.numel() * t.element_size()
        iters = 30 if nbytes < 100_000 else 10

        # Warmup
        _ = t.cpu().numpy().tobytes()
        _sync()

        # 1. analyze_tensor cost
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = analyze_tensor(t)
        _sync()
        analyze_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # 2. Pageable GPU -> CPU -> numpy -> bytes + CRC32
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            b = t.detach().contiguous().cpu().numpy().tobytes()
            _ = zlib.crc32(b)
        _sync()
        pageable_ser_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # 3. Pre-allocated Pinned Host Tensor copy (D2H + H2D async + single sync)
        pinned = torch.empty(t.shape, dtype=dt, pin_memory=True)
        stream = torch.cuda.Stream()
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.cuda.stream(stream):
                pinned.copy_(t, non_blocking=True)
                _ = torch.empty_like(t).copy_(pinned, non_blocking=True)
        stream.synchronize()
        pinned_rt_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # 4. Pageable roundtrip (D2H bytes -> np.frombuffer -> H2D)
        raw_b = t.detach().contiguous().cpu().numpy().tobytes()
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            b = t.detach().contiguous().cpu().numpy().tobytes()
            _ = zlib.crc32(b)
            _ = torch.from_numpy(__import__("numpy").frombuffer(b, dtype=__import__("numpy").uint8).copy().view(t.cpu().numpy().dtype)).reshape(shape).to(DEVICE)
        _sync()
        pageable_rt_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # 5. LZ4 / Zstd on CPU bytes (even when incompressible!)
        t0 = time.perf_counter()
        for _ in range(iters):
            c_lz4 = lz4.block.compress(raw_b, store_size=True)
            _ = lz4.block.decompress(c_lz4)
        lz4_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            c_zs = zctx.compress(raw_b)
            _ = zdctx.decompress(c_zs)
        zstd_ms = (time.perf_counter() - t0) * 1000.0 / iters

        results[label] = {
            "nbytes": nbytes,
            "analyze_tensor_ms": round(analyze_ms, 4),
            "pageable_d2h_bytes_crc_ms": round(pageable_ser_ms, 4),
            "pageable_roundtrip_ms": round(pageable_rt_ms, 4),
            "pinned_roundtrip_ms": round(pinned_rt_ms, 4),
            "lz4_rt_ms": round(lz4_ms, 4),
            "zstd_rt_ms": round(zstd_ms, 4),
            "pinned_speedup_vs_pageable": round(pageable_rt_ms / max(1e-6, pinned_rt_ms), 2),
        }
    return results


def profile_training_breakdown() -> Dict[str, Any]:
    torch.manual_seed(42)
    hidden, depth, batch = 768, 10, 64
    layers = []
    for _ in range(depth):
        layers.extend([nn.Linear(hidden, hidden), nn.GELU()])
    layers.append(nn.Linear(hidden, 32))
    model = nn.Sequential(*layers).to(DEVICE)
    x = torch.randn(batch, hidden, device=DEVICE)
    y = torch.randint(0, 32, (batch,), device=DEVICE)
    loss_fn = nn.CrossEntropyLoss()

    ctrl = UnifiedMemoryController(
        zone1_budget_bytes=32 * 1024 ** 2,
        zone2_budget_bytes=128 * 1024 ** 2,
        host_budget_bytes=1024 * 1024 ** 2,
    )
    opt = PagedAdamW(model.parameters(), controller=ctrl, lr=1e-3, weight_decay=1e-2)

    # Monkeypatch instrumentation cleanly around put_tensor / get_tensor / codec compress/decompress
    timings = defaultdict(float)
    counts = defaultdict(int)
    orig_put = ctrl.put_tensor
    orig_get = ctrl.get_tensor
    orig_free = ctrl.free_tensor
    orig_comp = ctrl.codec_engine.compress
    orig_dec = ctrl.codec_engine.decompress
    orig_ana = __import__("vramx.codecs", fromlist=["analyze_tensor"]).analyze_tensor

    import vramx.codecs as vcodecs

    def wrap_comp(*a, **kw):
        t0 = time.perf_counter()
        res = orig_comp(*a, **kw)
        timings["codec_compress_ms"] += (time.perf_counter() - t0) * 1000.0
        counts["codec_compress_calls"] += 1
        return res

    def wrap_dec(*a, **kw):
        t0 = time.perf_counter()
        res = orig_dec(*a, **kw)
        timings["codec_decompress_ms"] += (time.perf_counter() - t0) * 1000.0
        counts["codec_decompress_calls"] += 1
        return res

    def wrap_put(tensor, **kw):
        role = kw.get("role") or (kw["metadata"].role if kw.get("metadata") else TensorRole.GENERIC)
        key = f"put_{role.value}_ms"
        counts[f"put_{role.value}_n"] += 1
        counts["small_under_16kb_n" if tensor.numel() * tensor.element_size() < 16384 else "large_ge_16kb_n"] += 1
        t0 = time.perf_counter()
        res = orig_put(tensor, **kw)
        timings[key] += (time.perf_counter() - t0) * 1000.0
        return res

    def wrap_get(tid, **kw):
        role = ctrl._records[tid].metadata.role.value if tid in ctrl._records else "unknown"
        counts[f"get_{role}_n"] += 1
        t0 = time.perf_counter()
        res = orig_get(tid, **kw)
        timings[f"get_{role}_ms"] += (time.perf_counter() - t0) * 1000.0
        return res

    ctrl.codec_engine.compress = wrap_comp  # type: ignore[method-assign]
    ctrl.codec_engine.decompress = wrap_dec  # type: ignore[method-assign]
    ctrl.put_tensor = wrap_put  # type: ignore[method-assign]
    ctrl.get_tensor = wrap_get  # type: ignore[method-assign]

    try:
        # Warmup step 0 + profile steps 1..2
        opt.zero_grad(set_to_none=True)
        with ai_saved_tensors_hooks(ctrl, allow_lossy=False, min_bytes=4096):
            loss = loss_fn(model(x), y)
            loss.backward()
        opt.step()

        timings.clear()
        counts.clear()
        _sync()
        t_step0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with ai_saved_tensors_hooks(ctrl, allow_lossy=False, min_bytes=4096):
            tf0 = time.perf_counter()
            loss = loss_fn(model(x), y)
            _sync()
            timings["fwd_total_ms"] = (time.perf_counter() - tf0) * 1000.0

            tb0 = time.perf_counter()
            loss.backward()
            _sync()
            timings["bwd_total_ms"] = (time.perf_counter() - tb0) * 1000.0

        to0 = time.perf_counter()
        opt.step()
        _sync()
        timings["opt_step_total_ms"] = (time.perf_counter() - to0) * 1000.0
        timings["step_wall_ms"] = (time.perf_counter() - t_step0) * 1000.0

        return {
            "timings_ms": {k: round(v, 3) for k, v in sorted(timings.items())},
            "counts": dict(sorted(counts.items())),
        }
    finally:
        opt.close()
        ctrl.close()


def profile_kv_inference_breakdown() -> Dict[str, Any]:
    torch.manual_seed(99)
    num_layers, hidden, heads, kv_heads = 6, 384, 6, 2
    layers = nn.ModuleList([OffloadedCausalAttentionBlock(i, hidden, heads, kv_heads) for i in range(num_layers)]).to(DEVICE)
    layers.eval()

    ctrl = UnifiedMemoryController(zone1_budget_bytes=8 * 1024 ** 2, zone2_budget_bytes=16 * 1024 ** 2, host_budget_bytes=256 * 1024 ** 2)
    eng = LLMInferenceEngine(layers, ctrl, block_size=16, recent_tokens=32, warm_tokens=96, kv_quant_policy=PrecisionPolicy.FP8_E4M3, allow_lossy_kv=True, device=DEVICE)

    timings = defaultdict(float)
    counts = defaultdict(int)
    orig_store = ctrl._store_in_tier
    orig_mat = ctrl._materialize_record
    orig_comp = ctrl.codec_engine.compress

    def wrap_store(*a, **kw):
        t0 = time.perf_counter()
        res = orig_store(*a, **kw)
        timings["ctrl_store_in_tier_ms"] += (time.perf_counter() - t0) * 1000.0
        counts["ctrl_store_in_tier_n"] += 1
        return res

    def wrap_mat(*a, **kw):
        t0 = time.perf_counter()
        res = orig_mat(*a, **kw)
        timings["ctrl_materialize_ms"] += (time.perf_counter() - t0) * 1000.0
        counts["ctrl_materialize_n"] += 1
        return res

    def wrap_comp(*a, **kw):
        t0 = time.perf_counter()
        res = orig_comp(*a, **kw)
        timings["codec_compress_ms"] += (time.perf_counter() - t0) * 1000.0
        counts["codec_compress_n"] += 1
        return res

    ctrl._store_in_tier = wrap_store  # type: ignore[method-assign]
    ctrl._materialize_record = wrap_mat  # type: ignore[method-assign]
    ctrl.codec_engine.compress = wrap_comp  # type: ignore[method-assign]

    try:
        prompt = torch.randn(1, 256, hidden, device=DEVICE)
        with torch.no_grad():
            _sync()
            t0 = time.perf_counter()
            cur = eng.generate_step(prompt)[:, -1:, :]
            _sync()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            timings.clear()
            counts.clear()
            _sync()
            t1 = time.perf_counter()
            for _ in range(16):
                cur = eng.generate_step(cur)
            _sync()
            decode16_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "prefill_ms": round(prefill_ms, 2),
            "decode_16_steps_ms": round(decode16_ms, 2),
            "tok_per_sec": round(16.0 / (decode16_ms / 1000.0), 1),
            "timings_during_decode16_ms": {k: round(v, 3) for k, v in sorted(timings.items())},
            "counts_during_decode16": dict(sorted(counts.items())),
        }
    finally:
        ctrl.close()


def main() -> int:
    print(f"Profiling VRAMX-AI bottlenecks (with torch.profiler & cold/steady split) on {DEVICE}...")
    torch_prof_summary: Dict[str, Any] = {}
    if torch.cuda.is_available():
        try:
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            m = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 64)).to(DEVICE)
            x = torch.randn(16, 512, device=DEVICE)
            y = torch.randint(0, 64, (16,), device=DEVICE)
            ctrl = UnifiedMemoryController(host_budget_bytes=256 * 1024 ** 2)
            opt = PagedAdamW(m.parameters(), controller=ctrl, lr=1e-3)
            with torch.profiler.profile(activities=activities) as prof:
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    with ai_saved_tensors_hooks(ctrl, allow_lossy=False):
                        l = nn.functional.cross_entropy(m(x), y)
                        l.backward()
                    opt.step()
            avgs = prof.key_averages()
            cpu_total_us = sum(e.self_cpu_time_total for e in avgs)
            cuda_total_us = sum(getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0) for e in avgs)
            top_ops = [
                {"key": e.key[:48], "cpu_ms": round(e.self_cpu_time_total / 1000.0, 3), "calls": e.count}
                for e in sorted(avgs, key=lambda x: x.self_cpu_time_total, reverse=True)[:5]
            ]
            torch_prof_summary = {
                "self_cpu_total_ms": round(cpu_total_us / 1000.0, 3),
                "self_cuda_total_ms": round(cuda_total_us / 1000.0, 3),
                "top_cpu_ops": top_ops,
            }
            opt.close()
            ctrl.close()
        except Exception as exc:
            torch_prof_summary = {"error": str(exc)}

    report = {
        "primitives": profile_primitives(),
        "training_step_profile": profile_training_breakdown(),
        "kv_decode_profile": profile_kv_inference_breakdown(),
        "torch_profiler_summary": torch_prof_summary,
    }
    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "profile_optimized.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
