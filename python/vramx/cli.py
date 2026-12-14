"""Command-line observability and benchmark interface for VRAMX-AI."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import torch

import vramx
from vramx.codecs import CodecPolicyEngine
from vramx.config import VramxAIConfig
from vramx.controller import UnifiedMemoryController
from vramx.inference import LLMInferenceEngine, OffloadedCausalAttentionBlock
from vramx.metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole
from vramx.training import PagedAdamW, ai_saved_tensors_hooks


def _detect_codecs_available() -> Dict[str, Any]:
    out: Dict[str, Any] = {"zero_page": True, "raw": True, "bdi_cuda_c": False, "lz4": False, "zstd": False, "fp8_e4m3": hasattr(torch, "float8_e4m3fn")}
    try:
        import lz4.frame  # noqa: F401
        out["lz4"] = True
    except ImportError:
        pass
    try:
        import zstandard  # noqa: F401
        out["zstd"] = True
    except ImportError:
        pass
    try:
        lib = vramx._load_library()
        out["bdi_cuda_c"] = lib is not None
    except Exception:
        out["bdi_cuda_c"] = False
    return out


def cmd_info(args: argparse.Namespace) -> int:
    cfg = VramxAIConfig.from_yaml(args.config) if args.config else VramxAIConfig()
    payload: Dict[str, Any] = {
        "engine": "VRAMX-AI",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "codecs": _detect_codecs_available(),
        "config_mode": cfg.mode,
        "lossless_default": cfg.lossless_default,
        "eviction_policy": cfg.eviction_policy,
    }
    try:
        with vramx.Runtime(host_gb=0.25, disk_gb=0.0, zone2_mb=64, mode=cfg.mode) as rt:
            payload["device"] = rt.device_info()
            st = rt.stats()
            payload["c_runtime_io_uring_active"] = st["io_uring_active"]
            payload["c_runtime_virtualized_active"] = st["virtualized_active"]
    except Exception as exc:
        payload["c_runtime_error"] = str(exc)

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print("=== VRAMX-AI System Info ===")
    print(f"PyTorch:        {payload['torch_version']} (CUDA={payload['cuda_available']})")
    if "device" in payload and "name" in payload["device"]:
        d = payload["device"]
        tot_gib = d["total_vram_bytes"] / (1024 ** 3)
        free_gib = d["free_vram_bytes"] / (1024 ** 3)
        print(f"GPU Device {d['device_id']}:   {d['name']} (sm_{d['compute_capability'].replace('.', '')}, {d['multi_processor_count']} SMs)")
        print(f"GPU VRAM:       {free_gib:.2f} GiB free / {tot_gib:.2f} GiB total")
    print(f"Codecs Ready:   {payload['codecs']}")
    print(f"Default Mode:   {payload['config_mode']} (lossless_default={payload['lossless_default']}, eviction={payload['eviction_policy']})")
    if "c_runtime_io_uring_active" in payload:
        print(f"C Runtime:      io_uring_active={payload['c_runtime_io_uring_active']}, virtualized={payload['c_runtime_virtualized_active']}")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    cfg = VramxAIConfig.from_yaml(args.config) if args.config else VramxAIConfig()
    with vramx.Runtime(host_gb=0.5, disk_gb=0.0, zone2_mb=64, mode=cfg.mode) as rt:
        rt.enable_ai_optimization(cfg)
        snap = rt.ai_stats()

    if args.json:
        print(json.dumps(snap, indent=2))
        return 0

    dev = snap["device"]
    ctrl = snap["controller"]
    print("=== VRAMX-AI 4-Tier Memory Status ===")
    if "total_vram_bytes" in dev:
        print(
            f"Physical VRAM:  {dev['free_vram_bytes'] / (1024 ** 2):.1f} MiB free / "
            f"{dev['total_vram_bytes'] / (1024 ** 2):.1f} MiB total"
        )
    print(f"C Native Ptr:   {snap['c_runtime']['native_direct_bytes'] / (1024 ** 2):.2f} MiB")
    print("Controller Zone Usage:")
    for tier_name, used in ctrl["zone_used_bytes"].items():
        p = ctrl["zone_pressure"][tier_name] * 100.0
        print(f"  {tier_name:<12s}: {used / (1024 ** 2):8.2f} MiB ({p:5.1f}% pressure)")
    print(f"Eviction Policy: {ctrl['eviction_policy']} (evictions={ctrl['evictions']}, ghost_prom={ctrl['ghost_promotions']})")
    return 0


def cmd_compression(args: argparse.Namespace) -> int:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    samples = [
        ("zero_activation", torch.zeros(1024, 512, dtype=torch.float16, device=dev), TensorRole.ACTIVATION, False),
        ("repeated_pattern", torch.arange(512, dtype=torch.int32, device=dev).repeat(1024, 1), TensorRole.GENERIC, False),
        ("sparse_grad_90", (torch.randn(1024, 512, dtype=torch.float32, device=dev) * (torch.rand(1024, 512, device=dev) > 0.9)), TensorRole.GRADIENT, False),
        ("model_weight_fp16", torch.randn(1024, 512, dtype=torch.float16, device=dev) * 0.02, TensorRole.WEIGHT, bool(args.allow_lossy)),
        ("kv_cache_fp16", torch.randn(1, 8, 256, 64, dtype=torch.float16, device=dev) * 0.1, TensorRole.KV_CACHE, bool(args.allow_lossy)),
        ("incomp_random_u8", torch.randint(0, 256, (1024, 512), dtype=torch.uint8, device=dev), TensorRole.GENERIC, False),
    ]
    engine = CodecPolicyEngine(verify_integrity=True)
    rows: List[Dict[str, Any]] = []
    for name, t, role, allow_lossy in samples:
        prec = PrecisionPolicy.AUTO_ADAPTIVE if allow_lossy else PrecisionPolicy.LOSSLESS_STRICT
        meta = TensorMetadata(
            role=role,
            lossless_required=not allow_lossy,
            precision_policy=prec,
            dtype_str=str(t.dtype).replace("torch.", ""),
            shape=tuple(t.shape),
            name=name,
        )
        t0 = time.perf_counter()
        blob = engine.compress(t, meta, tier=MemoryTier.ZONE3_HOST_RAM)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        recon = engine.decompress(blob, device=dev)
        dec_ms = (time.perf_counter() - t1) * 1000.0
        max_err = float((t.float() - recon.float()).abs().max().item()) if t.dtype != torch.bool else 0.0
        rows.append({
            "sample": name,
            "codec": blob.codec_id.name,
            "orig_bytes": blob.original_bytes,
            "comp_bytes": blob.compressed_bytes,
            "ratio": round(blob.compression_ratio, 3),
            "enc_ms": round(enc_ms, 3),
            "dec_ms": round(dec_ms, 3),
            "max_err": max_err,
        })

    if args.json:
        print(json.dumps({"results": rows, "telemetry": engine.telemetry.snapshot()}, indent=2))
        return 0

    print("=== VRAMX-AI Adaptive Codec Probe ===")
    print(f"{'Sample':<20} {'Codec':<11} {'Orig KiB':>9} {'Comp KiB':>9} {'Ratio':>7} {'Enc ms':>8} {'Dec ms':>8} {'MaxErr':>10}")
    for r in rows:
        print(
            f"{r['sample']:<20} {r['codec']:<11} {r['orig_bytes']/1024:9.1f} {r['comp_bytes']/1024:9.1f} "
            f"{r['ratio']:7.2f}x {r['enc_ms']:8.2f} {r['dec_ms']:8.2f} {r['max_err']:10.2e}"
        )
    return 0


def _run_ai_training_benchmark() -> Dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)
    hidden, depth, batch, steps = 512, 8, 64, 5

    def make_model() -> torch.nn.Module:
        layers: List[torch.nn.Module] = []
        for _ in range(depth):
            layers.append(torch.nn.Linear(hidden, hidden))
            layers.append(torch.nn.GELU())
        layers.append(torch.nn.Linear(hidden, 16))
        return torch.nn.Sequential(*layers).to(dev)

    x = torch.randn(batch, hidden, device=dev)
    y = torch.randint(0, 16, (batch,), device=dev)
    loss_fn = torch.nn.CrossEntropyLoss()

    # 1. Native PyTorch baseline
    m_nat = make_model()
    init_sd = {k: v.detach().clone() for k, v in m_nat.state_dict().items()}
    opt_nat = torch.optim.AdamW(m_nat.parameters(), lr=1e-3, weight_decay=1e-2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt_nat.zero_grad(set_to_none=True)
        out = m_nat(x)
        loss_nat = loss_fn(out, y)
        loss_nat.backward()
        opt_nat.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        nat_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        nat_peak_mb = 0.0
    nat_ms = ((time.perf_counter() - t0) * 1000.0) / steps

    # 2. VRAMX-AI (activation offloading + PagedAdamW)
    m_ai = make_model()
    m_ai.load_state_dict(init_sd)
    ctrl = UnifiedMemoryController(
        zone1_budget_bytes=32 * 1024 * 1024,
        zone2_budget_bytes=64 * 1024 * 1024,
        host_budget_bytes=512 * 1024 * 1024,
        ssd_budget_bytes=512 * 1024 * 1024,
    )
    opt_ai = PagedAdamW(m_ai.parameters(), controller=ctrl, lr=1e-3, weight_decay=1e-2)
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        for _ in range(steps):
            opt_ai.zero_grad(set_to_none=True)
            with ai_saved_tensors_hooks(ctrl, allow_lossy=False, preferred_tier=MemoryTier.ZONE3_HOST_RAM):
                out = m_ai(x)
                loss_ai = loss_fn(out, y)
                loss_ai.backward()
            opt_ai.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            ai_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            ai_peak_mb = 0.0
        ai_ms = ((time.perf_counter() - t1) * 1000.0) / steps

        max_pdiff = max(
            float((p0 - p1).abs().max().item())
            for p0, p1 in zip(m_nat.parameters(), m_ai.parameters())
        )
        snap = ctrl.stats()
    finally:
        opt_ai.close()
        ctrl.close()

    return {
        "workload": f"{depth}-layer MLP H={hidden}, B={batch}, steps={steps}",
        "native_step_ms": round(nat_ms, 2),
        "native_peak_vram_mib": round(nat_peak_mb, 2),
        "vramx_ai_step_ms": round(ai_ms, 2),
        "vramx_ai_peak_vram_mib": round(ai_peak_mb, 2),
        "loss_diff": abs(float(loss_nat.item()) - float(loss_ai.item())),
        "max_param_diff": max_pdiff,
        "controller_stats": {
            "d2h_mib": round(snap["d2h_bytes"] / (1024 ** 2), 2),
            "h2d_mib": round(snap["h2d_bytes"] / (1024 ** 2), 2),
            "overall_ratio": round(snap["overall_ratio"], 2),
        },
    }


def _run_llm_inference_benchmark() -> Dict[str, Any]:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    num_layers, hidden, heads, kv_heads = 4, 256, 8, 4
    prefill_len, gen_tokens = 192, 32

    blocks = torch.nn.ModuleList(
        [OffloadedCausalAttentionBlock(i, hidden, heads, kv_heads) for i in range(num_layers)]
    ).to(dev)
    ctrl_lossless = UnifiedMemoryController(
        zone1_budget_bytes=8 * 1024 * 1024,
        zone2_budget_bytes=16 * 1024 * 1024,
        host_budget_bytes=256 * 1024 * 1024,
        ssd_budget_bytes=256 * 1024 * 1024,
    )
    ctrl_fp8 = UnifiedMemoryController(
        zone1_budget_bytes=8 * 1024 * 1024,
        zone2_budget_bytes=16 * 1024 * 1024,
        host_budget_bytes=256 * 1024 * 1024,
        ssd_budget_bytes=256 * 1024 * 1024,
    )
    try:
        eng_ll = LLMInferenceEngine(
            blocks,
            ctrl_lossless,
            block_size=16,
            recent_tokens=32,
            warm_tokens=96,
            kv_quant_policy=PrecisionPolicy.LOSSLESS_STRICT,
            allow_lossy_kv=False,
            device=dev,
        )
        eng_q = LLMInferenceEngine(
            blocks,
            ctrl_fp8,
            block_size=16,
            recent_tokens=32,
            warm_tokens=96,
            kv_quant_policy=PrecisionPolicy.FP8_E4M3,
            allow_lossy_kv=True,
            device=dev,
        )

        prompt = torch.randn(1, prefill_len, hidden, device=dev)
        res_ll = eng_ll.benchmark_decode(prompt, gen_tokens)
        res_q = eng_q.benchmark_decode(prompt, gen_tokens)

        k_ll, _ = eng_ll.kv_cache.get_kv(0)
        k_q, _ = eng_q.kv_cache.get_kv(0)
        kv_rmse = float(torch.sqrt(torch.mean((k_ll.float() - k_q.float()) ** 2)).item())
    finally:
        ctrl_lossless.close()
        ctrl_fp8.close()

    st_ll = res_ll["controller_stats"]
    st_q = res_q["controller_stats"]
    return {
        "workload": f"{num_layers}L GQA ({heads}Q/{kv_heads}KV, H={hidden}), prompt={prefill_len}, gen={gen_tokens}",
        "lossless": {
            "prefill_ms": round(res_ll["first_token_ms"], 2),
            "decode_tok_s": round(res_ll["tokens_per_sec"], 1),
            "kv_logical_kib": round(st_ll["logical_bytes"] / 1024.0, 1),
            "kv_physical_kib": round(st_ll["physical_bytes"] / 1024.0, 1),
            "kv_ratio": round(st_ll["overall_ratio"], 2),
        },
        "fp8_tiered_kv": {
            "prefill_ms": round(res_q["first_token_ms"], 2),
            "decode_tok_s": round(res_q["tokens_per_sec"], 1),
            "kv_logical_kib": round(st_q["logical_bytes"] / 1024.0, 1),
            "kv_physical_kib": round(st_q["physical_bytes"] / 1024.0, 1),
            "kv_ratio": round(st_q["overall_ratio"], 2),
            "layer0_k_rmse": round(kv_rmse, 6),
        },
    }


def cmd_benchmark(args: argparse.Namespace) -> int:
    results: Dict[str, Any] = {}
    if args.ai_training:
        results["ai_training"] = _run_ai_training_benchmark()
    elif args.llm_inference:
        results["llm_inference"] = _run_llm_inference_benchmark()
    else:
        results["ai_training"] = _run_ai_training_benchmark()
        results["llm_inference"] = _run_llm_inference_benchmark()

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    if "ai_training" in results:
        t = results["ai_training"]
        print("=== VRAMX-AI Training Benchmark ===")
        print(f"Workload:  {t['workload']}")
        print(f"Native:    {t['native_step_ms']:.2f} ms/step | peak VRAM {t['native_peak_vram_mib']:.2f} MiB")
        print(f"VRAMX-AI:  {t['vramx_ai_step_ms']:.2f} ms/step | peak VRAM {t['vramx_ai_peak_vram_mib']:.2f} MiB")
        print(f"Parity:    loss_diff={t['loss_diff']:.2e}, max_param_diff={t['max_param_diff']:.2e}")
    if "llm_inference" in results:
        i = results["llm_inference"]
        print("=== VRAMX-AI LLM Inference Benchmark ===")
        print(f"Workload:  {i['workload']}")
        print(
            f"Lossless KV:   prefill={i['lossless']['prefill_ms']} ms | "
            f"{i['lossless']['decode_tok_s']} tok/s | "
            f"{i['lossless']['kv_physical_kib']}/{i['lossless']['kv_logical_kib']} KiB "
            f"({i['lossless']['kv_ratio']}x)"
        )
        print(
            f"FP8 Tiered KV: prefill={i['fp8_tiered_kv']['prefill_ms']} ms | "
            f"{i['fp8_tiered_kv']['decode_tok_s']} tok/s | "
            f"{i['fp8_tiered_kv']['kv_physical_kib']}/{i['fp8_tiered_kv']['kv_logical_kib']} KiB "
            f"({i['fp8_tiered_kv']['kv_ratio']}x, K-RMSE={i['fp8_tiered_kv']['layer0_k_rmse']})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vramx", description="VRAMX-AI Adaptive GPU Memory Engine CLI")
    p.add_argument("--config", type=str, default=None, help="Optional path to vramx_ai YAML config")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    sub = p.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show GPU capabilities, codecs, and C runtime status")
    p_info.set_defaults(func=cmd_info)

    p_mem = sub.add_parser("memory", help="Inspect Zone 1/2/3/4 memory usage and budgets")
    p_mem.set_defaults(func=cmd_memory)

    p_cmp = sub.add_parser("compression", help="Run live adaptive codec selection probe")
    p_cmp.add_argument("--allow-lossy", action="store_true", help="Include opt-in INT8/FP8/NF4 quantization in probe")
    p_cmp.set_defaults(func=cmd_compression)

    p_ben = sub.add_parser("benchmark", help="Run live VRAMX-AI benchmarks")
    p_ben.add_argument("--ai-training", action="store_true", help="Run AI training offload vs native benchmark")
    p_ben.add_argument("--llm-inference", action="store_true", help="Run LLM KV cache inference benchmark")
    p_ben.set_defaults(func=cmd_benchmark)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
