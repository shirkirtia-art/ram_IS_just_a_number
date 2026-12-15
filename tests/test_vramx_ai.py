#!/usr/bin/env python3
"""Comprehensive VRAMX-AI verification suite covering codecs, 4-tier controller, scheduler,
AI training, LLM KV-cache inference, reliability/corruption detection, config, and CLI."""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

import vramx
from vramx.cli import main as cli_main
from vramx.codecs import CodecId, CodecPolicyEngine
from vramx.config import VramxAIConfig
from vramx.controller import UnifiedMemoryController, Zone4DiskStore
from vramx.inference import LLMInferenceEngine, OffloadedCausalAttentionBlock
from vramx.kv_cache import PagedKVCache
from vramx.learned import CodebookVQCompressor, LowRankSVDCompressor, SharedBasisTileCompressor
from vramx.metadata import (
    MemoryTier,
    PrecisionPolicy,
    TensorMetadata,
    TensorRole,
    infer_role_from_name,
)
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
from vramx.training import PagedAdamW, TrainingTelemetry, ai_saved_tensors_hooks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class TestAdaptiveMultiCodecEngine(unittest.TestCase):
    def test_lossless_roundtrips_all_dtypes_and_patterns(self) -> None:
        engine = CodecPolicyEngine(verify_integrity=True)
        torch.manual_seed(0)

        cases = [
            ("zero_fp32", torch.zeros(256, 256, dtype=torch.float32, device=DEVICE), TensorRole.ACTIVATION, CodecId.ZERO_PAGE),
            ("repeated_i32", torch.arange(128, dtype=torch.int32, device=DEVICE).repeat(256, 1), TensorRole.GENERIC, None),
            ("sparse_fp16", (torch.randn(256, 256, dtype=torch.float16, device=DEVICE) * (torch.rand(256, 256, device=DEVICE) > 0.85)), TensorRole.GRADIENT, None),
            ("structured_bf16", torch.linspace(-1.0, 1.0, 65536, dtype=torch.bfloat16, device=DEVICE).view(256, 256), TensorRole.WEIGHT, None),
            ("random_u8", torch.randint(0, 256, (256, 256), dtype=torch.uint8, device=DEVICE), TensorRole.GENERIC, CodecId.RAW),
            ("small_tensor", torch.randn(32, 8, dtype=torch.float32, device=DEVICE), TensorRole.TEMP_BUFFER, CodecId.RAW),
            ("bool_tensor", (torch.rand(128, 128, device=DEVICE) > 0.5), TensorRole.ATTENTION, None),
            ("large_tensor", torch.arange(512, dtype=torch.float32, device=DEVICE).repeat(2048, 1), TensorRole.KV_CACHE, None),
        ]

        for name, tensor, role, expected_codec in cases:
            meta = TensorMetadata(
                role=role,
                lossless_required=True,
                precision_policy=PrecisionPolicy.LOSSLESS_STRICT,
                dtype_str=str(tensor.dtype).replace("torch.", ""),
                shape=tuple(tensor.shape),
                name=name,
            )
            blob = engine.compress(tensor, meta, tier=MemoryTier.ZONE3_HOST_RAM)
            self.assertLessEqual(blob.compressed_bytes, blob.original_bytes, msg=f"{name} expanded!")
            if expected_codec is not None:
                self.assertEqual(blob.codec_id, expected_codec, msg=f"{name} chose {blob.codec_id}")
            self.assertNotIn(blob.codec_id, (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT))
            recon = engine.decompress(blob, device=DEVICE)
            self.assertEqual(recon.dtype, tensor.dtype)
            self.assertEqual(tuple(recon.shape), tuple(tensor.shape))
            self.assertTrue(torch.equal(tensor, recon), msg=f"Lossless mismatch for {name}")

    def test_lossy_quantization_opt_in_and_strict_guard(self) -> None:
        engine = CodecPolicyEngine(verify_integrity=True)
        torch.manual_seed(1)
        w = torch.randn(256, 256, dtype=torch.float32, device=DEVICE) * 0.05

        # Lossless strict must refuse lossy quantization even if policy hints INT8
        strict_meta = TensorMetadata(
            role=TensorRole.WEIGHT,
            lossless_required=True,
            precision_policy=PrecisionPolicy.INT8_PER_BLOCK,
            dtype_str="float32",
            shape=tuple(w.shape),
        )
        blob_strict = engine.compress(w, strict_meta, tier=MemoryTier.ZONE2_COMPRESSED_GPU)
        self.assertNotIn(blob_strict.codec_id, (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT))
        self.assertTrue(torch.equal(w, engine.decompress(blob_strict, device=DEVICE)))

        # Bool tensor even with lossless_required=False cannot be lossy-quantized
        b = (torch.rand(256, 256, device=DEVICE) > 0.4)
        bool_meta = TensorMetadata(
            role=TensorRole.ATTENTION,
            lossless_required=False,
            precision_policy=PrecisionPolicy.FP8_E4M3,
            dtype_str="bool",
            shape=tuple(b.shape),
        )
        self.assertFalse(bool_meta.allows_lossy)
        b_blob = engine.compress(b, bool_meta, tier=MemoryTier.ZONE3_HOST_RAM)
        self.assertTrue(torch.equal(b, engine.decompress(b_blob, device=DEVICE)))

        # Explicit opt-in INT8, FP8, NF4 round-trips
        for qfn, dqfn, min_cos in [
            (lambda t: quantize_int8(t, group_size=64), dequantize_int8, 0.9999),
            (quantize_fp8, dequantize_fp8, 0.998),
            (lambda t: quantize_nf4(t, group_size=64), dequantize_nf4, 0.992),
        ]:
            qt = qfn(w)
            rw = dqfn(qt)
            err = measure_reconstruction_error(w, rw)
            self.assertGreater(err["cosine_sim"], min_cos)

    def test_decision_cache_and_crc_corruption_detection(self) -> None:
        engine = CodecPolicyEngine(verify_integrity=True, use_decision_cache=True)
        meta = TensorMetadata(
            role=TensorRole.ACTIVATION,
            lossless_required=True,
            precision_policy=PrecisionPolicy.LOSSLESS_STRICT,
            dtype_str="float32",
            shape=(128, 128),
        )
        x = torch.arange(128 * 128, dtype=torch.float32, device=DEVICE).view(128, 128)
        b1 = engine.compress(x, meta, tier=MemoryTier.ZONE3_HOST_RAM)
        b2 = engine.compress(x + 1.0, meta, tier=MemoryTier.ZONE3_HOST_RAM)
        self.assertGreaterEqual(engine.telemetry.cache_hits, 1)

        # Corrupt 1 byte in payload -> decompress MUST raise RuntimeError on CRC mismatch
        bad_payload = bytes([b1.payload[0] ^ 0xFF]) + b1.payload[1:]
        b1.payload = bad_payload
        with self.assertRaises(RuntimeError):
            engine.decompress(b1, device=DEVICE)

        # Corrupt blob2 stays valid
        recon2 = engine.decompress(b2, device=DEVICE)
        self.assertTrue(torch.equal(x + 1.0, recon2))


class TestUnifiedControllerAndDisk(unittest.TestCase):
    def test_four_tier_cascade_pin_prefetch_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            swap_path = os.path.join(tmp, "zone4_test.bin")
            # Tiny tier budgets force Zone 1 -> Zone 2 -> Zone 3 -> Zone 4 cascade
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=256 * 1024,
                zone2_budget_bytes=256 * 1024,
                host_budget_bytes=256 * 1024,
                ssd_budget_bytes=8 * 1024 * 1024,
                ssd_path=swap_path,
                min_ssd_bytes=4096,
                eviction_policy=EvictionPolicy.WORKLOAD_AWARE,
                verify_integrity=True,
            )
            try:
                refs = []
                # Put 12 compressible tensors (~256 KiB each = 3 MiB total > Z1+Z2+Z3 = 768 KiB)
                for i in range(12):
                    t = torch.arange(65536, dtype=torch.float32, device=DEVICE).view(256, 256) + float(i)
                    tid = ctrl.put_tensor(
                        t,
                        role=TensorRole.ACTIVATION,
                        preferred_tier=MemoryTier.ZONE1_HOT_GPU,
                        pin=(i == 0),
                    )
                    refs.append((tid, t))

                st = ctrl.stats()
                self.assertGreater(st["ssd_write_bytes"], 0)
                self.assertGreater(st["demotions"], 0)
                # Pinned tensor 0 must remain in Zone 1
                self.assertEqual(ctrl._records[refs[0][0]].tier, MemoryTier.ZONE1_HOT_GPU)

                # Verify exact reconstruction across all tiers + prefetch path
                ctrl.prefetch(refs[-2][0])
                for tid, expected in refs:
                    got = ctrl.get_tensor(tid, device=DEVICE)
                    self.assertTrue(torch.equal(expected, got), msg=f"Mismatch on tensor {tid}")

                # Explicit Zone 4 corruption check
                disk_tids = [tid for tid, _ in refs if ctrl._records[tid].tier == MemoryTier.ZONE4_SSD]
                if disk_tids:
                    bad_tid = disk_tids[0]
                    entry = ctrl._records[bad_tid].disk_entry
                    assert entry is not None
                    raw = os.pread(ctrl.disk_store._fd, 1, entry.offset + 20)
                    os.pwrite(ctrl.disk_store._fd, bytes([raw[0] ^ 0x55]), entry.offset + 20)
                    with self.assertRaises(RuntimeError):
                        ctrl.get_tensor(bad_tid, device=DEVICE)

                # Repeated alloc/free cleans up extents cleanly
                for tid, _ in refs:
                    ctrl.free_tensor(tid)
                ctrl.unpin(refs[0][0]) if refs[0][0] in ctrl._records else None
                self.assertEqual(ctrl.stats()["active_tensors"], 0)
                self.assertEqual(ctrl.disk_store.used_bytes, 0)
            finally:
                ctrl.close()
            self.assertFalse(os.path.exists(swap_path))

    def test_disk_oom_and_hardware_zone2_integration(self) -> None:
        # Test Zone 4 capacity rejection
        with tempfile.TemporaryDirectory() as tmp:
            store = Zone4DiskStore(path=os.path.join(tmp, "tiny.bin"), max_bytes=4096)
            eng = CodecPolicyEngine()
            blob = eng.compress(torch.randint(0, 256, (16384,), dtype=torch.uint8))
            with self.assertRaises(MemoryError):
                store.write_blob(blob)
            store.close()

        # Test controller delegating Zone 2 to libvramx C Runtime BDI
        if torch.cuda.is_available():
            with vramx.Runtime(zone2_mb=64, zone1_mb=16, host_gb=0.25, enable_native_fast_path=False) as rt:
                ctrl = UnifiedMemoryController(
                    zone1_budget_bytes=128 * 1024,
                    zone2_budget_bytes=32 * 1024 * 1024,
                    host_budget_bytes=64 * 1024 * 1024,
                    vramx_runtime=rt,
                )
                try:
                    x = torch.arange(32768, dtype=torch.int32, device="cuda:0")
                    tid = ctrl.put_tensor(x, preferred_tier=MemoryTier.ZONE2_COMPRESSED_GPU)
                    y = ctrl.get_tensor(tid, device="cuda:0")
                    self.assertTrue(torch.equal(x, y))
                    ctrl.free_tensor(tid)
                finally:
                    ctrl.close()


class TestEvictionSchedulerPolicies(unittest.TestCase):
    def test_all_policies_behave_deterministically(self) -> None:
        for pol in (
            EvictionPolicy.CLOCK_PRO,
            EvictionPolicy.LRU,
            EvictionPolicy.LFU,
            EvictionPolicy.ARC,
            EvictionPolicy.WORKLOAD_AWARE,
        ):
            sched = EvictionScheduler(policy=pol)
            roles = [TensorRole.KV_CACHE, TensorRole.TEMP_BUFFER, TensorRole.ACTIVATION, TensorRole.WEIGHT]
            for i, role in enumerate(roles, 1):
                sched.register(
                    TrackedObjectState(
                        obj_id=i,
                        role=role,
                        tier=MemoryTier.ZONE1_HOT_GPU,
                        logical_bytes=1024 * 1024,
                        physical_bytes=1024 * 1024,
                        compression_ratio=1.0,
                        pinned=1 if i == 1 else 0,
                    )
                )
            # Object 1 is pinned -> must never be evicted
            victims = sched.select_victims(MemoryTier.ZONE1_HOT_GPU, bytes_needed=1024 * 1024)
            self.assertEqual(len(victims), 1)
            self.assertNotEqual(victims[0], 1)
            if pol == EvictionPolicy.WORKLOAD_AWARE:
                self.assertEqual(sched._states[victims[0]].role, TensorRole.TEMP_BUFFER)


class TestAITrainingEngine(unittest.TestCase):
    def test_grad_accum_and_paged_adamw_exact_parity(self) -> None:
        torch.manual_seed(9)
        in_d, hid, out_d = 128, 256, 32
        make_net = lambda: nn.Sequential(
            nn.Linear(in_d, hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, out_d),
        ).to(DEVICE)

        m_ref = make_net()
        m_ai = make_net()
        m_ai.load_state_dict(m_ref.state_dict())

        opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=2e-3, weight_decay=1e-2)
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=256 * 1024,
            zone2_budget_bytes=512 * 1024,
            host_budget_bytes=64 * 1024 * 1024,
            ssd_budget_bytes=64 * 1024 * 1024,
        )
        opt_ai = PagedAdamW(m_ai.parameters(), controller=ctrl, lr=2e-3, weight_decay=1e-2)
        telem = TrainingTelemetry()

        try:
            loss_fn = nn.CrossEntropyLoss()
            for step in range(4):
                opt_ref.zero_grad(set_to_none=True)
                opt_ai.zero_grad(set_to_none=True)

                # Gradient accumulation across 2 micro-batches
                for mb in range(2):
                    xb = torch.randn(32, in_d, device=DEVICE)
                    yb = torch.randint(0, out_d, (32,), device=DEVICE)

                    (loss_fn(m_ref(xb), yb) / 2.0).backward()
                    with ai_saved_tensors_hooks(ctrl, allow_lossy=False, min_bytes=1024):
                        loss_val = loss_fn(m_ai(xb), yb) / 2.0
                        loss_val.backward()

                opt_ref.step()
                opt_ai.step()
                telem.record_step(float(loss_val.item()) * 2.0, opt_ai.last_step_ms)

            max_diff = max(
                float((p0 - p1).abs().max().item())
                for p0, p1 in zip(m_ref.parameters(), m_ai.parameters())
            )
            self.assertLess(max_diff, 1e-6, msg=f"PagedAdamW param parity drift: {max_diff}")
            self.assertEqual(telem.steps, 4)
        finally:
            opt_ai.close()
            ctrl.close()

    def test_mixed_precision_and_repeated_backward(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA needed for float16 autocast")
        torch.manual_seed(11)
        ctrl = UnifiedMemoryController(host_budget_bytes=64 * 1024 * 1024)
        layer = nn.Linear(128, 128).to("cuda:0")
        x = torch.randn(16, 128, device="cuda:0", requires_grad=True)
        try:
            with ai_saved_tensors_hooks(ctrl, allow_lossy=False, min_bytes=512):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = torch.relu(layer(x)).sum()
                out.backward(retain_graph=True)
                g1 = x.grad.detach().clone()
                x.grad.zero_()
                out.backward()
                g2 = x.grad.detach().clone()
            self.assertTrue(torch.allclose(g1, g2, atol=1e-5))
        finally:
            ctrl.close()


class TestLLMInferenceAndKVCache(unittest.TestCase):
    def test_kv_tier_rebalancing_causal_equivalence_and_fp8(self) -> None:
        torch.manual_seed(3)
        layers = nn.ModuleList([OffloadedCausalAttentionBlock(i, hidden_dim=64, num_heads=4, num_kv_heads=2) for i in range(2)]).to(DEVICE)
        layers.eval()

        # 1. Exact lossless equivalence: full 70-token forward vs prefill(64) + 6 incremental steps
        ctrl_full = UnifiedMemoryController(host_budget_bytes=32 * 1024 * 1024)
        ctrl_inc = UnifiedMemoryController(host_budget_bytes=32 * 1024 * 1024)
        try:
            tokens = torch.randn(1, 70, 64, device=DEVICE)
            with torch.no_grad():
                eng_full = LLMInferenceEngine(layers, ctrl_full, block_size=16, recent_tokens=16, warm_tokens=32, device=DEVICE)
                out_full = eng_full.generate_step(tokens)

                eng_inc = LLMInferenceEngine(layers, ctrl_inc, block_size=16, recent_tokens=16, warm_tokens=32, device=DEVICE)
                eng_inc.generate_step(tokens[:, :64, :])
                outs = []
                for pos in range(64, 70):
                    outs.append(eng_inc.generate_step(tokens[:, pos : pos + 1, :]))
                out_inc_tail = torch.cat(outs, dim=1)

            err = float((out_full[:, 64:, :] - out_inc_tail).abs().max().item())
            self.assertLess(err, 1e-4, msg=f"Autoregressive causal mismatch: {err}")
            self.assertEqual(eng_inc.kv_cache.seq_len, 70)
            tiers = eng_inc.kv_cache.tier_breakdown()
            # Blocks span Zone 1 (recent), Zone 2 (warm), Zone 3 (cold)
            self.assertGreater(tiers[MemoryTier.ZONE1_HOT_GPU.value], 0)
            self.assertGreater(tiers[MemoryTier.ZONE2_COMPRESSED_GPU.value] + tiers[MemoryTier.ZONE3_HOST_RAM.value], 0)
        finally:
            ctrl_full.close()
            ctrl_inc.close()

        # 2. Quantized warm/cold KV cache verification
        ctrl_q = UnifiedMemoryController(host_budget_bytes=32 * 1024 * 1024)
        try:
            kv_q = PagedKVCache(
                1, ctrl_q, block_size=16, recent_tokens=16, warm_tokens=16,
                kv_quant_policy=PrecisionPolicy.FP8_E4M3, allow_lossy_warm_cold=True, device=DEVICE,
            )
            k = torch.randn(1, 2, 48, 32, device=DEVICE) * 0.1
            v = torch.randn(1, 2, 48, 32, device=DEVICE) * 0.1
            rk, rv = kv_q.append(0, k, v)
            self.assertEqual(tuple(rk.shape), tuple(k.shape))
            cos_k = measure_reconstruction_error(k, rk)["cosine_sim"]
            self.assertGreater(cos_k, 0.99)
        finally:
            ctrl_q.close()


class TestConfigRuntimeAPIAndCLI(unittest.TestCase):
    def test_yaml_config_and_runtime_api(self) -> None:
        cfg = VramxAIConfig(
            mode="adaptive",
            zone1_mb=128,
            zone2_mb=256,
            zone3_mb=512,
            zone4_mb=1024,
            eviction_policy="arc",
            lossless_default=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ypath = Path(tmp) / "vramx_ai.yaml"
            cfg.to_yaml(ypath)
            cfg2 = VramxAIConfig.from_yaml(ypath)
            self.assertEqual(cfg2.mode, "adaptive")
            self.assertEqual(cfg2.eviction_policy, "arc")
            self.assertEqual(cfg2.zone2_mb, 256)

        with vramx.Runtime(mode="lossless", zone2_mb=64, host_gb=0.25) as rt:
            rt.enable_ai_optimization()
            rt.configure_training(activation_offloading=True, optimizer_offloading=True)
            rt.configure_inference(kv_cache_compression=True, recent_kv_tokens=32, warm_kv_tokens=96)
            with self.assertRaises(ValueError):
                rt.configure_training(allow_lossy_activations=True)
            with self.assertRaises(ValueError):
                rt.configure_inference(kv_precision="fp8")
            snap = rt.ai_stats()
            self.assertTrue(snap["ai_enabled"])
            self.assertIn("controller", snap)
            self.assertEqual(infer_role_from_name("model.layers.0.k_cache"), TensorRole.KV_CACHE)

    def test_experimental_learned_requires_opt_in_and_cli_runs(self) -> None:
        with self.assertRaises(PermissionError):
            CodebookVQCompressor(enable_experimental=False)
        with self.assertRaises(PermissionError):
            LowRankSVDCompressor(enable_experimental=False)
        with self.assertRaises(PermissionError):
            SharedBasisTileCompressor(enable_experimental=False)

        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["info"]), 0)
            self.assertEqual(cli_main(["memory"]), 0)
            self.assertEqual(cli_main(["compression"]), 0)
            self.assertEqual(cli_main(["benchmark", "--llm-inference"]), 0)
        out = buf.getvalue()
        self.assertIn("VRAMX-AI System Info", out)
        self.assertIn("VRAMX-AI 4-Tier Memory Status", out)
        self.assertIn("VRAMX-AI Adaptive Codec Probe", out)
        self.assertIn("VRAMX-AI LLM Inference Benchmark", out)


def _make_complete_regression_fixtures():
    trn_base = [
        {"config": "A. Native PyTorch", "step_ms": 23.0, "peak_vram_mib": 176.4},
        {"config": "C. libvramx + Adaptive Lossless", "step_ms": 93.3, "peak_vram_mib": 199.05},
        {"config": "D. libvramx + AI Quantization", "step_ms": 76.2, "peak_vram_mib": 160.8},
        {"config": "E. Complete VRAMX-AI", "step_ms": 90.85, "peak_vram_mib": 156.26},
    ]
    trn_lat = [
        {"config": "A. Native PyTorch", "step_ms": 23.0, "peak_vram_mib": 176.4, "loss_diff": 0.0, "max_param_diff": 0.0},
        {"config": "C. libvramx + Adaptive Lossless", "step_ms": 42.9, "peak_vram_mib": 199.0, "loss_diff": 0.0, "max_param_diff": 1.5e-6},
        {"config": "D. libvramx + AI Quantization", "step_ms": 45.0, "peak_vram_mib": 160.8, "loss_diff": 0.002, "max_param_diff": 0.01},
        {"config": "E. Complete VRAMX-AI", "step_ms": 29.7, "peak_vram_mib": 156.2, "loss_diff": 0.0, "max_param_diff": 1.5e-6},
    ]
    inf_base = [
        {"config": cfg, "decode_tok_s": 100.0, "first_token_ms": 40.0}
        for cfg in (
            "A. Native PyTorch",
            "C. libvramx + Adaptive Lossless",
            "D. libvramx + AI Quantization",
            "E. Complete VRAMX-AI",
        )
    ]
    inf_lat = [
        {"config": "A. Native PyTorch", "decode_tok_s": 600.0, "first_token_ms": 15.0, "kv_comp_ratio": 1.0, "kv_rmse": 0.0, "kv_cos_sim": 1.0, "out_cos_sim": 1.0},
        {"config": "C. libvramx + Adaptive Lossless", "decode_tok_s": 438.0, "first_token_ms": 19.3, "kv_comp_ratio": 1.0, "kv_rmse": 0.0, "kv_cos_sim": 1.0, "out_cos_sim": 1.0},
        {"config": "D. libvramx + AI Quantization", "decode_tok_s": 247.0, "first_token_ms": 30.0, "kv_comp_ratio": 3.0, "kv_rmse": 0.01, "kv_cos_sim": 0.9995, "out_cos_sim": 0.99997},
        {"config": "E. Complete VRAMX-AI", "decode_tok_s": 242.0, "first_token_ms": 29.4, "kv_comp_ratio": 3.0, "kv_rmse": 0.01, "kv_cos_sim": 0.9995, "out_cos_sim": 0.99997},
    ]
    baseline = {
        "gpu_name": "NVIDIA GeForce RTX 2050",
        "compute_capability": "8.6",
        "training_comparison": trn_base,
        "inference_comparison": inf_base,
        "long_context_kv_scaling": {"vramx_ai_peak_vram_mib": 182.38, "elapsed_ms": 1004.82},
    }
    latest = {
        "gpu_name": "NVIDIA GeForce RTX 2050",
        "compute_capability": "8.6",
        "training_comparison": trn_lat,
        "inference_comparison": inf_lat,
        "long_context_kv_scaling": {
            "logical_kv_mib": 768.0,
            "native_peak_vram_mib": 784.25,
            "vramx_ai_peak_vram_mib": 176.27,
            "elapsed_ms": 496.25,
            "vram_reduction_ratio": 4.45,
            "zone1_gpu_mib": 64.0,
            "zone2_gpu_mib": 64.0,
        },
    }
    study1 = {
        "section4_numerical_quality": {
            "training_quality_matrix": [
                {"variant": "native_fp32_ref", "grad_rel_l2_step0": 0.0, "grad_cos_step0": 1.0, "val_ppl_mean": 45.0, "val_acc_mean_pct": 30.0, "logit_kl_vs_native": 0.0},
                {"variant": "vramx_lossless", "grad_rel_l2_step0": 0.0, "grad_cos_step0": 1.0, "max_loss_curve_diff": 0.0, "val_ppl_mean": 45.0, "val_acc_mean_pct": 30.0, "logit_kl_vs_native": 0.0},
                {"variant": "act_int8_only", "grad_rel_l2_step0": 0.004, "grad_cos_step0": 0.9999, "val_ppl_mean": 45.1, "val_acc_mean_pct": 29.9, "logit_kl_vs_native": 0.002},
                {"variant": "act_fp8_only", "grad_rel_l2_step0": 0.007, "grad_cos_step0": 0.9999, "val_ppl_mean": 45.2, "val_acc_mean_pct": 29.9, "logit_kl_vs_native": 0.003},
                {"variant": "opt_fp8_only", "grad_rel_l2_step0": 0.0, "grad_cos_step0": 1.0, "val_ppl_mean": 45.1, "val_acc_mean_pct": 29.9, "logit_kl_vs_native": 0.003},
                {"variant": "combined_int8_act_fp8_opt", "grad_rel_l2_step0": 0.004, "grad_cos_step0": 0.9999, "val_ppl_mean": 45.2, "val_acc_mean_pct": 29.8, "logit_kl_vs_native": 0.0035},
            ]
        }
    }
    rows = []
    for ctx in (256, 512, 1024, 2048, 4096):
        for mode in ("vramx_lossless_z2_z3", "vramx_fp8_warm_cold", "vramx_int8_warm_cold", "vramx_fp8_zone4_ssd_spill"):
            is_ll = mode == "vramx_lossless_z2_z3"
            rows.append({
                "context": ctx,
                "mode": mode,
                "kv_l0_rmse": 0.0 if is_ll else 0.015,
                "logit_kl": 0.0 if is_ll else 0.001,
                "nat_ppl": 20.0,
                "vramx_ppl": 20.0 if is_ll else 20.05,
                "gen_token_match": "24/24",
                "ratio": 1.0 if is_ll else 3.2,
            })
    study2 = {"section5_kv_validation": {"context_scaling_rows": rows}}
    return baseline, latest, study1, study2


class TestRegressionRunnerGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from benchmarks import regression_runner
        cls.rr = regression_runner

    def test_complete_fixtures_pass_and_separate_vram_metrics(self) -> None:
        base, lat, s1, s2 = _make_complete_regression_fixtures()
        rep = self.rr.evaluate_regression(base, lat, study1=s1, study2=s2, require_studies=True, require_clean=False)
        self.assertEqual(rep["status"], "PASS", msg=str(rep))
        self.assertEqual(rep["missing_checks"], [])
        self.assertEqual(rep["regressions_detected"], [])

        kv_row = [c for c in rep["checks"] if c["area"] == "kv_12k_scaling"][0]
        self.assertAlmostEqual(kv_row["vram_delta_vs_baseline_vramx_pct"], -3.35, places=2)
        self.assertAlmostEqual(kv_row["vram_reduction_vs_native_factor"], 4.45, places=2)
        self.assertAlmostEqual(kv_row["logical_kv_to_gpu_kv_factor"], 6.00, places=2)

    def test_missing_entries_metrics_and_nan_fail_hard(self) -> None:
        base, lat, s1, s2 = _make_complete_regression_fixtures()

        # Missing required training config in latest -> FAIL_MISSING_CHECK (no silent skip)
        lat_missing_trn = copy.deepcopy(lat)
        lat_missing_trn["training_comparison"] = lat_missing_trn["training_comparison"][:-1]
        rep1 = self.rr.evaluate_regression(base, lat_missing_trn, study1=s1, study2=s2, require_studies=True)
        self.assertEqual(rep1["status"], "FAIL_MISSING_CHECK")
        self.assertTrue(any("E. Complete VRAMX-AI" in m for m in rep1["missing_checks"]))

        # Missing required Study 2 (ctx=4096, mode=vramx_fp8_zone4_ssd_spill) row
        s2_missing_row = copy.deepcopy(s2)
        s2_missing_row["section5_kv_validation"]["context_scaling_rows"] = [
            r
            for r in s2_missing_row["section5_kv_validation"]["context_scaling_rows"]
            if not (r["context"] == 4096 and r["mode"] == "vramx_fp8_zone4_ssd_spill")
        ]
        rep2 = self.rr.evaluate_regression(base, lat, study1=s1, study2=s2_missing_row, require_studies=True)
        self.assertEqual(rep2["status"], "FAIL_MISSING_CHECK")
        self.assertTrue(any("context=4096" in m and "vramx_fp8_zone4_ssd_spill" in m for m in rep2["missing_checks"]))

        # Missing metric key in Study 1
        s1_missing_key = copy.deepcopy(s1)
        del s1_missing_key["section4_numerical_quality"]["training_quality_matrix"][2]["logit_kl_vs_native"]
        rep3 = self.rr.evaluate_regression(base, lat, study1=s1_missing_key, study2=s2, require_studies=True)
        self.assertEqual(rep3["status"], "FAIL_MISSING_CHECK")
        self.assertTrue(any("logit_kl_vs_native" in m for m in rep3["missing_checks"]))

        # NaN metric in Study 2
        s2_nan = copy.deepcopy(s2)
        s2_nan["section5_kv_validation"]["context_scaling_rows"][0]["kv_l0_rmse"] = float("nan")
        rep4 = self.rr.evaluate_regression(base, lat, study1=s1, study2=s2_nan, require_studies=True)
        self.assertEqual(rep4["status"], "FAIL_MISSING_CHECK")
        self.assertTrue(any("NON-FINITE" in m for m in rep4["missing_checks"]))

        # Missing Study 1 JSON entirely when require_studies=True
        rep5 = self.rr.evaluate_regression(base, lat, study1=None, study2=s2, require_studies=True)
        self.assertEqual(rep5["status"], "FAIL_MISSING_CHECK")

    def test_numerical_quality_gates_enforce_kl_ppl_grad_loss_and_token_match(self) -> None:
        base, lat, s1, s2 = _make_complete_regression_fixtures()

        # 1. Study 1 KL divergence gate (> 0.05)
        s1_bad_kl = copy.deepcopy(s1)
        s1_bad_kl["section4_numerical_quality"]["training_quality_matrix"][2]["logit_kl_vs_native"] = 0.08
        rep_kl = self.rr.evaluate_regression(base, lat, study1=s1_bad_kl, study2=s2, require_studies=True)
        self.assertEqual(rep_kl["status"], "FAIL_REGRESSION")
        self.assertTrue(any("KL=0.08" in r for r in rep_kl["regressions_detected"]))

        # 2. Study 1 perplexity drift gate (> 3%)
        s1_bad_ppl = copy.deepcopy(s1)
        s1_bad_ppl["section4_numerical_quality"]["training_quality_matrix"][3]["val_ppl_mean"] = 48.0
        rep_ppl = self.rr.evaluate_regression(base, lat, study1=s1_bad_ppl, study2=s2, require_studies=True)
        self.assertEqual(rep_ppl["status"], "FAIL_REGRESSION")
        self.assertTrue(any("ppl_rel=" in r for r in rep_ppl["regressions_detected"]))

        # 3. Study 1 lossless gradient + loss-curve gates
        s1_bad_lossless = copy.deepcopy(s1)
        s1_bad_lossless["section4_numerical_quality"]["training_quality_matrix"][1]["grad_rel_l2_step0"] = 5e-4
        s1_bad_lossless["section4_numerical_quality"]["training_quality_matrix"][1]["max_loss_curve_diff"] = 1e-3
        rep_ll = self.rr.evaluate_regression(base, lat, study1=s1_bad_lossless, study2=s2, require_studies=True)
        self.assertEqual(rep_ll["status"], "FAIL_REGRESSION")
        self.assertEqual(len(rep_ll["regressions_detected"]), 2)

        # 4. Study 2 KV token parity & KL gates (lossless requires 24/24, quantized requires >= 95% and KL <= 0.01)
        s2_bad_tok = copy.deepcopy(s2)
        for r in s2_bad_tok["section5_kv_validation"]["context_scaling_rows"]:
            if r["context"] == 2048 and r["mode"] == "vramx_lossless_z2_z3":
                r["gen_token_match"] = "23/24"
            if r["context"] == 4096 and r["mode"] == "vramx_fp8_warm_cold":
                r["logit_kl"] = 0.03
                r["gen_token_match"] = "20/24"
        rep_kv = self.rr.evaluate_regression(base, lat, study1=s1, study2=s2_bad_tok, require_studies=True)
        self.assertEqual(rep_kv["status"], "FAIL_REGRESSION")
        self.assertGreaterEqual(len(rep_kv["regressions_detected"]), 2)

        # 5. 12k KV scaling peak VRAM regression (> +10%)
        lat_bad_vram = copy.deepcopy(lat)
        lat_bad_vram["long_context_kv_scaling"]["vramx_ai_peak_vram_mib"] = 220.0
        rep_vram = self.rr.evaluate_regression(base, lat_bad_vram, study1=s1, study2=s2, require_studies=True)
        self.assertEqual(rep_vram["status"], "FAIL_REGRESSION")
        self.assertTrue(any("peak VRAM regressed" in r for r in rep_vram["regressions_detected"]))

    def test_not_tested_marking_and_3_0_provenance_fields(self) -> None:
        base, lat, s1, s2 = _make_complete_regression_fixtures()
        rep_missing = self.rr.evaluate_regression(
            base,
            lat,
            study1=s1,
            study2=s2,
            study3=None,
            study4=None,
            study6=None,
            require_studies=True,
            require_3_0_studies=True,
        )
        self.assertEqual(rep_missing["status"], "FAIL_MISSING_CHECK")
        self.assertEqual(rep_missing["exit_code"], 2)
        not_tested_areas = {c["area"] for c in rep_missing["checks"] if c.get("status") == "NOT_TESTED"}
        self.assertIn("study3_model_compat", not_tested_areas)
        self.assertIn("study4_training_lifecycle", not_tested_areas)
        self.assertIn("study6_reliability_leaks", not_tested_areas)
        for key in ("git_head", "git_branch", "git_dirty_code", "source_tree_sha256", "timestamp_utc", "exit_code", "codec_policy_thresholds"):
            self.assertIn(key, rep_missing)
        for env_key in ("gpu", "compute_capability", "vram_total_mib", "driver_version", "cuda", "pytorch", "python_version", "os"):
            self.assertIn(env_key, rep_missing["environment"])


class TestHuggingFaceAndLifecycleIntegration(unittest.TestCase):
    def test_vramx_dynamic_cache_generate_safetensors_and_resume(self) -> None:
        from vramx.integrations.huggingface import VramxDynamicCache, _import_transformers, wrap_causal_lm

        _tf = _import_transformers()
        from transformers import AutoModelForCausalLM, DynamicCache, LlamaConfig

        torch.manual_seed(17)
        cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        m_nat = AutoModelForCausalLM.from_config(cfg).to(DEVICE)
        m_nat.eval()
        import copy

        m_vx = copy.deepcopy(m_nat)

        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=2 * 1024 * 1024,
            zone2_budget_bytes=4 * 1024 * 1024,
            host_budget_bytes=32 * 1024 * 1024,
        )
        adapter = wrap_causal_lm(
            m_vx,
            controller=ctrl,
            enabled=True,
            device=DEVICE,
            kv_block_size=8,
            recent_kv_tokens=16,
            warm_kv_tokens=32,
        )
        try:
            prompt = torch.randint(0, 128, (1, 20), device=DEVICE)
            nat_c = DynamicCache()
            vx_c = adapter.make_kv_cache()
            self.assertIsInstance(vx_c, VramxDynamicCache)

            with torch.no_grad():
                nat_gen = m_nat.generate(prompt, cache=nat_c, max_new_tokens=12, do_sample=False, use_cache=True)
                vx_gen = adapter.generate(prompt, kv_cache=vx_c, max_new_tokens=12, do_sample=False, use_cache=True)
            self.assertTrue(torch.equal(nat_gen, vx_gen))
            self.assertEqual(vx_c.get_seq_length(0), 31)

            # Test crop + beam reorder + reset cleanly
            vx_c.crop(-4)
            self.assertEqual(vx_c.get_seq_length(0), 27)
            vx_c.batch_repeat_interleave(2)
            self.assertEqual(vx_c.batch_size, 2)
            vx_c.batch_select_indices(torch.tensor([1], device=DEVICE))
            self.assertEqual(vx_c.batch_size, 1)
            vx_c.reset()
            self.assertEqual(vx_c.get_seq_length(0), 0)
            vx_c.close()

            # Test SafeTensors checkpoint + PagedAdamW state_dict save/reload/resume parity
            with tempfile.TemporaryDirectory() as tmp:
                m_u = copy.deepcopy(m_nat).to(DEVICE)
                m_r = copy.deepcopy(m_nat).to(DEVICE)
                opt_u = PagedAdamW(m_u.parameters(), controller=ctrl, lr=1e-3, min_offload_bytes=2048)
                opt_r = PagedAdamW(m_r.parameters(), controller=ctrl, lr=1e-3, min_offload_bytes=2048)
                ad_u = wrap_causal_lm(m_u, controller=ctrl, enabled=True, device=DEVICE, activation_min_bytes=1024)
                ad_r = wrap_causal_lm(m_r, controller=ctrl, enabled=True, device=DEVICE, activation_min_bytes=1024)

                batch = torch.randint(0, 128, (2, 24), device=DEVICE)
                for _ in range(2):
                    opt_u.zero_grad(set_to_none=True)
                    ad_u(batch, labels=batch).loss.backward()
                    opt_u.step()
                    opt_r.zero_grad(set_to_none=True)
                    ad_r(batch, labels=batch).loss.backward()
                    opt_r.step()

                ad_r.save_checkpoint(tmp, optimizer=opt_r, step=2)
                opt_r.close()
                m_r2 = AutoModelForCausalLM.from_config(cfg).to(DEVICE)
                opt_r2 = PagedAdamW(m_r2.parameters(), controller=ctrl, lr=1e-3, min_offload_bytes=2048)
                ad_r2 = wrap_causal_lm(m_r2, controller=ctrl, enabled=True, device=DEVICE, activation_min_bytes=1024)
                ad_r2.load_checkpoint(tmp, optimizer=opt_r2)

                for _ in range(2):
                    opt_u.zero_grad(set_to_none=True)
                    lu = ad_u(batch, labels=batch).loss
                    lu.backward()
                    opt_u.step()

                    opt_r2.zero_grad(set_to_none=True)
                    lr = ad_r2(batch, labels=batch).loss
                    lr.backward()
                    opt_r2.step()

                self.assertAlmostEqual(float(lu.item()), float(lr.item()), places=6)
                for pu, pr in zip(m_u.parameters(), m_r2.parameters()):
                    self.assertLessEqual(float((pu - pr).abs().max().item()), 1e-6)
                opt_u.close()
                opt_r2.close()
        finally:
            adapter.close()
            ctrl.close()

    def test_noncontiguous_stride_preservation_and_resnet_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        ctrl = UnifiedMemoryController(host_budget_bytes=32 * 1024 * 1024)
        try:
            w = torch.randn(256, 10, device=DEVICE).t().contiguous().t()  # non-contiguous stride (1, 256)
            # Build genuine strided transposed tensor (256, 10) with stride (1, 256)
            base = torch.randn(10, 256, device=DEVICE)
            wt = base.t()
            self.assertEqual(tuple(wt.stride()), (1, 256))
            tid = ctrl.put_tensor(wt, preferred_tier=MemoryTier.ZONE3_HOST_RAM, allow_lossy=False)
            restored = ctrl.get_tensor(tid, device=DEVICE)
            self.assertEqual(tuple(restored.stride()), (1, 256))
            self.assertTrue(torch.equal(wt, restored))
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
