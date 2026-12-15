#!/usr/bin/env python3
"""Unit & integration tests for multi-model GPU residency suspend/restore across Tier 1-4."""

from __future__ import annotations

import gc
import os
import sys
import unittest
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from vramx.controller import UnifiedMemoryController  # noqa: E402
from vramx.integrations.huggingface import (  # noqa: E402
    VramxDynamicCache,
    VramxHFAdapter,
    _import_transformers,
    load_causal_lm,
)
from vramx.metadata import MemoryTier  # noqa: E402


class _ToyTiedModel(nn.Module):
    """Minimal tied-weight + buffer + multi-layer toy model for deterministic fault injection."""

    def __init__(self, vocab: int = 128, dim: int = 64, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, dtype=dtype)
        self.proj1 = nn.Linear(dim, dim, dtype=dtype)
        self.proj2 = nn.Linear(dim, dim, dtype=dtype)
        self.head = nn.Linear(dim, vocab, bias=False, dtype=dtype)
        # Share storage exactly like Hugging Face tied word embeddings
        self.head.weight = self.embed.weight
        self.register_buffer("scale_buf", torch.ones((dim,), dtype=dtype))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids) * self.scale_buf
        x = torch.tanh(self.proj1(x))
        x = self.proj2(x)
        return self.head(x)


def _cached(model_id: str) -> bool:
    try:
        _import_transformers()
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        return True
    except Exception:
        return False


HAS_CUDA = torch.cuda.is_available()
HAS_BOTH_MODELS = HAS_CUDA and _cached("HuggingFaceTB/SmolLM2-135M") and _cached("Qwen/Qwen2.5-0.5B")


class TestDualModelSuspendResume(unittest.TestCase):
    @unittest.skipUnless(HAS_BOTH_MODELS, "Requires CUDA and cached SmolLM2-135M + Qwen2.5-0.5B")
    def test_host_ram_and_ssd_suspend_resume_with_kv_and_tied_weights(self) -> None:
        torch.cuda.empty_cache()
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=2048 * (1024 ** 2),
            zone2_budget_bytes=512 * (1024 ** 2),
            host_budget_bytes=4096 * (1024 ** 2),
            ssd_budget_bytes=8192 * (1024 ** 2),
            min_ssd_bytes=0,
        )
        try:
            a, tok_a = load_causal_lm(
                "HuggingFaceTB/SmolLM2-135M",
                torch_dtype=torch.float16,
                local_files_only=True,
                controller=ctrl,
                enabled=True,
                device="cuda:0",
                recent_kv_tokens=32,
                warm_kv_tokens=128,
                kv_block_size=16,
            )
            b, tok_b = load_causal_lm(
                "Qwen/Qwen2.5-0.5B",
                torch_dtype=torch.float16,
                local_files_only=True,
                controller=ctrl,
                enabled=True,
                device="cuda:0",
                recent_kv_tokens=32,
                warm_kv_tokens=128,
                kv_block_size=16,
            )
            a.model.eval()
            b.model.eval()
            # Keep only B initially active after suspending A
            p_a1 = tok_a("The GPU virtual memory manager", return_tensors="pt")["input_ids"].to("cuda:0")
            kv_a = a.make_kv_cache()
            turn1_a = a.generate(p_a1, kv_cache=kv_a, max_new_tokens=10, do_sample=False, use_cache=True)
            k0_before = kv_a.paged_kv.get_kv(0)[0].detach().cpu()
            embed_before = a.model.model.embed_tokens.weight.detach().cpu()
            seq_before = kv_a.get_seq_length(0)

            # Suspend A to Zone 3 Host RAM
            s_a = a.suspend(MemoryTier.ZONE3_HOST_RAM, kv_caches=[kv_a])
            self.assertTrue(a.is_suspended)
            self.assertGreater(s_a["weight_logical_bytes"], 200 * (1024 ** 2))
            self.assertGreater(ctrl.stats()["zone_used_bytes"]["zone3_host_ram"], 200 * (1024 ** 2))
            self.assertEqual(a.num_parameters, 134515008)

            # Generate on B and suspend B to Zone 4 NVMe SSD
            p_b1 = tok_b("Explain transformer attention clearly:", return_tensors="pt")["input_ids"].to("cuda:0")
            kv_b = b.make_kv_cache()
            turn1_b = b.generate(p_b1, kv_cache=kv_b, max_new_tokens=10, do_sample=False, use_cache=True)
            kb0_before = kv_b.paged_kv.get_kv(0)[0].detach().cpu()

            s_b = b.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv_b])
            self.assertTrue(b.is_suspended)
            self.assertGreater(s_b["ssd_write_bytes_delta"], 500 * (1024 ** 2))
            self.assertGreater(ctrl.disk_store.used_bytes, 500 * (1024 ** 2))

            # At this point BOTH A (in Z3) and B (in Z4) are suspended -> only PyTorch cuBLAS workspace (~8.1 MiB) remains
            alloc_both_suspended = torch.cuda.memory_allocated("cuda:0") / (1024 ** 2)
            self.assertLess(alloc_both_suspended, 16.0)

            # Resume A from Zone 3 Host RAM and verify exact state + continuation
            r_a = a.resume(kv_caches=[kv_a])
            self.assertFalse(a.is_suspended)
            self.assertEqual(kv_a.get_seq_length(0), seq_before)
            self.assertEqual(
                a.model.model.embed_tokens.weight.data_ptr(),
                a.model.lm_head.weight.data_ptr(),
            )
            self.assertEqual(float((a.model.model.embed_tokens.weight.detach().cpu() - embed_before).abs().max().item()), 0.0)
            k0_after = kv_a.paged_kv.get_kv(0)[0].detach().cpu()
            self.assertEqual(float((k0_after - k0_before).abs().max().item()), 0.0)

            # Resume B from Zone 4 SSD and verify exact KV + SSD cleanup
            r_b = b.resume(kv_caches=[kv_b])
            self.assertGreater(r_b["ssd_read_bytes_delta"], 500 * (1024 ** 2))
            self.assertEqual(ctrl.disk_store.used_bytes, 0)
            kb0_after = kv_b.paged_kv.get_kv(0)[0].detach().cpu()
            self.assertEqual(float((kb0_after - kb0_before).abs().max().item()), 0.0)

            # Turn 2 continuations on both models must succeed cleanly
            f_a = tok_a("\nSecond turn:", return_tensors="pt")["input_ids"].to("cuda:0")
            t2_a = a.generate(torch.cat([turn1_a, f_a], dim=1), kv_cache=kv_a, max_new_tokens=8, do_sample=False, use_cache=True)
            self.assertEqual(t2_a.shape[1], turn1_a.shape[1] + f_a.shape[1] + 8)

            f_b = tok_b("\nContinue:", return_tensors="pt")["input_ids"].to("cuda:0")
            t2_b = b.generate(torch.cat([turn1_b, f_b], dim=1), kv_cache=kv_b, max_new_tokens=8, do_sample=False, use_cache=True)
            self.assertEqual(t2_b.shape[1], turn1_b.shape[1] + f_b.shape[1] + 8)

            a.close()
            b.close()
            del a, b, kv_a, kv_b, turn1_a, turn1_b, t2_a, t2_b
            self.assertEqual(ctrl.stats()["active_tensors"], 0)
            gc.collect()
            torch.cuda.empty_cache()
            post_close = torch.cuda.memory_allocated("cuda:0") / (1024 ** 2)
            self.assertLess(post_close, 16.0)
        finally:
            ctrl.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @unittest.skipUnless(HAS_CUDA and _cached("HuggingFaceTB/SmolLM2-135M"), "Requires CUDA + SmolLM2-135M")
    def test_auto_resume_and_weight_mutation_preservation(self) -> None:
        torch.cuda.empty_cache()
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=2048 * (1024 ** 2),
            zone2_budget_bytes=512 * (1024 ** 2),
            host_budget_bytes=4096 * (1024 ** 2),
            ssd_budget_bytes=4096 * (1024 ** 2),
        )
        try:
            a, tok_a = load_causal_lm(
                "HuggingFaceTB/SmolLM2-135M",
                torch_dtype=torch.float16,
                local_files_only=True,
                controller=ctrl,
                enabled=True,
                device="cuda:0",
            )
            p_ids = tok_a("Testing auto resume:", return_tensors="pt")["input_ids"].to("cuda:0")
            ref_logits = a(p_ids, use_cache=False).logits.detach().cpu()

            # Suspend, then call forward() directly WITHOUT manual resume() -> auto-resumes transparently
            a.suspend(MemoryTier.ZONE3_HOST_RAM)
            self.assertTrue(a.is_suspended)
            out_logits = a(p_ids, use_cache=False).logits.detach().cpu()
            self.assertFalse(a.is_suspended)
            self.assertEqual(float((out_logits - ref_logits).abs().max().item()), 0.0)

            # Mutate a weight tensor in-place (simulating an optimizer update) before next suspend
            with torch.no_grad():
                a.model.model.norm.weight.add_(0.25)
            norm_after_update = a.model.model.norm.weight.detach().cpu()
            a.suspend(MemoryTier.ZONE3_HOST_RAM)
            a.resume()
            self.assertEqual(
                float((a.model.model.norm.weight.detach().cpu() - norm_after_update).abs().max().item()),
                0.0,
            )
            a.close()
            del a
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            ctrl.close()


class TestResidencyReliabilityAndRecovery(unittest.TestCase):
    def test_cpu_only_fallback_suspend_and_resume(self) -> None:
        torch.manual_seed(7)
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=8 * (1024 ** 2),
            zone2_budget_bytes=8 * (1024 ** 2),
            host_budget_bytes=32 * (1024 ** 2),
            ssd_budget_bytes=32 * (1024 ** 2),
            min_ssd_bytes=0,
        )
        try:
            model = _ToyTiedModel(vocab=64, dim=32, dtype=torch.float32)
            adapter = VramxHFAdapter(model, controller=ctrl, enabled=True, device="cpu")
            kv = VramxDynamicCache(num_layers=2, controller=ctrl, block_size=8, recent_tokens=8, warm_tokens=16, device="cpu")
            adapter.register_kv_cache(kv)

            ids = torch.randint(0, 64, (1, 11), dtype=torch.long)
            ref_out = adapter(ids).detach().clone()
            k_in = torch.randn((1, 2, 11, 8), dtype=torch.float32)
            v_in = torch.randn((1, 2, 11, 8), dtype=torch.float32)
            kv.update(k_in, v_in, 0)
            kv.update(k_in * 0.5, v_in * 0.5, 1)
            ref_k0, ref_v0 = kv.paged_kv.get_kv(0)

            for tier in (MemoryTier.ZONE3_HOST_RAM, MemoryTier.ZONE4_SSD):
                adapter.suspend(tier, kv_caches=[kv])
                self.assertTrue(adapter.is_suspended)
                self.assertTrue(kv.paged_kv.is_suspended)
                self.assertEqual(adapter.num_parameters, sum(p.numel() for p in _ToyTiedModel(64, 32).parameters()))

                adapter.resume(device="cpu", kv_caches=[kv])
                self.assertFalse(adapter.is_suspended)
                self.assertFalse(kv.paged_kv.is_suspended)
                self.assertEqual(adapter.model.embed.weight.data_ptr(), adapter.model.head.weight.data_ptr())
                self.assertEqual(float((adapter(ids) - ref_out).abs().max().item()), 0.0)
                k0_after, v0_after = kv.paged_kv.get_kv(0)
                self.assertEqual(float((k0_after - ref_k0).abs().max().item()), 0.0)
                self.assertEqual(float((v0_after - ref_v0).abs().max().item()), 0.0)

            adapter.close()
            self.assertEqual(ctrl.stats()["active_tensors"], 0)
        finally:
            ctrl.close()

    def test_tied_dedup_close_while_suspended_and_kv_tail_reset(self) -> None:
        dev = "cuda:0" if HAS_CUDA else "cpu"
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=16 * (1024 ** 2),
            zone2_budget_bytes=16 * (1024 ** 2),
            host_budget_bytes=32 * (1024 ** 2),
            ssd_budget_bytes=32 * (1024 ** 2),
            min_ssd_bytes=0,
        )
        try:
            model = _ToyTiedModel(vocab=64, dim=32, dtype=torch.float32)
            adapter = VramxHFAdapter(model, controller=ctrl, enabled=True, device=dev)
            kv = VramxDynamicCache(num_layers=2, controller=ctrl, block_size=8, recent_tokens=8, warm_tokens=8, device=dev)
            adapter.register_kv_cache(kv)

            # 11 tokens => 1 full block (8) + 3-token partial tail per layer
            k_in = torch.randn((1, 2, 11, 8), device=dev)
            v_in = torch.randn((1, 2, 11, 8), device=dev)
            kv.update(k_in, v_in, 0)
            kv.update(k_in + 1.0, v_in - 1.0, 1)
            ref_k1, _ = kv.paged_kv.get_kv(1)

            adapter.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv])
            # Tied embed + head must share a single residency group
            embed_groups = [g for g in adapter._residency_groups if not g.is_buffer and g.shape == (64, 32)]
            self.assertEqual(len(embed_groups), 1)
            self.assertGreater(ctrl.disk_store.used_bytes, 0)

            # Reset layer 0 while KV cache is suspended; layer 1 must restore cleanly
            kv.paged_kv.reset_layer(0)
            self.assertEqual(kv.get_seq_length(0), 0)
            self.assertEqual(kv.get_seq_length(1), 11)

            adapter.resume(kv_caches=[kv])
            self.assertEqual(kv.get_seq_length(0), 0)
            k1_after, _ = kv.paged_kv.get_kv(1)
            self.assertEqual(float((k1_after - ref_k1).abs().max().item()), 0.0)

            # Re-suspend and close while suspended -> zero leaked tensors or SSD bytes
            adapter.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv])
            # Also verify calling close() directly on suspended KV cache works idempotently
            kv.close()
            adapter.close()
            self.assertEqual(ctrl.stats()["active_tensors"], 0)
            self.assertEqual(ctrl.disk_store.used_bytes, 0)
            self.assertFalse(adapter.is_suspended)

            # Verify ensure_weights_materialized auto-resumes suspended adapter before checkpointing
            adapter2 = VramxHFAdapter(_ToyTiedModel(vocab=64, dim=32, dtype=torch.float32), controller=ctrl, enabled=True, device=dev)
            adapter2.suspend(MemoryTier.ZONE3_HOST_RAM)
            self.assertTrue(adapter2.is_suspended)
            adapter2.ensure_weights_materialized()
            self.assertFalse(adapter2.is_suspended)
            self.assertGreater(adapter2.model.proj1.weight.numel(), 0)
            adapter2.close()
            self.assertEqual(ctrl.stats()["active_tensors"], 0)
        finally:
            ctrl.close()

    def test_failed_resume_and_crc_corruption_rollback(self) -> None:
        dev = "cuda:0" if HAS_CUDA else "cpu"
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=16 * (1024 ** 2),
            zone2_budget_bytes=16 * (1024 ** 2),
            host_budget_bytes=32 * (1024 ** 2),
            ssd_budget_bytes=32 * (1024 ** 2),
            min_ssd_bytes=0,
        )
        try:
            model = _ToyTiedModel(vocab=64, dim=32, dtype=torch.float32)
            adapter = VramxHFAdapter(model, controller=ctrl, enabled=True, device=dev)
            kv = VramxDynamicCache(num_layers=2, controller=ctrl, block_size=8, recent_tokens=8, warm_tokens=8, device=dev)
            adapter.register_kv_cache(kv)

            ids = torch.randint(0, 64, (1, 11), device=dev)
            ref_logits = adapter(ids).detach().cpu()
            kv.update(torch.randn((1, 2, 11, 8), device=dev), torch.randn((1, 2, 11, 8), device=dev), 0)
            kv.update(torch.randn((1, 2, 11, 8), device=dev), torch.randn((1, 2, 11, 8), device=dev), 1)
            ref_k0 = kv.paged_kv.get_kv(0)[0].detach().cpu()

            adapter.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv])
            self.assertTrue(adapter.is_suspended)
            orig_read_frame = ctrl.disk_store.read_frame
            reads = {"n": 0}

            def _fail_third_read(entry):
                reads["n"] += 1
                if reads["n"] == 3:
                    raise OSError("Injected mid-resume NVMe failure")
                return orig_read_frame(entry)

            # Inject failure halfway through weight resume -> rollback preserves suspended state cleanly
            ctrl.disk_store.read_frame = _fail_third_read  # type: ignore[method-assign]
            with self.assertRaises(OSError):
                adapter.resume(kv_caches=[kv])
            ctrl.disk_store.read_frame = orig_read_frame  # type: ignore[method-assign]

            self.assertTrue(adapter.is_suspended)
            self.assertTrue(kv.paged_kv.is_suspended)
            self.assertEqual(adapter.model.proj1.weight.numel(), 0)

            # Retry resume cleanly after failure clears -> bit-exact recovery
            adapter.resume(kv_caches=[kv])
            self.assertFalse(adapter.is_suspended)
            self.assertFalse(kv.paged_kv.is_suspended)
            self.assertEqual(float((adapter(ids).detach().cpu() - ref_logits).abs().max().item()), 0.0)
            self.assertEqual(float((kv.paged_kv.get_kv(0)[0].detach().cpu() - ref_k0).abs().max().item()), 0.0)

            # Inject failure inside KV restore after all model weights moved back to GPU -> weights roll back to Z4!
            adapter.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv])
            orig_get = ctrl.get_tensor
            gets = {"n": 0}

            def _fail_tail_restore(tid, **kwargs):
                gets["n"] += 1
                if gets["n"] >= 2:
                    raise RuntimeError("Injected mid-KV restore failure")
                return orig_get(tid, **kwargs)

            ctrl.get_tensor = _fail_tail_restore  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                adapter.resume(kv_caches=[kv])
            ctrl.get_tensor = orig_get  # type: ignore[method-assign]

            self.assertTrue(adapter.is_suspended)
            self.assertTrue(kv.paged_kv.is_suspended)
            adapter.resume(kv_caches=[kv])
            self.assertEqual(float((adapter(ids).detach().cpu() - ref_logits).abs().max().item()), 0.0)
            self.assertEqual(float((kv.paged_kv.get_kv(0)[0].detach().cpu() - ref_k0).abs().max().item()), 0.0)

            # Corrupt a byte inside Zone 4 SSD payload on disk -> CRC mismatch detected cleanly
            adapter.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv])
            first_entry = next(r.disk_entry for r in ctrl._records.values() if r.disk_entry is not None)
            with open(ctrl.disk_store.path, "r+b") as fh:
                corrupt_pos = first_entry.offset + max(24, first_entry.total_len - 4)
                fh.seek(corrupt_pos)
                b = fh.read(1)
                fh.seek(corrupt_pos)
                fh.write(bytes([b[0] ^ 0xFF]))

            with self.assertRaises(RuntimeError):
                adapter.resume(kv_caches=[kv])
            self.assertGreater(ctrl.disk_store.corrupt_reads, 0)
            self.assertTrue(adapter.is_suspended)
            adapter.close()
        finally:
            ctrl.close()

    def test_failed_suspend_disk_full_transactional_rollback(self) -> None:
        dev = "cuda:0" if HAS_CUDA else "cpu"
        model = _ToyTiedModel(vocab=256, dim=128, dtype=torch.float32)
        # Allow enough space for first couple tensors, fail before full model (~400 KiB) fits on SSD
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=16 * (1024 ** 2),
            zone2_budget_bytes=16 * (1024 ** 2),
            host_budget_bytes=32 * (1024 ** 2),
            ssd_budget_bytes=64 * 1024,
            min_ssd_bytes=0,
        )
        try:
            adapter = VramxHFAdapter(model, controller=ctrl, enabled=True, device=dev)
            kv = VramxDynamicCache(num_layers=1, controller=ctrl, block_size=8, recent_tokens=8, warm_tokens=8, device=dev)
            adapter.register_kv_cache(kv)
            ids = torch.randint(0, 256, (1, 10), device=dev)
            ref_out = adapter(ids).detach().cpu()
            kv.update(torch.randn((1, 2, 10, 8), device=dev), torch.randn((1, 2, 10, 8), device=dev), 0)
            ref_k0 = kv.paged_kv.get_kv(0)[0].detach().cpu()

            with self.assertRaises(MemoryError):
                adapter.suspend(MemoryTier.ZONE4_SSD, kv_caches=[kv])

            # Model and KV cache must roll back cleanly onto active device and stay 100% usable
            self.assertFalse(adapter.is_suspended)
            self.assertFalse(kv.paged_kv.is_suspended)
            self.assertEqual(float((adapter(ids).detach().cpu() - ref_out).abs().max().item()), 0.0)
            self.assertEqual(float((kv.paged_kv.get_kv(0)[0].detach().cpu() - ref_k0).abs().max().item()), 0.0)
            adapter.close()
        finally:
            ctrl.close()

    @unittest.skipUnless(HAS_CUDA, "Requires CUDA for PinnedHostPool budget & stream sync test")
    def test_pinned_pool_budget_overflow_stream_sync_and_cleanup(self) -> None:
        ctrl = UnifiedMemoryController(
            zone1_budget_bytes=64 * (1024 ** 2),
            zone2_budget_bytes=64 * (1024 ** 2),
            host_budget_bytes=32768,  # Strict 32 KiB PinnedHostPool cap triggers overflow event sync
            ssd_budget_bytes=64 * (1024 ** 2),
        )
        try:
            self.assertEqual(ctrl.pinned_pool.max_cached_bytes, 32768)
            tids = []
            refs = []
            for _ in range(4):
                t = torch.randn((128, 128), dtype=torch.float32, device="cuda:0")  # 64 KiB (> 32 KiB pool cap)
                refs.append(t.detach().cpu())
                tids.append(ctrl.put_tensor(t, preferred_tier=MemoryTier.ZONE3_HOST_RAM))
            for tid, ref in zip(tids, refs):
                restored = ctrl.get_tensor(tid, device="cuda:0")
                ctrl.free_tensor(tid)
                self.assertEqual(float((restored.detach().cpu() - ref).abs().max().item()), 0.0)
                self.assertLessEqual(ctrl.pinned_pool._cached_bytes, 32768)
            ctrl.pinned_pool.clear()
            self.assertEqual(ctrl.pinned_pool._cached_bytes, 0)
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
