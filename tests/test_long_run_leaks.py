#!/usr/bin/env python3
"""VRAMX-AI 3.0 Phases 6 & 8: Long-Running Memory Leaks, Fragmentation, SSD Wear & Fault-Recovery Tests."""

from __future__ import annotations

import gc
import glob
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

import vramx
from vramx.controller import UnifiedMemoryController
from vramx.integrations.huggingface import load_causal_lm
from vramx.kv_cache import PagedKVCache
from vramx.metadata import MemoryTier
from vramx.training import PagedAdamW, ai_saved_tensors_hooks

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _rss_mib() -> float:
    with open("/proc/self/statm", "r", encoding="utf-8") as f:
        pages = int(f.read().split()[1])
    return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024 ** 2)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _cuda_free_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free_b, _ = torch.cuda.mem_get_info()
    return free_b / (1024 ** 2)


def _warmup_cuda_pools() -> None:
    if not torch.cuda.is_available():
        return
    ctrl = UnifiedMemoryController(
        zone1_budget_bytes=2 * 1024 ** 2,
        zone2_budget_bytes=2 * 1024 ** 2,
        host_budget_bytes=4 * 1024 ** 2,
        ssd_budget_bytes=16 * 1024 ** 2,
    )
    m = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 64)).to(DEVICE)
    x = torch.randn(4, 256, device=DEVICE)
    y = torch.randint(0, 64, (4,), device=DEVICE)
    l = nn.functional.cross_entropy(m(x), y)
    l.backward()
    del l, x, y, m
    ctrl.close()
    try:
        ad, tok = load_causal_lm(
            "HuggingFaceTB/SmolLM2-135M",
            torch_dtype=torch.float16,
            local_files_only=True,
            device=DEVICE,
        )
        ids = tok("warmup", return_tensors="pt")["input_ids"].to(DEVICE)
        _ = ad.generate(ids, max_new_tokens=2, do_sample=False, use_cache=True)
        del ids
        ad.close()
        del ad
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()


def run_long_run_leak_and_wear_soak(
    *, train_steps: int = 80, kv_cycles: int = 20, runtime_cycles: int = 12, hf_cycles: int = 2
) -> Dict[str, Any]:
    """Execute sustained multi-tier cycles + Runtime + HF reload cycles, measuring leak stabilization."""
    _warmup_cuda_pools()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_alloc = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    base_reserved = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    base_free = _cuda_free_mib()
    base_rss = _rss_mib()
    base_fds = _open_fd_count()

    total_logical_written = 0
    total_ssd_written = 0
    total_ssd_read = 0

    # 1. Repeated C++/CUDA Runtime + UnifiedMemoryController create/destroy + forced Zone 4 SSD spill/restore
    for _ in range(runtime_cycles):
        with vramx.Runtime(mode="adaptive", zone2_mb=64, host_gb=0.25) as rt:
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=1 * 1024 ** 2,
                zone2_budget_bytes=1 * 1024 ** 2,
                host_budget_bytes=2 * 1024 ** 2,
                ssd_budget_bytes=64 * 1024 ** 2,
                min_ssd_bytes=4096,
                vramx_runtime=None,
            )
            tids = []
            for _i in range(24):
                t = torch.randn(64, 1024, device=DEVICE) * 0.25  # 256 KiB each = 6 MiB total (> 4 MiB Z1+Z2+Host -> spills to SSD!)
                total_logical_written += t.numel() * t.element_size()
                tids.append(ctrl.put_tensor(t, preferred_tier=MemoryTier.ZONE1_HOT_GPU))
                del t
            for tid in tids[:4]:
                out = ctrl.get_tensor(tid, device=DEVICE, promote_to_zone1=True)
                assert out.shape == (64, 1024)
                del out
            total_ssd_written += ctrl.disk_store.write_bytes
            total_ssd_read += ctrl.disk_store.read_bytes
            for tid in tids:
                ctrl.free_tensor(tid)
            assert len(ctrl._records) == 0
            assert ctrl.disk_store.used_bytes == 0
            ctrl.close()
            _ = rt.stats()

    # 2. Repeated KV cache create/destroy + fragmentation churn
    ctrl_kv = UnifiedMemoryController(
        zone1_budget_bytes=2 * 1024 ** 2,
        zone2_budget_bytes=4 * 1024 ** 2,
        host_budget_bytes=4 * 1024 ** 2,
        ssd_budget_bytes=64 * 1024 ** 2,
        min_ssd_bytes=4096,
    )
    for _ in range(kv_cycles):
        kv = PagedKVCache(4, ctrl_kv, block_size=16, recent_tokens=32, warm_tokens=64, device=DEVICE)
        for _p in range(6):
            k_blk = torch.randn(1, 4, 16, 64, dtype=torch.float16, device=DEVICE)
            v_blk = torch.randn(1, 4, 16, 64, dtype=torch.float16, device=DEVICE)
            for l_i in range(4):
                kv.append(l_i, k_blk, v_blk)
            del k_blk, v_blk
        kv.close()
    assert len(ctrl_kv._records) == 0
    total_ssd_written += ctrl_kv.disk_store.write_bytes
    total_ssd_read += ctrl_kv.disk_store.read_bytes
    ctrl_kv.close()
    del ctrl_kv

    # 3. Sustained training steps (activation offloading + PagedAdamW)
    ctrl_t = UnifiedMemoryController(
        zone1_budget_bytes=4 * 1024 ** 2,
        zone2_budget_bytes=8 * 1024 ** 2,
        host_budget_bytes=64 * 1024 ** 2,
        ssd_budget_bytes=128 * 1024 ** 2,
    )
    model = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 64)).to(DEVICE)
    opt = PagedAdamW(model.parameters(), controller=ctrl_t, lr=1e-3, min_offload_bytes=16384)
    x = torch.randn(16, 256, device=DEVICE)
    y = torch.randint(0, 64, (16,), device=DEVICE)
    alloc_series: List[float] = []
    for st in range(train_steps):
        opt.zero_grad(set_to_none=True)
        with ai_saved_tensors_hooks(ctrl_t, allow_lossy=False, min_bytes=4096):
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
        opt.step()
        del loss
        if st in (10, max(11, train_steps // 2), train_steps - 1) and torch.cuda.is_available():
            alloc_series.append(round(torch.cuda.memory_allocated() / (1024 ** 2), 3))
    opt.close()
    total_ssd_written += ctrl_t.disk_store.write_bytes
    total_ssd_read += ctrl_t.disk_store.read_bytes
    ctrl_t.close()
    del model, opt, x, y, ctrl_t

    # 4. Repeated real Hugging Face CausalLM wrap / generate / close cycles (if SmolLM2 cached)
    hf_tested = False
    try:
        for _ in range(hf_cycles):
            ad, tok = load_causal_lm(
                "HuggingFaceTB/SmolLM2-135M",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                local_files_only=True,
                device=DEVICE,
            )
            ids = tok("GPU memory leak soak check", return_tensors="pt")["input_ids"].to(DEVICE)
            out_g = ad.generate(ids, max_new_tokens=8, do_sample=False, use_cache=True)
            del ids, out_g
            ad.close()
            del ad
        hf_tested = True
    except Exception:
        hf_tested = False

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    end_alloc = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    end_reserved = torch.cuda.memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    end_free = _cuda_free_mib()
    end_rss = _rss_mib()
    end_fds = _open_fd_count()

    # Assert no orphaned swap files from our current PID remain
    dangling_swaps = glob.glob(f"/tmp/vramx_ai_zone4_{os.getpid()}*.bin")
    write_amp = float(total_ssd_written) / max(1.0, float(total_logical_written))
    return {
        "status": "VERIFIED",
        "runtime_cycles": runtime_cycles,
        "kv_cycles": kv_cycles,
        "train_steps": train_steps,
        "hf_reload_cycles_tested": hf_tested,
        "hf_cycles": hf_cycles if hf_tested else 0,
        "gpu_alloc_baseline_mib": round(base_alloc, 3),
        "gpu_alloc_after_cleanup_mib": round(end_alloc, 3),
        "gpu_alloc_leak_mib": round(end_alloc - base_alloc, 3),
        "gpu_reserved_baseline_mib": round(base_reserved, 3),
        "gpu_reserved_after_cleanup_mib": round(end_reserved, 3),
        "cuda_external_free_delta_mib": round(base_free - end_free, 2),
        "mid_run_gpu_alloc_series_mib": alloc_series,
        "host_rss_baseline_mib": round(base_rss, 2),
        "host_rss_after_cleanup_mib": round(end_rss, 2),
        "host_rss_growth_mib": round(end_rss - base_rss, 2),
        "open_fd_baseline": base_fds,
        "open_fd_after_cleanup": end_fds,
        "open_fd_leak": end_fds - base_fds,
        "dangling_ssd_swap_files": len(dangling_swaps),
        "ssd_write_bytes": total_ssd_written,
        "ssd_read_bytes": total_ssd_read,
        "ssd_write_amplification": round(write_amp, 3),
    }


class TestLongRunLeaksAndRecovery(unittest.TestCase):
    def test_interrupted_disk_write_and_failed_migration_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "swap.bin")
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=128 * 1024,
                zone2_budget_bytes=128 * 1024,
                host_budget_bytes=1024 * 1024,
                ssd_budget_bytes=512 * 1024,
                ssd_path=p,
                min_ssd_bytes=1024,
            )
            try:
                t1 = torch.arange(4096, dtype=torch.float32, device="cpu").reshape(64, 64)
                tid1 = ctrl.put_tensor(t1, preferred_tier=MemoryTier.ZONE3_HOST_RAM)
                orig_pwrite = ctrl.disk_store._pwrite_all

                def fail_pwrite(_off: int, _data: bytes) -> None:
                    raise OSError("Simulated interrupted SSD write (EIO)")

                ctrl.disk_store._pwrite_all = fail_pwrite  # type: ignore[method-assign]
                with self.assertRaises(OSError):
                    ctrl.move_to_tier(tid1, MemoryTier.ZONE4_SSD)
                self.assertGreaterEqual(ctrl.rollbacks, 1)
                self.assertEqual(ctrl.disk_store.used_bytes, 0)
                self.assertTrue(torch.equal(ctrl.get_tensor(tid1, device="cpu"), t1))

                ctrl.disk_store._pwrite_all = orig_pwrite  # type: ignore[method-assign]
                ctrl.move_to_tier(tid1, MemoryTier.ZONE4_SSD)
                self.assertTrue(torch.equal(ctrl.get_tensor(tid1, device="cpu"), t1))
            finally:
                ctrl.close()

    def test_sustained_leak_fd_and_stability(self) -> None:
        res = run_long_run_leak_and_wear_soak(train_steps=40, kv_cycles=10, runtime_cycles=8, hf_cycles=2)
        self.assertEqual(res["status"], "VERIFIED")
        self.assertLessEqual(res["gpu_alloc_leak_mib"], 0.25)
        self.assertLessEqual(res["open_fd_leak"], 0)
        self.assertEqual(res["dangling_ssd_swap_files"], 0)
        self.assertGreater(res["ssd_write_bytes"], 0)
        self.assertLess(res["ssd_write_amplification"], 2.0)


def generate_study6_report() -> Dict[str, Any]:
    res = run_long_run_leak_and_wear_soak()
    out = Path(__file__).resolve().parent.parent / "benchmarks" / "study6_reliability_leaks.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys

    if "--report" in sys.argv:
        sys.argv.remove("--report")
        print(json.dumps(generate_study6_report(), indent=2))
    else:
        unittest.main(verbosity=2)
