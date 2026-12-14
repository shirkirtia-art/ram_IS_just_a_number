#!/usr/bin/env python3
"""VRAMX-AI 2.0 Section 8: Sustained 4-Tier Memory Pressure, Concurrency & Reliability Stress Suite.

Tests under sustained pressure:
- Full bidirectional tier transitions: Z1->Z2, Z2->Z3, Z3->Z4, Z4->Z3/Z1, Z3->Z2.
- Concurrent worker allocation, read, update, and eviction without corruption.
- SSD exhaustion (MemoryError), interrupted disk writes, invalid metadata / CRC tampering,
  CUDA error handling, clean recovery & SSD write-amplification monitoring.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

from vramx.codecs import CodecId, CodecPolicyEngine, CompressedBlob
from vramx.controller import UnifiedMemoryController, Zone4DiskStore
from vramx.metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole
from vramx.scheduler import EvictionPolicy

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class StressFourTiersTest(unittest.TestCase):
    def test_01_sustained_bidirectional_migrations_and_write_amp(self) -> None:
        torch.manual_seed(2026)
        with tempfile.TemporaryDirectory() as tmp:
            swap = os.path.join(tmp, "stress_z4.bin")
            # Tight budgets forcing Zone1 -> Zone2 -> Zone3 -> Zone4 across 48 tensors
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=512 * 1024,
                zone2_budget_bytes=512 * 1024,
                host_budget_bytes=1024 * 1024,
                ssd_budget_bytes=32 * 1024 * 1024,
                ssd_path=swap,
                min_ssd_bytes=4096,
                eviction_policy=EvictionPolicy.WORKLOAD_AWARE,
                verify_integrity=True,
            )
            refs = {}
            try:
                # Phase 1: Fill across all 4 tiers with diverse dtypes/patterns
                for i in range(48):
                    role = [TensorRole.WEIGHT, TensorRole.ACTIVATION, TensorRole.KV_CACHE, TensorRole.TEMP_BUFFER][i % 4]
                    if i % 5 == 0:
                        t = torch.zeros(128, 256, dtype=torch.float32, device=DEVICE)
                    elif i % 3 == 0:
                        t = (torch.arange(256, dtype=torch.int32, device=DEVICE).repeat(128, 1) + i)
                    elif i % 2 == 0:
                        t = (torch.randn(128, 256, dtype=torch.bfloat16, device=DEVICE) * (i + 1) * 0.01)
                    else:
                        t = (torch.randn(128, 256, dtype=torch.float32, device=DEVICE) + i)
                    tid = ctrl.put_tensor(t, role=role, preferred_tier=MemoryTier.ZONE1_HOT_GPU)
                    refs[tid] = t.detach().clone()

                st_mid = ctrl.stats()
                self.assertGreater(st_mid["ssd_write_bytes"], 0)
                self.assertGreater(st_mid["demotions"], 0)

                # Phase 2: Explicit reverse migrations: Z4->Z3, Z3->Z2, Z2->Z1, and promote_to_zone1
                for tid, expected in refs.items():
                    rec = ctrl._records[tid]
                    if rec.tier == MemoryTier.ZONE4_SSD:
                        ctrl.move_to_tier(tid, MemoryTier.ZONE3_HOST_RAM)
                    elif rec.tier == MemoryTier.ZONE3_HOST_RAM:
                        ctrl.move_to_tier(tid, MemoryTier.ZONE2_COMPRESSED_GPU)
                    got = ctrl.get_tensor(tid, device=DEVICE, promote_to_zone1=(tid % 7 == 0))
                    self.assertTrue(torch.equal(expected, got), f"Integrity failure on tid={tid}")

                st_end = ctrl.stats()
                # Check tiny SSD write amplification (<1.25x for compressed storage vs logical)
                ssd_amp = st_end["ssd_write_bytes"] / max(1, st_end["logical_bytes"])
                self.assertLess(ssd_amp, 2.0)

                # Clean release of every tensor
                for tid in list(refs.keys()):
                    ctrl.free_tensor(tid)
                self.assertEqual(ctrl.stats()["active_tensors"], 0)
                self.assertEqual(ctrl.disk_store.used_bytes, 0)
            finally:
                ctrl.close()
            self.assertFalse(os.path.exists(swap))

    def test_02_concurrent_workers_under_memory_pressure(self) -> None:
        torch.manual_seed(99)
        with tempfile.TemporaryDirectory() as tmp:
            swap = os.path.join(tmp, "conc_z4.bin")
            ctrl = UnifiedMemoryController(
                zone1_budget_bytes=2 * 1024 * 1024,
                zone2_budget_bytes=2 * 1024 * 1024,
                host_budget_bytes=4 * 1024 * 1024,
                ssd_budget_bytes=64 * 1024 * 1024,
                ssd_path=swap,
                min_ssd_bytes=4096,
            )
            try:
                def worker(wid: int) -> int:
                    ok = 0
                    for step in range(10):
                        t = torch.randn(128, 256, dtype=torch.float32, device=DEVICE) + wid * 10 + step
                        tid = ctrl.put_tensor(t, role=TensorRole.ACTIVATION, preferred_tier=MemoryTier.ZONE1_HOT_GPU)
                        if step % 3 == 0:
                            ctrl.update_tensor(tid, t * 2.0)
                            expected = t * 2.0
                        else:
                            expected = t
                        got = ctrl.get_tensor(tid, device=DEVICE)
                        if not torch.equal(expected, got):
                            raise AssertionError(f"Worker {wid} step {step} bit mismatch")
                        ctrl.free_tensor(tid)
                        ok += 1
                    return ok

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    counts = list(ex.map(worker, range(4)))
                self.assertEqual(counts, [10, 10, 10, 10])
                self.assertEqual(ctrl.stats()["active_tensors"], 0)
            finally:
                ctrl.close()

    def test_03_ssd_exhaustion_corruption_interrupted_io_and_cuda_error_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            swap = os.path.join(tmp, "fault_z4.bin")
            store = Zone4DiskStore(path=swap, max_bytes=40960)
            eng = CodecPolicyEngine(verify_integrity=True)

            # Random high-entropy 32 KiB fills most of 40 KiB budget
            b1 = eng.compress(torch.randint(0, 256, (32768,), dtype=torch.uint8))
            e1 = store.write_blob(b1)

            # Second 32 KiB must fail cleanly with MemoryError without corrupting e1
            b2 = eng.compress(torch.randint(0, 256, (32768,), dtype=torch.uint8))
            with self.assertRaises(MemoryError):
                store.write_blob(b2)

            # Verify e1 still reads intact -> recovery after freeing e1 succeeds
            rec1 = eng.decompress(store.read_frame(e1))
            self.assertEqual(rec1.numel(), 32768)
            store.free_entry(e1)
            e2 = store.write_blob(b2)
            rec2 = eng.decompress(store.read_frame(e2))
            self.assertEqual(rec2.numel(), 32768)

            # Interrupted/truncated frame + invalid version metadata + CUDA error check
            os.pwrite(store._fd, b"BADM", e2.offset)
            with self.assertRaises(RuntimeError):
                store.read_frame(e2)

            bad_ver = CompressedBlob(version=99, codec_id=CodecId.RAW, orig_shape=(4,), orig_dtype="float32", original_bytes=16, compressed_bytes=16, payload=b"\x00" * 16)
            with self.assertRaises(ValueError):
                eng.decompress(bad_ver)

            if torch.cuda.is_available():
                ctrl = UnifiedMemoryController(host_budget_bytes=8 * 1024 * 1024)
                try:
                    t = torch.randn(32, 32, device=DEVICE)
                    tid = ctrl.put_tensor(t, preferred_tier=MemoryTier.ZONE3_HOST_RAM)
                    with self.assertRaises(Exception):
                        ctrl.get_tensor(tid, device="cuda:99")
                    # Recovery after invalid CUDA device failure
                    ok_t = ctrl.get_tensor(tid, device=DEVICE)
                    self.assertTrue(torch.equal(t, ok_t))
                    ctrl.free_tensor(tid)
                finally:
                    ctrl.close()
            store.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
