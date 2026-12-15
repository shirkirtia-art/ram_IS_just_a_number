"""Unified 4-tier AI-aware GPU/Host/SSD memory controller for VRAMX-AI."""

from __future__ import annotations

import json
import os
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .codecs import CodecId, CodecPolicyEngine, CompressedBlob, analyze_tensor, restore_tensor_stride
from .metadata import (
    MemoryTier,
    PrecisionPolicy,
    TensorMetadata,
    TensorRole,
    default_metadata_for_role,
    is_safe_strided_layout,
)
from .quantization import (
    QuantMetadata,
    QuantizedTensor,
    dequantize_fp8,
    dequantize_int8,
    dequantize_nf4,
    quantize_fp8,
    quantize_int8,
    quantize_nf4,
)
from .scheduler import EvictionPolicy, EvictionScheduler, PrefetchScheduler, TrackedObjectState

_DISK_MAGIC = b"VXZ4"


class PinnedHostPool:
    """Stream-safe reusable pool of page-locked (cudaHostAlloc) host byte slabs."""

    def __init__(self, max_cached_bytes: int = 256 * (1024 ** 2)) -> None:
        self.max_cached_bytes = int(max_cached_bytes)
        self._buckets: Dict[int, List[Tuple[torch.Tensor, Optional[Any]]]] = {}
        self._cached_bytes = 0
        self._lock = threading.Lock()
        self.allocs = 0
        self.reuses = 0

    @staticmethod
    def _bucket_size(nbytes: int) -> int:
        if nbytes <= 4096:
            return 4096
        align = 4096 if nbytes < 262144 else 65536
        return ((nbytes + align - 1) // align) * align

    def acquire(self, nbytes: int, *, wait_on_stream: Optional[Any] = None) -> torch.Tensor:
        sz = self._bucket_size(max(1, int(nbytes)))
        with self._lock:
            lst = self._buckets.get(sz)
            if lst:
                buf, ev = lst.pop()
                self._cached_bytes -= sz
                self.reuses += 1
                if ev is not None and torch.cuda.is_available():
                    if wait_on_stream is not None:
                        wait_on_stream.wait_event(ev)
                    else:
                        ev.synchronize()
                return buf
        self.allocs += 1
        return torch.empty((sz,), dtype=torch.uint8, pin_memory=torch.cuda.is_available())

    def release(self, backing: Optional[torch.Tensor], *, ready_event: Optional[Any] = None) -> None:
        if backing is None:
            return
        sz = int(backing.numel())
        with self._lock:
            if self._cached_bytes + sz > self.max_cached_bytes:
                if ready_event is not None and torch.cuda.is_available():
                    ready_event.synchronize()
                return
            self._buckets.setdefault(sz, []).append((backing, ready_event))
            self._cached_bytes += sz

    def clear(self) -> None:
        with self._lock:
            if torch.cuda.is_available():
                for lst in self._buckets.values():
                    for _, ev in lst:
                        if ev is not None:
                            ev.synchronize()
            self._buckets.clear()
            self._cached_bytes = 0


@dataclass
class _DiskEntry:
    offset: int
    total_len: int
    blob: CompressedBlob


@dataclass
class TensorRecord:
    tensor_id: int
    metadata: TensorMetadata
    tier: MemoryTier
    codec_id: CodecId
    logical_bytes: int
    physical_bytes: int
    shape: Tuple[int, ...]
    dtype_str: str
    device_str: str
    gpu_tensor: Optional[torch.Tensor] = None
    gpu_quant: Optional[QuantizedTensor] = None
    vramx_buf: Optional[Any] = None
    host_blob: Optional[CompressedBlob] = None
    pinned_host: Optional[torch.Tensor] = None
    pinned_backing: Optional[torch.Tensor] = None
    pinned_quant_meta: Optional[QuantMetadata] = None
    pinned_scales: Optional[torch.Tensor] = None
    d2h_event: Optional[Any] = None
    h2d_event: Optional[Any] = None
    disk_entry: Optional[_DiskEntry] = None
    orig_stride: Optional[Tuple[int, ...]] = None


class Zone4DiskStore:
    """Managed Zone 4 SSD swap store with sparse free-extent reuse and CRC32 validation."""

    def __init__(self, path: Optional[str] = None, max_bytes: int = 16 * (1024 ** 3)) -> None:
        if path is None:
            path = f"/tmp/vramx_ai_zone4_{os.getpid()}.bin"
        self.path = path
        self.max_bytes = int(max_bytes)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        self._next_offset = 0
        self._free_extents: List[Tuple[int, int]] = []
        self.used_bytes = 0
        self.peak_used_bytes = 0
        self.write_bytes = 0
        self.read_bytes = 0
        self.write_ops = 0
        self.read_ops = 0
        self.io_errors = 0
        self.corrupt_reads = 0
        self._lock = threading.Lock()

    def write_blob(self, blob: CompressedBlob) -> _DiskEntry:
        meta_dict = {
            "v": blob.version,
            "c": int(blob.codec_id),
            "s": list(blob.orig_shape),
            "os": list(blob.orig_stride) if blob.orig_stride else None,
            "d": blob.orig_dtype,
            "ob": blob.original_bytes,
            "cb": blob.compressed_bytes,
            "sd": blob.scales_dtype,
            "ss": list(blob.scales_shape) if blob.scales_shape else None,
            "qm": blob.quant_meta.to_bytes().decode("utf-8") if blob.quant_meta else None,
            "rt": blob.role_tag,
        }
        hdr_json = json.dumps(meta_dict, separators=(",", ":")).encode("utf-8")
        scales = blob.scales_bytes or b""
        payload = blob.payload
        crc_data = hdr_json + payload + scales
        crc = zlib.crc32(crc_data) & 0xFFFFFFFF
        prefix = struct.pack("<4sIIII", _DISK_MAGIC, len(hdr_json), len(payload), len(scales), crc)
        frame = prefix + hdr_json + payload + scales
        need = len(frame)

        with self._lock:
            off = self._alloc_extent_locked(need)
            if off < 0:
                self.io_errors += 1
                raise MemoryError(f"Zone 4 SSD capacity exhausted ({self.used_bytes}/{self.max_bytes} B)")
            try:
                self._pwrite_all(off, frame)
            except Exception:
                # Roll back tentatatively claimed extent on interrupted write / ENOSPC
                self.io_errors += 1
                if off + need == self._next_offset:
                    self._next_offset = off
                else:
                    self._free_extents.append((off, need))
                raise
            self.used_bytes += need
            self.peak_used_bytes = max(self.peak_used_bytes, self.used_bytes)
            self.write_bytes += need
            self.write_ops += 1
        return _DiskEntry(offset=off, total_len=need, blob=blob)

    def read_frame(self, entry: _DiskEntry) -> CompressedBlob:
        with self._lock:
            try:
                raw = self._pread_all(entry.offset, entry.total_len)
            except Exception:
                self.io_errors += 1
                raise
            self.read_bytes += len(raw)
            self.read_ops += 1

        if len(raw) < 20:
            self.corrupt_reads += 1
            raise RuntimeError("Zone 4 SSD corrupt frame header")
        magic, hdr_len, pay_len, sc_len, expected_crc = struct.unpack("<4sIIII", raw[:20])
        if magic != _DISK_MAGIC:
            self.corrupt_reads += 1
            raise RuntimeError("Zone 4 SSD bad frame magic")
        pos = 20
        hdr_json = raw[pos : pos + hdr_len]
        pos += hdr_len
        payload = raw[pos : pos + pay_len]
        pos += pay_len
        scales = raw[pos : pos + sc_len]
        actual_crc = zlib.crc32(hdr_json + payload + scales) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            self.corrupt_reads += 1
            raise RuntimeError(f"Zone 4 SSD CRC mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}")

        d = json.loads(hdr_json.decode("utf-8"))
        q_meta = QuantMetadata.from_bytes(d["qm"].encode("utf-8")) if d["qm"] else None
        return CompressedBlob(
            version=int(d["v"]),
            codec_id=CodecId(int(d["c"])),
            orig_shape=tuple(int(x) for x in d["s"]),
            orig_dtype=str(d["d"]),
            original_bytes=int(d["ob"]),
            compressed_bytes=int(d["cb"]),
            payload=payload,
            scales_bytes=scales if sc_len > 0 else None,
            scales_dtype=d["sd"],
            scales_shape=tuple(int(x) for x in d["ss"]) if d["ss"] else None,
            quant_meta=q_meta,
            checksum_crc32=None,
            role_tag=str(d["rt"]),
            orig_stride=tuple(int(x) for x in d["os"]) if d.get("os") else None,
        )

    def free_entry(self, entry: _DiskEntry) -> None:
        with self._lock:
            self._free_extents.append((entry.offset, entry.total_len))
            self.used_bytes = max(0, self.used_bytes - entry.total_len)
            if self.used_bytes == 0:
                self._next_offset = 0
                self._free_extents.clear()

    def _alloc_extent_locked(self, need: int) -> int:
        for i, (off, sz) in enumerate(self._free_extents):
            if sz >= need:
                self._free_extents.pop(i)
                if sz > need:
                    self._free_extents.append((off + need, sz - need))
                return off
        if self._next_offset + need > self.max_bytes:
            return -1
        off = self._next_offset
        self._next_offset += need
        return off

    def _pwrite_all(self, offset: int, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.pwrite(self._fd, view[sent:], offset + sent)
            if n <= 0:
                raise OSError("Short pwrite on Zone 4 SSD")
            sent += n

    def _pread_all(self, offset: int, length: int) -> bytes:
        chunks = []
        done = 0
        while done < length:
            b = os.pread(self._fd, length - done, offset + done)
            if not b:
                raise OSError("Unexpected EOF reading Zone 4 SSD")
            chunks.append(b)
            done += len(b)
        return b"".join(chunks)

    def close(self) -> None:
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1
        if getattr(self, "path", "") and os.path.exists(self.path):
            try:
                os.unlink(self.path)
            except OSError:
                pass


class UnifiedMemoryController:
    """Central 4-tier AI memory controller tracking pressure, tiers, codecs, eviction & prefetch."""

    def __init__(
        self,
        *,
        zone1_budget_bytes: int = 1024 * (1024 ** 2),
        zone2_budget_bytes: int = 1536 * (1024 ** 2),
        host_budget_bytes: int = 4096 * (1024 ** 2),
        ssd_budget_bytes: int = 16 * (1024 ** 3),
        ssd_path: Optional[str] = None,
        min_ssd_bytes: int = 16384,
        eviction_policy: EvictionPolicy = EvictionPolicy.WORKLOAD_AWARE,
        verify_integrity: bool = True,
        zstd_level: int = 3,
        vramx_runtime: Optional[Any] = None,
        device_id: int = 0,
    ) -> None:
        self.zone_budgets: Dict[MemoryTier, int] = {
            MemoryTier.ZONE1_HOT_GPU: int(zone1_budget_bytes),
            MemoryTier.ZONE2_COMPRESSED_GPU: int(zone2_budget_bytes),
            MemoryTier.ZONE3_HOST_RAM: int(host_budget_bytes),
            MemoryTier.ZONE4_SSD: int(ssd_budget_bytes),
        }
        self.zone_used: Dict[MemoryTier, int] = {t: 0 for t in MemoryTier}
        self.min_ssd_bytes = int(min_ssd_bytes)
        self.device_id = int(device_id)
        self.vramx_runtime = vramx_runtime

        self.codec_engine = CodecPolicyEngine(
            verify_integrity=verify_integrity, zstd_level=zstd_level
        )
        self.scheduler = EvictionScheduler(policy=eviction_policy)
        self.prefetch_scheduler = PrefetchScheduler(window=2)
        self.disk_store = Zone4DiskStore(path=ssd_path, max_bytes=ssd_budget_bytes)

        self._records: Dict[int, TensorRecord] = {}
        self._next_id = 1
        self._lock = threading.Lock()
        self._prefetch_streams: Dict[int, Any] = {}
        self._d2h_streams: Dict[int, Any] = {}
        self._prefetch_stream: Optional[torch.cuda.Stream] = (
            self._get_prefetch_stream(f"cuda:{self.device_id}") if torch.cuda.is_available() else None
        )
        self._d2h_stream: Optional[torch.cuda.Stream] = (
            self._get_d2h_stream(f"cuda:{self.device_id}") if torch.cuda.is_available() else None
        )
        self.pinned_pool = PinnedHostPool(max_cached_bytes=min(host_budget_bytes, 512 * (1024 ** 2)))
        self._prefetched_ready: Dict[int, torch.Tensor] = {}

        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.promotions = 0
        self.demotions = 0
        self.migration_failures = 0
        self.rollbacks = 0

    @staticmethod
    def _parse_device_index(dev_str: str, fallback: int = 0) -> Optional[int]:
        if not dev_str or dev_str == "cpu" or "cuda" not in dev_str:
            return None
        if ":" in dev_str:
            try:
                return int(dev_str.split(":", 1)[1])
            except ValueError:
                return fallback
        return fallback

    def _get_prefetch_stream(self, dev_str: str) -> Optional[torch.cuda.Stream]:
        if not torch.cuda.is_available():
            return None
        idx = self._parse_device_index(dev_str, self.device_id)
        if idx is None or idx >= torch.cuda.device_count():
            return None
        st = self._prefetch_streams.get(idx)
        if st is None:
            st = torch.cuda.Stream(device=idx)
            self._prefetch_streams[idx] = st
        return st

    def _get_d2h_stream(self, dev_str: str) -> Optional[torch.cuda.Stream]:
        if not torch.cuda.is_available():
            return None
        idx = self._parse_device_index(dev_str, self.device_id)
        if idx is None or idx >= torch.cuda.device_count():
            return None
        st = self._d2h_streams.get(idx)
        if st is None:
            st = torch.cuda.Stream(device=idx)
            self._d2h_streams[idx] = st
        return st

    def pressure(self, tier: MemoryTier) -> float:
        budget = max(1, self.zone_budgets[tier])
        return float(self.zone_used[tier]) / float(budget)

    def put_tensor(
        self,
        tensor: torch.Tensor,
        *,
        metadata: Optional[TensorMetadata] = None,
        preferred_tier: MemoryTier = MemoryTier.ZONE1_HOT_GPU,
        role: TensorRole = TensorRole.GENERIC,
        allow_lossy: bool = False,
        pin: bool = False,
    ) -> int:
        dt_str = str(tensor.dtype).replace("torch.", "")
        shape = tuple(int(s) for s in tensor.shape)
        raw_stride = tuple(int(s) for s in tensor.stride())
        orig_stride = (
            raw_stride
            if (not tensor.is_contiguous() and is_safe_strided_layout(shape, raw_stride))
            else None
        )
        if metadata is None:
            metadata = default_metadata_for_role(
                role, shape=shape, dtype_str=dt_str, allow_lossy=allow_lossy
            )
        if metadata.orig_stride is None and orig_stride is not None:
            metadata.orig_stride = orig_stride
        logical_bytes = int(tensor.numel() * tensor.element_size())

        tid = self._next_id
        self._next_id += 1

        target_tier = self._choose_initial_tier(preferred_tier, logical_bytes)
        rec = self._store_in_tier(tid, tensor, metadata, target_tier)

        self._records[tid] = rec
        self.zone_used[rec.tier] += rec.physical_bytes
        st = TrackedObjectState(
            obj_id=tid,
            role=metadata.role,
            tier=rec.tier,
            logical_bytes=logical_bytes,
            physical_bytes=rec.physical_bytes,
            compression_ratio=float(logical_bytes) / max(1.0, float(rec.physical_bytes)),
            layer_idx=metadata.layer_idx,
            pinned=1 if pin else 0,
        )
        self.scheduler.register(st)
        self._enforce_tier_budget(rec.tier, exclude_id=tid)
        return tid

    def get_tensor(
        self,
        tensor_id: int,
        *,
        device: Optional[str] = None,
        promote_to_zone1: bool = False,
    ) -> torch.Tensor:
        rec = self._records[tensor_id]
        target_dev = device or rec.device_str
        self.scheduler.record_access(tensor_id)
        preds = self.prefetch_scheduler.observe_access(tensor_id)

        if tensor_id in self._prefetched_ready:
            out = self._prefetched_ready.pop(tensor_id)
            if self._prefetch_stream is not None and out.is_cuda:
                st = self._get_prefetch_stream(str(out.device)) or self._prefetch_stream
                cur_st = torch.cuda.current_stream(out.device)
                cur_st.wait_stream(st)
                out.record_stream(cur_st)
            if target_dev and str(out.device) != target_dev:
                out = out.to(target_dev)
            if promote_to_zone1 and rec.tier != MemoryTier.ZONE1_HOT_GPU:
                self._promote_record_to_zone1(rec, out)
            self._schedule_prefetch_list(preds)
            return out

        out = self._materialize_record(rec, target_dev)
        if promote_to_zone1 and rec.tier != MemoryTier.ZONE1_HOT_GPU and out.is_cuda:
            self._promote_record_to_zone1(rec, out)

        self._schedule_prefetch_list(preds)
        return out

    def move_to_tier(self, tensor_id: int, target_tier: MemoryTier) -> TensorRecord:
        rec = self._records[tensor_id]
        if rec.tier == target_tier:
            return rec
        src_tier = rec.tier
        # Avoid unnecessary GPU roundtrip when demoting Zone 3 -> Zone 4 SSD
        if src_tier == MemoryTier.ZONE3_HOST_RAM and target_tier == MemoryTier.ZONE4_SSD:
            if rec.pinned_host is not None and rec.pinned_quant_meta is None:
                if rec.d2h_event is not None and torch.cuda.is_available():
                    rec.d2h_event.synchronize()
                tensor = rec.pinned_host.clone()
            elif rec.host_blob is not None:
                tensor = self.codec_engine.decompress(rec.host_blob, device="cpu")
            else:
                tensor = self._materialize_record(rec, rec.device_str)
        else:
            tensor = self._materialize_record(rec, rec.device_str)
        # Transactional tier transition: stage destination BEFORE releasing source payload
        try:
            new_rec = self._store_in_tier(tensor_id, tensor, rec.metadata, target_tier)
        except Exception:
            self.migration_failures += 1
            self.rollbacks += 1
            raise
        self._release_storage_payload(rec)
        self.zone_used[src_tier] = max(0, self.zone_used[src_tier] - rec.physical_bytes)

        self._records[tensor_id] = new_rec
        self.zone_used[new_rec.tier] += new_rec.physical_bytes
        self.scheduler.update_tier(tensor_id, new_rec.tier, new_rec.physical_bytes)
        if list(MemoryTier).index(new_rec.tier) > list(MemoryTier).index(src_tier):
            self.demotions += 1
        else:
            self.promotions += 1
        self._enforce_tier_budget(new_rec.tier, exclude_id=tensor_id)
        return new_rec

    def update_tensor(
        self,
        tensor_id: int,
        tensor: torch.Tensor,
        *,
        assume_nonzero: bool = True,
        compute_event: Optional[Any] = None,
    ) -> TensorRecord:
        """In-place update re-using existing slot ID and pinned host backing with zero reallocation."""
        rec = self._records[tensor_id]
        if assume_nonzero:
            rec.metadata.assume_nonzero = True
        self._prefetched_ready.pop(tensor_id, None)

        nbytes = int(tensor.numel() * tensor.element_size())
        if (
            rec.tier == MemoryTier.ZONE3_HOST_RAM
            and rec.pinned_host is not None
            and rec.pinned_quant_meta is None
            and rec.codec_id == CodecId.RAW
            and nbytes == rec.logical_bytes
            and self.pressure(MemoryTier.ZONE3_HOST_RAM) < self.codec_engine.cost_model.host_pressure_high
        ):
            src = tensor.detach().contiguous()
            if src.is_cuda and self._d2h_stream is not None:
                caller_st = torch.cuda.current_stream(src.device)
                src.record_stream(self._d2h_stream)
                with torch.cuda.stream(self._d2h_stream):
                    if rec.h2d_event is not None:
                        self._d2h_stream.wait_event(rec.h2d_event)
                    if compute_event is not None:
                        self._d2h_stream.wait_event(compute_event)
                    else:
                        self._d2h_stream.wait_stream(caller_st)
                    rec.pinned_host.copy_(src, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self._d2h_stream)
                    rec.d2h_event = ev
                    rec.h2d_event = None
                self.d2h_bytes += nbytes
                self.codec_engine.telemetry.record_pinned_raw(nbytes, cost_bypass=True)
            else:
                if rec.h2d_event is not None and torch.cuda.is_available():
                    rec.h2d_event.synchronize()
                rec.pinned_host.copy_(src.cpu(), non_blocking=False)
                rec.d2h_event = None
                rec.h2d_event = None
            self.scheduler.record_access(tensor_id)
            return rec

        src_tier = rec.tier
        old_phys = rec.physical_bytes
        try:
            new_rec = self._store_in_tier(tensor_id, tensor, rec.metadata, src_tier, compute_event=compute_event)
        except Exception:
            self.migration_failures += 1
            self.rollbacks += 1
            raise
        self._release_storage_payload(rec)
        self.zone_used[src_tier] = max(0, self.zone_used[src_tier] - old_phys)
        self._records[tensor_id] = new_rec
        self.zone_used[new_rec.tier] += new_rec.physical_bytes
        self.scheduler.update_tier(tensor_id, new_rec.tier, new_rec.physical_bytes)
        self._enforce_tier_budget(new_rec.tier, exclude_id=tensor_id)
        return new_rec

    def free_tensor(self, tensor_id: int) -> None:
        rec = self._records.pop(tensor_id, None)
        if rec is None:
            return
        self._prefetched_ready.pop(tensor_id, None)
        self.zone_used[rec.tier] = max(0, self.zone_used[rec.tier] - rec.physical_bytes)
        self._release_storage_payload(rec)
        self.scheduler.remove(tensor_id)

    def pin(self, tensor_id: int) -> None:
        st = self.scheduler._states.get(tensor_id)
        if st is not None:
            st.pinned += 1

    def unpin(self, tensor_id: int) -> None:
        st = self.scheduler._states.get(tensor_id)
        if st is not None and st.pinned > 0:
            st.pinned -= 1

    def prefetch(self, tensor_id: int) -> None:
        rec = self._records.get(tensor_id)
        if rec is None or rec.tier in (MemoryTier.ZONE1_HOT_GPU, MemoryTier.ZONE2_COMPRESSED_GPU):
            return
        if tensor_id in self._prefetched_ready:
            return
        self.prefetch_scheduler.mark_prefetched(tensor_id)
        pf_stream = self._get_prefetch_stream(rec.device_str)
        if pf_stream is not None and "cuda" in rec.device_str:
            with torch.cuda.stream(pf_stream):
                t = self._materialize_record(rec, rec.device_str)
            self._prefetched_ready[tensor_id] = t
        else:
            self._prefetched_ready[tensor_id] = self._materialize_record(rec, rec.device_str)

    def _schedule_prefetch_list(self, preds: List[int]) -> None:
        for pid in preds:
            rec = self._records.get(pid)
            if rec is not None and rec.tier in (MemoryTier.ZONE3_HOST_RAM, MemoryTier.ZONE4_SSD):
                self.prefetch(pid)

    def _choose_initial_tier(self, preferred: MemoryTier, logical_bytes: int) -> MemoryTier:
        if preferred == MemoryTier.ZONE1_HOT_GPU and (
            self.zone_used[MemoryTier.ZONE1_HOT_GPU] + logical_bytes <= self.zone_budgets[MemoryTier.ZONE1_HOT_GPU]
        ):
            return MemoryTier.ZONE1_HOT_GPU
        return preferred

    def _enforce_tier_budget(self, tier: MemoryTier, *, exclude_id: Optional[int] = None) -> None:
        next_tier_map = {
            MemoryTier.ZONE1_HOT_GPU: MemoryTier.ZONE2_COMPRESSED_GPU,
            MemoryTier.ZONE2_COMPRESSED_GPU: MemoryTier.ZONE3_HOST_RAM,
            MemoryTier.ZONE3_HOST_RAM: MemoryTier.ZONE4_SSD,
        }
        nxt = next_tier_map.get(tier)
        if nxt is None:
            return
        over = self.zone_used[tier] - self.zone_budgets[tier]
        if over <= 0:
            return
        victims = self.scheduler.select_victims(
            tier, over, exclude_ids=[exclude_id] if exclude_id is not None else None
        )
        for vid in victims:
            if nxt == MemoryTier.ZONE4_SSD:
                rec = self._records.get(vid)
                if rec is not None and rec.logical_bytes < self.min_ssd_bytes:
                    continue
            self.move_to_tier(vid, nxt)

    def _promote_record_to_zone1(self, rec: TensorRecord, gpu_tensor: torch.Tensor) -> None:
        if not gpu_tensor.is_cuda:
            return
        self._release_storage_payload(rec)
        self.zone_used[rec.tier] = max(0, self.zone_used[rec.tier] - rec.physical_bytes)
        rec.tier = MemoryTier.ZONE1_HOT_GPU
        rec.codec_id = CodecId.RAW
        rec.gpu_tensor = gpu_tensor
        rec.physical_bytes = rec.logical_bytes
        self.zone_used[MemoryTier.ZONE1_HOT_GPU] += rec.physical_bytes
        self.scheduler.update_tier(rec.tensor_id, MemoryTier.ZONE1_HOT_GPU, rec.physical_bytes)
        self.promotions += 1
        self._enforce_tier_budget(MemoryTier.ZONE1_HOT_GPU, exclude_id=rec.tensor_id)

    def _store_in_tier(
        self,
        tensor_id: int,
        tensor: torch.Tensor,
        metadata: TensorMetadata,
        tier: MemoryTier,
        compute_event: Optional[Any] = None,
    ) -> TensorRecord:
        dt_str = str(tensor.dtype).replace("torch.", "")
        shape = tuple(int(s) for s in tensor.shape)
        raw_stride = tuple(int(s) for s in tensor.stride())
        orig_stride = (
            raw_stride
            if (not tensor.is_contiguous() and is_safe_strided_layout(shape, raw_stride))
            else metadata.orig_stride
        )
        logical_bytes = int(tensor.numel() * tensor.element_size())
        dev_str = str(tensor.device)

        if tier == MemoryTier.ZONE1_HOT_GPU:
            t_gpu = tensor.detach()
            if not t_gpu.is_cuda and torch.cuda.is_available():
                t_gpu = t_gpu.to(f"cuda:{self.device_id}")
                self.h2d_bytes += logical_bytes
            return TensorRecord(
                tensor_id=tensor_id,
                metadata=metadata,
                tier=MemoryTier.ZONE1_HOT_GPU,
                codec_id=CodecId.RAW,
                logical_bytes=logical_bytes,
                physical_bytes=logical_bytes,
                shape=shape,
                dtype_str=dt_str,
                device_str=str(t_gpu.device),
                gpu_tensor=t_gpu,
                orig_stride=orig_stride,
            )

        if tier == MemoryTier.ZONE2_COMPRESSED_GPU:
            # On-device quantization eliminates GPU->CPU->GPU roundtrips completely
            if metadata.allows_lossy:
                t_dev = tensor.detach()
                if not t_dev.is_cuda and torch.cuda.is_available():
                    t_dev = t_dev.to(f"cuda:{self.device_id}")
                pol = metadata.precision_policy
                t0 = time.perf_counter()
                gs = metadata.quant_group_size if pol != PrecisionPolicy.INT8_SYMMETRIC else 0
                if pol == PrecisionPolicy.NF4_GROUPED and (metadata.is_model_weight or logical_bytes >= 65536):
                    qt = quantize_nf4(t_dev, group_size=max(2, metadata.quant_group_size))
                    cid = CodecId.NF4_QUANT
                elif pol == PrecisionPolicy.FP8_E4M3:
                    qt = quantize_fp8(t_dev, group_size=0)
                    cid = CodecId.FP8_QUANT
                elif pol in (PrecisionPolicy.INT8_SYMMETRIC, PrecisionPolicy.INT8_PER_BLOCK) or (
                    pol == PrecisionPolicy.AUTO_ADAPTIVE and metadata.is_optimizer_state
                ):
                    qt = quantize_int8(t_dev, group_size=gs)
                    cid = CodecId.INT8_QUANT
                else:
                    qt = quantize_fp8(t_dev, group_size=0)
                    cid = CodecId.FP8_QUANT
                comp_b = qt.compressed_bytes
                if comp_b < logical_bytes:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.codec_engine.telemetry.record_gpu_quant(cid, logical_bytes, comp_b, dt_ms)
                    return TensorRecord(
                        tensor_id=tensor_id,
                        metadata=metadata,
                        tier=MemoryTier.ZONE2_COMPRESSED_GPU,
                        codec_id=cid,
                        logical_bytes=logical_bytes,
                        physical_bytes=comp_b,
                        shape=shape,
                        dtype_str=dt_str,
                        device_str=str(t_dev.device),
                        gpu_quant=qt,
                    )

            # Prefer libvramx GPU hardware BDI for lossless buffers when Runtime is provided
            if metadata.lossless_required and self.vramx_runtime is not None and logical_bytes >= 4096:
                from . import allocate

                vb = allocate(self.vramx_runtime, shape, dtype=tensor.dtype, hint="auto")
                vb.upload(tensor)
                return TensorRecord(
                    tensor_id=tensor_id,
                    metadata=metadata,
                    tier=MemoryTier.ZONE2_COMPRESSED_GPU,
                    codec_id=CodecId.BDI,
                    logical_bytes=logical_bytes,
                    physical_bytes=logical_bytes,  # Upper bound; hardware Z2 ratio tracked in Runtime.stats()
                    shape=shape,
                    dtype_str=dt_str,
                    device_str=dev_str,
                    vramx_buf=vb,
                    orig_stride=orig_stride,
                )

            t_gpu = tensor.detach()
            if not t_gpu.is_cuda and torch.cuda.is_available():
                t_gpu = t_gpu.to(f"cuda:{self.device_id}")
            if not metadata.assume_nonzero and logical_bytes >= self.codec_engine.min_compress_bytes and bool((t_gpu == 0).all().item()):
                self.codec_engine.telemetry.record_gpu_quant(CodecId.ZERO_PAGE, logical_bytes, 0, 0.0)
                return TensorRecord(
                    tensor_id=tensor_id,
                    metadata=metadata,
                    tier=MemoryTier.ZONE2_COMPRESSED_GPU,
                    codec_id=CodecId.ZERO_PAGE,
                    logical_bytes=logical_bytes,
                    physical_bytes=0,
                    shape=shape,
                    dtype_str=dt_str,
                    device_str=str(t_gpu.device),
                )
            return TensorRecord(
                tensor_id=tensor_id,
                metadata=metadata,
                tier=MemoryTier.ZONE2_COMPRESSED_GPU,
                codec_id=CodecId.RAW,
                logical_bytes=logical_bytes,
                physical_bytes=logical_bytes,
                shape=shape,
                dtype_str=dt_str,
                device_str=str(t_gpu.device),
                gpu_tensor=t_gpu,
                orig_stride=orig_stride,
            )

        if tier == MemoryTier.ZONE3_HOST_RAM:
            t_p = self.pressure(MemoryTier.ZONE3_HOST_RAM)
            chosen_codec, _ = self.codec_engine.choose_codec(tensor, metadata, MemoryTier.ZONE3_HOST_RAM, tier_pressure=t_p)
            if chosen_codec == CodecId.RAW and logical_bytes > 0:
                t0 = time.perf_counter()
                d2h_stream = self._get_d2h_stream(dev_str)
                backing = self.pinned_pool.acquire(logical_bytes, wait_on_stream=d2h_stream)
                host_view = backing[:logical_bytes].view(tensor.dtype).view(shape)
                src = tensor.detach().contiguous()
                ev = None
                if src.is_cuda and d2h_stream is not None:
                    caller_st = torch.cuda.current_stream(src.device)
                    src.record_stream(d2h_stream)
                    with torch.cuda.stream(d2h_stream):
                        if compute_event is not None:
                            d2h_stream.wait_event(compute_event)
                        else:
                            d2h_stream.wait_stream(caller_st)
                        host_view.copy_(src, non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record(d2h_stream)
                    self.d2h_bytes += logical_bytes
                else:
                    host_view.copy_(src.cpu() if src.is_cuda else src, non_blocking=False)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.codec_engine.telemetry.record_pinned_raw(logical_bytes, dt_ms=dt_ms, cost_bypass=True)
                return TensorRecord(
                    tensor_id=tensor_id,
                    metadata=metadata,
                    tier=MemoryTier.ZONE3_HOST_RAM,
                    codec_id=CodecId.RAW,
                    logical_bytes=logical_bytes,
                    physical_bytes=logical_bytes,
                    shape=shape,
                    dtype_str=dt_str,
                    device_str=dev_str,
                    pinned_host=host_view,
                    pinned_backing=backing,
                    d2h_event=ev,
                    orig_stride=orig_stride,
                )

            # Fast pinned host storage for quantized FP8/INT8 tensors (both qdata & scales live in pinned backing)
            if chosen_codec in (CodecId.FP8_QUANT, CodecId.INT8_QUANT) and tensor.is_cuda:
                t0 = time.perf_counter()
                src_dev = tensor.detach()
                gs = metadata.quant_group_size if metadata.precision_policy != PrecisionPolicy.INT8_SYMMETRIC else 0
                qt = (
                    quantize_int8(src_dev, group_size=gs)
                    if chosen_codec == CodecId.INT8_QUANT
                    else quantize_fp8(src_dev, group_size=0)
                )
                comp_b = qt.compressed_bytes
                if comp_b < logical_bytes:
                    qbytes = int(qt.qdata.numel() * qt.qdata.element_size())
                    s_off = ((qbytes + 7) // 8) * 8
                    sbytes = int(qt.scales.numel() * qt.scales.element_size())
                    backing = self.pinned_pool.acquire(s_off + sbytes, wait_on_stream=self._d2h_stream)
                    q_host = backing[:qbytes].view(qt.qdata.dtype).view(qt.qdata.shape)
                    s_host = backing[s_off : s_off + sbytes].view(qt.scales.dtype).view(qt.scales.shape)
                    ev = None
                    if self._d2h_stream is not None:
                        caller_st = torch.cuda.current_stream(src_dev.device)
                        qt.qdata.record_stream(self._d2h_stream)
                        qt.scales.record_stream(self._d2h_stream)
                        with torch.cuda.stream(self._d2h_stream):
                            self._d2h_stream.wait_stream(caller_st)
                            q_host.copy_(qt.qdata, non_blocking=True)
                            s_host.copy_(qt.scales, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(self._d2h_stream)
                    else:
                        q_host.copy_(qt.qdata.cpu())
                        s_host.copy_(qt.scales.cpu())
                    self.d2h_bytes += comp_b
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    self.codec_engine.telemetry.record_gpu_quant(chosen_codec, logical_bytes, comp_b, dt_ms)
                    return TensorRecord(
                        tensor_id=tensor_id,
                        metadata=metadata,
                        tier=MemoryTier.ZONE3_HOST_RAM,
                        codec_id=chosen_codec,
                        logical_bytes=logical_bytes,
                        physical_bytes=comp_b,
                        shape=shape,
                        dtype_str=dt_str,
                        device_str=dev_str,
                        pinned_host=q_host,
                        pinned_backing=backing,
                        pinned_quant_meta=qt.meta,
                        pinned_scales=s_host,
                        d2h_event=ev,
                    )

            if tensor.is_cuda:
                self.d2h_bytes += logical_bytes
            blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE3_HOST_RAM, force_codec=chosen_codec, tier_pressure=t_p)
            return TensorRecord(
                tensor_id=tensor_id,
                metadata=metadata,
                tier=MemoryTier.ZONE3_HOST_RAM,
                codec_id=blob.codec_id,
                logical_bytes=logical_bytes,
                physical_bytes=blob.compressed_bytes,
                shape=shape,
                dtype_str=dt_str,
                device_str=dev_str,
                host_blob=blob,
            )

        if tensor.is_cuda:
            self.d2h_bytes += logical_bytes

        # Zone 4 SSD: respect min_ssd_bytes to avoid write amplification on tiny blobs
        if logical_bytes < self.min_ssd_bytes:
            blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE3_HOST_RAM, tier_pressure=self.pressure(MemoryTier.ZONE3_HOST_RAM))
            return TensorRecord(
                tensor_id=tensor_id,
                metadata=metadata,
                tier=MemoryTier.ZONE3_HOST_RAM,
                codec_id=blob.codec_id,
                logical_bytes=logical_bytes,
                physical_bytes=blob.compressed_bytes,
                shape=shape,
                dtype_str=dt_str,
                device_str=dev_str,
                host_blob=blob,
            )

        blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE4_SSD, tier_pressure=self.pressure(MemoryTier.ZONE4_SSD))
        entry = self.disk_store.write_blob(blob)
        return TensorRecord(
            tensor_id=tensor_id,
            metadata=metadata,
            tier=MemoryTier.ZONE4_SSD,
            codec_id=blob.codec_id,
            logical_bytes=logical_bytes,
            physical_bytes=entry.total_len,
            shape=shape,
            dtype_str=dt_str,
            device_str=dev_str,
            disk_entry=entry,
        )

    def _quant_tensor_from_blob(self, blob: CompressedBlob, *, device: str) -> QuantizedTensor:
        from .codecs import _raw_bytes_to_tensor

        assert blob.quant_meta is not None and blob.scales_bytes is not None
        assert blob.scales_dtype is not None and blob.scales_shape is not None
        q_dt = "int8" if blob.codec_id == CodecId.INT8_QUANT else "uint8"
        qdata = _raw_bytes_to_tensor(blob.payload, q_dt, (len(blob.payload),), device=device)
        scales = _raw_bytes_to_tensor(blob.scales_bytes, blob.scales_dtype, blob.scales_shape, device=device)
        return QuantizedTensor(qdata=qdata, scales=scales, meta=blob.quant_meta)

    def _materialize_record(self, rec: TensorRecord, target_device: str) -> torch.Tensor:
        if rec.tier == MemoryTier.ZONE1_HOT_GPU and rec.gpu_tensor is not None:
            return rec.gpu_tensor if str(rec.gpu_tensor.device) == target_device else rec.gpu_tensor.to(target_device)

        if rec.tier == MemoryTier.ZONE2_COMPRESSED_GPU:
            if rec.vramx_buf is not None:
                return restore_tensor_stride(rec.vramx_buf.download(device=target_device), rec.orig_stride)
            if rec.gpu_quant is not None:
                if rec.codec_id == CodecId.INT8_QUANT:
                    out = dequantize_int8(rec.gpu_quant)
                elif rec.codec_id == CodecId.FP8_QUANT:
                    out = dequantize_fp8(rec.gpu_quant)
                else:
                    out = dequantize_nf4(rec.gpu_quant)
                out = out if str(out.device) == target_device else out.to(target_device)
                return restore_tensor_stride(out, rec.orig_stride)
            if rec.codec_id == CodecId.ZERO_PAGE:
                from .codecs import _STR_TO_TORCH_DTYPE

                out = torch.zeros(rec.shape, dtype=_STR_TO_TORCH_DTYPE[rec.dtype_str], device=target_device)
                return restore_tensor_stride(out, rec.orig_stride)
            assert rec.gpu_tensor is not None
            return rec.gpu_tensor if str(rec.gpu_tensor.device) == target_device else rec.gpu_tensor.to(target_device)

        if rec.tier == MemoryTier.ZONE3_HOST_RAM:
            if rec.pinned_quant_meta is not None and rec.pinned_host is not None and rec.pinned_scales is not None:
                t0 = time.perf_counter()
                if "cuda" in target_device and torch.cuda.is_available():
                    st = torch.cuda.current_stream(target_device)
                    if rec.d2h_event is not None:
                        st.wait_event(rec.d2h_event)
                    qd = torch.empty(rec.pinned_host.shape, dtype=rec.pinned_host.dtype, device=target_device)
                    sc = torch.empty(rec.pinned_scales.shape, dtype=rec.pinned_scales.dtype, device=target_device)
                    qd.copy_(rec.pinned_host, non_blocking=True)
                    sc.copy_(rec.pinned_scales, non_blocking=True)
                    qt = QuantizedTensor(qdata=qd, scales=sc, meta=rec.pinned_quant_meta)
                    out = dequantize_int8(qt) if rec.codec_id == CodecId.INT8_QUANT else dequantize_fp8(qt)
                    h2d_ev = torch.cuda.Event()
                    h2d_ev.record(st)
                    rec.h2d_event = h2d_ev
                    self.h2d_bytes += rec.physical_bytes
                else:
                    if rec.d2h_event is not None and torch.cuda.is_available():
                        rec.d2h_event.synchronize()
                    qt = QuantizedTensor(qdata=rec.pinned_host.clone(), scales=rec.pinned_scales.clone(), meta=rec.pinned_quant_meta)
                    out = dequantize_int8(qt) if rec.codec_id == CodecId.INT8_QUANT else dequantize_fp8(qt)
                self.codec_engine.telemetry.decompress_calls += 1
                self.codec_engine.telemetry.decompress_ms += (time.perf_counter() - t0) * 1000.0
                return out
            if rec.pinned_host is not None:
                t0 = time.perf_counter()
                if "cuda" in target_device and torch.cuda.is_available():
                    st = torch.cuda.current_stream(target_device)
                    if rec.d2h_event is not None:
                        st.wait_event(rec.d2h_event)
                    out = torch.empty(rec.shape, dtype=rec.pinned_host.dtype, device=target_device)
                    out.copy_(rec.pinned_host, non_blocking=True)
                    if rec.orig_stride is not None:
                        out = restore_tensor_stride(out, rec.orig_stride)
                    h2d_ev = torch.cuda.Event()
                    h2d_ev.record(st)
                    rec.h2d_event = h2d_ev
                    self.h2d_bytes += rec.logical_bytes
                else:
                    if rec.d2h_event is not None and torch.cuda.is_available():
                        rec.d2h_event.synchronize()
                    out = restore_tensor_stride(rec.pinned_host.clone(), rec.orig_stride)
                self.codec_engine.telemetry.decompress_calls += 1
                self.codec_engine.telemetry.decompress_ms += (time.perf_counter() - t0) * 1000.0
                return out
        if rec.tier == MemoryTier.ZONE3_HOST_RAM and rec.host_blob is not None:
            blob = rec.host_blob
            out = self.codec_engine.decompress(blob, device=target_device)
            if "cuda" in target_device:
                if blob.codec_id == CodecId.ZERO_PAGE:
                    pass
                elif blob.codec_id in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT):
                    self.h2d_bytes += rec.physical_bytes
                else:
                    self.h2d_bytes += blob.original_bytes
            return out

        if rec.tier == MemoryTier.ZONE4_SSD and rec.disk_entry is not None:
            blob = self.disk_store.read_frame(rec.disk_entry)
            out = self.codec_engine.decompress(blob, device=target_device)
            if "cuda" in target_device:
                if blob.codec_id == CodecId.ZERO_PAGE:
                    pass
                elif blob.codec_id in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT):
                    self.h2d_bytes += blob.compressed_bytes
                else:
                    self.h2d_bytes += blob.original_bytes
            return out

        raise RuntimeError(f"Corrupt TensorRecord state for tensor_id={rec.tensor_id} in tier={rec.tier}")

    def _release_storage_payload(self, rec: TensorRecord) -> None:
        rec.gpu_tensor = None
        rec.gpu_quant = None
        if rec.vramx_buf is not None:
            rec.vramx_buf.free()
            rec.vramx_buf = None
        rec.host_blob = None
        if rec.pinned_backing is not None:
            ready = rec.h2d_event or rec.d2h_event
            self.pinned_pool.release(rec.pinned_backing, ready_event=ready)
            rec.pinned_backing = None
            rec.pinned_host = None
            rec.pinned_quant_meta = None
            rec.pinned_scales = None
            rec.d2h_event = None
            rec.h2d_event = None
        if rec.disk_entry is not None:
            self.disk_store.free_entry(rec.disk_entry)
            rec.disk_entry = None

    def stats(self) -> Dict[str, Any]:
        total_logical = sum(r.logical_bytes for r in self._records.values())
        total_physical = sum(r.physical_bytes for r in self._records.values())
        role_bytes: Dict[str, int] = {}
        for r in self._records.values():
            k = r.metadata.role.value
            role_bytes[k] = role_bytes.get(k, 0) + r.logical_bytes

        return {
            "active_tensors": len(self._records),
            "logical_bytes": total_logical,
            "physical_bytes": total_physical,
            "overall_ratio": float(total_logical) / max(1.0, float(total_physical)),
            "zone_used_bytes": {t.value: int(self.zone_used[t]) for t in MemoryTier},
            "zone_pressure": {t.value: round(self.pressure(t), 4) for t in MemoryTier},
            "pinned_pool_cached_bytes": int(self.pinned_pool._cached_bytes),
            "pinned_pool_allocs": int(self.pinned_pool.allocs),
            "pinned_pool_reuses": int(self.pinned_pool.reuses),
            "role_logical_bytes": role_bytes,
            "promotions": self.promotions,
            "demotions": self.demotions,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "ssd_write_bytes": self.disk_store.write_bytes,
            "ssd_read_bytes": self.disk_store.read_bytes,
            "ssd_write_ops": self.disk_store.write_ops,
            "ssd_read_ops": self.disk_store.read_ops,
            "ssd_peak_used_bytes": self.disk_store.peak_used_bytes,
            "ssd_io_errors": self.disk_store.io_errors,
            "ssd_corrupt_reads": self.disk_store.corrupt_reads,
            "migration_failures": self.migration_failures,
            "rollbacks": self.rollbacks,
            "eviction_policy": self.scheduler.policy.value,
            "evictions": self.scheduler.evictions,
            "ghost_promotions": self.scheduler.ghost_promotions,
            "refaults": self.scheduler.refaults,
            "prefetch": self.prefetch_scheduler.stats(),
            "codecs": self.codec_engine.telemetry.snapshot(),
        }

    def close(self) -> None:
        for tid in list(self._records.keys()):
            self.free_tensor(tid)
        self.pinned_pool.clear()
        self.disk_store.close()

    def __enter__(self) -> "UnifiedMemoryController":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
