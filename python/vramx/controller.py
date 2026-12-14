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

from .codecs import CodecId, CodecPolicyEngine, CompressedBlob, analyze_tensor
from .metadata import MemoryTier, TensorMetadata, TensorRole, default_metadata_for_role
from .quantization import QuantMetadata, QuantizedTensor, dequantize_fp8, dequantize_int8, dequantize_nf4
from .scheduler import EvictionPolicy, EvictionScheduler, PrefetchScheduler, TrackedObjectState

_DISK_MAGIC = b"VXZ4"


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
    disk_entry: Optional[_DiskEntry] = None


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
        self._lock = threading.Lock()

    def write_blob(self, blob: CompressedBlob) -> _DiskEntry:
        meta_dict = {
            "v": blob.version,
            "c": int(blob.codec_id),
            "s": list(blob.orig_shape),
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
                raise MemoryError(f"Zone 4 SSD capacity exhausted ({self.used_bytes}/{self.max_bytes} B)")
            self._pwrite_all(off, frame)
            self.used_bytes += need
            self.peak_used_bytes = max(self.peak_used_bytes, self.used_bytes)
            self.write_bytes += need
            self.write_ops += 1
        return _DiskEntry(offset=off, total_len=need, blob=blob)

    def read_frame(self, entry: _DiskEntry) -> CompressedBlob:
        with self._lock:
            raw = self._pread_all(entry.offset, entry.total_len)
            self.read_bytes += len(raw)
            self.read_ops += 1

        if len(raw) < 20:
            raise RuntimeError("Zone 4 SSD corrupt frame header")
        magic, hdr_len, pay_len, sc_len, expected_crc = struct.unpack("<4sIIII", raw[:20])
        if magic != _DISK_MAGIC:
            raise RuntimeError("Zone 4 SSD bad frame magic")
        pos = 20
        hdr_json = raw[pos : pos + hdr_len]
        pos += hdr_len
        payload = raw[pos : pos + pay_len]
        pos += pay_len
        scales = raw[pos : pos + sc_len]
        actual_crc = zlib.crc32(hdr_json + payload + scales) & 0xFFFFFFFF
        if actual_crc != expected_crc:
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
        self._prefetch_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.device_id) if torch.cuda.is_available() else None
        )
        self._prefetched_ready: Dict[int, torch.Tensor] = {}

        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.promotions = 0
        self.demotions = 0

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
        if metadata is None:
            metadata = default_metadata_for_role(
                role, shape=shape, dtype_str=dt_str, allow_lossy=allow_lossy
            )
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
            if self._prefetch_stream is not None:
                torch.cuda.current_stream(out.device).wait_stream(self._prefetch_stream)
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
        tensor = self._materialize_record(rec, rec.device_str)
        self._release_storage_payload(rec)
        self.zone_used[src_tier] = max(0, self.zone_used[src_tier] - rec.physical_bytes)

        new_rec = self._store_in_tier(tensor_id, tensor, rec.metadata, target_tier)
        self._records[tensor_id] = new_rec
        self.zone_used[new_rec.tier] += new_rec.physical_bytes
        self.scheduler.update_tier(tensor_id, new_rec.tier, new_rec.physical_bytes)
        if list(MemoryTier).index(new_rec.tier) > list(MemoryTier).index(src_tier):
            self.demotions += 1
        else:
            self.promotions += 1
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
        if self._prefetch_stream is not None and "cuda" in rec.device_str:
            with torch.cuda.stream(self._prefetch_stream):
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
    ) -> TensorRecord:
        dt_str = str(tensor.dtype).replace("torch.", "")
        shape = tuple(int(s) for s in tensor.shape)
        logical_bytes = int(tensor.numel() * tensor.element_size())
        dev_str = str(tensor.device) if tensor.is_cuda else f"cuda:{self.device_id}"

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
            )

        if tier == MemoryTier.ZONE2_COMPRESSED_GPU:
            # Prefer libvramx GPU hardware BDI for lossless buffers when Runtime is provided
            if metadata.lossless_required and self.vramx_runtime is not None:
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
                )
            blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE2_COMPRESSED_GPU)
            if blob.codec_id in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT):
                # Store quantized payload + scales directly on GPU
                q_t = self._quant_tensor_from_blob(blob, device=dev_str if torch.cuda.is_available() else "cpu")
                return TensorRecord(
                    tensor_id=tensor_id,
                    metadata=metadata,
                    tier=MemoryTier.ZONE2_COMPRESSED_GPU,
                    codec_id=blob.codec_id,
                    logical_bytes=logical_bytes,
                    physical_bytes=blob.compressed_bytes,
                    shape=shape,
                    dtype_str=dt_str,
                    device_str=dev_str,
                    gpu_quant=q_t,
                )
            t_gpu = tensor.detach()
            if not t_gpu.is_cuda and torch.cuda.is_available():
                t_gpu = t_gpu.to(f"cuda:{self.device_id}")
            return TensorRecord(
                tensor_id=tensor_id,
                metadata=metadata,
                tier=MemoryTier.ZONE2_COMPRESSED_GPU,
                codec_id=blob.codec_id,
                logical_bytes=logical_bytes,
                physical_bytes=blob.compressed_bytes if blob.codec_id == CodecId.ZERO_PAGE else logical_bytes,
                shape=shape,
                dtype_str=dt_str,
                device_str=str(t_gpu.device),
                gpu_tensor=None if blob.codec_id == CodecId.ZERO_PAGE else t_gpu,
            )

        if tensor.is_cuda:
            self.d2h_bytes += logical_bytes

        if tier == MemoryTier.ZONE3_HOST_RAM:
            blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE3_HOST_RAM)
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

        # Zone 4 SSD: respect min_ssd_bytes to avoid write amplification on tiny blobs
        if logical_bytes < self.min_ssd_bytes:
            blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE3_HOST_RAM)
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

        blob = self.codec_engine.compress(tensor, metadata, MemoryTier.ZONE4_SSD)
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
                return rec.vramx_buf.download(device=target_device)
            if rec.gpu_quant is not None:
                if rec.codec_id == CodecId.INT8_QUANT:
                    out = dequantize_int8(rec.gpu_quant)
                elif rec.codec_id == CodecId.FP8_QUANT:
                    out = dequantize_fp8(rec.gpu_quant)
                else:
                    out = dequantize_nf4(rec.gpu_quant)
                return out if str(out.device) == target_device else out.to(target_device)
            if rec.codec_id == CodecId.ZERO_PAGE:
                from .codecs import _STR_TO_TORCH_DTYPE

                return torch.zeros(rec.shape, dtype=_STR_TO_TORCH_DTYPE[rec.dtype_str], device=target_device)
            assert rec.gpu_tensor is not None
            return rec.gpu_tensor if str(rec.gpu_tensor.device) == target_device else rec.gpu_tensor.to(target_device)

        if rec.tier == MemoryTier.ZONE3_HOST_RAM and rec.host_blob is not None:
            out = self.codec_engine.decompress(rec.host_blob, device=target_device)
            if "cuda" in target_device:
                self.h2d_bytes += rec.physical_bytes
            return out

        if rec.tier == MemoryTier.ZONE4_SSD and rec.disk_entry is not None:
            blob = self.disk_store.read_frame(rec.disk_entry)
            out = self.codec_engine.decompress(blob, device=target_device)
            if "cuda" in target_device:
                self.h2d_bytes += rec.physical_bytes
            return out

        raise RuntimeError(f"Corrupt TensorRecord state for tensor_id={rec.tensor_id} in tier={rec.tier}")

    def _release_storage_payload(self, rec: TensorRecord) -> None:
        rec.gpu_tensor = None
        rec.gpu_quant = None
        if rec.vramx_buf is not None:
            rec.vramx_buf.free()
            rec.vramx_buf = None
        rec.host_blob = None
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
        self.disk_store.close()

    def __enter__(self) -> "UnifiedMemoryController":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
