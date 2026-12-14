"""Modular multi-codec compression framework and adaptive policy engine for VRAMX-AI."""

from __future__ import annotations

import math
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Optional, Tuple

import lz4.block
import numpy as np
import torch
import zstandard as zstd

from .metadata import MemoryTier, PrecisionPolicy, TensorMetadata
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

VRAMX_CODEC_MAGIC = b"VXAC"
VRAMX_CODEC_VERSION = 1


class CodecId(IntEnum):
    ZERO_PAGE = 0
    BDI = 1
    LZ4 = 2
    ZSTD = 3
    INT8_QUANT = 4
    FP8_QUANT = 5
    NF4_QUANT = 6
    RAW = 7


_STR_TO_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "int64": torch.int64,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


@dataclass
class DataStats:
    nbytes: int
    numel: int
    zero_ratio: float
    byte_entropy_bpb: float  # [0.0 .. 8.0] Shannon bits per byte
    std_val: float
    min_val: float
    max_val: float


@dataclass
class CompressedBlob:
    version: int
    codec_id: CodecId
    orig_shape: Tuple[int, ...]
    orig_dtype: str
    original_bytes: int
    compressed_bytes: int
    payload: bytes
    scales_bytes: Optional[bytes] = None
    scales_dtype: Optional[str] = None
    scales_shape: Optional[Tuple[int, ...]] = None
    quant_meta: Optional[QuantMetadata] = None
    checksum_crc32: Optional[int] = None
    role_tag: str = "generic"

    @property
    def compression_ratio(self) -> float:
        denom = max(1, self.compressed_bytes)
        return float(self.original_bytes) / float(denom)


def _dtype_to_str(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def _tensor_to_raw_bytes(t: torch.Tensor) -> bytes:
    cpu_t = t.detach().contiguous().cpu()
    if cpu_t.dtype == torch.bfloat16:
        return cpu_t.view(torch.uint16).numpy().tobytes()
    return cpu_t.numpy().tobytes()


def _raw_bytes_to_tensor(raw: bytes, dtype_str: str, shape: Tuple[int, ...], device: str = "cpu") -> torch.Tensor:
    dt = _STR_TO_TORCH_DTYPE[dtype_str]
    arr = np.frombuffer(raw, dtype=np.uint8).copy()
    if dt == torch.bfloat16:
        t = torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16).reshape(shape)
    else:
        np_dt = torch.empty((), dtype=dt).numpy().dtype
        t = torch.from_numpy(arr.view(np_dt)).reshape(shape)
    if device != "cpu":
        t = t.to(device, non_blocking=False)
    return t


def analyze_tensor(tensor: torch.Tensor, sample_elems: int = 4096) -> DataStats:
    """Fast bounded-sample entropy and zero-ratio analyzer (avoids full O(N) scans)."""
    t = tensor.detach()
    numel = int(t.numel())
    nbytes = int(numel * t.element_size())
    if numel == 0:
        return DataStats(0, 0, 1.0, 0.0, 0.0, 0.0, 0.0)

    flat = t.reshape(-1)
    if numel > sample_elems:
        step = max(1, numel // sample_elems)
        samp = flat[::step][:sample_elems]
    else:
        samp = flat

    samp_cpu = samp.cpu()
    if samp_cpu.dtype == torch.bool:
        zero_ratio = float((~samp_cpu).float().mean().item())
        raw_u8 = samp_cpu.numpy().view(np.uint8)
        fvals = samp_cpu.float()
    else:
        zero_ratio = float((samp_cpu == 0).float().mean().item())
        if samp_cpu.dtype == torch.bfloat16:
            raw_u8 = samp_cpu.view(torch.uint16).numpy().view(np.uint8)
        else:
            raw_u8 = samp_cpu.numpy().view(np.uint8)
        fvals = samp_cpu.float()

    counts = np.bincount(raw_u8.reshape(-1), minlength=256).astype(np.float64)
    probs = counts[counts > 0.0] / max(1.0, float(raw_u8.size))
    entropy = float(-np.sum(probs * np.log2(probs)))

    min_v = float(fvals.min().item())
    max_v = float(fvals.max().item())
    std_v = float(fvals.std().item()) if fvals.numel() > 1 else 0.0
    return DataStats(
        nbytes=nbytes,
        numel=numel,
        zero_ratio=zero_ratio,
        byte_entropy_bpb=entropy,
        std_val=std_v,
        min_val=min_v,
        max_val=max_v,
    )


@dataclass
class CodecTelemetry:
    compress_calls: int = 0
    decompress_calls: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    compress_ms: float = 0.0
    decompress_ms: float = 0.0
    raw_fallbacks: int = 0
    expansion_prevented: int = 0
    checksum_verified: int = 0
    cache_hits: int = 0
    codec_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def snapshot(self) -> Dict[str, object]:
        ratio = float(self.bytes_in) / max(1.0, float(self.bytes_out))
        return {
            "compress_calls": self.compress_calls,
            "decompress_calls": self.decompress_calls,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "overall_compression_ratio": ratio,
            "compress_ms": self.compress_ms,
            "decompress_ms": self.decompress_ms,
            "raw_fallbacks": self.raw_fallbacks,
            "expansion_prevented": self.expansion_prevented,
            "checksum_verified": self.checksum_verified,
            "cache_hits": self.cache_hits,
            "codec_counts": dict(self.codec_counts),
        }


class CodecPolicyEngine:
    """Adaptive multi-codec compression engine with caching, raw fallback & integrity verification."""

    def __init__(
        self,
        *,
        zero_threshold: float = 0.999,
        verify_integrity: bool = True,
        zstd_level: int = 3,
        use_decision_cache: bool = True,
        min_compress_bytes: int = 512,
    ) -> None:
        self.zero_threshold = float(zero_threshold)
        self.verify_integrity = bool(verify_integrity)
        self.zstd_level = int(zstd_level)
        self.use_decision_cache = bool(use_decision_cache)
        self.min_compress_bytes = int(min_compress_bytes)
        self._zstd_cctx = zstd.ZstdCompressor(level=self.zstd_level)
        self._zstd_dctx = zstd.ZstdDecompressor()
        self._decision_cache: Dict[Tuple[object, ...], CodecId] = {}
        self.telemetry = CodecTelemetry()

    def clear_cache(self) -> None:
        self._decision_cache.clear()

    def choose_codec(
        self,
        data: torch.Tensor,
        tensor_metadata: TensorMetadata,
        memory_tier: MemoryTier,
        stats: Optional[DataStats] = None,
    ) -> Tuple[CodecId, DataStats]:
        if stats is None:
            stats = analyze_tensor(data)

        if stats.nbytes < self.min_compress_bytes or memory_tier == MemoryTier.ZONE1_HOT_GPU:
            return CodecId.RAW, stats

        # Zero check overrides cache so a freshly zeroed buffer still elides cleanly
        if stats.zero_ratio >= self.zero_threshold and bool((data == 0).all().item()):
            return CodecId.ZERO_PAGE, stats

        cache_key = (
            tensor_metadata.role.value,
            tensor_metadata.dtype_str or _dtype_to_str(data.dtype),
            tuple(data.shape),
            memory_tier.value,
            tensor_metadata.lossless_required,
            tensor_metadata.precision_policy.value,
            tensor_metadata.is_recent_token,
        )
        if self.use_decision_cache and cache_key in self._decision_cache:
            self.telemetry.cache_hits += 1
            return self._decision_cache[cache_key], stats

        codec = self._select_uncached(stats, tensor_metadata, memory_tier)
        if self.use_decision_cache:
            self._decision_cache[cache_key] = codec
        return codec, stats

    def _select_uncached(
        self,
        stats: DataStats,
        meta: TensorMetadata,
        tier: MemoryTier,
    ) -> CodecId:
        if not meta.allows_lossy:
            return self._select_lossless(stats, tier)

        if meta.is_kv_cache and meta.is_recent_token:
            return self._select_lossless(stats, tier)

        pol = meta.precision_policy
        if pol == PrecisionPolicy.NF4_GROUPED and meta.is_model_weight:
            return CodecId.NF4_QUANT
        if pol == PrecisionPolicy.FP8_E4M3:
            return CodecId.FP8_QUANT
        if pol in (PrecisionPolicy.INT8_SYMMETRIC, PrecisionPolicy.INT8_PER_BLOCK):
            return CodecId.INT8_QUANT
        if pol == PrecisionPolicy.AUTO_ADAPTIVE:
            if meta.is_model_weight:
                return CodecId.NF4_QUANT if stats.nbytes >= 65536 else CodecId.FP8_QUANT
            if meta.is_activation or meta.is_kv_cache:
                return CodecId.FP8_QUANT
            if meta.is_optimizer_state:
                return CodecId.INT8_QUANT
        return self._select_lossless(stats, tier)

    @staticmethod
    def _select_lossless(stats: DataStats, tier: MemoryTier) -> CodecId:
        if tier == MemoryTier.ZONE2_COMPRESSED_GPU:
            # BDI wins when per-byte entropy shows structure; high-entropy stays RAW
            return CodecId.BDI if stats.byte_entropy_bpb <= 6.2 else CodecId.RAW
        if tier == MemoryTier.ZONE3_HOST_RAM:
            if stats.byte_entropy_bpb <= 5.2 and stats.nbytes >= 262144:
                return CodecId.ZSTD
            if stats.byte_entropy_bpb <= 7.1:
                return CodecId.LZ4
            return CodecId.RAW
        if tier == MemoryTier.ZONE4_SSD:
            if stats.byte_entropy_bpb <= 7.4:
                return CodecId.ZSTD
            return CodecId.RAW
        return CodecId.RAW

    def compress(
        self,
        tensor: torch.Tensor,
        metadata: Optional[TensorMetadata] = None,
        tier: MemoryTier = MemoryTier.ZONE3_HOST_RAM,
        *,
        force_codec: Optional[CodecId] = None,
    ) -> CompressedBlob:
        if metadata is None:
            metadata = TensorMetadata(
                dtype_str=_dtype_to_str(tensor.dtype),
                shape=tuple(tensor.shape),
            )
        t0 = time.perf_counter()
        dtype_str = _dtype_to_str(tensor.dtype)
        shape = tuple(int(s) for s in tensor.shape)
        orig_bytes = int(tensor.numel() * tensor.element_size())

        if force_codec is not None:
            if force_codec in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT) and metadata.lossless_required:
                raise ValueError(
                    f"Refusing lossy codec {force_codec.name} on tensor requiring lossless reconstruction"
                )
            codec = force_codec
        else:
            codec, _ = self.choose_codec(tensor, metadata, tier)

        # In Zone 2 GPU tier with BDI selected, host helper encodes raw + flags BDI or passes to libvramx Runtime
        payload = b""
        scales_bytes = None
        scales_dtype = None
        scales_shape = None
        q_meta: Optional[QuantMetadata] = None

        if codec == CodecId.ZERO_PAGE:
            payload = b""
            comp_bytes = 0
        elif codec in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT):
            gs = metadata.quant_group_size if metadata.precision_policy != PrecisionPolicy.INT8_SYMMETRIC else 0
            if codec == CodecId.INT8_QUANT:
                qt: QuantizedTensor = quantize_int8(tensor, group_size=gs)
            elif codec == CodecId.FP8_QUANT:
                qt = quantize_fp8(tensor, group_size=gs)
            else:
                qt = quantize_nf4(tensor, group_size=max(2, metadata.quant_group_size))
            payload = _tensor_to_raw_bytes(qt.qdata)
            scales_bytes = _tensor_to_raw_bytes(qt.scales)
            scales_dtype = _dtype_to_str(qt.scales.dtype)
            scales_shape = tuple(int(s) for s in qt.scales.shape)
            q_meta = qt.meta
            # Never expand tensor size unnecessarily even after quantization
            if len(payload) + len(scales_bytes) >= orig_bytes:
                codec = CodecId.RAW
                payload = _tensor_to_raw_bytes(tensor)
                scales_bytes = None
                scales_dtype = None
                scales_shape = None
                q_meta = None
                self.telemetry.expansion_prevented += 1
            comp_bytes = len(payload) + (len(scales_bytes) if scales_bytes else 0)
        elif codec in (CodecId.LZ4, CodecId.ZSTD):
            raw = _tensor_to_raw_bytes(tensor)
            comp = (
                lz4.block.compress(raw, store_size=True)
                if codec == CodecId.LZ4
                else self._zstd_cctx.compress(raw)
            )
            if len(comp) >= int(len(raw) * 0.98):
                codec = CodecId.RAW
                payload = raw
                self.telemetry.expansion_prevented += 1
                self.telemetry.raw_fallbacks += 1
            else:
                payload = comp
            comp_bytes = len(payload)
        else:
            # RAW or host-fallback representation for BDI when serialized on CPU
            raw = _tensor_to_raw_bytes(tensor)
            if codec == CodecId.RAW:
                self.telemetry.raw_fallbacks += 1
            payload = raw
            comp_bytes = len(payload)

        crc = zlib.crc32(payload) & 0xFFFFFFFF if (self.verify_integrity and payload) else 0
        dt_ms = (time.perf_counter() - t0) * 1000.0

        self.telemetry.compress_calls += 1
        self.telemetry.bytes_in += orig_bytes
        self.telemetry.bytes_out += comp_bytes
        self.telemetry.compress_ms += dt_ms
        self.telemetry.codec_counts[codec.name] += 1

        return CompressedBlob(
            version=VRAMX_CODEC_VERSION,
            codec_id=codec,
            orig_shape=shape,
            orig_dtype=dtype_str,
            original_bytes=orig_bytes,
            compressed_bytes=comp_bytes,
            payload=payload,
            scales_bytes=scales_bytes,
            scales_dtype=scales_dtype,
            scales_shape=scales_shape,
            quant_meta=q_meta,
            checksum_crc32=crc if self.verify_integrity else None,
            role_tag=metadata.role.value,
        )

    def decompress(self, blob: CompressedBlob, *, device: str = "cpu") -> torch.Tensor:
        t0 = time.perf_counter()
        if blob.version != VRAMX_CODEC_VERSION:
            raise ValueError(f"Unsupported VRAMX codec container version: {blob.version}")
        if self.verify_integrity and blob.checksum_crc32 is not None and blob.payload:
            actual_crc = zlib.crc32(blob.payload) & 0xFFFFFFFF
            if actual_crc != blob.checksum_crc32:
                raise RuntimeError(
                    f"Integrity check failed for {blob.codec_id.name}: expected crc=0x{blob.checksum_crc32:08x}, got 0x{actual_crc:08x}"
                )
            self.telemetry.checksum_verified += 1

        if blob.codec_id == CodecId.ZERO_PAGE:
            dt = _STR_TO_TORCH_DTYPE[blob.orig_dtype]
            out = torch.zeros(blob.orig_shape, dtype=dt, device=device)
        elif blob.codec_id in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT):
            assert blob.quant_meta is not None and blob.scales_bytes is not None
            assert blob.scales_dtype is not None and blob.scales_shape is not None
            q_dtype = "int8" if blob.codec_id == CodecId.INT8_QUANT else "uint8"
            qdata = _raw_bytes_to_tensor(blob.payload, q_dtype, (len(blob.payload),), device=device)
            scales = _raw_bytes_to_tensor(blob.scales_bytes, blob.scales_dtype, blob.scales_shape, device=device)
            qt = QuantizedTensor(qdata=qdata, scales=scales, meta=blob.quant_meta)
            if blob.codec_id == CodecId.INT8_QUANT:
                out = dequantize_int8(qt)
            elif blob.codec_id == CodecId.FP8_QUANT:
                out = dequantize_fp8(qt)
            else:
                out = dequantize_nf4(qt)
        elif blob.codec_id == CodecId.LZ4:
            raw = lz4.block.decompress(blob.payload)
            if len(raw) != blob.original_bytes:
                raise RuntimeError(f"LZ4 size mismatch: got {len(raw)}, expected {blob.original_bytes}")
            out = _raw_bytes_to_tensor(raw, blob.orig_dtype, blob.orig_shape, device=device)
        elif blob.codec_id == CodecId.ZSTD:
            raw = self._zstd_dctx.decompress(blob.payload, max_output_size=blob.original_bytes)
            if len(raw) != blob.original_bytes:
                raise RuntimeError(f"Zstd size mismatch: got {len(raw)}, expected {blob.original_bytes}")
            out = _raw_bytes_to_tensor(raw, blob.orig_dtype, blob.orig_shape, device=device)
        else:
            if len(blob.payload) != blob.original_bytes:
                raise RuntimeError(f"RAW size mismatch: got {len(blob.payload)}, expected {blob.original_bytes}")
            out = _raw_bytes_to_tensor(blob.payload, blob.orig_dtype, blob.orig_shape, device=device)

        self.telemetry.decompress_calls += 1
        self.telemetry.decompress_ms += (time.perf_counter() - t0) * 1000.0
        return out
