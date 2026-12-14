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

from .metadata import MemoryTier, PrecisionPolicy, TensorMetadata, is_safe_strided_layout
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
    orig_stride: Optional[Tuple[int, ...]] = None

    @property
    def compression_ratio(self) -> float:
        denom = max(1, self.compressed_bytes)
        return float(self.original_bytes) / float(denom)


def restore_tensor_stride(t: torch.Tensor, orig_stride: Optional[Tuple[int, ...]]) -> torch.Tensor:
    """Restore original non-contiguous memory layout (e.g., transposed weights, channels_last) safely."""
    if orig_stride is None or t.numel() == 0:
        return t
    target_stride = tuple(int(s) for s in orig_stride)
    if tuple(int(s) for s in t.stride()) == target_stride:
        return t
    if not is_safe_strided_layout(tuple(int(s) for s in t.shape), target_stride):
        return t
    out = torch.empty_strided(t.shape, target_stride, dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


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

    samp_cpu = samp.contiguous().cpu()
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


def _sample_all_zero(data: torch.Tensor, sample_elems: int = 256) -> bool:
    numel = int(data.numel())
    if numel == 0:
        return True
    flat = data.reshape(-1)
    if numel > sample_elems:
        step = max(1, numel // sample_elems)
        samp = flat[::step][:sample_elems]
    else:
        samp = flat
    if not bool((samp == 0).all().item()):
        return False
    return bool((data == 0).all().item())


@dataclass
class CodecCostModel:
    """Empirical latency + bandwidth + pressure cost model for codec selection."""

    pcie_gbps: float = 2.2
    ssd_gbps: float = 0.35
    host_pressure_high: float = 0.65
    mem_value_s_per_gb: float = 0.70
    min_compress_ratio_host: float = 1.30
    max_store_ratio_ssd: float = 0.90
    no_expansion_ratio: float = 0.98
    enc_gbps: Dict[CodecId, float] = field(
        default_factory=lambda: {
            CodecId.RAW: 100.0,
            CodecId.LZ4: 1.6,
            CodecId.ZSTD: 0.75,
            CodecId.BDI: 7.5,
            CodecId.INT8_QUANT: 1.4,
            CodecId.FP8_QUANT: 1.5,
            CodecId.NF4_QUANT: 0.35,
            CodecId.ZERO_PAGE: 50.0,
        }
    )
    dec_gbps: Dict[CodecId, float] = field(
        default_factory=lambda: {
            CodecId.RAW: 100.0,
            CodecId.LZ4: 2.8,
            CodecId.ZSTD: 1.3,
            CodecId.BDI: 14.0,
            CodecId.INT8_QUANT: 2.5,
            CodecId.FP8_QUANT: 2.5,
            CodecId.NF4_QUANT: 2.0,
            CodecId.ZERO_PAGE: 50.0,
        }
    )

    def update_throughput(self, codec: CodecId, nbytes: int, enc_ms: float = 0.0, dec_ms: float = 0.0) -> None:
        if nbytes < 16384:
            return
        gb = nbytes / (1024 ** 3)
        if enc_ms > 0.01:
            inst = gb / (enc_ms / 1000.0)
            prev = self.enc_gbps.get(codec, inst)
            self.enc_gbps[codec] = 0.8 * prev + 0.2 * inst
        if dec_ms > 0.01:
            inst = gb / (dec_ms / 1000.0)
            prev = self.dec_gbps.get(codec, inst)
            self.dec_gbps[codec] = 0.8 * prev + 0.2 * inst

    def estimated_seconds(
        self,
        codec: CodecId,
        nbytes: int,
        est_ratio: float,
        tier: MemoryTier,
        reuse_freq: int,
    ) -> float:
        gb = nbytes / (1024 ** 3)
        bw = self.ssd_gbps if tier == MemoryTier.ZONE4_SSD else self.pcie_gbps
        t_enc = 0.0 if codec == CodecId.RAW else gb / max(0.05, self.enc_gbps.get(codec, 1.0))
        t_dec = 0.0 if codec == CodecId.RAW else (gb / max(0.05, self.dec_gbps.get(codec, 1.0))) * max(1, reuse_freq)
        comp_gb = gb / max(1.0, est_ratio)
        # Write once + read once per reuse when moving off-GPU
        t_tx = comp_gb / bw + (comp_gb / bw) * max(1, reuse_freq)
        return t_enc + t_dec + t_tx

    def should_compress_lossless(
        self,
        stats: DataStats,
        tier: MemoryTier,
        reuse_freq: int,
        tier_pressure: float,
    ) -> CodecId:
        if tier == MemoryTier.ZONE2_COMPRESSED_GPU:
            return CodecId.BDI if stats.byte_entropy_bpb <= 6.2 else CodecId.RAW

        # Estimate achievable lossless ratios from Shannon entropy + sparse zero runs
        eff_bpb = stats.byte_entropy_bpb * (1.0 - 0.5 * max(0.0, stats.zero_ratio - 0.5))
        est_lz4_ratio = 8.0 / max(1.0, eff_bpb * 1.12)
        est_zstd_ratio = 8.0 / max(0.8, eff_bpb * 1.00)

        if tier == MemoryTier.ZONE4_SSD:
            if est_zstd_ratio >= 1.12 or stats.byte_entropy_bpb <= 7.4:
                return CodecId.ZSTD
            return CodecId.RAW

        if tier == MemoryTier.ZONE3_HOST_RAM:
            raw_cost = self.estimated_seconds(CodecId.RAW, stats.nbytes, 1.0, tier, reuse_freq)
            best = CodecId.RAW
            best_score = raw_cost
            gb = stats.nbytes / (1024 ** 3)
            # Balance compression+decompression CPU time against memory bytes saved and host tier pressure
            pressure_mult = 1.0 + 3.0 * max(0.0, tier_pressure - 0.15)
            for cand, est_r in ((CodecId.LZ4, est_lz4_ratio), (CodecId.ZSTD, est_zstd_ratio)):
                if est_r < self.min_compress_ratio_host and tier_pressure < self.host_pressure_high:
                    continue
                saved_gb = gb * (1.0 - 1.0 / max(1.0, est_r))
                mem_credit = self.mem_value_s_per_gb * pressure_mult * saved_gb
                c_cost = self.estimated_seconds(cand, stats.nbytes, est_r, tier, reuse_freq) - mem_credit
                if c_cost < best_score:
                    best_score = c_cost
                    best = cand
            return best

        return CodecId.RAW


@dataclass
class CodecTelemetry:
    compress_calls: int = 0
    decompress_calls: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    compress_ms: float = 0.0
    decompress_ms: float = 0.0
    raw_fallbacks: int = 0
    cost_model_raw_bypasses: int = 0
    expansion_prevented: int = 0
    checksum_verified: int = 0
    cache_hits: int = 0
    codec_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record_gpu_quant(self, codec: CodecId, orig_bytes: int, comp_bytes: int, dt_ms: float = 0.0) -> None:
        self.compress_calls += 1
        self.bytes_in += int(orig_bytes)
        self.bytes_out += int(comp_bytes)
        self.compress_ms += dt_ms
        self.codec_counts[codec.name] += 1

    def record_pinned_raw(self, orig_bytes: int, dt_ms: float = 0.0, cost_bypass: bool = True) -> None:
        self.compress_calls += 1
        self.bytes_in += int(orig_bytes)
        self.bytes_out += int(orig_bytes)
        self.compress_ms += dt_ms
        self.raw_fallbacks += 1
        if cost_bypass:
            self.cost_model_raw_bypasses += 1
        self.codec_counts[CodecId.RAW.name] += 1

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
            "cost_model_raw_bypasses": self.cost_model_raw_bypasses,
            "expansion_prevented": self.expansion_prevented,
            "checksum_verified": self.checksum_verified,
            "cache_hits": self.cache_hits,
            "codec_counts": dict(self.codec_counts),
        }


class CodecPolicyEngine:
    """Adaptive multi-codec compression engine with cost-model selection, caching, raw fallback & integrity."""

    def __init__(
        self,
        *,
        zero_threshold: float = 0.999,
        verify_integrity: bool = True,
        zstd_level: int = 3,
        use_decision_cache: bool = True,
        min_compress_bytes: int = 512,
        cost_model: Optional[CodecCostModel] = None,
    ) -> None:
        self.zero_threshold = float(zero_threshold)
        self.verify_integrity = bool(verify_integrity)
        self.zstd_level = int(zstd_level)
        self.use_decision_cache = bool(use_decision_cache)
        self.min_compress_bytes = int(min_compress_bytes)
        self.cost_model = cost_model or CodecCostModel()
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
        tier_pressure: float = 0.0,
    ) -> Tuple[CodecId, Optional[DataStats]]:
        orig_bytes = int(data.numel() * data.element_size())
        if orig_bytes < self.min_compress_bytes or memory_tier == MemoryTier.ZONE1_HOT_GPU:
            return CodecId.RAW, stats

        pressure_bucket = int(tier_pressure >= self.cost_model.host_pressure_high)
        cache_key = (
            tensor_metadata.role.value,
            tensor_metadata.dtype_str or _dtype_to_str(data.dtype),
            tuple(data.shape),
            memory_tier.value,
            tensor_metadata.lossless_required,
            tensor_metadata.precision_policy.value,
            tensor_metadata.is_recent_token,
            pressure_bucket,
        )

        if self.use_decision_cache and cache_key in self._decision_cache:
            # Fast zero check only if tensor is not guaranteed nonzero, avoiding expensive histogram scans
            if not tensor_metadata.assume_nonzero and _sample_all_zero(data):
                return CodecId.ZERO_PAGE, stats
            self.telemetry.cache_hits += 1
            return self._decision_cache[cache_key], stats

        if stats is None:
            stats = analyze_tensor(data)

        if stats.zero_ratio >= self.zero_threshold and bool((data == 0).all().item()):
            return CodecId.ZERO_PAGE, stats

        codec = self._select_uncached(stats, tensor_metadata, memory_tier, tier_pressure)
        if self.use_decision_cache and codec != CodecId.ZERO_PAGE:
            self._decision_cache[cache_key] = codec
        return codec, stats

    def _select_uncached(
        self,
        stats: DataStats,
        meta: TensorMetadata,
        tier: MemoryTier,
        tier_pressure: float = 0.0,
    ) -> CodecId:
        if not meta.allows_lossy:
            codec = self.cost_model.should_compress_lossless(
                stats, tier, meta.access_freq, tier_pressure
            )
            if codec == CodecId.RAW and stats.byte_entropy_bpb <= 6.8 and tier == MemoryTier.ZONE3_HOST_RAM:
                self.telemetry.cost_model_raw_bypasses += 1
            return codec

        if meta.is_kv_cache and meta.is_recent_token:
            return self.cost_model.should_compress_lossless(
                stats, tier, meta.access_freq, tier_pressure
            )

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
            if meta.is_activation:
                return CodecId.INT8_QUANT
            if meta.is_kv_cache or meta.is_optimizer_state:
                return CodecId.FP8_QUANT
        return self.cost_model.should_compress_lossless(
            stats, tier, meta.access_freq, tier_pressure
        )

    def compress(
        self,
        tensor: torch.Tensor,
        metadata: Optional[TensorMetadata] = None,
        tier: MemoryTier = MemoryTier.ZONE3_HOST_RAM,
        *,
        force_codec: Optional[CodecId] = None,
        tier_pressure: float = 0.0,
    ) -> CompressedBlob:
        if metadata is None:
            metadata = TensorMetadata(
                dtype_str=_dtype_to_str(tensor.dtype),
                shape=tuple(tensor.shape),
            )
        t0 = time.perf_counter()
        dtype_str = _dtype_to_str(tensor.dtype)
        shape = tuple(int(s) for s in tensor.shape)
        raw_stride = tuple(int(s) for s in tensor.stride())
        orig_stride = (
            raw_stride
            if (not tensor.is_contiguous() and is_safe_strided_layout(shape, raw_stride))
            else None
        )
        orig_bytes = int(tensor.numel() * tensor.element_size())

        if force_codec is not None:
            if force_codec in (CodecId.INT8_QUANT, CodecId.FP8_QUANT, CodecId.NF4_QUANT) and metadata.lossless_required:
                raise ValueError(
                    f"Refusing lossy codec {force_codec.name} on tensor requiring lossless reconstruction"
                )
            codec = force_codec
        else:
            codec, _ = self.choose_codec(tensor, metadata, tier, tier_pressure=tier_pressure)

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
            max_keep_ratio = (
                self.cost_model.no_expansion_ratio
                if tier == MemoryTier.ZONE4_SSD
                else self.cost_model.max_store_ratio_ssd
            )
            if len(comp) >= int(len(raw) * max_keep_ratio):
                codec = CodecId.RAW
                payload = raw
                self.telemetry.expansion_prevented += 1
                self.telemetry.raw_fallbacks += 1
            else:
                payload = comp
            comp_bytes = len(payload)
            dt_ms_c = (time.perf_counter() - t0) * 1000.0
            if codec in (CodecId.LZ4, CodecId.ZSTD):
                self.cost_model.update_throughput(codec, orig_bytes, enc_ms=dt_ms_c)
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
            orig_stride=orig_stride,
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

        dt_dec = (time.perf_counter() - t0) * 1000.0
        self.telemetry.decompress_calls += 1
        self.telemetry.decompress_ms += dt_dec
        if blob.codec_id in (CodecId.LZ4, CodecId.ZSTD):
            self.cost_model.update_throughput(blob.codec_id, blob.original_bytes, dec_ms=dt_dec)
        return restore_tensor_stride(out, blob.orig_stride)
