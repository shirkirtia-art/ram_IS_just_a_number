"""Optional quantization primitives (INT8, FP8 E4M3, NF4) with exact reconstruction metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch

_NF4_LEVELS = torch.tensor(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=torch.float32,
)


def _str_to_dtype(s: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "torch.float32": torch.float32,
        "float16": torch.float16,
        "torch.float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "torch.bfloat16": torch.bfloat16,
    }
    if s not in mapping:
        raise ValueError(f"Unsupported float dtype string: {s}")
    return mapping[s]


@dataclass
class QuantMetadata:
    method: str  # "int8_tensor" | "int8_block" | "fp8_e4m3" | "fp8_block" | "nf4"
    orig_shape: Tuple[int, ...]
    orig_dtype: str
    numel: int
    group_size: int
    padded_numel: int

    def to_bytes(self) -> bytes:
        payload = {
            "m": self.method,
            "s": list(self.orig_shape),
            "d": self.orig_dtype,
            "n": self.numel,
            "g": self.group_size,
            "p": self.padded_numel,
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "QuantMetadata":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            method=str(d["m"]),
            orig_shape=tuple(int(x) for x in d["s"]),
            orig_dtype=str(d["d"]),
            numel=int(d["n"]),
            group_size=int(d["g"]),
            padded_numel=int(d["p"]),
        )


@dataclass
class QuantizedTensor:
    qdata: torch.Tensor
    scales: torch.Tensor
    meta: QuantMetadata

    @property
    def compressed_bytes(self) -> int:
        return int(self.qdata.numel() * self.qdata.element_size()) + int(
            self.scales.numel() * self.scales.element_size()
        )

    @property
    def original_bytes(self) -> int:
        dt = _str_to_dtype(self.meta.orig_dtype)
        elem_sz = 4 if dt == torch.float32 else 2
        return int(self.meta.numel * elem_sz)


def quantize_int8(tensor: torch.Tensor, group_size: int = 0) -> QuantizedTensor:
    """Symmetric INT8 quantization (per-tensor if group_size<=0 else per-block)."""
    orig_dtype = str(tensor.dtype).replace("torch.", "")
    orig_shape = tuple(tensor.shape)
    flat = tensor.detach().float().reshape(-1)
    n = flat.numel()
    if group_size > 0:
        pad = (group_size - (n % group_size)) % group_size
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blocks = flat.view(-1, group_size)
        absmax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scales = (absmax / 127.0).to(torch.float32)
        q = torch.clamp(torch.round(blocks / scales), -127, 127).to(torch.int8).reshape(-1)
        meta = QuantMetadata("int8_block", orig_shape, orig_dtype, n, group_size, flat.numel())
        return QuantizedTensor(qdata=q, scales=scales.squeeze(1), meta=meta)

    absmax = flat.abs().amax().clamp_min(1e-12)
    scale = (absmax / 127.0).reshape(1).to(torch.float32)
    q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
    meta = QuantMetadata("int8_tensor", orig_shape, orig_dtype, n, 0, n)
    return QuantizedTensor(qdata=q, scales=scale, meta=meta)


def dequantize_int8(qt: QuantizedTensor) -> torch.Tensor:
    dt = _str_to_dtype(qt.meta.orig_dtype)
    if qt.meta.method == "int8_block":
        g = qt.meta.group_size
        q = qt.qdata.float().view(-1, g)
        deq = (q * qt.scales.unsqueeze(1)).reshape(-1)[: qt.meta.numel]
        return deq.view(qt.meta.orig_shape).to(dt)
    deq = qt.qdata.float() * qt.scales[0]
    return deq[: qt.meta.numel].view(qt.meta.orig_shape).to(dt)


def quantize_fp8(tensor: torch.Tensor, group_size: int = 0) -> QuantizedTensor:
    """OCP E4M3FN quantization with per-tensor or per-block absmax scaling."""
    orig_dtype = str(tensor.dtype).replace("torch.", "")
    orig_shape = tuple(tensor.shape)
    flat = tensor.detach().float().reshape(-1)
    n = flat.numel()
    fp8_max = 448.0
    if group_size > 0:
        pad = (group_size - (n % group_size)) % group_size
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blocks = flat.view(-1, group_size)
        absmax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scales = (absmax / fp8_max).to(torch.float32)
        scaled = torch.clamp(blocks / scales, -fp8_max, fp8_max)
        q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
        meta = QuantMetadata("fp8_block", orig_shape, orig_dtype, n, group_size, flat.numel())
        return QuantizedTensor(qdata=q_u8, scales=scales.squeeze(1), meta=meta)

    absmax = flat.abs().amax().clamp_min(1e-12)
    scale = (absmax / fp8_max).reshape(1).to(torch.float32)
    scaled = torch.clamp(flat / scale, -fp8_max, fp8_max)
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
    meta = QuantMetadata("fp8_e4m3", orig_shape, orig_dtype, n, 0, n)
    return QuantizedTensor(qdata=q_u8, scales=scale, meta=meta)


def dequantize_fp8(qt: QuantizedTensor) -> torch.Tensor:
    dt = _str_to_dtype(qt.meta.orig_dtype)
    vals = qt.qdata.view(torch.float8_e4m3fn).float()
    if qt.meta.method == "fp8_block":
        g = qt.meta.group_size
        deq = (vals.view(-1, g) * qt.scales.unsqueeze(1)).reshape(-1)[: qt.meta.numel]
        return deq.view(qt.meta.orig_shape).to(dt)
    deq = vals * qt.scales[0]
    return deq[: qt.meta.numel].view(qt.meta.orig_shape).to(dt)


def quantize_nf4(tensor: torch.Tensor, group_size: int = 64) -> QuantizedTensor:
    """Group-wise 4-bit NormalFloat quantization packed 2 nibbles per uint8."""
    if group_size <= 0 or (group_size & 1) != 0:
        raise ValueError("NF4 group_size must be a positive even integer")
    orig_dtype = str(tensor.dtype).replace("torch.", "")
    orig_shape = tuple(tensor.shape)
    flat = tensor.detach().float().reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, group_size)
    scales = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).to(torch.float16)
    normed = blocks / scales.float()

    levels = _NF4_LEVELS.to(device=flat.device)
    # Vectorized nearest-level lookup in [0..15]
    idx = (normed.unsqueeze(-1) - levels.view(1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8)
    idx_pairs = idx.view(-1, 2)
    packed = ((idx_pairs[:, 0] & 0x0F) | ((idx_pairs[:, 1] & 0x0F) << 4)).contiguous()
    meta = QuantMetadata("nf4", orig_shape, orig_dtype, n, group_size, flat.numel())
    return QuantizedTensor(qdata=packed, scales=scales.squeeze(1), meta=meta)


def dequantize_nf4(qt: QuantizedTensor) -> torch.Tensor:
    dt = _str_to_dtype(qt.meta.orig_dtype)
    levels = _NF4_LEVELS.to(device=qt.qdata.device)
    lo = (qt.qdata & 0x0F).to(torch.long)
    hi = ((qt.qdata >> 4) & 0x0F).to(torch.long)
    unpacked = torch.stack((levels[lo], levels[hi]), dim=1).reshape(-1, qt.meta.group_size)
    deq = (unpacked * qt.scales.float().unsqueeze(1)).reshape(-1)[: qt.meta.numel]
    return deq.view(qt.meta.orig_shape).to(dt)


def measure_reconstruction_error(ref: torch.Tensor, recon: torch.Tensor) -> Dict[str, float]:
    """Return max_abs_err, rel_l2_err, and cosine similarity between tensors."""
    r = ref.detach().float().reshape(-1)
    x = recon.detach().float().reshape(-1)
    diff = (r - x).abs()
    max_abs = float(diff.max().item()) if r.numel() > 0 else 0.0
    r_norm = float(r.norm().item())
    rel_l2 = float((r - x).norm().item()) / max(r_norm, 1e-12)
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item()) if r.numel() > 0 else 0.0
    x_norm = float(x.norm().item())
    cos = float(torch.dot(r, x).item()) / max(r_norm * x_norm, 1e-12)
    return {"max_abs_err": max_abs, "rel_l2_err": rel_l2, "rmse": rmse, "cosine_sim": cos}
