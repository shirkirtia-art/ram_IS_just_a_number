"""AI-aware tensor classification and memory-policy metadata for VRAMX-AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple


class TensorRole(str, Enum):
    WEIGHT = "weight"
    ACTIVATION = "activation"
    GRADIENT = "gradient"
    OPTIMIZER_STATE = "optimizer_state"
    KV_CACHE = "kv_cache"
    TEMP_BUFFER = "temp_buffer"
    ATTENTION = "attention"
    EMBEDDING = "embedding"
    GENERIC = "generic"


class MemoryTier(str, Enum):
    ZONE1_HOT_GPU = "zone1_hot_gpu"
    ZONE2_COMPRESSED_GPU = "zone2_compressed_gpu"
    ZONE3_HOST_RAM = "zone3_host_ram"
    ZONE4_SSD = "zone4_ssd"


class PrecisionPolicy(str, Enum):
    LOSSLESS_STRICT = "lossless_strict"
    AUTO_ADAPTIVE = "auto_adaptive"
    INT8_SYMMETRIC = "int8_symmetric"
    INT8_PER_BLOCK = "int8_per_block"
    FP8_E4M3 = "fp8_e4m3"
    NF4_GROUPED = "nf4_grouped"


def is_safe_strided_layout(shape: Tuple[int, ...], stride: Tuple[int, ...]) -> bool:
    """Return True if (shape, stride) is a dense non-overlapping layout safe to reconstruct via empty_strided."""
    if len(shape) != len(stride) or not shape:
        return False
    numel = 1
    dims = []
    for sz, st in zip(shape, stride):
        sz_i, st_i = int(sz), int(st)
        if sz_i == 0:
            return False
        numel *= sz_i
        if sz_i > 1:
            if st_i <= 0:
                return False
            dims.append((st_i, sz_i))
    if not dims:
        return True
    dims.sort(key=lambda x: x[0])
    expected_min_stride = 1
    max_offset = 0
    for st_i, sz_i in dims:
        if st_i < expected_min_stride:
            return False
        expected_min_stride = st_i * sz_i
        max_offset += st_i * (sz_i - 1)
    # Disallow sparse huge strides (> 2x logical numel span)
    return max_offset < max(numel * 2, numel + 16)


@dataclass
class TensorMetadata:
    """AI-specific tensor descriptor guiding tier placement, codecs, and eviction."""

    role: TensorRole = TensorRole.GENERIC
    lossless_required: bool = True
    precision_policy: PrecisionPolicy = PrecisionPolicy.LOSSLESS_STRICT
    dtype_str: str = "float32"
    shape: Tuple[int, ...] = ()
    orig_stride: Optional[Tuple[int, ...]] = None
    name: str = ""
    layer_idx: int = -1
    access_freq: int = 1
    is_recent_token: bool = True
    quant_group_size: int = 64
    priority_boost: float = 0.0
    assume_nonzero: bool = False
    tags: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_model_weight(self) -> bool:
        return self.role in (TensorRole.WEIGHT, TensorRole.EMBEDDING)

    @property
    def is_activation(self) -> bool:
        return self.role in (TensorRole.ACTIVATION, TensorRole.ATTENTION)

    @property
    def is_gradient(self) -> bool:
        return self.role == TensorRole.GRADIENT

    @property
    def is_optimizer_state(self) -> bool:
        return self.role == TensorRole.OPTIMIZER_STATE

    @property
    def is_kv_cache(self) -> bool:
        return self.role == TensorRole.KV_CACHE

    @property
    def allows_lossy(self) -> bool:
        return (
            not self.lossless_required
            and self.precision_policy != PrecisionPolicy.LOSSLESS_STRICT
            and "float" in self.dtype_str
        )


def infer_role_from_name(name: str, default: TensorRole = TensorRole.GENERIC) -> TensorRole:
    """Heuristic role classification from tensor/module names."""
    low = name.lower()
    if any(k in low for k in ("exp_avg", "momentum", "optimizer", "adam")):
        return TensorRole.OPTIMIZER_STATE
    if any(k in low for k in ("k_cache", "v_cache", "kv_cache", "past_key", "past_value")):
        return TensorRole.KV_CACHE
    if any(k in low for k in ("embed", "wte", "wpe", "lm_head")):
        return TensorRole.EMBEDDING
    if any(k in low for k in (".grad", "grad_")):
        return TensorRole.GRADIENT
    if any(k in low for k in ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "softmax")):
        if "weight" in low or "bias" in low:
            return TensorRole.WEIGHT
        return TensorRole.ATTENTION
    if any(k in low for k in ("weight", "bias", "proj", "norm.weight")):
        return TensorRole.WEIGHT
    if any(k in low for k in ("act", "hidden", "out", "resid")):
        return TensorRole.ACTIVATION
    return default


def default_metadata_for_role(
    role: TensorRole,
    *,
    shape: Tuple[int, ...] = (),
    dtype_str: str = "float32",
    name: str = "",
    allow_lossy: bool = False,
    precision_policy: Optional[PrecisionPolicy] = None,
) -> TensorMetadata:
    """Construct safe default metadata (lossless unless lossy is explicitly requested)."""
    if not allow_lossy:
        pol = PrecisionPolicy.LOSSLESS_STRICT
        lossless = True
    else:
        lossless = False
        if precision_policy is not None:
            pol = precision_policy
        elif role in (TensorRole.WEIGHT, TensorRole.EMBEDDING):
            pol = PrecisionPolicy.NF4_GROUPED
        elif role in (TensorRole.KV_CACHE, TensorRole.ACTIVATION, TensorRole.ATTENTION):
            pol = PrecisionPolicy.FP8_E4M3
        elif role == TensorRole.OPTIMIZER_STATE:
            pol = PrecisionPolicy.INT8_PER_BLOCK
        else:
            pol = PrecisionPolicy.LOSSLESS_STRICT
            lossless = True

    return TensorMetadata(
        role=role,
        lossless_required=lossless,
        precision_policy=pol,
        dtype_str=dtype_str,
        shape=tuple(shape),
        name=name,
    )
