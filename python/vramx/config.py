"""YAML-backed configuration schema for VRAMX-AI (only verified, active settings)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Union

import yaml

from .metadata import PrecisionPolicy
from .scheduler import EvictionPolicy


@dataclass
class ZoneConfig:
    enabled: bool = True
    compression: str = "adaptive"
    budget_mb: int = 1024


@dataclass
class VramxAIConfig:
    mode: str = "adaptive"  # "adaptive" | "lossless" | "native_fast"
    zone1_mb: int = 512
    zone2_mb: int = 1536
    zone3_mb: int = 4096
    zone4_mb: int = 16384
    zone2_compression: str = "adaptive"
    zone3_compression: str = "adaptive"
    zone4_compression: str = "zstd"
    activation_offloading: bool = True
    optimizer_offloading: bool = True
    mixed_precision: bool = False
    kv_cache_compression: bool = True
    adaptive_prefetching: bool = True
    recent_kv_tokens: int = 32
    warm_kv_tokens: int = 128
    quantization_enabled: bool = False
    default_precision: str = "fp16"  # "fp16" | "int8_per_block" | "fp8_e4m3" | "nf4_grouped"
    quant_group_size: int = 64
    lossless_default: bool = True
    verify_integrity: bool = True
    eviction_policy: str = "workload_aware"
    monitoring_enabled: bool = True

    def resolved_precision_policy(self) -> PrecisionPolicy:
        if not self.quantization_enabled or self.lossless_default:
            return PrecisionPolicy.LOSSLESS_STRICT
        m = self.default_precision.strip().lower()
        mapping = {
            "int8": PrecisionPolicy.INT8_PER_BLOCK,
            "int8_symmetric": PrecisionPolicy.INT8_SYMMETRIC,
            "int8_per_block": PrecisionPolicy.INT8_PER_BLOCK,
            "fp8": PrecisionPolicy.FP8_E4M3,
            "fp8_e4m3": PrecisionPolicy.FP8_E4M3,
            "nf4": PrecisionPolicy.NF4_GROUPED,
            "nf4_grouped": PrecisionPolicy.NF4_GROUPED,
            "fp16": PrecisionPolicy.LOSSLESS_STRICT,
        }
        return mapping.get(m, PrecisionPolicy.AUTO_ADAPTIVE)

    def resolved_eviction_policy(self) -> EvictionPolicy:
        return EvictionPolicy(self.eviction_policy.strip().lower())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vramx_ai": {
                "mode": self.mode,
                "memory": {
                    "zone1": {"enabled": True, "budget_mb": self.zone1_mb},
                    "zone2": {"enabled": True, "compression": self.zone2_compression, "budget_mb": self.zone2_mb},
                    "zone3": {"enabled": True, "compression": self.zone3_compression, "budget_mb": self.zone3_mb},
                    "zone4": {"enabled": True, "compression": self.zone4_compression, "budget_mb": self.zone4_mb},
                    "eviction_policy": self.eviction_policy,
                },
                "ai": {
                    "training": {
                        "activation_offloading": self.activation_offloading,
                        "optimizer_offloading": self.optimizer_offloading,
                        "mixed_precision": self.mixed_precision,
                    },
                    "inference": {
                        "kv_cache_compression": self.kv_cache_compression,
                        "adaptive_prefetching": self.adaptive_prefetching,
                        "recent_kv_tokens": self.recent_kv_tokens,
                        "warm_kv_tokens": self.warm_kv_tokens,
                    },
                },
                "quantization": {
                    "enabled": self.quantization_enabled,
                    "default_precision": self.default_precision,
                    "group_size": self.quant_group_size,
                },
                "safety": {
                    "lossless_default": self.lossless_default,
                    "verify_integrity": self.verify_integrity,
                },
                "monitoring": {"enabled": self.monitoring_enabled},
            }
        }

    def to_yaml(self, path: Union[str, Path]) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "VramxAIConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        root = raw.get("vramx_ai", raw)
        mem = root.get("memory", {})
        ai = root.get("ai", {})
        trn = ai.get("training", {})
        inf = ai.get("inference", {})
        q = root.get("quantization", {})
        s = root.get("safety", {})
        m = root.get("monitoring", {})
        return cls(
            mode=str(root.get("mode", "adaptive")),
            zone1_mb=int(mem.get("zone1", {}).get("budget_mb", 512)),
            zone2_mb=int(mem.get("zone2", {}).get("budget_mb", 1536)),
            zone3_mb=int(mem.get("zone3", {}).get("budget_mb", 4096)),
            zone4_mb=int(mem.get("zone4", {}).get("budget_mb", 16384)),
            zone2_compression=str(mem.get("zone2", {}).get("compression", "adaptive")),
            zone3_compression=str(mem.get("zone3", {}).get("compression", "adaptive")),
            zone4_compression=str(mem.get("zone4", {}).get("compression", "zstd")),
            eviction_policy=str(mem.get("eviction_policy", "workload_aware")),
            activation_offloading=bool(trn.get("activation_offloading", True)),
            optimizer_offloading=bool(trn.get("optimizer_offloading", True)),
            mixed_precision=bool(trn.get("mixed_precision", False)),
            kv_cache_compression=bool(inf.get("kv_cache_compression", True)),
            adaptive_prefetching=bool(inf.get("adaptive_prefetching", True)),
            recent_kv_tokens=int(inf.get("recent_kv_tokens", 32)),
            warm_kv_tokens=int(inf.get("warm_kv_tokens", 128)),
            quantization_enabled=bool(q.get("enabled", False)),
            default_precision=str(q.get("default_precision", "fp16")),
            quant_group_size=int(q.get("group_size", 64)),
            lossless_default=bool(s.get("lossless_default", True)),
            verify_integrity=bool(s.get("verify_integrity", True)),
            monitoring_enabled=bool(m.get("enabled", True)),
        )
