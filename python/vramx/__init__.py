from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import functools
import math
import os
import weakref
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


VRAMX_DOMAIN_U32 = 0
VRAMX_DOMAIN_I32 = 1
VRAMX_DOMAIN_F32 = 2

VRAMX_HINT_AUTO = 0
VRAMX_HINT_UNCOMPRESSED = 1
VRAMX_HINT_FORCE_COMPRESSED = 2

VRAMX_EXTENT_AUTO = 0
VRAMX_EXTENT_4KB = 1
VRAMX_EXTENT_64KB = 2
VRAMX_EXTENT_256KB = 3


class VramxConfigC(ctypes.Structure):
    _fields_ = [
        ("max_virtual_pages", ctypes.c_uint32),
        ("zone2_superslabs", ctypes.c_uint32),
        ("zone1_frames", ctypes.c_uint32),
        ("host_pool_bytes", ctypes.c_uint64),
        ("disk_pool_bytes", ctypes.c_uint64),
        ("disk_pool_path", ctypes.c_char_p),
        ("source_dir", ctypes.c_char_p),
        ("staging_bytes", ctypes.c_uint32),
        ("evict_staging_bytes", ctypes.c_uint32),
        ("max_staging_pages", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("enable_native_fast_path", ctypes.c_uint8),
        ("use_primary_context", ctypes.c_uint8),
    ]


class VramxStatsC(ctypes.Structure):
    _fields_ = [
        ("zone1_checkouts", ctypes.c_uint64),
        ("zone1_flushes", ctypes.c_uint64),
        ("host_evictions", ctypes.c_uint64),
        ("host_prefetches", ctypes.c_uint64),
        ("host_pool_used_bytes", ctypes.c_uint64),
        ("disk_write_bytes", ctypes.c_uint64),
        ("disk_read_bytes", ctypes.c_uint64),
        ("disk_write_ops", ctypes.c_uint64),
        ("disk_read_ops", ctypes.c_uint64),
        ("peak_disk_used_bytes", ctypes.c_uint64),
        ("native_direct_bytes", ctypes.c_uint64),
        ("demotion_count", ctypes.c_uint64),
        ("pte_rollbacks", ctypes.c_uint64),
        ("reclaimed_slabs", ctypes.c_uint64),
        ("zone2_total_superslabs", ctypes.c_uint32),
        ("free_zone2_superslabs", ctypes.c_uint32),
        ("host_backed_pages", ctypes.c_uint32),
        ("disk_backed_pages", ctypes.c_uint32),
        ("runtime_errors", ctypes.c_uint32),
        ("last_status", ctypes.c_int32),
        ("virtualized_active", ctypes.c_uint8),
        ("io_uring_active", ctypes.c_uint8),
    ]


class VramxError(RuntimeError):
    def __init__(self, code: int, msg: str) -> None:
        super().__init__(f"vramx error {code}: {msg}")
        self.code = code


_LIB: Optional[ctypes.CDLL] = None
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    candidates = []
    env_path = os.environ.get("VRAMX_LIB_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.extend([
        str(_REPO_ROOT / "build" / "libvramx.so"),
        "/tmp/vramx/libvramx.so",
        str(Path(__file__).resolve().parent / "libvramx.so"),
    ])
    sys_found = ctypes.util.find_library("vramx")
    if sys_found:
        candidates.append(sys_found)

    chosen = None
    for path in candidates:
        if path and os.path.exists(path):
            chosen = path
            break
    if chosen is None:
        raise FileNotFoundError(
            "Could not locate libvramx.so (build via `make shared` or set VRAMX_LIB_PATH). "
            f"Searched: {candidates}"
        )

    lib = ctypes.CDLL(chosen)
    lib.vramx_default_config.argtypes = [ctypes.POINTER(VramxConfigC)]
    lib.vramx_default_config.restype = None

    lib.vramx_runtime_create.argtypes = [ctypes.POINTER(VramxConfigC), ctypes.POINTER(ctypes.c_void_p)]
    lib.vramx_runtime_create.restype = ctypes.c_int32

    lib.vramx_runtime_destroy.argtypes = [ctypes.c_void_p]
    lib.vramx_runtime_destroy.restype = None

    lib.vramx_runtime_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(VramxStatsC)]
    lib.vramx_runtime_stats.restype = ctypes.c_int32

    lib.vramx_buffer_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.vramx_buffer_alloc.restype = ctypes.c_int32

    lib.vramx_buffer_free.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.vramx_buffer_free.restype = None

    lib.vramx_buffer_upload.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
    ]
    lib.vramx_buffer_upload.restype = ctypes.c_int32

    lib.vramx_buffer_download.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t
    ]
    lib.vramx_buffer_download.restype = ctypes.c_int32

    lib.vramx_buffer_upload_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t
    ]
    lib.vramx_buffer_upload_cuda.restype = ctypes.c_int32

    lib.vramx_buffer_download_cuda.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t
    ]
    lib.vramx_buffer_download_cuda.restype = ctypes.c_int32

    lib.vramx_buffer_acquire_native_cuda_ptr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.vramx_buffer_acquire_native_cuda_ptr.restype = ctypes.c_int32

    lib.vramx_buffer_release_native_cuda_ptr.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint8
    ]
    lib.vramx_buffer_release_native_cuda_ptr.restype = None

    lib.vramx_c_status_string.argtypes = [ctypes.c_int32]
    lib.vramx_c_status_string.restype = ctypes.c_char_p

    _LIB = lib
    return _LIB


def _check_status(lib: ctypes.CDLL, rc: int) -> None:
    if rc != 0:
        raw = lib.vramx_c_status_string(rc)
        msg = raw.decode("utf-8", errors="replace") if raw else "UNKNOWN"
        raise VramxError(rc, msg)


def _hint_to_c(hint: Union[str, int]) -> int:
    if isinstance(hint, int):
        return hint
    key = hint.strip().lower()
    mapping = {
        "auto": VRAMX_HINT_AUTO,
        "uncompressed": VRAMX_HINT_UNCOMPRESSED,
        "force_compressed": VRAMX_HINT_FORCE_COMPRESSED,
    }
    if key not in mapping:
        raise ValueError(f"Unknown compression hint: {hint!r}")
    return mapping[key]


def _extent_to_c(extent: Union[str, int]) -> int:
    if isinstance(extent, int):
        return extent
    key = extent.strip().lower()
    mapping = {
        "auto": VRAMX_EXTENT_AUTO,
        "4kb": VRAMX_EXTENT_4KB,
        "page_4kb": VRAMX_EXTENT_4KB,
        "64kb": VRAMX_EXTENT_64KB,
        "extent_64kb": VRAMX_EXTENT_64KB,
        "256kb": VRAMX_EXTENT_256KB,
        "extent_256kb": VRAMX_EXTENT_256KB,
    }
    if key not in mapping:
        raise ValueError(f"Unknown extent hint: {extent!r}")
    return mapping[key]


def _domain_for_dtype(dtype: Any, domain: Optional[Union[str, int]]) -> int:
    if domain is not None:
        if isinstance(domain, int):
            return domain
        key = domain.strip().lower()
        return {"u32": VRAMX_DOMAIN_U32, "i32": VRAMX_DOMAIN_I32, "f32": VRAMX_DOMAIN_F32}[key]
    if torch is not None:
        if dtype == torch.float32:
            return VRAMX_DOMAIN_F32
        if dtype in (torch.int32, torch.int16, torch.int8, torch.int64):
            return VRAMX_DOMAIN_I32
    return VRAMX_DOMAIN_U32


def _cai_typestr_for_dtype(dtype: Any) -> Tuple[str, Optional[Any]]:
    if torch is not None:
        if dtype == torch.float32:
            return "<f4", None
        if dtype == torch.float16:
            return "<f2", None
        if dtype == torch.bfloat16:
            return "<u2", torch.bfloat16
        if dtype == torch.int32:
            return "<i4", None
        if dtype == torch.int64:
            return "<i8", None
        if dtype == torch.int16:
            return "<i2", None
        if dtype == torch.int8:
            return "<i1", None
        if dtype == torch.uint8:
            return "<u1", None
        if dtype == torch.bool:
            return "|b1", None
    raise TypeError(f"Unsupported tensor dtype for CUDA array interface: {dtype}")


class _CudaArrayView:
    def __init__(self, ptr: int, shape: Tuple[int, ...], typestr: str, readonly: bool = False) -> None:
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": typestr,
            "data": (int(ptr), bool(readonly)),
            "version": 3,
        }


class Runtime:
    """Python wrapper around libvramx C runtime with primary-context CUDA interop."""

    def __init__(
        self,
        *,
        zone2_mb: Optional[int] = None,
        zone1_mb: Optional[int] = None,
        host_gb: float = 1.0,
        disk_gb: float = 0.0,
        disk_path: str = "/tmp/vramx_nvme_swap.bin",
        source_dir: Optional[str] = None,
        max_virtual_pages: int = 8388608,
        staging_mb: int = 4,
        device_id: int = 0,
        enable_native_fast_path: bool = True,
        use_primary_context: bool = True,
        mode: str = "adaptive",
        ai_config: Optional[Any] = None,
    ) -> None:
        valid_modes = {"adaptive", "lossless", "native_fast"}
        norm_mode = str(mode).strip().lower()
        if norm_mode not in valid_modes:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(valid_modes)}")
        self.mode = norm_mode
        if use_primary_context and torch is not None and torch.cuda.is_available():
            # Ensure PyTorch initializes the CUDA primary context on device_id before retaining
            with torch.cuda.device(device_id):
                torch.cuda.init()
                _ = torch.empty((1,), dtype=torch.uint8, device=f"cuda:{device_id}")

        self._lib = _load_library()
        cfg = VramxConfigC()
        self._lib.vramx_default_config(ctypes.byref(cfg))
        cfg.max_virtual_pages = int(max_virtual_pages)
        cfg.zone2_superslabs = 0 if zone2_mb is None else int(zone2_mb) * 4
        if zone1_mb is not None:
            cfg.zone1_frames = int(zone1_mb) * 256
        cfg.host_pool_bytes = int(host_gb * (1024 ** 3))
        cfg.disk_pool_bytes = int(disk_gb * (1024 ** 3))
        self._disk_path_bytes = disk_path.encode("utf-8") if disk_path else b""
        cfg.disk_pool_path = self._disk_path_bytes if self._disk_path_bytes else None
        resolved_src = source_dir or str(_REPO_ROOT)
        self._src_dir_bytes = resolved_src.encode("utf-8")
        cfg.source_dir = self._src_dir_bytes
        cfg.staging_bytes = int(staging_mb) * 1024 * 1024
        cfg.evict_staging_bytes = int(staging_mb) * 1024 * 1024
        cfg.max_staging_pages = max(256, int(staging_mb) * 256)
        cfg.device_id = int(device_id)
        cfg.enable_native_fast_path = 1 if enable_native_fast_path else 0
        cfg.use_primary_context = 1 if use_primary_context else 0

        handle = ctypes.c_void_p()
        rc = self._lib.vramx_runtime_create(ctypes.byref(cfg), ctypes.byref(handle))
        _check_status(self._lib, rc)
        self._handle = handle
        self._device_id = int(device_id)
        self._closed = False
        self._finalizer = weakref.finalize(self, _destroy_runtime_handle, self._lib, handle)
        self._ai_config: Optional[Any] = ai_config
        self._ai_controller: Optional[Any] = None
        self._training_settings: Dict[str, Any] = {
            "activation_offloading": True,
            "optimizer_offloading": True,
            "mixed_precision": False,
            "allow_lossy_activations": False,
        }
        self._inference_settings: Dict[str, Any] = {
            "kv_cache_compression": True,
            "adaptive_prefetching": True,
            "recent_kv_tokens": 32,
            "warm_kv_tokens": 128,
            "kv_precision": "fp16",
        }
        if ai_config is not None:
            self.enable_ai_optimization(ai_config)

    @property
    def handle(self) -> ctypes.c_void_p:
        if self._closed or not self._handle:
            raise RuntimeError("vramx.Runtime has been closed")
        return self._handle

    def stats(self) -> Dict[str, Any]:
        st = VramxStatsC()
        rc = self._lib.vramx_runtime_stats(self.handle, ctypes.byref(st))
        _check_status(self._lib, rc)
        return {
            "zone1_checkouts": int(st.zone1_checkouts),
            "zone1_flushes": int(st.zone1_flushes),
            "host_evictions": int(st.host_evictions),
            "host_prefetches": int(st.host_prefetches),
            "host_pool_used_bytes": int(st.host_pool_used_bytes),
            "disk_write_bytes": int(st.disk_write_bytes),
            "disk_read_bytes": int(st.disk_read_bytes),
            "disk_write_ops": int(st.disk_write_ops),
            "disk_read_ops": int(st.disk_read_ops),
            "peak_disk_used_bytes": int(st.peak_disk_used_bytes),
            "native_direct_bytes": int(st.native_direct_bytes),
            "demotion_count": int(st.demotion_count),
            "pte_rollbacks": int(st.pte_rollbacks),
            "reclaimed_slabs": int(st.reclaimed_slabs),
            "zone2_total_superslabs": int(st.zone2_total_superslabs),
            "free_zone2_superslabs": int(st.free_zone2_superslabs),
            "host_backed_pages": int(st.host_backed_pages),
            "disk_backed_pages": int(st.disk_backed_pages),
            "runtime_errors": int(st.runtime_errors),
            "last_status": int(st.last_status),
            "virtualized_active": bool(st.virtualized_active),
            "io_uring_active": bool(st.io_uring_active),
        }

    def device_info(self) -> Dict[str, Any]:
        """Query live GPU topology and runtime capabilities without hardcoded assumptions."""
        info: Dict[str, Any] = {
            "device_id": self._device_id,
            "mode": self.mode,
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        }
        if torch is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(self._device_id)
            free_b, total_b = torch.cuda.mem_get_info(self._device_id)
            info.update({
                "name": str(props.name),
                "compute_capability": f"{props.major}.{props.minor}",
                "total_vram_bytes": int(total_b),
                "free_vram_bytes": int(free_b),
                "multi_processor_count": int(props.multi_processor_count),
            })
        return info

    @property
    def ai_controller(self) -> Any:
        if self._ai_controller is None:
            return self.enable_ai_optimization(self._ai_config)
        return self._ai_controller

    def enable_ai_optimization(self, config: Optional[Any] = None) -> Any:
        """Enable the 4-tier AI memory controller with hardware-scaled defaults."""
        if torch is None:
            raise RuntimeError("PyTorch is required for VRAMX-AI optimization")
        from .config import VramxAIConfig
        from .controller import UnifiedMemoryController
        from .scheduler import EvictionPolicy

        if config is None:
            if self._ai_config is None:
                # Dynamically derive conservative defaults from observed GPU memory instead of hardcoding.
                cfg = VramxAIConfig(mode=self.mode)
                if torch.cuda.is_available():
                    total_mb = int(torch.cuda.get_device_properties(self._device_id).total_memory // (1024 ** 2))
                    cfg.zone1_mb = max(128, min(2048, int(total_mb * 0.25)))
                    cfg.zone2_mb = max(256, min(4096, int(total_mb * 0.35)))
                self._ai_config = cfg
        else:
            self._ai_config = config

        cfg = self._ai_config
        if self._ai_controller is None:
            ev_policy = EvictionPolicy(cfg.eviction_policy.strip().lower())
            self._ai_controller = UnifiedMemoryController(
                zone1_budget_bytes=int(cfg.zone1_mb) * 1024 * 1024,
                zone2_budget_bytes=int(cfg.zone2_mb) * 1024 * 1024,
                host_budget_bytes=int(cfg.zone3_mb) * 1024 * 1024,
                ssd_budget_bytes=int(cfg.zone4_mb) * 1024 * 1024,
                eviction_policy=ev_policy,
                verify_integrity=bool(cfg.verify_integrity),
                vramx_runtime=self,
                device_id=self._device_id,
            )
            self._training_settings.update({
                "activation_offloading": bool(cfg.activation_offloading),
                "optimizer_offloading": bool(cfg.optimizer_offloading),
                "mixed_precision": bool(cfg.mixed_precision),
            })
            self._inference_settings.update({
                "kv_cache_compression": bool(cfg.kv_cache_compression),
                "adaptive_prefetching": bool(cfg.adaptive_prefetching),
                "recent_kv_tokens": int(cfg.recent_kv_tokens),
                "warm_kv_tokens": int(cfg.warm_kv_tokens),
                "kv_precision": str(cfg.default_precision),
            })
        return self._ai_controller

    def configure_training(
        self,
        *,
        activation_offloading: bool = True,
        optimizer_offloading: bool = True,
        mixed_precision: bool = False,
        allow_lossy_activations: bool = False,
    ) -> Dict[str, Any]:
        """Configure AI training offloading policies on the unified memory controller."""
        self.enable_ai_optimization()
        if allow_lossy_activations and self.mode == "lossless":
            raise ValueError("Cannot enable lossy activations while Runtime mode='lossless'")
        self._training_settings = {
            "activation_offloading": bool(activation_offloading),
            "optimizer_offloading": bool(optimizer_offloading),
            "mixed_precision": bool(mixed_precision),
            "allow_lossy_activations": bool(allow_lossy_activations),
        }
        if self._ai_config is not None:
            self._ai_config.activation_offloading = bool(activation_offloading)
            self._ai_config.optimizer_offloading = bool(optimizer_offloading)
            self._ai_config.mixed_precision = bool(mixed_precision)
        return dict(self._training_settings)

    def configure_inference(
        self,
        *,
        kv_cache_compression: bool = True,
        adaptive_prefetching: bool = True,
        recent_kv_tokens: int = 32,
        warm_kv_tokens: int = 128,
        kv_precision: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Configure LLM inference KV-cache residency and prefetch settings."""
        self.enable_ai_optimization()
        resolved_prec = kv_precision or self._inference_settings.get("kv_precision", "fp16")
        if self.mode == "lossless" and str(resolved_prec).lower() in ("int8", "int8_per_block", "fp8", "fp8_e4m3", "nf4", "nf4_grouped"):
            raise ValueError("Lossy KV precision cannot be configured when Runtime mode='lossless'")
        self._inference_settings = {
            "kv_cache_compression": bool(kv_cache_compression),
            "adaptive_prefetching": bool(adaptive_prefetching),
            "recent_kv_tokens": int(recent_kv_tokens),
            "warm_kv_tokens": int(warm_kv_tokens),
            "kv_precision": str(resolved_prec),
        }
        if self._ai_config is not None:
            self._ai_config.kv_cache_compression = bool(kv_cache_compression)
            self._ai_config.adaptive_prefetching = bool(adaptive_prefetching)
            self._ai_config.recent_kv_tokens = int(recent_kv_tokens)
            self._ai_config.warm_kv_tokens = int(warm_kv_tokens)
        return dict(self._inference_settings)

    def ai_saved_tensors_hooks(self, *, min_bytes: int = 4096):
        """Return AI-aware autograd activation offloading context using current training policy."""
        from .metadata import MemoryTier, PrecisionPolicy
        from .training import ai_saved_tensors_hooks

        ctrl = self.ai_controller
        allow_lossy = bool(self._training_settings.get("allow_lossy_activations", False)) and self.mode != "lossless"
        prec = PrecisionPolicy.AUTO_ADAPTIVE if allow_lossy else PrecisionPolicy.LOSSLESS_STRICT
        return ai_saved_tensors_hooks(
            ctrl,
            allow_lossy=allow_lossy,
            precision_policy=prec,
            preferred_tier=MemoryTier.ZONE3_HOST_RAM,
            min_bytes=min_bytes,
        )

    def create_optimizer(
        self,
        params: Iterable[Any],
        *,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        quantize_states: bool = False,
    ) -> Any:
        """Create a PagedAdamW optimizer wired into this Runtime's UnifiedMemoryController."""
        from .training import PagedAdamW

        ctrl = self.ai_controller
        if quantize_states and self.mode == "lossless":
            raise ValueError("Cannot quantize optimizer states when Runtime mode='lossless'")
        return PagedAdamW(
            params,
            controller=ctrl,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            quantize_states=quantize_states,
        )

    def create_kv_cache(self, num_layers: int, *, block_size: int = 16) -> Any:
        """Create a PagedKVCache configured from runtime inference settings."""
        from .kv_cache import PagedKVCache
        from .metadata import PrecisionPolicy

        ctrl = self.ai_controller
        prec_str = str(self._inference_settings.get("kv_precision", "fp16")).lower()
        prec_map = {
            "fp16": PrecisionPolicy.LOSSLESS_STRICT,
            "fp32": PrecisionPolicy.LOSSLESS_STRICT,
            "lossless": PrecisionPolicy.LOSSLESS_STRICT,
            "int8": PrecisionPolicy.INT8_PER_BLOCK,
            "int8_per_block": PrecisionPolicy.INT8_PER_BLOCK,
            "fp8": PrecisionPolicy.FP8_E4M3,
            "fp8_e4m3": PrecisionPolicy.FP8_E4M3,
            "nf4": PrecisionPolicy.NF4_GROUPED,
            "nf4_grouped": PrecisionPolicy.NF4_GROUPED,
        }
        policy = prec_map.get(prec_str, PrecisionPolicy.LOSSLESS_STRICT)
        allow_lossy = (policy != PrecisionPolicy.LOSSLESS_STRICT) and self.mode != "lossless"
        return PagedKVCache(
            num_layers=num_layers,
            controller=ctrl,
            block_size=block_size,
            recent_tokens=int(self._inference_settings.get("recent_kv_tokens", 32)),
            warm_tokens=int(self._inference_settings.get("warm_kv_tokens", 128)),
            kv_quant_policy=policy if allow_lossy else PrecisionPolicy.LOSSLESS_STRICT,
            allow_lossy_warm_cold=allow_lossy,
            device=f"cuda:{self._device_id}" if (torch is not None and torch.cuda.is_available()) else "cpu",
        )

    def ai_stats(self) -> Dict[str, Any]:
        """Combined C runtime + VRAMX-AI 4-tier controller observability snapshot."""
        out: Dict[str, Any] = {
            "device": self.device_info(),
            "c_runtime": self.stats(),
            "training_config": dict(self._training_settings),
            "inference_config": dict(self._inference_settings),
            "ai_enabled": self._ai_controller is not None,
        }
        if self._ai_controller is not None:
            out["controller"] = self._ai_controller.stats()
        return out

    def close(self) -> None:
        if not self._closed:
            if self._ai_controller is not None:
                self._ai_controller.close()
                self._ai_controller = None
            self._closed = True
            self._finalizer()
            self._handle = ctypes.c_void_p(None)

    def shutdown(self) -> None:
        self.close()

    def __enter__(self) -> "Runtime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _destroy_runtime_handle(lib: ctypes.CDLL, handle: ctypes.c_void_p) -> None:
    if handle and handle.value:
        lib.vramx_runtime_destroy(handle)


def _free_buffer_finalizer(rt: Runtime, buf_id: int) -> None:
    if not rt._closed and rt._handle and rt._handle.value:
        rt._lib.vramx_buffer_free(rt._handle, int(buf_id))


class VramxBuffer:
    def __init__(
        self,
        runtime: Runtime,
        buffer_id: int,
        shape: Tuple[int, ...],
        dtype: Any,
        nbytes: int,
    ) -> None:
        self.runtime = runtime
        self.buffer_id = int(buffer_id)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.nbytes = int(nbytes)
        self._freed = False
        self._finalizer = weakref.finalize(self, _free_buffer_finalizer, runtime, self.buffer_id)

    def upload(self, tensor: Any, byte_offset: int = 0) -> None:
        if self._freed:
            raise RuntimeError("VramxBuffer has been freed")
        if torch is not None and isinstance(tensor, torch.Tensor):
            t = tensor.detach().contiguous()
            nbytes = int(t.numel() * t.element_size())
            if nbytes == 0:
                return
            if t.is_cuda:
                torch.cuda.current_stream(t.device).synchronize()
                rc = self.runtime._lib.vramx_buffer_upload_cuda(
                    self.runtime.handle, self.buffer_id, int(t.data_ptr()), nbytes, int(byte_offset)
                )
            else:
                rc = self.runtime._lib.vramx_buffer_upload(
                    self.runtime.handle, self.buffer_id, ctypes.c_void_p(int(t.data_ptr())), nbytes, int(byte_offset)
                )
            _check_status(self.runtime._lib, rc)
            return

        # Fallback for NumPy / buffer protocol
        mv = memoryview(tensor).cast("B")
        buf = (ctypes.c_uint8 * mv.nbytes).from_buffer(mv)
        rc = self.runtime._lib.vramx_buffer_upload(
            self.runtime.handle, self.buffer_id, ctypes.cast(buf, ctypes.c_void_p), mv.nbytes, int(byte_offset)
        )
        _check_status(self.runtime._lib, rc)

    def download(self, out: Optional[Any] = None, device: str = "cuda", byte_offset: int = 0) -> Any:
        if self._freed:
            raise RuntimeError("VramxBuffer has been freed")
        if torch is None:
            raise RuntimeError("PyTorch is required for VramxBuffer.download without host buffer")
        if out is None:
            dev = f"cuda:{self.runtime._device_id}" if device == "cuda" else device
            out = torch.empty(self.shape, dtype=self.dtype, device=dev)
        if self.nbytes == 0:
            return out
        if not out.is_contiguous():
            raise ValueError("Destination tensor must be contiguous")
        if out.is_cuda:
            torch.cuda.current_stream(out.device).synchronize()
            rc = self.runtime._lib.vramx_buffer_download_cuda(
                self.runtime.handle, self.buffer_id, int(out.data_ptr()), self.nbytes, int(byte_offset)
            )
        else:
            rc = self.runtime._lib.vramx_buffer_download(
                self.runtime.handle, self.buffer_id, ctypes.c_void_p(int(out.data_ptr())), self.nbytes, int(byte_offset)
            )
        _check_status(self.runtime._lib, rc)
        return out

    @contextlib.contextmanager
    def acquire_cuda_tensor(self, dirty_writeback: bool = False) -> Iterator[Any]:
        if torch is None:
            raise RuntimeError("PyTorch is required for acquire_cuda_tensor")
        if self._freed:
            raise RuntimeError("VramxBuffer has been freed")
        ptr = ctypes.c_uint64(0)
        sz = ctypes.c_size_t(0)
        rc = self.runtime._lib.vramx_buffer_acquire_native_cuda_ptr(
            self.runtime.handle, self.buffer_id, ctypes.byref(ptr), ctypes.byref(sz)
        )
        _check_status(self.runtime._lib, rc)
        try:
            typestr, cast_dtype = _cai_typestr_for_dtype(self.dtype)
            view_obj = _CudaArrayView(ptr.value, self.shape, typestr, readonly=not dirty_writeback)
            t = torch.as_tensor(view_obj, device=f"cuda:{self.runtime._device_id}")
            if cast_dtype is not None:
                t = t.view(cast_dtype)
            yield t
            if dirty_writeback:
                torch.cuda.current_stream(t.device).synchronize()
        finally:
            self.runtime._lib.vramx_buffer_release_native_cuda_ptr(
                self.runtime.handle, self.buffer_id, ptr.value, 1 if dirty_writeback else 0
            )

    def free(self) -> None:
        if not self._freed:
            self._freed = True
            self._finalizer()

    def close(self) -> None:
        self.free()


def allocate(
    runtime: Runtime,
    shape: Sequence[int],
    dtype: Any = None,
    hint: Union[str, int] = "auto",
    domain: Optional[Union[str, int]] = None,
    extent: Union[str, int] = "auto",
) -> VramxBuffer:
    if dtype is None:
        if torch is None:
            raise ValueError("dtype must be specified when PyTorch is unavailable")
        dtype = torch.float32
    shape_t = tuple(int(s) for s in shape)
    numel = math.prod(shape_t) if shape_t else 1
    elem_size = int(torch.empty((), dtype=dtype).element_size()) if torch is not None else 4
    nbytes = numel * elem_size

    buf_id = ctypes.c_uint32(0)
    rc = runtime._lib.vramx_buffer_alloc(
        runtime.handle,
        nbytes,
        _domain_for_dtype(dtype, domain),
        _hint_to_c(hint),
        _extent_to_c(extent),
        ctypes.byref(buf_id),
    )
    _check_status(runtime._lib, rc)
    return VramxBuffer(runtime, buf_id.value, shape_t, dtype, nbytes)


def saved_tensors_hooks(
    runtime: Runtime,
    hint: Union[str, int] = "auto",
    min_bytes: int = 4096,
):
    """PyTorch autograd saved_tensors_hooks context manager offloading activations via libvramx."""
    if torch is None:
        raise RuntimeError("PyTorch is required for vramx.saved_tensors_hooks")

    def pack_hook(tensor: Any) -> Tuple[str, Any]:
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
            return ("raw", tensor)
        nbytes = int(tensor.numel() * tensor.element_size())
        if nbytes < min_bytes:
            return ("raw", tensor)
        if isinstance(tensor, torch.nn.Parameter):
            return ("raw", tensor)

        vbuf = allocate(runtime, tensor.shape, dtype=tensor.dtype, hint=hint)
        vbuf.upload(tensor)
        return ("vramx", vbuf, str(tensor.device))

    def unpack_hook(packed: Tuple[Any, ...]) -> Any:
        tag = packed[0]
        if tag == "raw":
            return packed[1]
        _, vbuf, dev_str = packed
        return vbuf.download(device=dev_str)

    return torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)


if torch is not None:

    class OffloadedSequential(torch.nn.Sequential):
        """torch.nn.Sequential running inside vramx.saved_tensors_hooks during training forward/backward."""

        def __init__(
            self,
            *args: Any,
            runtime: Runtime,
            hint: Union[str, int] = "auto",
            min_bytes: int = 4096,
        ) -> None:
            super().__init__(*args)
            self.vramx_runtime = runtime
            self.vramx_hint = hint
            self.vramx_min_bytes = int(min_bytes)

        def forward(self, input: Any) -> Any:  # type: ignore[override]
            with saved_tensors_hooks(
                self.vramx_runtime, hint=self.vramx_hint, min_bytes=self.vramx_min_bytes
            ):
                return super().forward(input)


    def offload_module(
        module: "torch.nn.Module",
        runtime: Runtime,
        hint: Union[str, int] = "auto",
        min_bytes: int = 4096,
    ) -> "torch.nn.Module":
        """Wrap module.forward cleanly so saved autograd activations offload through libvramx."""
        if getattr(module, "_vramx_offloaded", False):
            return module
        orig_forward = module.forward

        @functools.wraps(orig_forward)
        def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            with saved_tensors_hooks(runtime, hint=hint, min_bytes=min_bytes):
                return orig_forward(*args, **kwargs)

        module.forward = wrapped_forward  # type: ignore[method-assign]
        module._vramx_orig_forward = orig_forward  # type: ignore[attr-defined]
        module._vramx_offloaded = True  # type: ignore[attr-defined]
        return module

else:  # pragma: no cover

    class OffloadedSequential:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required for OffloadedSequential")

    def offload_module(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("PyTorch is required for offload_module")


from .config import VramxAIConfig, ZoneConfig
from . import integrations
from .metadata import (
    MemoryTier,
    PrecisionPolicy,
    TensorMetadata,
    TensorRole,
    default_metadata_for_role,
    infer_role_from_name,
)
from .scheduler import EvictionPolicy, EvictionScheduler, PrefetchScheduler, TrackedObjectState

if torch is not None:
    from .codecs import CodecId, CodecPolicyEngine, CodecTelemetry, CompressedBlob, DataStats, analyze_tensor
    from .controller import TensorRecord, UnifiedMemoryController, Zone4DiskStore
    from .inference import LLMInferenceEngine, OffloadedCausalAttentionBlock
    from .kv_cache import KVBlockRef, PagedKVCache
    from .quantization import (
        QuantMetadata,
        QuantizedTensor,
        dequantize_fp8,
        dequantize_int8,
        dequantize_nf4,
        measure_reconstruction_error,
        quantize_fp8,
        quantize_int8,
        quantize_nf4,
    )
    from .training import PagedAdamW, TrainingTelemetry, ai_saved_tensors_hooks

__all__ = [
    "Runtime",
    "VramxBuffer",
    "VramxError",
    "OffloadedSequential",
    "allocate",
    "saved_tensors_hooks",
    "offload_module",
    "VramxAIConfig",
    "ZoneConfig",
    "TensorRole",
    "MemoryTier",
    "PrecisionPolicy",
    "TensorMetadata",
    "infer_role_from_name",
    "default_metadata_for_role",
    "EvictionPolicy",
    "EvictionScheduler",
    "PrefetchScheduler",
    "TrackedObjectState",
    "CodecId",
    "CodecPolicyEngine",
    "CodecTelemetry",
    "CompressedBlob",
    "DataStats",
    "analyze_tensor",
    "Zone4DiskStore",
    "TensorRecord",
    "UnifiedMemoryController",
    "PagedAdamW",
    "TrainingTelemetry",
    "ai_saved_tensors_hooks",
    "KVBlockRef",
    "PagedKVCache",
    "OffloadedCausalAttentionBlock",
    "LLMInferenceEngine",
    "integrations",
    "QuantMetadata",
    "QuantizedTensor",
    "quantize_int8",
    "dequantize_int8",
    "quantize_fp8",
    "dequantize_fp8",
    "quantize_nf4",
    "dequantize_nf4",
    "measure_reconstruction_error",
    "VRAMX_DOMAIN_U32",
    "VRAMX_DOMAIN_I32",
    "VRAMX_DOMAIN_F32",
    "VRAMX_HINT_AUTO",
    "VRAMX_HINT_UNCOMPRESSED",
    "VRAMX_HINT_FORCE_COMPRESSED",
    "VRAMX_EXTENT_AUTO",
    "VRAMX_EXTENT_4KB",
    "VRAMX_EXTENT_64KB",
    "VRAMX_EXTENT_256KB",
]
