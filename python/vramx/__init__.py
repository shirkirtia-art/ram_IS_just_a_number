from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import functools
import math
import os
import weakref
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union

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
    ) -> None:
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

    def close(self) -> None:
        if not self._closed:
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


__all__ = [
    "Runtime",
    "VramxBuffer",
    "VramxError",
    "OffloadedSequential",
    "allocate",
    "saved_tensors_hooks",
    "offload_module",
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
