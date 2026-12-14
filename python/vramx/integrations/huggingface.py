"""Real Hugging Face Transformers & SafeTensors integration for VRAMX-AI.

Supports:
- AutoModelForCausalLM loading & transparent wrapping (`enabled=False` preserves native behavior).
- `VramxDynamicCache(Cache)` drop-in replacement for `transformers.DynamicCache` backed by
  4-tier `PagedKVCache` (recent Zone 1 GPU, warm Zone 2 lossless/FP8/INT8, cold Zone 3/4 Host/SSD).
- Full `model.generate(...)`, KV-cache reuse, multi-turn extension, crop, and beam reordering.
- Autograd activation offloading (`ai_saved_tensors_hooks`), optional transformer-layer weight
  offloading, and `PagedAdamW` training integration.
- Full SafeTensors checkpoint save/reload & optimizer/LR-scheduler resume.
"""

from __future__ import annotations

import contextlib
import gc
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..controller import UnifiedMemoryController
from ..kv_cache import PagedKVCache
from ..metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole, infer_role_from_name
from ..training import ai_saved_tensors_hooks


def _import_transformers():
    """Import `transformers` cleanly, guarding against mismatched local `torchvision` wheels."""
    import transformers
    import transformers.utils as tu
    import transformers.utils.import_utils as iu

    try:
        import torchvision  # noqa: F401
    except (RuntimeError, OSError, ImportError):
        tu.is_torchvision_available = lambda: False
        iu.is_torchvision_available = lambda: False
    return transformers


_tf = _import_transformers()
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache  # noqa: E402


class VramxDynamicLayer(CacheLayerMixin):
    """Single transformer layer cache slot backed by `PagedKVCache` (4-tier residency)."""

    is_sliding = False
    is_croppable = True
    supports_early_init = False

    def __init__(self, paged_kv: PagedKVCache, layer_idx: int) -> None:
        self.paged_kv = paged_kv
        self.layer_idx = int(layer_idx)
        self.device: Optional[torch.device] = None
        self.dtype: Optional[torch.dtype] = None
        self._batch_size: int = -1
        self.is_initialized = False

    @property
    def keys(self) -> Optional[torch.Tensor]:
        if not self.is_initialized or self.get_seq_length() == 0:
            return None
        k, _ = self.paged_kv.get_kv(self.layer_idx)
        return k

    @keys.setter
    def keys(self, val: Optional[torch.Tensor]) -> None:
        return

    @property
    def values(self) -> Optional[torch.Tensor]:
        if not self.is_initialized or self.get_seq_length() == 0:
            return None
        _, v = self.paged_kv.get_kv(self.layer_idx)
        return v

    @values.setter
    def values(self, val: Optional[torch.Tensor]) -> None:
        return

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self._batch_size = int(key_states.shape[0])
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        elif key_states.shape[0] != self._batch_size:
            self._batch_size = int(key_states.shape[0])
        return self.paged_kv.append(self.layer_idx, key_states, value_states)

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        return self.get_seq_length() + int(query_length), 0

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.layer_idx >= self.paged_kv.num_layers:
            return 0
        return int(self.paged_kv.seq_len_per_layer[self.layer_idx])

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.paged_kv.reset_layer(self.layer_idx)
        self.is_initialized = False
        self._batch_size = -1

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(f"Positive crop `{tokens_to_remove}` unsupported by transformers 5.x Cache")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        self.paged_kv.crop_layer(self.layer_idx, abs(int(tokens_to_remove)))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.get_seq_length() > 0:
            k, v = self.paged_kv.get_kv(self.layer_idx)
            self.paged_kv.replace_layer(
                self.layer_idx,
                k.repeat_interleave(repeats, dim=0),
                v.repeat_interleave(repeats, dim=0),
            )
            self._batch_size = int(k.shape[0] * repeats)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.get_seq_length() > 0:
            k, v = self.paged_kv.get_kv(self.layer_idx)
            idx = indices.to(k.device)
            self.paged_kv.replace_layer(self.layer_idx, k[idx, ...], v[idx, ...])
            self._batch_size = int(idx.numel())

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self.get_seq_length() > 0:
            k, v = self.paged_kv.get_kv(self.layer_idx)
            b = beam_idx.to(k.device)
            self.paged_kv.replace_layer(
                self.layer_idx, k.index_select(0, b), v.index_select(0, b)
            )


class VramxDynamicCache(Cache):
    """Drop-in Hugging Face `DynamicCache` backed by VRAMX-AI `PagedKVCache` across 4 memory tiers."""

    def __init__(
        self,
        num_layers: int = 0,
        controller: Optional[UnifiedMemoryController] = None,
        *,
        block_size: int = 16,
        recent_tokens: int = 32,
        warm_tokens: int = 128,
        kv_quant_policy: PrecisionPolicy = PrecisionPolicy.LOSSLESS_STRICT,
        allow_lossy_warm_cold: bool = False,
        device: str = "cuda:0",
    ) -> None:
        self._owns_controller = controller is None
        self.controller = controller or UnifiedMemoryController(device_id=_dev_idx(device))
        self.paged_kv = PagedKVCache(
            num_layers=max(0, int(num_layers)),
            controller=self.controller,
            block_size=block_size,
            recent_tokens=recent_tokens,
            warm_tokens=warm_tokens,
            kv_quant_policy=kv_quant_policy,
            allow_lossy_warm_cold=allow_lossy_warm_cold,
            device=device,
        )
        layers = [VramxDynamicLayer(self.paged_kv, i) for i in range(max(0, int(num_layers)))]
        super().__init__(layers=layers)

    def _ensure_layer_idx(self, layer_idx: int) -> None:
        self.paged_kv.ensure_layer(layer_idx)
        while len(self.layers) <= layer_idx:
            idx = len(self.layers)
            self.layers.append(VramxDynamicLayer(self.paged_kv, idx))

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self._ensure_layer_idx(layer_idx)
        return self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

    @property
    def batch_size(self) -> int:
        values = [layer.batch_size for layer in self.layers if getattr(layer, "is_initialized", False)]
        if not values:
            return -1
        return values[0]

    def memory_stats(self) -> Dict[str, Any]:
        ctrl_stats = self.controller.stats()
        kv_recs = [
            r for r in self.controller._records.values() if r.metadata.role == TensorRole.KV_CACHE
        ]
        logical_kv = sum(r.logical_bytes for r in kv_recs)
        physical_kv = sum(r.physical_bytes for r in kv_recs)
        for tk in self.paged_kv._tail_k:
            if tk is not None:
                sz = int(tk.numel() * tk.element_size()) * 2
                logical_kv += sz
                physical_kv += sz
        return {
            "seq_len": self.get_seq_length(0) if self.layers else 0,
            "num_layers_active": sum(1 for l in self.layers if l.is_initialized),
            "kv_logical_mib": logical_kv / (1024.0 ** 2),
            "kv_physical_mib": physical_kv / (1024.0 ** 2),
            "kv_compression_ratio": float(logical_kv) / max(1.0, float(physical_kv)),
            "tier_blocks": self.paged_kv.tier_breakdown(),
            "controller": ctrl_stats,
        }

    def close(self) -> None:
        self.paged_kv.close()
        if self._owns_controller:
            self.controller.close()


def _dev_idx(dev: Union[str, torch.device]) -> int:
    s = str(dev)
    if s.startswith("cuda:"):
        try:
            return int(s.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


class VramxHFAdapter:
    """Adapter wrapping a Hugging Face `AutoModelForCausalLM` with VRAMX-AI memory management."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Optional[Any] = None,
        *,
        controller: Optional[UnifiedMemoryController] = None,
        enabled: bool = True,
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        kv_quant_policy: PrecisionPolicy = PrecisionPolicy.LOSSLESS_STRICT,
        allow_lossy_kv: bool = False,
        allow_lossy_activations: bool = False,
        recent_kv_tokens: int = 32,
        warm_kv_tokens: int = 128,
        kv_block_size: int = 16,
        activation_min_bytes: int = 4096,
        weight_offload: bool = False,
        disable_hub_kernels: bool = True,
    ) -> None:
        if allow_lossy_kv and kv_quant_policy == PrecisionPolicy.LOSSLESS_STRICT:
            kv_quant_policy = PrecisionPolicy.FP8_E4M3
        self.model = model
        if disable_hub_kernels and hasattr(self.model, "use_kernels"):
            self.model.use_kernels = False
        self.tokenizer = tokenizer
        self.enabled = bool(enabled)
        self.device = str(device)
        self._owns_controller = controller is None and self.enabled
        self.controller = (
            controller if controller is not None else (UnifiedMemoryController(device_id=_dev_idx(self.device)) if self.enabled else None)
        )
        self.kv_quant_policy = kv_quant_policy
        self.allow_lossy_kv = bool(allow_lossy_kv)
        self.allow_lossy_activations = bool(allow_lossy_activations)
        self.recent_kv_tokens = int(recent_kv_tokens)
        self.warm_kv_tokens = int(warm_kv_tokens)
        self.kv_block_size = int(kv_block_size)
        self.activation_min_bytes = int(activation_min_bytes)
        self.weight_offload = bool(weight_offload)
        self.last_kv_cache: Optional[Cache] = None
        self._weight_handles: List[Tuple[nn.Parameter, int, str]] = []
        self._hook_handles: List[Any] = []

        if self.enabled and self.weight_offload:
            self._install_weight_offloading()
        else:
            self.model.to(self.device)

    def _find_decoder_layers(self) -> Optional[nn.ModuleList]:
        for attr_chain in (("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers"), ("layers",)):
            cur: Any = self.model
            ok = True
            for attr in attr_chain:
                cur = getattr(cur, attr, None)
                if cur is None:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
                return cur
        return None

    def _install_weight_offloading(self) -> None:
        """Keep embeddings/lm_head on GPU while streaming large decoder layers via Zone 3 when requested."""
        assert self.controller is not None
        layers = self._find_decoder_layers()
        if layers is None:
            self.model.to(self.device)
            return

        # Keep non-decoder modules on target device
        layer_param_ids = {id(p) for lyr in layers for p in lyr.parameters()}
        for name, mod in self.model.named_modules():
            if not list(mod.children()):
                for p in mod.parameters(recurse=False):
                    if id(p) not in layer_param_ids:
                        p.data = p.data.to(self.device)
                for b in mod.buffers(recurse=False):
                    b.data = b.data.to(self.device)

        for idx, layer in enumerate(layers):
            layer_tids: List[Tuple[nn.Parameter, int]] = []
            for pname, p in layer.named_parameters():
                meta = TensorMetadata(
                    role=infer_role_from_name(f"layers.{idx}.{pname}", TensorRole.WEIGHT),
                    lossless_required=True,
                    precision_policy=PrecisionPolicy.LOSSLESS_STRICT,
                    dtype_str=str(p.dtype).replace("torch.", ""),
                    shape=tuple(p.shape),
                    layer_idx=idx,
                    name=f"layers.{idx}.{pname}",
                )
                tid = self.controller.put_tensor(
                    p.data, metadata=meta, preferred_tier=MemoryTier.ZONE3_HOST_RAM, allow_lossy=False
                )
                self._weight_handles.append((p, tid, self.device))
                layer_tids.append((p, tid))
                p.data = torch.empty((0,), dtype=p.dtype, device="cpu")
            for b in layer.buffers():
                b.data = b.data.to(self.device)

            def _pre_fwd(_mod: nn.Module, _inp: Any, tids: List[Tuple[nn.Parameter, int]] = layer_tids, li: int = idx) -> None:
                assert self.controller is not None
                for p_ref, tid_ref in tids:
                    p_ref.data = self.controller.get_tensor(tid_ref, device=self.device)
                if li + 1 < len(layers):
                    pass

            def _post_fwd(_mod: nn.Module, _inp: Any, _out: Any, tids: List[Tuple[nn.Parameter, int]] = layer_tids) -> None:
                # In eval/no_grad mode release immediately; in training keep resident until optimizer step/close
                if not torch.is_grad_enabled():
                    for p_ref, _ in tids:
                        p_ref.data = torch.empty((0,), dtype=p_ref.dtype, device="cpu")

            self._hook_handles.append(layer.register_forward_pre_hook(_pre_fwd))
            self._hook_handles.append(layer.register_forward_hook(_post_fwd))

    def ensure_weights_materialized(self) -> None:
        if not self._weight_handles or self.controller is None:
            return
        for p_ref, tid_ref, _ in self._weight_handles:
            if p_ref.data.numel() == 0 or str(p_ref.device) != self.device:
                p_ref.data = self.controller.get_tensor(tid_ref, device=self.device)

    @property
    def num_parameters(self) -> int:
        if self._weight_handles:
            total = 0
            counted = set()
            for p_ref, tid_ref, _ in self._weight_handles:
                counted.add(id(p_ref))
                if self.controller is not None and tid_ref in self.controller._records:
                    rec = self.controller._records[tid_ref]
                    n = 1
                    for d in rec.shape:
                        n *= int(d)
                    total += n
                else:
                    total += p_ref.numel()
            for p in self.model.parameters():
                if id(p) not in counted:
                    total += p.numel()
            return total
        return int(sum(p.numel() for p in self.model.parameters()))

    def make_kv_cache(self) -> Cache:
        n_layers = int(getattr(getattr(self.model, "config", None), "num_hidden_layers", 0))
        if not self.enabled or self.controller is None:
            return DynamicCache()
        return VramxDynamicCache(
            num_layers=n_layers,
            controller=self.controller,
            block_size=self.kv_block_size,
            recent_tokens=self.recent_kv_tokens,
            warm_tokens=self.warm_kv_tokens,
            kv_quant_policy=self.kv_quant_policy,
            allow_lossy_warm_cold=self.allow_lossy_kv,
            device=self.device,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self.enabled and self.controller is not None and torch.is_grad_enabled() and self.model.training:
            with ai_saved_tensors_hooks(
                self.controller,
                allow_lossy=self.allow_lossy_activations,
                preferred_tier=MemoryTier.ZONE3_HOST_RAM,
                min_bytes=self.activation_min_bytes,
            ):
                return self.model(*args, **kwargs)
        return self.model(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    @torch.no_grad()
    def generate(
        self,
        *args: Any,
        kv_cache: Optional[Cache] = None,
        use_vramx_cache: bool = True,
        **kwargs: Any,
    ) -> Any:
        if "use_cache" not in kwargs:
            kwargs["use_cache"] = True
        cache = kv_cache
        if cache is None and kwargs["use_cache"]:
            if use_vramx_cache and self.enabled:
                cache = self.make_kv_cache()
            else:
                cache = DynamicCache()
        if cache is not None and "past_key_values" not in kwargs and "cache" not in kwargs:
            kwargs["cache" if hasattr(self.model, "config") and int(str(_tf.__version__).split(".")[0]) >= 5 else "past_key_values"] = cache
        out = self.model.generate(*args, **kwargs)
        self.last_kv_cache = kwargs.get("cache", kwargs.get("past_key_values", cache))
        return out

    def save_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        step: int = 0,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Path:
        from safetensors.torch import save_model

        self.ensure_weights_materialized()
        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save model weights cleanly via SafeTensors (handles tied word embeddings properly)
        save_model(self.model, str(out_dir / "model.safetensors"))
        if hasattr(self.model, "config") and self.model.config is not None:
            self.model.config.save_pretrained(str(out_dir))
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(str(out_dir))

        meta: Dict[str, Any] = {
            "step": int(step),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "extra_state": extra_state or {},
        }
        if optimizer is not None:
            meta["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None and hasattr(scheduler, "state_dict"):
            meta["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(meta, out_dir / "trainer_state.pt")
        (out_dir / "vramx_checkpoint.json").write_text(
            json.dumps({"format": "safetensors", "step": int(step), "num_parameters": self.num_parameters}, indent=2),
            encoding="utf-8",
        )
        return out_dir

    def load_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        strict: bool = True,
        restore_rng: bool = True,
    ) -> Dict[str, Any]:
        from safetensors.torch import load_model

        in_dir = Path(checkpoint_dir)
        load_model(self.model, str(in_dir / "model.safetensors"), strict=strict, device=self.device)
        state_path = in_dir / "trainer_state.pt"
        if not state_path.exists():
            return {"step": 0}
        meta = torch.load(state_path, map_location="cpu", weights_only=False)
        if optimizer is not None and "optimizer_state_dict" in meta:
            optimizer.load_state_dict(meta["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in meta:
            scheduler.load_state_dict(meta["scheduler_state_dict"])
        if restore_rng:
            if "torch_rng_state" in meta:
                torch.set_rng_state(meta["torch_rng_state"])
            if torch.cuda.is_available() and meta.get("cuda_rng_state_all"):
                cur_states = meta["cuda_rng_state_all"]
                if len(cur_states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(cur_states)
        return {"step": int(meta.get("step", 0)), "extra_state": meta.get("extra_state", {})}

    def memory_stats(self) -> Dict[str, Any]:
        cuda_alloc = (
            torch.cuda.memory_allocated(self.device) / (1024.0 ** 2)
            if torch.cuda.is_available() and "cuda" in self.device
            else 0.0
        )
        cuda_peak = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2)
            if torch.cuda.is_available() and "cuda" in self.device
            else 0.0
        )
        return {
            "enabled": self.enabled,
            "device": self.device,
            "num_parameters": self.num_parameters,
            "pytorch_allocated_mib": round(cuda_alloc, 3),
            "pytorch_peak_allocated_mib": round(cuda_peak, 3),
            "controller": self.controller.stats() if self.controller is not None else {},
            "kv_cache": (
                self.last_kv_cache.memory_stats()
                if isinstance(self.last_kv_cache, VramxDynamicCache)
                else {}
            ),
        }

    def close(self) -> None:
        for h in self._hook_handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._hook_handles.clear()
        if isinstance(self.last_kv_cache, VramxDynamicCache):
            self.last_kv_cache.close()
            self.last_kv_cache = None
        if self.controller is not None:
            for _, tid, _ in self._weight_handles:
                self.controller.free_tensor(tid)
        self._weight_handles.clear()
        if self._owns_controller and self.controller is not None:
            self.controller.close()
        self.controller = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "VramxHFAdapter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def wrap_causal_lm(model: nn.Module, tokenizer: Optional[Any] = None, **kwargs: Any) -> VramxHFAdapter:
    """Wrap any already-loaded Hugging Face `AutoModelForCausalLM` with VRAMX-AI management."""
    return VramxHFAdapter(model, tokenizer=tokenizer, **kwargs)


def load_causal_lm(
    model_name_or_path: Union[str, Path],
    *,
    torch_dtype: Union[str, torch.dtype] = "auto",
    local_files_only: bool = False,
    use_kernels: bool = False,
    **wrapper_kwargs: Any,
) -> Tuple[VramxHFAdapter, Any]:
    """Load an `AutoModelForCausalLM` + `AutoTokenizer` (from Hub or SafeTensors dir) wrapped in VRAMX-AI."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_name_or_path), local_files_only=local_files_only)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    dtype_kw = "dtype" if int(str(_tf.__version__).split(".")[0]) >= 5 else "torch_dtype"
    load_kw: Dict[str, Any] = {dtype_kw: torch_dtype, "local_files_only": local_files_only}
    if int(str(_tf.__version__).split(".")[0]) >= 5:
        load_kw["use_kernels"] = use_kernels
    model = AutoModelForCausalLM.from_pretrained(str(model_name_or_path), **load_kw)
    adapter = VramxHFAdapter(model, tokenizer=tok, **wrapper_kwargs)
    return adapter, tok


__all__ = [
    "VramxDynamicLayer",
    "VramxDynamicCache",
    "VramxHFAdapter",
    "wrap_causal_lm",
    "load_causal_lm",
]
