"""AI Training Memory Engine: PagedAdamW, activation offloading hooks & training telemetry."""

from __future__ import annotations

import math
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch

from .controller import UnifiedMemoryController
from .metadata import MemoryTier, PrecisionPolicy, TensorMetadata, TensorRole, infer_role_from_name


def ai_saved_tensors_hooks(
    controller: UnifiedMemoryController,
    *,
    allow_lossy: bool = False,
    precision_policy: PrecisionPolicy = PrecisionPolicy.LOSSLESS_STRICT,
    preferred_tier: MemoryTier = MemoryTier.ZONE3_HOST_RAM,
    min_bytes: int = 4096,
):
    """Autograd saved_tensors_hooks backed by UnifiedMemoryController (safe multi-unpack & GC cleanup)."""

    class _Handle:
        def __init__(self, tid: int) -> None:
            self.tid = tid
            self._finalizer = weakref.finalize(self, controller.free_tensor, tid)

        def release(self) -> None:
            self._finalizer()

    packed_tids: List[int] = []

    def pack_hook(tensor: torch.Tensor) -> Tuple[str, Any]:
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
            return ("raw", tensor)
        if isinstance(tensor, torch.nn.Parameter):
            return ("raw", tensor)
        nbytes = int(tensor.numel() * tensor.element_size())
        if nbytes < min_bytes:
            return ("raw", tensor)

        meta = TensorMetadata(
            role=TensorRole.ACTIVATION,
            lossless_required=not allow_lossy,
            precision_policy=precision_policy if allow_lossy else PrecisionPolicy.LOSSLESS_STRICT,
            dtype_str=str(tensor.dtype).replace("torch.", ""),
            shape=tuple(int(s) for s in tensor.shape),
        )
        tid = controller.put_tensor(
            tensor, metadata=meta, preferred_tier=preferred_tier, allow_lossy=allow_lossy
        )
        packed_tids.append(tid)
        return ("vxai", _Handle(tid), str(tensor.device))

    def unpack_hook(packed: Tuple[Any, ...]) -> torch.Tensor:
        if packed[0] == "raw":
            return packed[1]
        _, handle, dev_str = packed
        out = controller.get_tensor(handle.tid, device=dev_str)
        if len(packed_tids) >= 2 and packed_tids[-1] == handle.tid:
            packed_tids.pop()
            if packed_tids:
                controller.prefetch(packed_tids[-1])
        return out

    return torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)


class PagedAdamW(torch.optim.Optimizer):
    """AdamW optimizer keeping momentum/variance states offloaded in UnifiedMemoryController.

    Matches PyTorch torch.optim.AdamW numerics by default (lossless_required=True) while
    streaming optimizer states onto GPU parameter-by-parameter so large optimizer states
    do not stay pinned inside limited VRAM.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        controller: Optional[UnifiedMemoryController] = None,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        *,
        offload_tier: MemoryTier = MemoryTier.ZONE3_HOST_RAM,
        quantize_states: bool = False,
        state_precision: PrecisionPolicy = PrecisionPolicy.FP8_E4M3,
        min_offload_bytes: int = 16384,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

        self._owns_controller = controller is None
        self.controller = controller or UnifiedMemoryController()
        self.offload_tier = offload_tier
        self.quantize_states = bool(quantize_states)
        self.state_precision = state_precision
        self.min_offload_bytes = int(min_offload_bytes)
        self._state_ids: Dict[int, Tuple[int, int, int]] = {}  # id(param) -> (step, m_tid, v_tid)
        self.last_step_ms: float = 0.0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        t0 = time.perf_counter()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            active_params = [p for p in group["params"] if p.grad is not None]

            for idx, p in enumerate(active_params):
                grad = p.grad
                assert grad is not None
                if grad.is_sparse:
                    raise RuntimeError("PagedAdamW does not support sparse gradients")

                nbytes = int(p.numel() * p.element_size())
                if nbytes < self.min_offload_bytes:
                    st = self.state[p]
                    if not st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                        st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                    st["step"] += 1
                    step_num = int(st["step"])
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.lerp_(grad, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_num
                    bc2 = 1.0 - beta2 ** step_num
                    denom = (exp_avg_sq.sqrt() / (bc2 ** 0.5)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-(lr / bc1))
                    continue

                pid = id(p)
                dev = str(p.device)
                if pid not in self._state_ids:
                    zeros_m = torch.zeros_like(p, memory_format=torch.contiguous_format)
                    zeros_v = torch.zeros_like(p, memory_format=torch.contiguous_format)
                    state_prec = self.state_precision if self.quantize_states else PrecisionPolicy.LOSSLESS_STRICT
                    m_meta = TensorMetadata(
                        role=TensorRole.OPTIMIZER_STATE,
                        lossless_required=not self.quantize_states,
                        precision_policy=state_prec,
                        dtype_str=str(p.dtype).replace("torch.", ""),
                        shape=tuple(int(s) for s in p.shape),
                        name=f"opt_m_{pid}",
                    )
                    v_meta = TensorMetadata(
                        role=TensorRole.OPTIMIZER_STATE,
                        lossless_required=not self.quantize_states,
                        precision_policy=state_prec,
                        dtype_str=str(p.dtype).replace("torch.", ""),
                        shape=tuple(int(s) for s in p.shape),
                        name=f"opt_v_{pid}",
                    )
                    m_tid = self.controller.put_tensor(
                        zeros_m,
                        metadata=m_meta,
                        preferred_tier=self.offload_tier,
                        allow_lossy=self.quantize_states,
                    )
                    v_tid = self.controller.put_tensor(
                        zeros_v,
                        metadata=v_meta,
                        preferred_tier=self.offload_tier,
                        allow_lossy=self.quantize_states,
                    )
                    self._state_ids[pid] = (0, m_tid, v_tid)

                step_num, m_tid, v_tid = self._state_ids[pid]
                step_num += 1

                # Materialize current parameter states while scheduling async lookahead prefetch for next param
                exp_avg = self.controller.get_tensor(m_tid, device=dev)
                exp_avg_sq = self.controller.get_tensor(v_tid, device=dev)
                if idx + 1 < len(active_params):
                    next_pid = id(active_params[idx + 1])
                    nxt = self._state_ids.get(next_pid)
                    if nxt is not None:
                        self.controller.prefetch(nxt[1])
                        self.controller.prefetch(nxt[2])

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                exp_avg.lerp_(grad, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step_num
                bias_correction2 = 1.0 - beta2 ** step_num
                denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                step_size = lr / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size)

                comp_ev = torch.cuda.Event() if p.is_cuda else None
                if comp_ev is not None:
                    comp_ev.record(torch.cuda.current_stream(p.device))
                self.controller.update_tensor(m_tid, exp_avg, assume_nonzero=True, compute_event=comp_ev)
                self.controller.update_tensor(v_tid, exp_avg_sq, assume_nonzero=True, compute_event=comp_ev)
                self._state_ids[pid] = (step_num, m_tid, v_tid)
                self.state[p]["step"] = step_num
                del exp_avg, exp_avg_sq

        self.last_step_ms = (time.perf_counter() - t0) * 1000.0
        return loss

    @torch.no_grad()
    def state_dict(self) -> Dict[str, Any]:
        """Serialize complete AdamW state (materializing offloaded m/v tensors for checkpoints)."""
        base = super().state_dict()
        param_map: Dict[int, torch.nn.Parameter] = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                param_map[idx] = p
                idx += 1
        for pid_idx, p in param_map.items():
            info = self._state_ids.get(id(p))
            if info is None:
                continue
            step_num, m_tid, v_tid = info
            m_cpu = self.controller.get_tensor(m_tid, device="cpu").clone()
            v_cpu = self.controller.get_tensor(v_tid, device="cpu").clone()
            base["state"][pid_idx] = {
                "step": int(step_num),
                "exp_avg": m_cpu,
                "exp_avg_sq": v_cpu,
            }
        return base

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore checkpointed optimizer states cleanly back into controller tiers."""
        for _, m_tid, v_tid in self._state_ids.values():
            self.controller.free_tensor(m_tid)
            self.controller.free_tensor(v_tid)
        self._state_ids.clear()

        super().load_state_dict(state_dict)
        state_prec = self.state_precision if self.quantize_states else PrecisionPolicy.LOSSLESS_STRICT
        for group in self.param_groups:
            for p in group["params"]:
                nbytes = int(p.numel() * p.element_size())
                st = self.state.get(p)
                if not st or nbytes < self.min_offload_bytes:
                    continue
                if "exp_avg" in st and "exp_avg_sq" in st:
                    step_val = st["step"]
                    step_num = int(step_val.item()) if isinstance(step_val, torch.Tensor) else int(step_val)
                    dev = str(p.device)
                    m_t = st.pop("exp_avg").to(device=dev, dtype=p.dtype)
                    v_t = st.pop("exp_avg_sq").to(device=dev, dtype=p.dtype)
                    pid = id(p)
                    m_meta = TensorMetadata(
                        role=TensorRole.OPTIMIZER_STATE,
                        lossless_required=not self.quantize_states,
                        precision_policy=state_prec,
                        dtype_str=str(p.dtype).replace("torch.", ""),
                        shape=tuple(int(s) for s in p.shape),
                        name=f"opt_m_{pid}",
                    )
                    v_meta = TensorMetadata(
                        role=TensorRole.OPTIMIZER_STATE,
                        lossless_required=not self.quantize_states,
                        precision_policy=state_prec,
                        dtype_str=str(p.dtype).replace("torch.", ""),
                        shape=tuple(int(s) for s in p.shape),
                        name=f"opt_v_{pid}",
                    )
                    m_tid = self.controller.put_tensor(
                        m_t, metadata=m_meta, preferred_tier=self.offload_tier, allow_lossy=self.quantize_states
                    )
                    v_tid = self.controller.put_tensor(
                        v_t, metadata=v_meta, preferred_tier=self.offload_tier, allow_lossy=self.quantize_states
                    )
                    self._state_ids[pid] = (step_num, m_tid, v_tid)
                    st["step"] = step_num

    def close(self) -> None:
        for _, m_tid, v_tid in self._state_ids.values():
            self.controller.free_tensor(m_tid)
            self.controller.free_tensor(v_tid)
        self._state_ids.clear()
        if self._owns_controller:
            self.controller.close()


@dataclass
class TrainingTelemetry:
    steps: int = 0
    total_step_ms: float = 0.0
    peak_vram_bytes: int = 0
    last_loss: float = 0.0
    history: List[Dict[str, float]] = field(default_factory=list)

    def record_step(self, loss_val: float, step_ms: float) -> None:
        self.steps += 1
        self.total_step_ms += step_ms
        self.last_loss = loss_val
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        self.peak_vram_bytes = max(self.peak_vram_bytes, peak)
        self.history.append(
            {
                "step": float(self.steps),
                "loss": loss_val,
                "step_ms": step_ms,
                "peak_vram_mib": peak / (1024.0 * 1024.0),
            }
        )
