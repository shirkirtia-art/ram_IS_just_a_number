# AI Training Memory Engine

## 1. Capabilities & Compatibility Scope

VRAMX-AI preserves all v3.7 training primitives (`vramx.saved_tensors_hooks`, `vramx.OffloadedSequential`, `vramx.offload_module`) while adding `UnifiedMemoryController`-backed training APIs in `python/vramx/training.py`:

- **`ai_saved_tensors_hooks(controller, ...)`:** Routes autograd saved activations into `UnifiedMemoryController` (`Zone 3 Host` by default, cascading to `Zone 4 SSD` under host pressure), using adaptive lossless `LZ4`/`ZSTD`/`ZERO_PAGE`/`RAW` compression or optional explicit lossy storage (`allow_lossy=True`). Supports multi-unpack (`retain_graph=True`), gradient accumulation across micro-batches, and automatic slot reclamation via `weakref.finalize`.
- **`PagedAdamW(params, controller=..., ...)`:** PyTorch `torch.optim.Optimizer` subclass storing `exp_avg` (`m`) and `exp_avg_sq` (`v`) states off-GPU in `UnifiedMemoryController` (`TensorRole.OPTIMIZER_STATE`), streaming each parameter's states onto GPU transiently for updates so optimizer states do not stay pinned in scarce VRAM. Supports both exact FP32 lossless states (`lossless_required=True`, matching `torch.optim.AdamW` to `< 1e-6` param difference) and optional `quantize_states=True` (`INT8_PER_BLOCK`).
- **`TrainingTelemetry`:** Tracks per-step latency (`ms`), cumulative training step time, and PyTorch `max_memory_allocated()` across steps.

## 2. Usage via `vramx.Runtime`

```python
import torch
import vramx

with vramx.Runtime(mode="adaptive") as rt:
    rt.enable_ai_optimization()
    rt.configure_training(activation_offloading=True, optimizer_offloading=True)

    model = build_model().cuda()
    optimizer = rt.create_optimizer(model.parameters(), lr=1e-3, weight_decay=1e-2)

    optimizer.zero_grad(set_to_none=True)
    with rt.ai_saved_tensors_hooks(min_bytes=4096):
        loss = loss_fn(model(inputs), targets)
        loss.backward()
    optimizer.step()
```

## 3. Correctness Guarantees & Tested Scope

Verified deterministic properties (`tests/test_vramx_ai.py`):
- **Gradient accumulation parity:** Multi-microbatch accumulation (`loss / accum_steps`) with `ai_saved_tensors_hooks` + `PagedAdamW` matches native `torch.optim.AdamW` within `< 1e-6` parameter difference.
- **Repeated backward (`retain_graph=True`):** Repeated `.backward()` passes safely re-fetch offloaded saved tensors without premature release.
- **Mixed precision (`torch.amp.autocast("cuda", dtype=torch.float16)`):** Preserves `float16`/`bfloat16`/`float32` saved activation dtypes through compression/decompression.

> [!NOTE]
> Arbitrary third-party architectures (e.g., distributed FSDP/DDP hooks, custom C++ autograd Extensions holding non-`Tensor` state, or sparse gradients—which `PagedAdamW` explicitly rejects with `RuntimeError`) are outside the currently verified scope.
