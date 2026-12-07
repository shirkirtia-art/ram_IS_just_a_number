#!/usr/bin/env python3
"""Verify libvramx.so C ABI, Tier-4 NVMe round-trip parity, and ~6.0 GiB PyTorch backprop."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint_sequential

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import vramx  # noqa: E402


def verify_nvme_roundtrip() -> None:
    print("=== [PyTorch Check 1] VRAM -> Host -> NVMe -> VRAM Bit-Exact Round-Trip ===")
    swap_path = "/tmp/vramx_py_roundtrip.bin"
    # 6 x 128 MiB = 768 MiB structured FP32 tensors (~2.67x BDI -> ~288 MiB across 64 MiB Z2 + 128 MiB Host + NVMe)
    with vramx.Runtime(
        zone2_mb=64,
        zone1_mb=16,
        host_gb=0.125,
        disk_gb=1.0,
        disk_path=swap_path,
        enable_native_fast_path=False,
        use_primary_context=True,
    ) as rt:
        refs = []
        vbufs = []
        shape = (4096, 8192)  # 33,554,432 floats = 128 MiB
        cols = (torch.arange(shape[1], device="cuda", dtype=torch.int32) & 31).float()
        rows = (torch.arange(shape[0], device="cuda", dtype=torch.int32).unsqueeze(1) & 31).float()

        for idx in range(6):
            t = 298.15 + rows * 0.01 + cols * 3.0517578e-5 + float(idx) * 0.001
            vb = vramx.allocate(rt, shape, dtype=torch.float32, hint="force_compressed")
            vb.upload(t)
            refs.append(t.cpu())
            vbufs.append(vb)
            del t

        st_mid = rt.stats()
        assert st_mid["disk_write_bytes"] > 0, f"Expected NVMe writes, got {st_mid}"
        assert st_mid["disk_backed_pages"] > 0, f"Expected disk-backed pages, got {st_mid}"

        max_err = 0.0
        for idx, (ref_cpu, vb) in enumerate(zip(refs, vbufs)):
            if idx == 0:
                with vb.acquire_cuda_tensor(dirty_writeback=True) as t_view:
                    diff0 = float((t_view.cpu() - ref_cpu).abs().max().item())
                    max_err = max(max_err, diff0)
                    t_view.add_(1.5)
                ref_cpu.add_(1.5)
                t_dl = vb.download(device="cuda")
                diff_mut = float((t_dl.cpu() - ref_cpu).abs().max().item())
                max_err = max(max_err, diff_mut)
            else:
                t_dl = vb.download(device="cuda")
                diff = float((t_dl.cpu() - ref_cpu).abs().max().item())
                max_err = max(max_err, diff)

        st_end = rt.stats()
        assert st_end["disk_read_bytes"] > 0, f"Expected NVMe reads, got {st_end}"
        assert st_end["runtime_errors"] == 0, f"Unexpected runtime_errors: {st_end}"
        assert max_err == 0.0, f"Expected exact 0.0 bit error, got {max_err}"

        print(
            f"[PASS] PyTorch NVMe Round-Trip (768 MiB): "
            f"W={st_end['disk_write_bytes'] / (1024**2):.1f} MiB ({st_end['disk_write_ops']} ops), "
            f"R={st_end['disk_read_bytes'] / (1024**2):.1f} MiB ({st_end['disk_read_ops']} ops), "
            f"PeakDisk={st_end['peak_disk_used_bytes'] / (1024**2):.1f} MiB, "
            f"max_abs_err={max_err:.1f}"
        )

    assert not os.path.exists(swap_path), f"Swap file {swap_path} was not unlinked on close"


class SmoothResidualBlock(nn.Module):
    """Low-weight-footprint residual block whose saved activations are 256 MiB/block."""

    def __init__(self, dim: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # Small 1024x1024 linear projections (4 MiB each) with smooth scale so activations stay bounded
        w1 = torch.randn((dim, dim), generator=g, dtype=torch.float32) * 0.01
        w2 = torch.randn((dim, dim), generator=g, dtype=torch.float32) * 0.01
        self.w1 = nn.Parameter(w1)
        self.w2 = nn.Parameter(w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre = torch.matmul(x, self.w1)
        h = torch.relu(pre)
        return x + torch.matmul(h, self.w2)


def build_blocks(num_blocks: int, dim: int) -> nn.ModuleList:
    return nn.ModuleList([SmoothResidualBlock(dim, seed=1000 + i).cuda() for i in range(num_blocks)])


def make_structured_activation(batch: int, seq: int, dim: int) -> torch.Tensor:
    # Structured FP32 tensor (smooth banded deltas + non-zero offsets -> ~2-3x BDI compression)
    row = torch.arange(batch * seq, device="cuda", dtype=torch.float32).view(batch, seq, 1)
    col = torch.arange(dim, device="cuda", dtype=torch.float32).view(1, 1, dim)
    base = 1.0 + (row.remainder(32.0)) * 0.01 + (col.remainder(64.0)) * 1e-4
    return base.contiguous().clone().detach().requires_grad_(True)


def _probe_eager_oom(num_blocks: int, dim: int, batch: int, seq: int) -> bool:
    oom_hit = False
    blocks_oom = None
    x_oom = None
    y = None
    try:
        torch.cuda.empty_cache()
        blocks_oom = build_blocks(num_blocks, dim)
        x_oom = make_structured_activation(batch, seq, dim)
        y = x_oom
        for blk in blocks_oom:
            y = blk(y)
        (y * 0.001).sum().backward()
        torch.cuda.synchronize()
    except torch.OutOfMemoryError:
        oom_hit = True
    finally:
        y = None
        x_oom = None
        blocks_oom = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return oom_hit


def verify_6gib_backprop() -> None:
    print("\n=== [PyTorch Check 2] ~6.0 GiB Saved-Activation Backprop on 4 GB RTX 2050 ===")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    num_blocks = 24  # 24 * 256 MiB distinct saved tensors (x_i + h_i) = 6.00 GiB activations
    dim = 1024
    batch, seq = 128, 256  # (128, 256, 1024) FP32 = 128.0 MiB/tensor

    # 1. Confirm eager un-offloaded forward+backward on 6.0 GiB activations OOMs on 4 GB RTX 2050
    assert _probe_eager_oom(num_blocks, dim, batch, seq), (
        "Expected naive un-offloaded 6.0 GiB backprop to OOM on 4 GB GPU"
    )
    gc.collect()
    torch.cuda.empty_cache()
    print("[PASS] Naive Eager (NO hooks, 6.0 GiB activations): hit expected torch.OutOfMemoryError on 4 GB GPU")

    # 2. Compute exact 6.0 GiB reference gradients via gradient checkpointing (segments=8) cleanly
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    seq_ref = nn.Sequential(*list(build_blocks(num_blocks, dim)))
    x_ref = make_structured_activation(batch, seq, dim)
    out_ref = checkpoint_sequential(seq_ref, segments=8, input=x_ref, use_reentrant=False)
    loss_ref = (out_ref * 0.001).sum()
    loss_ref.backward()
    torch.cuda.synchronize()

    ref_x_grad = x_ref.grad.detach().cpu().clone()
    ref_param_grads = [p.grad.detach().cpu().clone() for p in seq_ref.parameters()]
    ref_loss_val = float(loss_ref.item())
    del out_ref, loss_ref, x_ref, seq_ref
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 3. Run full ~6.0 GiB saved-activation backprop through libvramx (VRAM -> Host -> NVMe)
    swap_path = "/tmp/vramx_py_6g_backprop.bin"
    with vramx.Runtime(
        zone2_mb=384,
        zone1_mb=32,
        host_gb=1.5,
        disk_gb=10.0,
        disk_path=swap_path,
        max_virtual_pages=8388608,
        staging_mb=4,
        enable_native_fast_path=False,
        use_primary_context=True,
    ) as rt:
        blocks_vx = build_blocks(num_blocks, dim)
        model_seq = vramx.OffloadedSequential(*list(blocks_vx), runtime=rt, hint="auto")
        # Also smoke-test offload_module idempotency / wrapper on a separate tiny module
        tiny_mod = vramx.offload_module(nn.Linear(16, 16).cuda(), rt)
        _ = tiny_mod(torch.zeros((2, 16), device="cuda"))

        x_vx = make_structured_activation(batch, seq, dim)
        out_vx = model_seq(x_vx)
        loss_vx = (out_vx * 0.001).sum()
        st_fwd = rt.stats()
        loss_vx.backward()
        torch.cuda.synchronize()
        st_bwd = rt.stats()

        peak_torch_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        vx_x_grad = x_vx.grad.detach().cpu()
        max_grad_err = float((vx_x_grad - ref_x_grad).abs().max().item())
        for p, g_ref in zip(model_seq.parameters(), ref_param_grads):
            err = float((p.grad.detach().cpu() - g_ref).abs().max().item())
            max_grad_err = max(max_grad_err, err)
        loss_diff = abs(float(loss_vx.item()) - ref_loss_val)

        assert st_bwd["runtime_errors"] == 0, f"Unexpected runtime_errors: {st_bwd}"
        assert st_fwd["host_evictions"] > 0 or st_fwd["host_pool_used_bytes"] > 0, (
            f"Expected host offloading during 6 GiB forward pass, got {st_fwd}"
        )
        assert st_fwd["disk_write_bytes"] > 0 and st_bwd["disk_read_bytes"] > 0, (
            f"Expected NVMe spillover during 6 GiB forward/backward, got fwd={st_fwd}, bwd={st_bwd}"
        )
        assert max_grad_err < 1e-6, f"Gradient mismatch vs checkpoint ref: {max_grad_err}"

        print(
            f"[PASS] vramx.OffloadedSequential (24 blocks, ~6.0 GiB saved activations): "
            f"PyTorchPeakVRAM={peak_torch_mib:.1f} MiB, "
            f"FwdDiskW={st_fwd['disk_write_bytes'] / (1024**2):.1f} MiB, "
            f"BwdDiskR={st_bwd['disk_read_bytes'] / (1024**2):.1f} MiB, "
            f"PeakDisk={st_bwd['peak_disk_used_bytes'] / (1024**2):.1f} MiB, "
            f"loss_diff={loss_diff:.2e}, max_grad_err={max_grad_err:.2e}"
        )

    assert not os.path.exists(swap_path), f"Swap file {swap_path} was not unlinked on close"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run verify_pytorch_vramx.py")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    verify_nvme_roundtrip()
    verify_6gib_backprop()
    print("\nALL PYTORCH + LIBVRAMX.SO + NVME VERIFICATIONS PASSED")


if __name__ == "__main__":
    main()
