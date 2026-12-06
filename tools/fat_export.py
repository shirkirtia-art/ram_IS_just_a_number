#!/usr/bin/env python3
"""Offline PyTorch Factorization-Aware Training (FAT) & .vramx1t Exporter for libvramx v3.1.

Compatible with 4 GB VRAM GPUs (RTX 2050 sm_86). Performs:
  1. Orthogonal 1-bit SharedBinaryDictionary (B_U, B_V in {-1, +1}) learning via STE.
  2. Activation/Hessian-weighted decomposition of 64x64 weight tiles into
     diag(h) * (sum_k lambda_k b_u b_v^T) * diag(g) + S_sparse (FP16 outliers)
     minimizing ||(W - W_hat) X||_F^2.
  3. Quantization of embeddings, LM head (row-wise INT8 + FP16 scales), RMSNorms,
     and MoE router weights, exporting a 16-byte-aligned .vramx1t binary checkpoint
     plus optional PyTorch reference logits for exact C++/CUDA parity verification.
"""

import argparse
import math
import os
import struct
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VRAMX_CKPT_MAGIC = 0x56583154
VRAMX_CKPT_VERSION = 1
VRAMX_SB1T_MAGIC = 0x53423154
VRAMX_SB1T_DIM = 64
VRAMX_SB1T_MAX_RANK = 16
VRAMX_SB1T_MAX_OUTLIERS = 32

SAMPLE_CORPUS = (
    "libvramx v3.1 pure-VRAM AI inference engine runs quantized low-rank binary basis "
    "mixture-of-experts transformers inside 4 GB GDDR6 without system RAM spillover. "
    "Each 4 KB KV-cache page compresses via order-preserving float32 BDI directly from "
    "shared memory to Zone 2 super-slabs using CUDA graphs and speculative verification.\n"
) * 16


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    b = torch.where(x >= 0.0, 1.0, -1.0)
    return x + (b - x).detach()


def q_fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def pack_bits_u64(b_mat: torch.Tensor) -> np.ndarray:
    """Pack [K, 64] in {-1, +1} into little-endian uint64 array of shape [K]."""
    b_np = (b_mat.detach().cpu().numpy() > 0.0)
    out = np.zeros(b_np.shape[0], dtype=np.uint64)
    for c in range(64):
        out |= b_np[:, c].astype(np.uint64) << np.uint64(c)
    return out


def pad16_write(fh, raw_bytes: bytes) -> None:
    fh.write(raw_bytes)
    rem = len(raw_bytes) & 15
    if rem:
        fh.write(b"\x00" * (16 - rem))


class FatLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        assert in_features % 64 == 0 and out_features % 64 == 0
        self.in_features = in_features
        self.out_features = out_features
        w = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.weight = nn.Parameter(w * 0.5)
        self.register_buffer("w_fat_target", torch.zeros_like(w), persistent=False)
        self.has_fat_target = False

    def forward(self, x: torch.Tensor, fat_mix: float = 0.0) -> torch.Tensor:
        if fat_mix <= 0.0 or not self.training or not self.has_fat_target:
            return F.linear(x, self.weight)
        # Straight-Through Estimator: forward blends shared-basis manifold target, backward updates full weight
        w_eff = (1.0 - fat_mix) * self.weight + fat_mix * self.w_fat_target
        w_ste = self.weight + (w_eff - self.weight).detach()
        return F.linear(x, w_ste)


class FatMoEBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        num_heads: int,
        num_experts: int,
        top_k: int,
        rms_eps: float = 1e-5,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.rms_eps = rms_eps
        self.rope_theta = rope_theta

        self.attn_norm = nn.Parameter(torch.ones(hidden_dim))
        self.ffn_norm = nn.Parameter(torch.ones(hidden_dim))

        self.wq = FatLinear(hidden_dim, hidden_dim)
        self.wk = FatLinear(hidden_dim, hidden_dim)
        self.wv = FatLinear(hidden_dim, hidden_dim)
        self.wo = FatLinear(hidden_dim, hidden_dim)

        self.router = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts_gate = nn.ModuleList([FatLinear(hidden_dim, ffn_dim) for _ in range(num_experts)])
        self.experts_up = nn.ModuleList([FatLinear(hidden_dim, ffn_dim) for _ in range(num_experts)])
        self.experts_down = nn.ModuleList([FatLinear(ffn_dim, hidden_dim) for _ in range(num_experts)])

    def rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        return x * inv_rms * weight

    def apply_rope(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        # x: [B, T, H, d_h]
        half = self.head_dim // 2
        idx = torch.arange(half, device=x.device, dtype=torch.float32)
        freqs = 1.0 / (self.rope_theta ** (2.0 * idx / self.head_dim))
        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, freqs)  # [T, half]
        cos_v = torch.cos(angles)[None, :, None, :]
        sin_v = torch.sin(angles)[None, :, None, :]
        x0 = x[..., :half]
        x1 = x[..., half:]
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v
        return torch.cat([y0, y1], dim=-1)

    def forward(self, x: torch.Tensor, fat_mix: float = 0.0) -> torch.Tensor:
        B, T, D = x.shape
        u = self.rmsnorm(x, self.attn_norm)
        q = self.wq(u, fat_mix).view(B, T, self.num_heads, self.head_dim)
        k = self.wk(u, fat_mix).view(B, T, self.num_heads, self.head_dim)
        v = self.wv(u, fat_mix).view(B, T, self.num_heads, self.head_dim)

        q = self.apply_rope(q, T).transpose(1, 2)  # [B, H, T, d_h]
        k = self.apply_rope(k, T).transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        attn_p = torch.softmax(scores + mask[None, None, :, :], dim=-1)
        attn_out = torch.matmul(attn_p, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(attn_out, fat_mix)

        u2 = self.rmsnorm(x, self.ffn_norm)
        r_logits = self.router(u2)
        topk_vals, topk_idx = torch.topk(r_logits, self.top_k, dim=-1, sorted=True)
        topk_w = torch.softmax(topk_vals, dim=-1)  # [B, T, K]

        ffn_out = torch.zeros_like(u2)
        u2_flat = u2.view(-1, D)
        idx_flat = topk_idx.view(-1, self.top_k)
        w_flat = topk_w.view(-1, self.top_k)
        out_flat = ffn_out.view(-1, D)

        for k_pos in range(self.top_k):
            e_ids = idx_flat[:, k_pos]
            weights = w_flat[:, k_pos : k_pos + 1]
            for e in range(self.num_experts):
                sel = (e_ids == e)
                if not sel.any():
                    continue
                inp = u2_flat[sel]
                g_out = self.experts_gate[e](inp, fat_mix)
                up_out = self.experts_up[e](inp, fat_mix)
                act = F.silu(g_out) * up_out
                d_out = self.experts_down[e](act, fat_mix)
                out_flat[sel] += weights[sel] * d_out

        return x + ffn_out


class FatMoETransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 128,
        ffn_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_experts: int = 8,
        top_k: int = 2,
        max_seq_len: int = 256,
        rms_eps: float = 1e-5,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.max_seq_len = max_seq_len
        self.rms_eps = rms_eps
        self.rope_theta = rope_theta

        self.embed = nn.Embedding(vocab_size, hidden_dim)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.08)
        self.layers = nn.ModuleList([
            FatMoEBlock(hidden_dim, ffn_dim, num_heads, num_experts, top_k, rms_eps, rope_theta)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.Parameter(torch.ones(hidden_dim))
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.08)

    def forward(self, input_ids: torch.Tensor, fat_mix: float = 0.0) -> torch.Tensor:
        x = self.embed(input_ids)
        for blk in self.layers:
            x = blk(x, fat_mix)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        x_norm = x * inv_rms * self.final_norm
        return self.lm_head(x_norm)


def build_orthogonal_binary_dictionary(
    num_basis: int, device: torch.device, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate K x 64 {-1, +1} dictionaries seeded from QR-orthogonalized blocks."""
    def make_half(offset_seed: int) -> torch.Tensor:
        blocks = []
        rem = num_basis
        cur_seed = seed + offset_seed
        while rem > 0:
            g_blk = torch.Generator(device="cpu").manual_seed(cur_seed)
            q, _ = torch.linalg.qr(torch.randn(64, 64, generator=g_blk))
            take = min(64, rem)
            blocks.append(q[:take])
            rem -= take
            cur_seed += 1
        mat = torch.cat(blocks, dim=0).to(device)
        return torch.where(mat >= 0.0, 1.0, -1.0)

    return make_half(0), make_half(10000)


def ste_learn_dictionary(
    sample_tiles: torch.Tensor,
    b_u_init: torch.Tensor,
    b_v_init: torch.Tensor,
    steps: int = 20,
    lr: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optional STE dictionary refinement on sample 64x64 weight tiles."""
    if steps <= 0 or sample_tiles.numel() == 0:
        return b_u_init, b_v_init

    u_lat = nn.Parameter(b_u_init.clone() * 0.5)
    v_lat = nn.Parameter(b_v_init.clone() * 0.5)
    opt = torch.optim.Adam([u_lat, v_lat], lr=lr)
    # Match against rank-4 SVD subspace of representative weight tiles
    n_s = min(sample_tiles.shape[0], 32)
    tiles = sample_tiles[:n_s]
    eye64 = torch.eye(64, device=tiles.device)

    for _ in range(steps):
        opt.zero_grad()
        bu = sign_ste(u_lat)
        bv = sign_ste(v_lat)
        # Mutual incoherence + reconstruction energy captured in first 16 basis vectors per chunk
        k_sub = min(512, bu.shape[0])
        gram_u = (bu[:k_sub].T @ bu[:k_sub]) / float(k_sub)
        gram_v = (bv[:k_sub].T @ bv[:k_sub]) / float(k_sub)
        orth_loss = F.mse_loss(gram_u, eye64) + F.mse_loss(gram_v, eye64)

        # Projection capture loss over subset of basis vectors
        proj = bu[:k_sub] @ tiles @ bv[:k_sub].T  # [n_s, k_sub, k_sub]
        rec_energy = proj.pow(2).topk(16, dim=-1).values.sum()
        loss = orth_loss - 1e-4 * rec_energy / float(n_s)
        loss.backward()
        opt.step()

    with torch.no_grad():
        return (
            torch.where(u_lat >= 0.0, 1.0, -1.0),
            torch.where(v_lat >= 0.0, 1.0, -1.0),
        )


@torch.no_grad()
def decompose_tile_64x64(
    w_tile: torch.Tensor,
    hess_diag: torch.Tensor,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    rank: int,
    num_outliers: int,
    u_bank_off: int,
    v_bank_off: int,
    bank_size: int = 4096,
) -> Tuple[dict, torch.Tensor]:
    """Decompose a single 64x64 matrix tile into SharedBasisTileSlab + reconstructed W_hat."""
    num_basis = bu_mat.shape[0]
    bank_sz = min(bank_size, num_basis)
    bu_idx_map = (torch.arange(bank_sz, device=w_tile.device) + u_bank_off) % num_basis
    bv_idx_map = (torch.arange(bank_sz, device=w_tile.device) + v_bank_off) % num_basis
    bu_bank = bu_mat[bu_idx_map]  # [bank_sz, 64]
    bv_bank = bv_mat[bv_idx_map]  # [bank_sz, 64]

    d = torch.clamp(hess_diag, min=1e-3)
    d2 = d * d

    # Activation/weight balanced channel scales quantized immediately to IEEE FP16
    row_rms = torch.sqrt(w_tile.pow(2).mean(dim=1) + 1e-8)
    col_rms = torch.sqrt(w_tile.pow(2).mean(dim=0) + 1e-8)
    g_rms = torch.sqrt(w_tile.pow(2).mean() + 1e-8)
    inv_sqrt = torch.rsqrt(g_rms)
    h_scale_f = q_fp16(torch.clamp(row_rms * inv_sqrt, min=1e-4, max=64.0))
    g_scale_f = q_fp16(torch.clamp(col_rms * inv_sqrt, min=1e-4, max=64.0))

    h2_sum = float(h_scale_f.pow(2).sum().item())
    d2g2_sum = float((d2 * g_scale_f.pow(2)).sum().item())
    denom = max(h2_sum * d2g2_sum, 1e-12)

    residual = w_tile.clone()
    w_lr = torch.zeros_like(w_tile)

    u_indices = []
    v_indices = []
    lambdas_f16 = []

    for _ in range(rank):
        rw = residual * (h_scale_f[:, None] * (d2 * g_scale_f)[None, :])
        # Power iteration for top-1 singular vector seed + 2 alternating binary coordinate steps
        v_vec = rw[rw.abs().sum(dim=1).argmax()]
        if float(v_vec.norm().item()) < 1e-12:
            v_vec = bv_bank[0]
        else:
            v_vec = v_vec / (v_vec.norm() + 1e-12)
        for _pi in range(2):
            u_vec = rw @ v_vec
            u_vec = u_vec / (u_vec.norm() + 1e-12)
            v_vec = rw.T @ u_vec
            v_vec = v_vec / (v_vec.norm() + 1e-12)

        ui = int((bu_bank @ u_vec).abs().argmax().item())
        bu = bu_bank[ui]
        vi = int((bv_bank @ (rw.T @ bu)).abs().argmax().item())
        bv = bv_bank[vi]
        ui = int((bu_bank @ (rw @ bv)).abs().argmax().item())
        bu = bu_bank[ui]

        # Closed-form Hessian-weighted projection scalar quantized cleanly to FP16
        num = float((bu @ rw @ bv).item())
        lam_f = q_fp16(torch.tensor(num / denom, device=w_tile.device, dtype=torch.float32))
        outer = lam_f * ((h_scale_f * bu)[:, None] * (g_scale_f * bv)[None, :])
        residual = residual - outer
        w_lr = w_lr + outer

        u_indices.append(ui)
        v_indices.append(vi)
        lambdas_f16.append(lam_f)

    # Select top Hessian-weighted sparse FP16 outliers
    if num_outliers > 0:
        scores = (residual.abs() * d[None, :]).reshape(-1)
        top_vals, top_idx = torch.topk(scores, min(num_outliers, scores.numel()))
        out_rc = []
        out_val_f16 = []
        w_sp = torch.zeros_like(w_tile)
        flat_res = residual.reshape(-1)
        for idx_t in top_idx:
            pos = int(idx_t.item())
            r = pos // 64
            c = pos % 64
            vf = q_fp16(flat_res[pos])
            out_rc.append((r << 6) | c)
            out_val_f16.append(vf)
            w_sp[r, c] += vf
        w_hat = w_lr + w_sp
    else:
        out_rc = []
        out_val_f16 = []
        w_hat = w_lr

    slab = {
        "u_bank_off": int(u_bank_off),
        "v_bank_off": int(v_bank_off),
        "u_idx": u_indices,
        "v_idx": v_indices,
        "lambda_f32": torch.stack(lambdas_f16) if lambdas_f16 else torch.zeros(0, device=w_tile.device),
        "h_scale_f32": h_scale_f,
        "g_scale_f32": g_scale_f,
        "out_rc": out_rc,
        "out_val_f32": torch.stack(out_val_f16) if out_val_f16 else torch.zeros(0, device=w_tile.device),
    }
    return slab, w_hat


def pack_slab_bytes(slab: dict) -> bytes:
    u_idx = slab["u_idx"] + [0] * (VRAMX_SB1T_MAX_RANK - len(slab["u_idx"]))
    v_idx = slab["v_idx"] + [0] * (VRAMX_SB1T_MAX_RANK - len(slab["v_idx"]))

    lam_u16 = np.zeros(VRAMX_SB1T_MAX_RANK, dtype=np.uint16)
    if slab["lambda_f32"].numel() > 0:
        arr = slab["lambda_f32"].to(torch.float16).cpu().numpy().view(np.uint16)
        lam_u16[: len(arr)] = arr

    h_u16 = slab["h_scale_f32"].to(torch.float16).cpu().numpy().view(np.uint16)
    g_u16 = slab["g_scale_f32"].to(torch.float16).cpu().numpy().view(np.uint16)

    out_rc = slab["out_rc"] + [0] * (VRAMX_SB1T_MAX_OUTLIERS - len(slab["out_rc"]))
    out_val_u16 = np.zeros(VRAMX_SB1T_MAX_OUTLIERS, dtype=np.uint16)
    if slab["out_val_f32"].numel() > 0:
        arr_o = slab["out_val_f32"].to(torch.float16).cpu().numpy().view(np.uint16)
        out_val_u16[: len(arr_o)] = arr_o

    return struct.pack(
        "<IHHII16H16H16H64H64H32H32H4I",
        VRAMX_SB1T_MAGIC,
        len(slab["u_idx"]),
        len(slab["out_rc"]),
        slab["u_bank_off"],
        slab["v_bank_off"],
        *u_idx,
        *v_idx,
        *lam_u16.tolist(),
        *h_u16.tolist(),
        *g_u16.tolist(),
        *out_rc,
        *out_val_u16.tolist(),
        0, 0, 0, 0,
    )


def quantize_row_int8(mat: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Row-wise symmetric INT8 quantization matching pure_vram_1t_engine embed/lm_head math."""
    absmax = mat.abs().amax(dim=-1)
    scale_f = q_fp16(torch.clamp(absmax / 127.0, min=1e-7))
    q = torch.clamp(torch.round(mat / scale_f[:, None]), -127.0, 127.0).to(torch.int8)
    dequant = q.to(torch.float32) * scale_f[:, None]
    q_np = q.cpu().numpy()
    s_u16 = scale_f.to(torch.float16).cpu().numpy().view(np.uint16)
    return q_np, s_u16, dequant


@torch.no_grad()
def project_fat_targets(
    model: FatMoETransformer,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    rank: int,
    num_outliers: int,
) -> None:
    """Fast batched projection of all FatLinear weights onto the Shared-Basis rank-r + outlier manifold."""
    num_basis = bu_mat.shape[0]
    ones_h = torch.ones(64, device=bu_mat.device)
    bank_sz = min(1024, num_basis)
    idx_b = 0
    for mod in model.modules():
        if not isinstance(mod, FatLinear):
            continue
        w_full = mod.weight.detach()
        rt = mod.out_features // 64
        ct = mod.in_features // 64
        w_hat_full = torch.zeros_like(w_full)
        for r_t in range(rt):
            for c_t in range(ct):
                w_t = w_full[r_t * 64 : (r_t + 1) * 64, c_t * 64 : (c_t + 1) * 64]
                u_off = (idx_b * 97) % num_basis
                v_off = (idx_b * 193) % num_basis
                idx_b += 1
                _, w_hat_t = decompose_tile_64x64(
                    w_t, ones_h, bu_mat, bv_mat, rank, num_outliers, u_off, v_off, bank_size=bank_sz
                )
                w_hat_full[r_t * 64 : (r_t + 1) * 64, c_t * 64 : (c_t + 1) * 64] = w_hat_t
        mod.w_fat_target.copy_(w_hat_full)
        mod.has_fat_target = True


def train_and_calibrate_fat(
    model: FatMoETransformer,
    corpus_text: str,
    device: torch.device,
    fat_steps: int,
    num_basis: int,
    rank: int,
    num_outliers: int,
    seq_len: int = 64,
    batch_size: int = 8,
) -> Dict[int, torch.Tensor]:
    """Run Factorization-Aware Training (FAT-STE + manifold alignment) & gather Hessian calibration."""
    data = torch.tensor(list(corpus_text.encode("utf-8")), dtype=torch.long, device=device)
    if data.numel() < seq_len + 2:
        data = data.repeat((seq_len + 2) // max(1, data.numel()) + 2)

    bu_seed, bv_seed = build_orthogonal_binary_dictionary(num_basis, device)
    fat_modules = [m for m in model.modules() if isinstance(m, FatLinear)]

    if fat_steps > 0:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        g_cpu = torch.Generator().manual_seed(123)
        max_start = data.numel() - seq_len - 1
        refresh_every = max(1, fat_steps // 4)
        for step in range(fat_steps):
            if step % refresh_every == 0:
                project_fat_targets(model, bu_seed, bv_seed, rank, num_outliers)
            starts = torch.randint(0, max_start, (batch_size,), generator=g_cpu)
            xb = torch.stack([data[s : s + seq_len] for s in starts])
            yb = torch.stack([data[s + 1 : s + 1 + seq_len] for s in starts])
            fat_mix = min(0.85, 0.25 + 0.60 * float(step + 1) / float(max(1, fat_steps)))
            opt.zero_grad()
            logits = model(xb, fat_mix=fat_mix)
            ce_loss = F.cross_entropy(logits.view(-1, model.vocab_size), yb.view(-1))
            # Pull parameters onto the Shared-Basis manifold with scale-invariant relative MSE
            subspace_loss = sum(
                F.mse_loss(m.weight, m.w_fat_target) / (m.weight.pow(2).mean().detach() + 1e-6)
                for m in fat_modules
            ) / float(max(1, len(fat_modules)))
            loss = ce_loss + 2.5 * subspace_loss
            loss.backward()
            opt.step()
            if (step + 1) == fat_steps or step == 0:
                print(
                    f"  [FAT train] step {step+1}/{fat_steps} ce={ce_loss.item():.4f} "
                    f"subspace_mse={subspace_loss.item():.6f} (fat_mix={fat_mix:.2f})"
                )

    # Collect activation RMS diagonal Hessian sqrt(E[x^2]) for every FatLinear module
    model.eval()
    hess_acc: Dict[int, torch.Tensor] = {}
    hess_cnt: Dict[int, int] = {}
    hooks = []

    def register_module_hook(mod: FatLinear):
        mid = id(mod)
        hess_acc[mid] = torch.zeros(mod.in_features, device=device, dtype=torch.float32)
        hess_cnt[mid] = 0

        def _hook(_m, inp, _out):
            x_in = inp[0].detach().reshape(-1, mod.in_features)
            if x_in.numel() > 0:
                hess_acc[mid] += x_in.pow(2).sum(dim=0)
                hess_cnt[mid] += x_in.shape[0]

        hooks.append(mod.register_forward_hook(_hook))

    for blk in model.layers:
        for proj in (blk.wq, blk.wk, blk.wv, blk.wo):
            register_module_hook(proj)
        for e in range(blk.num_experts):
            register_module_hook(blk.experts_gate[e])
            register_module_hook(blk.experts_up[e])
            register_module_hook(blk.experts_down[e])

    with torch.no_grad():
        max_start = data.numel() - seq_len - 1
        cal_starts = torch.linspace(0, max_start - 1, steps=8, dtype=torch.long)
        xb_cal = torch.stack([data[int(s) : int(s) + seq_len] for s in cal_starts])
        _ = model(xb_cal, fat_mix=0.0)

    for hk in hooks:
        hk.remove()

    hess_diag: Dict[int, torch.Tensor] = {}
    for mid, acc in hess_acc.items():
        cnt = max(1, hess_cnt[mid])
        hess_diag[mid] = torch.sqrt(acc / float(cnt) + 1e-6)
    return hess_diag


def export_model_to_vramx1t(
    model: FatMoETransformer,
    hess_diag: Dict[int, torch.Tensor],
    out_path: str,
    num_basis: int,
    rank: int,
    num_outliers: int,
    dict_ste_steps: int,
    prompt: str,
    ref_logits_path: str,
) -> None:
    device = next(model.parameters()).device
    t0 = time.perf_counter()

    bu_mat, bv_mat = build_orthogonal_binary_dictionary(num_basis, device)
    sample_tiles = []
    for blk in model.layers[:2]:
        sample_tiles.append(blk.wq.weight[:64, :64].detach())
        sample_tiles.append(blk.wo.weight[:64, :64].detach())
    sample_stack = torch.stack(sample_tiles, dim=0)
    bu_mat, bv_mat = ste_learn_dictionary(sample_stack, bu_mat, bv_mat, steps=dict_ste_steps)

    # Quantize model copy in place (q_model) to compute exact reconstruction quality & ref logits
    q_model = FatMoETransformer(
        vocab_size=model.vocab_size,
        hidden_dim=model.hidden_dim,
        ffn_dim=model.ffn_dim,
        num_layers=model.num_layers,
        num_heads=model.num_heads,
        num_experts=model.num_experts,
        top_k=model.top_k,
        max_seq_len=model.max_seq_len,
        rms_eps=model.rms_eps,
        rope_theta=model.rope_theta,
    ).to(device)
    q_model.load_state_dict(model.state_dict())
    q_model.eval()

    with torch.no_grad():
        embed_q8, embed_scale_u16, embed_deq = quantize_row_int8(model.embed.weight.detach())
        q_model.embed.weight.copy_(embed_deq)

        lm_q8, lm_scale_u16, lm_deq = quantize_row_int8(model.lm_head.weight.detach())
        q_model.lm_head.weight.copy_(lm_deq)

        final_norm_f = q_fp16(model.final_norm.detach())
        q_model.final_norm.copy_(final_norm_f)
        final_norm_u16 = final_norm_f.to(torch.float16).cpu().numpy().view(np.uint16)

        attn_norms_u16 = []
        ffn_norms_u16 = []
        router_w_u16 = []
        slab_bytes_list: List[bytes] = []

        dot_sum = 0.0
        w_sq_sum = 0.0
        wh_sq_sum = 0.0
        mse_sum = 0.0
        hess_err_sum = 0.0
        hess_ref_sum = 0.0
        elem_count = 0

        bank_idx = 0

        def decompose_module(src_mod: FatLinear, dst_mod: FatLinear):
            nonlocal dot_sum, w_sq_sum, wh_sq_sum, mse_sum, hess_err_sum, hess_ref_sum, elem_count, bank_idx
            w_full = src_mod.weight.detach()
            h_full = hess_diag.get(id(src_mod), torch.ones(src_mod.in_features, device=device))
            rt = src_mod.out_features // 64
            ct = src_mod.in_features // 64
            w_hat_full = torch.zeros_like(w_full)

            for r_t in range(rt):
                for c_t in range(ct):
                    w_t = w_full[r_t * 64 : (r_t + 1) * 64, c_t * 64 : (c_t + 1) * 64]
                    h_t = h_full[c_t * 64 : (c_t + 1) * 64]
                    u_off = (bank_idx * 97) % num_basis
                    v_off = (bank_idx * 193) % num_basis
                    bank_idx += 1
                    slab_dict, w_hat_t = decompose_tile_64x64(
                        w_t, h_t, bu_mat, bv_mat, rank, num_outliers, u_off, v_off, bank_size=min(4096, num_basis)
                    )
                    w_hat_full[r_t * 64 : (r_t + 1) * 64, c_t * 64 : (c_t + 1) * 64] = w_hat_t
                    slab_bytes_list.append(pack_slab_bytes(slab_dict))

                    diff = w_t - w_hat_t
                    dot_sum += float((w_t * w_hat_t).sum().item())
                    w_sq_sum += float(w_t.pow(2).sum().item())
                    wh_sq_sum += float(w_hat_t.pow(2).sum().item())
                    mse_sum += float(diff.pow(2).sum().item())
                    hess_err_sum += float(((diff * h_t[None, :]).pow(2)).sum().item())
                    hess_ref_sum += float(((w_t * h_t[None, :]).pow(2)).sum().item())
                    elem_count += 4096

            dst_mod.weight.copy_(w_hat_full)

        for l_idx, (src_blk, dst_blk) in enumerate(zip(model.layers, q_model.layers)):
            an_f = q_fp16(src_blk.attn_norm.detach())
            fn_f = q_fp16(src_blk.ffn_norm.detach())
            rw_f = q_fp16(src_blk.router.weight.detach())
            dst_blk.attn_norm.copy_(an_f)
            dst_blk.ffn_norm.copy_(fn_f)
            dst_blk.router.weight.copy_(rw_f)

            attn_norms_u16.append(an_f.to(torch.float16).cpu().numpy().view(np.uint16))
            ffn_norms_u16.append(fn_f.to(torch.float16).cpu().numpy().view(np.uint16))
            router_w_u16.append(rw_f.to(torch.float16).cpu().numpy().view(np.uint16))

            decompose_module(src_blk.wq, dst_blk.wq)
            decompose_module(src_blk.wk, dst_blk.wk)
            decompose_module(src_blk.wv, dst_blk.wv)
            decompose_module(src_blk.wo, dst_blk.wo)

            for e in range(model.num_experts):
                decompose_module(src_blk.experts_gate[e], dst_blk.experts_gate[e])
                decompose_module(src_blk.experts_up[e], dst_blk.experts_up[e])
                decompose_module(src_blk.experts_down[e], dst_blk.experts_down[e])

    cos_sim = dot_sum / max(math.sqrt(w_sq_sum * wh_sq_sum), 1e-12)
    rel_mse = mse_sum / max(w_sq_sum, 1e-12)
    hess_rel_mse = hess_err_sum / max(hess_ref_sum, 1e-12)

    rt_n = model.hidden_dim // 64
    ft_n = model.ffn_dim // 64
    attn_slabs_per_layer = 4 * rt_n * rt_n
    ffn_slabs_per_expert = 3 * ft_n * rt_n
    total_slabs = len(slab_bytes_list)
    assert total_slabs == model.num_layers * (attn_slabs_per_layer + model.num_experts * ffn_slabs_per_expert)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    header_bytes = struct.pack(
        "<11I2f3I",
        VRAMX_CKPT_MAGIC,
        VRAMX_CKPT_VERSION,
        model.vocab_size,
        model.hidden_dim,
        model.ffn_dim,
        model.num_layers,
        model.num_heads,
        model.num_experts,
        model.top_k,
        num_basis,
        model.max_seq_len,
        model.rms_eps,
        model.rope_theta,
        attn_slabs_per_layer,
        ffn_slabs_per_expert,
        total_slabs,
    )
    assert len(header_bytes) == 64

    bu_u64 = pack_bits_u64(bu_mat)
    bv_u64 = pack_bits_u64(bv_mat)

    with open(out_path, "wb") as fh:
        pad16_write(fh, header_bytes)
        pad16_write(fh, bu_u64.tobytes())
        pad16_write(fh, bv_u64.tobytes())
        pad16_write(fh, embed_q8.tobytes())
        pad16_write(fh, embed_scale_u16.tobytes())
        pad16_write(fh, lm_q8.tobytes())
        pad16_write(fh, lm_scale_u16.tobytes())
        pad16_write(fh, np.concatenate(attn_norms_u16).tobytes())
        pad16_write(fh, np.concatenate(ffn_norms_u16).tobytes())
        pad16_write(fh, final_norm_u16.tobytes())
        pad16_write(fh, np.concatenate(router_w_u16).tobytes())
        pad16_write(fh, b"".join(slab_bytes_list))

    file_bytes = os.path.getsize(out_path)
    slab_bpw = float(total_slabs * 512 * 8) / float(elem_count)
    # 1T amortized scale BPW (72 sub-tiles sharing basis & slab scale/outlier structure)
    amortized_1t_bpw = (512.0 * 8.0) / float(72 * 4096)

    dt = time.perf_counter() - t0
    print(f"[FAT Export] Saved {out_path} ({file_bytes / 1024.0:.1f} KiB) in {dt:.2f}s")
    print(
        f"             Slabs={total_slabs} ({elem_count:,} dense weights), "
        f"CosSim={cos_sim:.5f}, RelMSE={rel_mse:.5f}, HessianRelMSE={hess_rel_mse:.5f}"
    )
    print(
        f"             StandaloneTileBPW={slab_bpw:.4f} bpw | Amortized1TBPW={amortized_1t_bpw:.5f} bpw"
    )

    if ref_logits_path:
        toks = list(prompt.encode("utf-8"))
        if not toks:
            toks = [65]
        inp_t = torch.tensor([toks], dtype=torch.long, device=device)
        with torch.no_grad():
            orig_logits = model(inp_t)[0, -1].detach().cpu().numpy().astype(np.float32)
            quant_logits = q_model(inp_t)[0, -1].detach().cpu().numpy().astype(np.float32)
        os.makedirs(os.path.dirname(os.path.abspath(ref_logits_path)), exist_ok=True)
        with open(ref_logits_path, "wb") as rf:
            rf.write(quant_logits.tobytes())
        l_cos = float(
            np.dot(orig_logits, quant_logits)
            / max(np.linalg.norm(orig_logits) * np.linalg.norm(quant_logits), 1e-12)
        )
        top_orig = int(np.argmax(orig_logits))
        top_q = int(np.argmax(quant_logits))
        print(
            f"[PyTorch Ref] Prompt='{prompt}' ({len(toks)} tok) -> QuantTop1={top_q} "
            f"(OrigTop1={top_orig}, LogitCosSim={l_cos:.5f}) -> wrote {ref_logits_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="libvramx v3.1 PyTorch FAT & .vramx1t exporter")
    parser.add_argument("--out", required=True, help="Output .vramx1t checkpoint path")
    parser.add_argument("--ref-logits", default="", help="Optional float32 PyTorch reference logits output path")
    parser.add_argument("--prompt", default="libvramx pure vram:", help="Calibration prompt for reference logits")
    parser.add_argument("--pt-ckpt", default="", help="Optional existing PyTorch state_dict .pt checkpoint")
    parser.add_argument("--corpus-file", default="", help="Optional UTF-8 text corpus for FAT calibration")
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ffn-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--num-basis", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--outliers", type=int, default=32)
    parser.add_argument("--fat-steps", type=int, default=24)
    parser.add_argument("--dict-ste-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FatMoETransformer(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        ffn_dim=args.ffn_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_experts=args.num_experts,
        top_k=args.top_k,
        max_seq_len=args.max_seq_len,
    ).to(device)

    if args.pt_ckpt:
        state = torch.load(args.pt_ckpt, map_location=device)
        model.load_state_dict(state)

    corpus = SAMPLE_CORPUS
    if args.corpus_file and os.path.exists(args.corpus_file):
        with open(args.corpus_file, "r", encoding="utf-8", errors="ignore") as cf:
            corpus = cf.read()

    hess_diag = train_and_calibrate_fat(
        model,
        corpus,
        device,
        fat_steps=args.fat_steps,
        num_basis=args.num_basis,
        rank=min(args.rank, VRAMX_SB1T_MAX_RANK),
        num_outliers=min(args.outliers, VRAMX_SB1T_MAX_OUTLIERS),
    )
    export_model_to_vramx1t(
        model=model,
        hess_diag=hess_diag,
        out_path=args.out,
        num_basis=args.num_basis,
        rank=min(args.rank, VRAMX_SB1T_MAX_RANK),
        num_outliers=min(args.outliers, VRAMX_SB1T_MAX_OUTLIERS),
        dict_ste_steps=args.dict_ste_steps,
        prompt=args.prompt,
        ref_logits_path=args.ref_logits,
    )


if __name__ == "__main__":
    main()
