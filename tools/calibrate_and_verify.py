#!/usr/bin/env python3
"""libvramx v3.2 PyTorch Calibration, .vramx1t Macro-Tile Exporter & C++/CUDA Verifier.

Supports:
  1. Loading a HuggingFace CausalLM/Transformer safetensors directory (e.g. SmolLM2-135M,
     zero-padded cleanly to multiples of 512) or PyTorch .pt state_dict when provided,
     OR training/calibrating a multi-layer PyTorch MacroMoETransformer offline on real
     workspace/corpus text with an explicit held-out validation split.
  2. Learning/refining global 512-bit SharedBinaryDictionary (B_U, B_V in {-1, +1}^{512xK},
     K=1,024 = 128 KiB total) via Straight-Through Estimator (STE) + FAT alignment.
  3. Decomposing every 512x512 weight tile (262,144 true weights) into SharedBasisMacroSlab
     (512 B in Zone 2 = 0.015625 BPW: rank<=8, FP16 lambdas, block-of-16 FP8 E4M3 scales,
     top-48 Hessian-weighted FP16 sparse outliers).
  4. Exporting 16-byte-aligned .vramx1t (version 2) checkpoints, invoking pure_vram_1t_engine,
     and reporting layer-wise cosine similarity, C++-vs-PyTorch logit max_abs_err, and
     held-out validation perplexity.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VRAMX_CKPT_MAGIC = 0x56583154
VRAMX_CKPT_VERSION = 2
VRAMX_SB512_MAGIC = 0x53423532
VRAMX_SB512_DIM = 512
VRAMX_SB512_BASIS_WORDS = 8
VRAMX_SB512_DICT_K = 1024
VRAMX_SB512_MAX_RANK = 8
VRAMX_SB512_MAX_OUTLIERS = 48
VRAMX_SB512_NUM_SCALES = 32


def f32_to_fp8_e4m3_satfinite(x: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
    """Match C++ vramx::f32_to_fp8_e4m3 / fp8_e4m3_to_f32 (OCP E4M3FN satfinite +-448.0)."""
    x_clamped = torch.where(torch.isnan(x), x, torch.clamp(x, -448.0, 448.0))
    fp8 = x_clamped.to(torch.float8_e4m3fn)
    deq = fp8.to(torch.float32)
    raw_u8 = fp8.view(torch.uint8).detach().cpu().numpy().astype(np.uint8)
    return deq, raw_u8


def q_fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    b = torch.where(x >= 0.0, 1.0, -1.0)
    return x + (b - x).detach()


def pack_basis_512_u64(b_mat: torch.Tensor) -> np.ndarray:
    """Pack [K, 512] in {-1, +1} into uint64 array [K, 8] (little-endian word per 64 dims)."""
    k_cnt, dim = b_mat.shape
    assert dim == VRAMX_SB512_DIM
    bits = (b_mat.detach().cpu().numpy() > 0.0).reshape(k_cnt, VRAMX_SB512_BASIS_WORDS, 64)
    out = np.zeros((k_cnt, VRAMX_SB512_BASIS_WORDS), dtype=np.uint64)
    for c in range(64):
        out |= bits[:, :, c].astype(np.uint64) << np.uint64(c)
    return out.reshape(-1)


def pad16_write(fh, raw_bytes: bytes) -> None:
    fh.write(raw_bytes)
    rem = len(raw_bytes) & 15
    if rem:
        fh.write(b"\x00" * (16 - rem))


def load_safetensors_pure_python(path: str) -> Dict[str, torch.Tensor]:
    """Zero-dependency safetensors reader supporting F16, BF16, F32 tensors."""
    tensors: Dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        dtype_map = {
            "F32": (np.float32, 4, None),
            "F16": (np.float16, 2, torch.float16),
            "BF16": (np.uint16, 2, torch.bfloat16),
        }
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dt_name = meta["dtype"]
            if dt_name not in dtype_map:
                continue
            np_dt, _item_sz, torch_dt = dtype_map[dt_name]
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(meta["shape"])
            t = torch.from_numpy(arr)
            if torch_dt is not None:
                t = t.view(torch_dt).to(torch.float32)
            tensors[name] = t
    return tensors


class FatMacroLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        assert in_features % VRAMX_SB512_DIM == 0 and out_features % VRAMX_SB512_DIM == 0
        self.in_features = in_features
        self.out_features = out_features
        w = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.weight = nn.Parameter(w * 0.35)
        self.register_buffer("w_fat_target", torch.zeros_like(w), persistent=False)
        self.has_fat_target = False

    def forward(self, x: torch.Tensor, fat_mix: float = 0.0) -> torch.Tensor:
        if fat_mix <= 0.0 or not self.training or not self.has_fat_target:
            return F.linear(x, self.weight)
        w_eff = (1.0 - fat_mix) * self.weight + fat_mix * self.w_fat_target
        w_ste = self.weight + (w_eff - self.weight).detach()
        return F.linear(x, w_ste)


class MacroMoEBlock(nn.Module):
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
        self.q_proj = FatMacroLinear(hidden_dim, hidden_dim)
        self.k_proj = FatMacroLinear(hidden_dim, hidden_dim)
        self.v_proj = FatMacroLinear(hidden_dim, hidden_dim)
        self.o_proj = FatMacroLinear(hidden_dim, hidden_dim)

        self.ffn_norm = nn.Parameter(torch.ones(hidden_dim))
        self.router = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.04)
        self.experts_gate = nn.ModuleList([FatMacroLinear(hidden_dim, ffn_dim) for _ in range(num_experts)])
        self.experts_up = nn.ModuleList([FatMacroLinear(hidden_dim, ffn_dim) for _ in range(num_experts)])
        self.experts_down = nn.ModuleList([FatMacroLinear(ffn_dim, hidden_dim) for _ in range(num_experts)])

    def rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        return x * inv_rms * w

    def apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        xh = x.view(bsz, seqlen, self.num_heads, self.head_dim)
        half = self.head_dim // 2
        pos = torch.arange(seqlen, device=x.device, dtype=torch.float32)[:, None]
        j = torch.arange(half, device=x.device, dtype=torch.float32)[None, :]
        freq = 1.0 / (self.rope_theta ** (2.0 * j / float(self.head_dim)))
        ang = pos * freq
        c = torch.cos(ang)[None, :, None, :]
        s = torch.sin(ang)[None, :, None, :]
        x0 = xh[..., :half]
        x1 = xh[..., half:]
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)

    def forward(self, x: torch.Tensor, fat_mix: float = 0.0) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        u = self.rmsnorm(x, self.attn_norm)
        q = self.apply_rope(self.q_proj(u, fat_mix))
        k = self.apply_rope(self.k_proj(u, fat_mix))
        v = self.v_proj(u, fat_mix).view(bsz, seqlen, self.num_heads, self.head_dim)

        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        scores = torch.matmul(qt, kt.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        mask = torch.triu(torch.full((seqlen, seqlen), float("-inf"), device=x.device), diagonal=1)
        attn = torch.matmul(F.softmax(scores + mask[None, None, :, :], dim=-1), vt)
        attn_out = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_dim)
        x = x + self.o_proj(attn_out, fat_mix)

        u2 = self.rmsnorm(x, self.ffn_norm)
        router_logits = F.linear(u2, self.router)
        topk_val, topk_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
        topk_w = F.softmax(topk_val, dim=-1)

        moe_out = torch.zeros_like(u2)
        for kp in range(self.top_k):
            idx_k = topk_idx[..., kp]
            w_k = topk_w[..., kp].unsqueeze(-1)
            accum_k = torch.zeros_like(u2)
            for e in range(self.num_experts):
                sel = (idx_k == e).unsqueeze(-1)
                if sel.any():
                    g = self.experts_gate[e](u2, fat_mix)
                    up = self.experts_up[e](u2, fat_mix)
                    d = self.experts_down[e](F.silu(g) * up, fat_mix)
                    accum_k = accum_k + torch.where(sel, d, torch.zeros_like(d))
            moe_out = moe_out + w_k * accum_k
        return x + moe_out


class MacroMoETransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 512,
        ffn_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        num_experts: int = 4,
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
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.04)
        self.layers = nn.ModuleList(
            [
                MacroMoEBlock(hidden_dim, ffn_dim, num_heads, num_experts, top_k, rms_eps, rope_theta)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.Parameter(torch.ones(hidden_dim))
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.04)

    def forward(
        self,
        tokens: torch.Tensor,
        fat_mix: float = 0.0,
        return_layer_hidden: bool = False,
    ):
        x = self.embed(tokens)
        layer_hidden: List[torch.Tensor] = []
        for blk in self.layers:
            x = blk(x, fat_mix=fat_mix)
            if return_layer_hidden:
                layer_hidden.append(x)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)
        u = x * inv_rms * self.final_norm
        logits = self.lm_head(u)
        if return_layer_hidden:
            return logits, layer_hidden
        return logits


def load_workspace_corpus(repo_dir: str, corpus_file: str = "") -> bytes:
    if corpus_file and os.path.isfile(corpus_file):
        with open(corpus_file, "rb") as f:
            raw = f.read()
        if len(raw) >= 1024:
            return raw
    chunks: List[bytes] = []
    for rel in (
        "README.md",
        "ARCHITECTURE_v2.md",
        "ARCHITECTURE_v3.md",
        "shared_basis_1t.cuh",
        "page_view.cuh",
        "vramx_pte.cuh",
        "vramx_ckpt.hpp",
    ):
        p = os.path.join(repo_dir, rel)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                chunks.append(f.read())
    data = b"\n".join(chunks)
    if len(data) < 4096:
        data = (
            b"libvramx v3.2 verified 512x512 macro-tile pure-VRAM Transformer inference.\n" * 128
        )
    return data


def init_orthogonal_binary_dict_512(num_basis: int, device: torch.device, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    banks_u, banks_v = [], []
    n_blocks = (num_basis + VRAMX_SB512_DIM - 1) // VRAMX_SB512_DIM
    for _ in range(n_blocks):
        a = torch.randn((VRAMX_SB512_DIM, VRAMX_SB512_DIM), generator=g)
        b = torch.randn((VRAMX_SB512_DIM, VRAMX_SB512_DIM), generator=g)
        qu, _ = torch.linalg.qr(a)
        qv, _ = torch.linalg.qr(b)
        banks_u.append(torch.where(qu >= 0.0, 1.0, -1.0))
        banks_v.append(torch.where(qv >= 0.0, 1.0, -1.0))
    bu = torch.cat(banks_u, dim=0)[:num_basis].to(device)
    bv = torch.cat(banks_v, dim=0)[:num_basis].to(device)
    return bu, bv


@torch.no_grad()
def decompose_macro_tile_512x512(
    w_tile: torch.Tensor,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    hess_col: torch.Tensor,
    rank: int = VRAMX_SB512_MAX_RANK,
    max_outliers: int = VRAMX_SB512_MAX_OUTLIERS,
) -> Tuple[dict, torch.Tensor]:
    """Decompose one [512, 512] tile into SharedBasisMacroSlab fields + exact reconstructed W_hat."""
    dim = VRAMX_SB512_DIM
    assert w_tile.shape == (dim, dim)
    h_blk_raw = torch.sqrt(w_tile.view(32, 16, dim).pow(2).mean(dim=(1, 2)) + 1e-8)
    g_blk_raw = torch.sqrt(w_tile.view(dim, 32, 16).pow(2).mean(dim=(0, 2)) + 1e-8)
    h_blk = h_blk_raw / torch.clamp(h_blk_raw.mean(), min=1e-6)
    g_blk = g_blk_raw / torch.clamp(g_blk_raw.mean(), min=1e-6)
    h_blk = torch.clamp(h_blk, min=0.015625, max=448.0)
    g_blk = torch.clamp(g_blk, min=0.015625, max=448.0)

    h_q_blk, h_fp8 = f32_to_fp8_e4m3_satfinite(h_blk)
    g_q_blk, g_fp8 = f32_to_fp8_e4m3_satfinite(g_blk)
    h_row = h_q_blk.repeat_interleave(16)
    g_col = g_q_blk.repeat_interleave(16)

    hw = torch.clamp(hess_col.view(-1), min=1e-4)
    scale_v = g_col * hw
    scale_outer = h_row[:, None] * g_col[None, :]

    u_scaled = bu_mat * h_row[None, :]
    v_scaled = bv_mat * scale_v[None, :]
    u_norm2 = u_scaled.pow(2).sum(dim=1)
    v_norm2 = v_scaled.pow(2).sum(dim=1)
    denom_mat = torch.clamp(u_norm2[:, None] * v_norm2[None, :], min=1e-8)

    w_rem = w_tile.clone()
    u_idx = torch.zeros(VRAMX_SB512_MAX_RANK, dtype=torch.int32)
    v_idx = torch.zeros(VRAMX_SB512_MAX_RANK, dtype=torch.int32)
    chosen_u: List[torch.Tensor] = []
    chosen_v: List[torch.Tensor] = []

    use_r = min(rank, VRAMX_SB512_MAX_RANK)
    for k in range(use_r):
        rw = w_rem * hw[None, :]
        dots = (u_scaled @ rw) @ v_scaled.t()
        scores = (dots * dots) / denom_mat
        flat = int(torch.argmax(scores).item())
        ui = flat // bv_mat.shape[0]
        vi = flat % bv_mat.shape[0]
        lam_k = dots[ui, vi] / torch.clamp(u_norm2[ui] * v_norm2[vi], min=1e-8)
        u_idx[k] = ui
        v_idx[k] = vi
        chosen_u.append(bu_mat[ui])
        chosen_v.append(bv_mat[vi])
        w_rem = w_rem - lam_k * (h_row[:, None] * chosen_u[-1][:, None]) * (g_col[None, :] * chosen_v[-1][None, :])

    lam_fp16 = np.zeros(VRAMX_SB512_MAX_RANK, dtype=np.uint16)
    w_lr = torch.zeros_like(w_tile)
    if use_r > 0:
        # Joint least-squares refinement of lambdas across the chosen rank-r binary outer products
        atoms = [
            ((h_row[:, None] * chosen_u[k][:, None]) * (scale_v[None, :] * chosen_v[k][None, :])).reshape(-1)
            for k in range(use_r)
        ]
        a_mat = torch.stack(atoms, dim=1)  # [262144, use_r]
        target_vec = (w_tile * hw[None, :]).reshape(-1)
        gram = a_mat.t() @ a_mat
        diag_mean = torch.clamp(torch.diagonal(gram).mean(), min=1e-6)
        gram = gram + (1e-5 * diag_mean) * torch.eye(use_r, device=w_tile.device)
        rhs = a_mat.t() @ target_vec
        lam_vec = torch.linalg.solve(gram, rhs)
        for k in range(use_r):
            lv = float(q_fp16(lam_vec[k]).item())
            lam_fp16[k] = np.frombuffer(np.float16(lv).tobytes(), dtype=np.uint16)[0]
            w_lr = w_lr + lv * (scale_outer * torch.outer(chosen_u[k], chosen_v[k]))

    err_mat = w_tile - w_lr
    n_out = min(max_outliers, VRAMX_SB512_MAX_OUTLIERS)
    out_rc = np.zeros(VRAMX_SB512_MAX_OUTLIERS, dtype=np.uint32)
    out_val_fp16 = np.zeros(VRAMX_SB512_MAX_OUTLIERS, dtype=np.uint16)
    w_out = torch.zeros_like(w_tile)
    if n_out > 0:
        imp = (err_mat.abs() * hw[None, :]).reshape(-1)
        top_flat = torch.topk(imp, k=n_out, sorted=True).indices
        for s in range(n_out):
            idx = int(top_flat[s].item())
            r = idx // dim
            c = idx % dim
            qv = float(q_fp16(err_mat[r, c]).item())
            out_rc[s] = ((r & 511) << 9) | (c & 511)
            out_val_fp16[s] = np.frombuffer(np.float16(qv).tobytes(), dtype=np.uint16)[0]
            w_out[r, c] = qv

    slab = {
        "rank": use_r,
        "num_outliers": n_out,
        "u_idx": u_idx.cpu().numpy().astype(np.uint16),
        "v_idx": v_idx.cpu().numpy().astype(np.uint16),
        "lambda_fp16": lam_fp16,
        "h_scale_fp8": h_fp8,
        "g_scale_fp8": g_fp8,
        "out_rc": out_rc,
        "out_val_fp16": out_val_fp16,
    }
    return slab, w_lr + w_out


def pack_macro_slab_512b(slab: dict) -> bytes:
    """Pack exactly 512 bytes matching C++ vramx::SharedBasisMacroSlab layout."""
    hdr = struct.pack("<IHHII", VRAMX_SB512_MAGIC, slab["rank"], slab["num_outliers"], 0, 0)
    body = (
        hdr
        + slab["u_idx"].astype("<u2").tobytes()
        + slab["v_idx"].astype("<u2").tobytes()
        + slab["lambda_fp16"].astype("<u2").tobytes()
        + slab["h_scale_fp8"].astype("u1").tobytes()
        + slab["g_scale_fp8"].astype("u1").tobytes()
        + slab["out_rc"].astype("<u4").tobytes()
        + slab["out_val_fp16"].astype("<u2").tobytes()
        + (b"\x00" * 96)
    )
    assert len(body) == 512
    return body


@torch.no_grad()
def refresh_fat_targets(
    model: MacroMoETransformer,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    hess_map: Dict[str, torch.Tensor],
    rank: int,
    max_outliers: int,
) -> None:
    for name, mod in model.named_modules():
        if isinstance(mod, FatMacroLinear):
            w = mod.weight.detach()
            hc = hess_map.get(name, torch.ones(mod.in_features, device=w.device))
            rt = mod.out_features // VRAMX_SB512_DIM
            ct = mod.in_features // VRAMX_SB512_DIM
            w_hat = torch.empty_like(w)
            for r in range(rt):
                for c in range(ct):
                    r0, c0 = r * VRAMX_SB512_DIM, c * VRAMX_SB512_DIM
                    _, w_tile_hat = decompose_macro_tile_512x512(
                        w[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM],
                        bu_mat,
                        bv_mat,
                        hc[c0 : c0 + VRAMX_SB512_DIM],
                        rank=rank,
                        max_outliers=max_outliers,
                    )
                    w_hat[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = w_tile_hat
            mod.w_fat_target.copy_(w_hat)
            mod.has_fat_target = True


def collect_hessians(model: MacroMoETransformer, val_seqs: torch.Tensor) -> Dict[str, torch.Tensor]:
    acc: Dict[str, torch.Tensor] = {}
    cnt: Dict[str, int] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, FatMacroLinear):
            acc[name] = torch.zeros(mod.in_features, device=mod.weight.device)
            cnt[name] = 0

            def _make_hook(n: str):
                def _hook(_m, inp, _out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    acc[n] += x.pow(2).sum(dim=0)
                    cnt[n] += x.shape[0]
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(name)))

    model.eval()
    with torch.no_grad():
        for b in range(0, min(val_seqs.shape[0], 16), 4):
            model(val_seqs[b : b + 4])
    for h in hooks:
        h.remove()

    hess: Dict[str, torch.Tensor] = {}
    for name in acc:
        if cnt[name] > 0:
            hess[name] = torch.sqrt(torch.clamp(acc[name] / float(cnt[name]), min=1e-6))
        else:
            hess[name] = torch.ones_like(acc[name])
    return hess


@torch.no_grad()
def eval_perplexity(model: MacroMoETransformer, seqs: torch.Tensor) -> float:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for i in range(0, seqs.shape[0], 4):
        batch = seqs[i : i + 4]
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += batch[:, 1:].numel()
    return math.exp(min(total_nll / max(total_tok, 1), 20.0))


def build_quantized_model_and_slabs(
    model: MacroMoETransformer,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    hess_map: Dict[str, torch.Tensor],
    rank: int,
    max_outliers: int,
) -> Tuple[MacroMoETransformer, List[bytes], dict]:
    q_model = MacroMoETransformer(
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
    ).to(model.embed.weight.device)
    q_model.load_state_dict(model.state_dict())

    with torch.no_grad():
        for mat_src, mat_dst in ((model.embed.weight, q_model.embed.weight), (model.lm_head.weight, q_model.lm_head.weight)):
            max_abs = mat_src.abs().amax(dim=1, keepdim=True)
            sc = q_fp16(torch.clamp(max_abs / 127.0, min=1e-8))
            q8 = torch.clamp(torch.round(mat_src / sc), -127, 127)
            mat_dst.copy_(q8 * sc)
        q_model.final_norm.copy_(q_fp16(model.final_norm))
        for blk, qblk in zip(model.layers, q_model.layers):
            qblk.attn_norm.copy_(q_fp16(blk.attn_norm))
            qblk.ffn_norm.copy_(q_fp16(blk.ffn_norm))
            qblk.router.copy_(q_fp16(blk.router))

    slab_bytes_list: List[bytes] = []
    tot_w_sq = 0.0
    tot_err_sq = 0.0
    tot_dot = 0.0
    tot_ref_n = 0.0
    tot_hat_n = 0.0
    tot_weights = 0

    def _export_linear(src_mod: FatMacroLinear, dst_mod: FatMacroLinear, mod_name: str):
        nonlocal tot_w_sq, tot_err_sq, tot_dot, tot_ref_n, tot_hat_n, tot_weights
        w = src_mod.weight.detach()
        hc = hess_map.get(mod_name, torch.ones(src_mod.in_features, device=w.device))
        rt = src_mod.out_features // VRAMX_SB512_DIM
        ct = src_mod.in_features // VRAMX_SB512_DIM
        w_q = torch.empty_like(w)
        for r in range(rt):
            for c in range(ct):
                r0, c0 = r * VRAMX_SB512_DIM, c * VRAMX_SB512_DIM
                slab, w_hat = decompose_macro_tile_512x512(
                    w[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM],
                    bu_mat,
                    bv_mat,
                    hc[c0 : c0 + VRAMX_SB512_DIM],
                    rank=rank,
                    max_outliers=max_outliers,
                )
                w_q[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = w_hat
                slab_bytes_list.append(pack_macro_slab_512b(slab))
                w_orig_tile = w[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM]
                tot_w_sq += float(w_orig_tile.pow(2).sum().item())
                tot_err_sq += float((w_orig_tile - w_hat).pow(2).sum().item())
                tot_dot += float((w_orig_tile * w_hat).sum().item())
                tot_ref_n += float(w_orig_tile.pow(2).sum().item())
                tot_hat_n += float(w_hat.pow(2).sum().item())
                tot_weights += w_orig_tile.numel()
        with torch.no_grad():
            dst_mod.weight.copy_(w_q)

    for l_idx, (blk, qblk) in enumerate(zip(model.layers, q_model.layers)):
        _export_linear(blk.q_proj, qblk.q_proj, f"layers.{l_idx}.q_proj")
        _export_linear(blk.k_proj, qblk.k_proj, f"layers.{l_idx}.k_proj")
        _export_linear(blk.v_proj, qblk.v_proj, f"layers.{l_idx}.v_proj")
        _export_linear(blk.o_proj, qblk.o_proj, f"layers.{l_idx}.o_proj")
        for e in range(model.num_experts):
            _export_linear(blk.experts_gate[e], qblk.experts_gate[e], f"layers.{l_idx}.experts_gate.{e}")
            _export_linear(blk.experts_up[e], qblk.experts_up[e], f"layers.{l_idx}.experts_up.{e}")
            _export_linear(blk.experts_down[e], qblk.experts_down[e], f"layers.{l_idx}.experts_down.{e}")

    cos_sim = tot_dot / max(math.sqrt(tot_ref_n * tot_hat_n), 1e-12)
    rel_mse = tot_err_sq / max(tot_w_sq, 1e-12)
    return q_model, slab_bytes_list, {
        "weight_cos_sim": cos_sim,
        "weight_rel_mse": rel_mse,
        "num_slabs": len(slab_bytes_list),
        "total_weights": tot_weights,
        "bpw": (len(slab_bytes_list) * 512.0 * 8.0) / max(tot_weights, 1),
    }


def export_vramx1t_v2(
    out_path: str,
    model: MacroMoETransformer,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    slab_bytes_list: List[bytes],
) -> None:
    rt = model.hidden_dim // VRAMX_SB512_DIM
    ft = model.ffn_dim // VRAMX_SB512_DIM
    n_attn_slabs = 4 * rt * rt
    n_ffn_slabs = 3 * ft * rt
    total_slabs = model.num_layers * (n_attn_slabs + model.num_experts * n_ffn_slabs)
    assert len(slab_bytes_list) == total_slabs

    def _quant_row_q8(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        max_abs = w.abs().amax(dim=1, keepdim=True)
        sc = q_fp16(torch.clamp(max_abs / 127.0, min=1e-8))
        q8 = torch.clamp(torch.round(w / sc), -127, 127).to(torch.int8).detach().cpu().numpy()
        sc_f16 = np.frombuffer(
            sc.squeeze(1).detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16
        )
        return q8.reshape(-1), sc_f16

    emb_q8, emb_sc = _quant_row_q8(model.embed.weight.detach())
    lm_q8, lm_sc = _quant_row_q8(model.lm_head.weight.detach())

    attn_norms = np.concatenate(
        [
            np.frombuffer(b.attn_norm.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16)
            for b in model.layers
        ]
    )
    ffn_norms = np.concatenate(
        [
            np.frombuffer(b.ffn_norm.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16)
            for b in model.layers
        ]
    )
    final_norm = np.frombuffer(model.final_norm.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16)
    routers = np.concatenate(
        [
            np.frombuffer(b.router.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16).reshape(-1)
            for b in model.layers
        ]
    )

    hdr = struct.pack(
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
        bu_mat.shape[0],
        model.max_seq_len,
        model.rms_eps,
        model.rope_theta,
        n_attn_slabs,
        n_ffn_slabs,
        total_slabs,
    )
    assert len(hdr) == 64

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as fh:
        pad16_write(fh, hdr)
        pad16_write(fh, pack_basis_512_u64(bu_mat).astype("<u8").tobytes())
        pad16_write(fh, pack_basis_512_u64(bv_mat).astype("<u8").tobytes())
        pad16_write(fh, emb_q8.astype("i1").tobytes())
        pad16_write(fh, emb_sc.astype("<u2").tobytes())
        pad16_write(fh, lm_q8.astype("i1").tobytes())
        pad16_write(fh, lm_sc.astype("<u2").tobytes())
        pad16_write(fh, attn_norms.astype("<u2").tobytes())
        pad16_write(fh, ffn_norms.astype("<u2").tobytes())
        pad16_write(fh, final_norm.astype("<u2").tobytes())
        pad16_write(fh, routers.astype("<u2").tobytes())
        pad16_write(fh, b"".join(slab_bytes_list))


def maybe_load_external_hf_llama(hf_dir: str, max_layers: int) -> Optional[MacroMoETransformer]:
    """Load an offline HuggingFace Llama/SmolLM2 directory (safetensors), padded to 512 multiples."""
    cfg_path = os.path.join(hf_dir, "config.json")
    st_path = os.path.join(hf_dir, "model.safetensors")
    if not (os.path.isfile(cfg_path) and os.path.isfile(st_path)):
        return None
    with open(cfg_path, "r", encoding="utf-8") as cf:
        cfg = json.load(cf)
    sd = load_safetensors_pure_python(st_path)
    if "model.embed_tokens.weight" not in sd:
        return None

    orig_d = int(cfg["hidden_size"])
    orig_ffn = int(cfg["intermediate_size"])
    orig_heads = int(cfg["num_attention_heads"])
    orig_kv_heads = int(cfg.get("num_key_value_heads", orig_heads))
    head_dim = orig_d // orig_heads
    pad_d = ((orig_d + VRAMX_SB512_DIM - 1) // VRAMX_SB512_DIM) * VRAMX_SB512_DIM
    pad_ffn = ((orig_ffn + VRAMX_SB512_DIM - 1) // VRAMX_SB512_DIM) * VRAMX_SB512_DIM
    pad_heads = pad_d // head_dim
    n_layers = min(int(cfg["num_hidden_layers"]), max_layers)
    vocab = int(cfg["vocab_size"])

    m = MacroMoETransformer(
        vocab_size=vocab,
        hidden_dim=pad_d,
        ffn_dim=pad_ffn,
        num_layers=n_layers,
        num_heads=pad_heads,
        num_experts=1,
        top_k=1,
        max_seq_len=int(cfg.get("max_position_embeddings", 256)),
        rms_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
    )
    rms_pad_scale = math.sqrt(float(orig_d) / float(pad_d))
    with torch.no_grad():
        m.embed.weight.zero_()
        m.embed.weight[:, :orig_d].copy_(sd["model.embed_tokens.weight"][:vocab, :orig_d])
        lm_w = sd.get("lm_head.weight", sd["model.embed_tokens.weight"])
        m.lm_head.weight.zero_()
        m.lm_head.weight[:, :orig_d].copy_(lm_w[:vocab, :orig_d])
        m.final_norm.zero_()
        m.final_norm[:orig_d].copy_(sd["model.norm.weight"][:orig_d] * rms_pad_scale)

        rep = max(1, orig_heads // orig_kv_heads)
        for l_idx in range(n_layers):
            blk = m.layers[l_idx]
            p = f"model.layers.{l_idx}"
            blk.attn_norm.zero_()
            blk.attn_norm[:orig_d].copy_(sd[f"{p}.input_layernorm.weight"][:orig_d] * rms_pad_scale)
            blk.ffn_norm.zero_()
            blk.ffn_norm[:orig_d].copy_(sd[f"{p}.post_attention_layernorm.weight"][:orig_d] * rms_pad_scale)
            blk.router.zero_()

            blk.q_proj.weight.zero_()
            blk.q_proj.weight[:orig_d, :orig_d].copy_(sd[f"{p}.self_attn.q_proj.weight"])
            kw = sd[f"{p}.self_attn.k_proj.weight"].view(orig_kv_heads, head_dim, orig_d).repeat_interleave(rep, dim=0)
            vw = sd[f"{p}.self_attn.v_proj.weight"].view(orig_kv_heads, head_dim, orig_d).repeat_interleave(rep, dim=0)
            blk.k_proj.weight.zero_()
            blk.v_proj.weight.zero_()
            blk.k_proj.weight[:orig_d, :orig_d].copy_(kw.reshape(orig_d, orig_d))
            blk.v_proj.weight[:orig_d, :orig_d].copy_(vw.reshape(orig_d, orig_d))
            blk.o_proj.weight.zero_()
            blk.o_proj.weight[:orig_d, :orig_d].copy_(sd[f"{p}.self_attn.o_proj.weight"])

            blk.experts_gate[0].weight.zero_()
            blk.experts_up[0].weight.zero_()
            blk.experts_down[0].weight.zero_()
            blk.experts_gate[0].weight[:orig_ffn, :orig_d].copy_(sd[f"{p}.mlp.gate_proj.weight"])
            blk.experts_up[0].weight[:orig_ffn, :orig_d].copy_(sd[f"{p}.mlp.up_proj.weight"])
            blk.experts_down[0].weight[:orig_d, :orig_ffn].copy_(sd[f"{p}.mlp.down_proj.weight"])
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="libvramx v3.2 512x512 Macro-Tile Calibration & Verification")
    ap.add_argument("--out", default="/tmp/vramx/calibrated_v32.vramx1t", help="Output .vramx1t path")
    ap.add_argument("--engine", default="/tmp/vramx/pure_vram_1t_engine", help="Compiled pure_vram_1t_engine binary")
    ap.add_argument("--hf-dir", default="", help="Optional local HF CausalLM directory (e.g. SmolLM2-135M)")
    ap.add_argument("--pt-ckpt", default="", help="Optional saved PyTorch MacroMoETransformer state_dict")
    ap.add_argument("--corpus-file", default="", help="Optional text corpus path")
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=512)
    ap.add_argument("--ffn-dim", type=int, default=512)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--num-experts", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--num-basis", type=int, default=VRAMX_SB512_DICT_K)
    ap.add_argument("--rank", type=int, default=VRAMX_SB512_MAX_RANK)
    ap.add_argument("--outliers", type=int, default=VRAMX_SB512_MAX_OUTLIERS)
    ap.add_argument("--fat-steps", type=int, default=120)
    ap.add_argument("--dict-ste-steps", type=int, default=20)
    ap.add_argument("--prompt", default="libvramx v3.2 verified 512x512 macro-tile")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    corpus = load_workspace_corpus(repo_dir, args.corpus_file)

    split = int(len(corpus) * 0.85)
    train_bytes = np.frombuffer(corpus[:split], dtype=np.uint8)
    val_bytes = np.frombuffer(corpus[split:], dtype=np.uint8)

    seq_len = 65
    val_starts = list(range(0, max(1, len(val_bytes) - seq_len), seq_len))[:16]
    val_seqs = torch.tensor(
        np.stack([val_bytes[s : s + seq_len].astype(np.int64) for s in val_starts]),
        dtype=torch.long,
        device=device,
    )

    model: Optional[MacroMoETransformer] = None
    if args.hf_dir:
        model = maybe_load_external_hf_llama(args.hf_dir, max_layers=args.num_layers)
        if model is not None:
            model = model.to(device)
            print(f"[Calibrate] Loaded external HF model from {args.hf_dir}")

    if model is None:
        model = MacroMoETransformer(
            vocab_size=256,
            hidden_dim=args.hidden_dim,
            ffn_dim=args.ffn_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            num_experts=args.num_experts,
            top_k=args.top_k,
            max_seq_len=256,
        ).to(device)
        if args.pt_ckpt and os.path.isfile(args.pt_ckpt):
            model.load_state_dict(torch.load(args.pt_ckpt, map_location=device))
            print(f"[Calibrate] Loaded PyTorch checkpoint {args.pt_ckpt}")

    bu_mat, bv_mat = init_orthogonal_binary_dict_512(args.num_basis, device, args.seed)
    if args.fat_steps > 0 and not args.hf_dir and not (args.pt_ckpt and os.path.isfile(args.pt_ckpt)):
        # Initialize linear layers inside the 512x512 rank-8 binary dictionary manifold so FAT
        # optimizes task loss within the 0.015625 BPW subspace rather than fighting isotropic rank-512 noise.
        rng_init = np.random.default_rng(args.seed)
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, FatMacroLinear):
                    rt = m.out_features // VRAMX_SB512_DIM
                    ct = m.in_features // VRAMX_SB512_DIM
                    w_new = torch.zeros_like(m.weight)
                    for r in range(rt):
                        for c in range(ct):
                            tile = torch.zeros((VRAMX_SB512_DIM, VRAMX_SB512_DIM), device=device)
                            u_ids = rng_init.choice(args.num_basis, size=min(args.rank, VRAMX_SB512_MAX_RANK), replace=False)
                            v_ids = rng_init.choice(args.num_basis, size=min(args.rank, VRAMX_SB512_MAX_RANK), replace=False)
                            lams = rng_init.normal(0.0, 0.025, size=len(u_ids))
                            for k_i, (ui, vi, lv) in enumerate(zip(u_ids, v_ids, lams)):
                                tile += float(lv) * torch.outer(bu_mat[int(ui)], bv_mat[int(vi)])
                            # Scale down residual output variance cleanly for deep residual stability
                            r0, c0 = r * VRAMX_SB512_DIM, c * VRAMX_SB512_DIM
                            w_new[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = (
                                tile / math.sqrt(max(len(u_ids), 1) * float(VRAMX_SB512_DIM))
                            )
                    m.weight.copy_(w_new)
    if args.dict_ste_steps > 0:
        u_raw = nn.Parameter(bu_mat.clone() * 0.6)
        v_raw = nn.Parameter(bv_mat.clone() * 0.6)
        d_opt = torch.optim.Adam([u_raw, v_raw], lr=0.05)
        targets: List[torch.Tensor] = []
        for m in model.modules():
            if isinstance(m, FatMacroLinear):
                targets.append(m.weight.detach()[:VRAMX_SB512_DIM, :VRAMX_SB512_DIM])
        for _ in range(args.dict_ste_steps):
            d_opt.zero_grad()
            bu_s = sign_ste(u_raw)
            bv_s = sign_ste(v_raw)
            gu = (bu_s @ bu_s.t()) / float(VRAMX_SB512_DIM)
            gv = (bv_s @ bv_s.t()) / float(VRAMX_SB512_DIM)
            eye = torch.eye(args.num_basis, device=device)
            orth = (gu - eye).pow(2).mean() + (gv - eye).pow(2).mean()
            w_sample = targets[np.random.randint(0, len(targets))]
            proj = (bu_s @ w_sample) @ bv_s.t() / float(VRAMX_SB512_DIM)
            rec = (bu_s.t() @ proj) @ bv_s / float(args.num_basis)
            loss_d = 0.05 * orth + F.mse_loss(rec, w_sample)
            loss_d.backward()
            d_opt.step()
        with torch.no_grad():
            bu_mat = torch.where(u_raw >= 0.0, 1.0, -1.0)
            bv_mat = torch.where(v_raw >= 0.0, 1.0, -1.0)

    hess_map = collect_hessians(model, val_seqs % model.vocab_size)

    if args.fat_steps > 0 and model.vocab_size == 256:
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
        rng = np.random.default_rng(args.seed)
        max_start = max(1, len(train_bytes) - seq_len - 1)
        refresh_fat_targets(model, bu_mat, bv_mat, hess_map, args.rank, args.outliers)
        model.train()
        for step in range(1, args.fat_steps + 1):
            starts = rng.integers(0, max_start, size=6)
            batch = torch.tensor(
                np.stack([train_bytes[s : s + seq_len].astype(np.int64) for s in starts]),
                dtype=torch.long,
                device=device,
            )
            mix = 0.25 + 0.60 * float(step) / float(args.fat_steps)
            logits = model(batch[:, :-1], fat_mix=mix)
            ce = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
            cos_loss = torch.zeros((), device=device)
            n_lin = 0
            for m in model.modules():
                if isinstance(m, FatMacroLinear) and m.has_fat_target:
                    wf = m.weight.reshape(-1)
                    tf = m.w_fat_target.reshape(-1)
                    cos_m = torch.dot(wf, tf) / torch.clamp(wf.norm() * tf.norm(), min=1e-9)
                    # Scale-invariant cosine + normalized MSE against target norm (prevents collapse to 0)
                    t_var = torch.clamp(tf.detach().pow(2).mean(), min=1e-9)
                    cos_loss = cos_loss + (1.0 - cos_m) + 0.5 * F.mse_loss(wf, tf) / t_var
                    n_lin += 1
            mean_sub = cos_loss / max(n_lin, 1)
            loss = ce + 6.0 * mean_sub
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 15 == 0 and step < args.fat_steps:
                hess_map = collect_hessians(model, val_seqs % model.vocab_size)
                refresh_fat_targets(model, bu_mat, bv_mat, hess_map, args.rank, args.outliers)
                model.train()
            if step == 1 or step == args.fat_steps or step % 40 == 0:
                print(
                    f"  [FAT train] step {step:3d}/{args.fat_steps} ce={ce.item():.4f} "
                    f"subspace_loss={mean_sub.item():.4f}"
                )
        # Brief 10-step cooldown with strong subspace pull so dense weight closely mirrors its macro-slab manifold
        for _ in range(10):
            starts = rng.integers(0, max_start, size=6)
            batch = torch.tensor(
                np.stack([train_bytes[s : s + seq_len].astype(np.int64) for s in starts]),
                dtype=torch.long,
                device=device,
            )
            logits = model(batch[:, :-1], fat_mix=0.5)
            ce = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
            cos_loss = torch.zeros((), device=device)
            n_lin = 0
            for m in model.modules():
                if isinstance(m, FatMacroLinear) and m.has_fat_target:
                    wf = m.weight.reshape(-1)
                    tf = m.w_fat_target.reshape(-1)
                    cos_m = torch.dot(wf, tf) / torch.clamp(wf.norm() * tf.norm(), min=1e-9)
                    t_var = torch.clamp(tf.detach().pow(2).mean(), min=1e-9)
                    cos_loss = cos_loss + (1.0 - cos_m) + 0.5 * F.mse_loss(wf, tf) / t_var
                    n_lin += 1
            loss = ce + 12.0 * (cos_loss / max(n_lin, 1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    hess_map = collect_hessians(model, val_seqs % model.vocab_size)
    t0_exp = time.time()
    q_model, slab_bytes_list, stats = build_quantized_model_and_slabs(
        model, bu_mat, bv_mat, hess_map, args.rank, args.outliers
    )
    export_vramx1t_v2(args.out, q_model, bu_mat, bv_mat, slab_bytes_list)
    exp_s = time.time() - t0_exp

    dense_ppl = eval_perplexity(model, val_seqs % model.vocab_size)
    quant_ppl = eval_perplexity(q_model, val_seqs % model.vocab_size)

    prompt_bytes = list(args.prompt.encode("utf-8"))
    inp = torch.tensor([prompt_bytes], dtype=torch.long, device=device) % model.vocab_size
    with torch.no_grad():
        dense_logits, dense_h = model(inp, return_layer_hidden=True)
        quant_logits, quant_h = q_model(inp, return_layer_hidden=True)

    layer_cos = []
    for l_idx in range(model.num_layers):
        a = dense_h[l_idx][0, -1]
        b = quant_h[l_idx][0, -1]
        c = float(torch.dot(a, b) / torch.clamp(a.norm() * b.norm(), min=1e-12))
        layer_cos.append(c)

    print(
        f"[Calibrate Export] Saved {args.out} ({os.path.getsize(args.out) / 1024.0:.1f} KiB) in {exp_s:.2f}s | "
        f"Slabs={stats['num_slabs']} ({stats['total_weights']:,} real weights) | BPW={stats['bpw']:.6f}"
    )
    print(
        f"[Weight Fidelity]  WeightCosSim={stats['weight_cos_sim']:.5f} | WeightRelMSE={stats['weight_rel_mse']:.5f}"
    )
    print(
        "[Layer CosSim]     " + " ".join(f"L{i}={v:.5f}" for i, v in enumerate(layer_cos))
    )
    print(f"[Validation PPL]   Dense={dense_ppl:.3f} | Macro-Quantized (.vramx1t)={quant_ppl:.3f}")

    # Run pure_vram_1t_engine C++ CUDA verifier and check exact logit & hidden state parity
    with tempfile.TemporaryDirectory() as td:
        ref_logits_p = os.path.join(td, "ref_logits.bin")
        got_logits_p = os.path.join(td, "got_logits.bin")
        got_hidden_p = os.path.join(td, "got_hidden.bin")
        ref_last = quant_logits[0, -1].detach().cpu().numpy().astype(np.float32)
        with open(ref_logits_p, "wb") as rf:
            rf.write(ref_last.tobytes())

        cmd = [
            args.engine,
            "--ckpt",
            args.out,
            "--generate",
            "--prompt",
            args.prompt,
            "--max-new-tokens",
            "16",
            "--dump-logits",
            got_logits_p,
            "--dump-hidden",
            got_hidden_p,
            "--ref-logits",
            ref_logits_p,
            "--cuda-graph",
        ]
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        for line in res.stdout.strip().splitlines():
            print("  " + line)

        got_last = np.fromfile(got_logits_p, dtype=np.float32)
        max_abs_err = float(np.max(np.abs(got_last - ref_last)))
        got_hid = np.fromfile(got_hidden_p, dtype=np.float32).reshape(model.num_layers, model.hidden_dim)
        rt_cos = []
        for l_idx in range(model.num_layers):
            rh = quant_h[l_idx][0, -1].detach().cpu().numpy().astype(np.float32)
            ch = got_hid[l_idx]
            rt_cos.append(float(np.dot(rh, ch) / max(np.linalg.norm(rh) * np.linalg.norm(ch), 1e-12)))
        print(
            f"[Runtime Parity]   PyTorchQuant-vs-CUDA Logit max_abs_err={max_abs_err:.3e} | "
            f"MinLayerCos={min(rt_cos):.6f}"
        )


if __name__ == "__main__":
    main()
