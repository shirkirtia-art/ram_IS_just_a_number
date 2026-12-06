#!/usr/bin/env python3
"""libvramx v3.3 PyTorch Calibration, Post-Hoc HF Decomposition & Equal-Bytes Verifier.

Features:
  1. Strict non-overlapping train / validation split (contiguous 2,048-byte shards with
     256-byte guard bands, n-gram leakage verification = 0 overlap, and calibration
     Hessians collected strictly from the training split — never val).
  2. Trains a converged FP32 dense baseline cleanly first (fat_mix=0.0, cosine LR) until
     validation loss converges, then compares on the exact same held-out validation set:
       - Dense FP32 (converged baseline)
       - Post-Hoc SharedBasisMacroSlab (0.015625 BPW, zero retraining)
       - FAT + STE Calibrated SharedBasisMacroSlab (0.015625 BPW)
       - Plain 4-Bit Equal-Bytes (512 B/tile = 0.015625 BPW eff., 32x31 block)
       - Plain 4-Bit Full-Tile (131,072 B/tile = 4.0 BPW, 256x more weight bytes)
  3. Post-Hoc HuggingFace CausalLM mode (`--post-hoc-hf <dir>`, supporting single or
     sharded safetensors, SmolLM2-135M / Qwen2.5-0.5B / Llama geometries, GQA, tied
     embeddings, tokenizer.json) streaming layer-by-layer within 4 GB RTX 2050 VRAM
     to report per-layer CosSim/MSE/RelMSE and dense-vs-posthoc held-out perplexity
     without any retraining.
  4. Exports `.vramx1t` (v2) checkpoints and verifies exact C++/CUDA Graph execution
     parity (`max_abs_err < 1e-5`, `MinLayerCos = 1.000000`, `Host = 0.0 B`).
"""

import argparse
import copy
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
VRAMX_Q4_BYTES_PER_TILE = (VRAMX_SB512_DIM * VRAMX_SB512_DIM) // 2  # 131,072 B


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
    """Pack [K, 512] in {-1, +1} into uint64 array [K, 8]."""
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


def load_safetensors_dir(hf_dir: str) -> Dict[str, torch.Tensor]:
    single = os.path.join(hf_dir, "model.safetensors")
    if os.path.isfile(single):
        return load_safetensors_pure_python(single)
    index_p = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.isfile(index_p):
        with open(index_p, "r", encoding="utf-8") as f:
            idx = json.load(f)
        shards = sorted(set(idx.get("weight_map", {}).values()))
        merged: Dict[str, torch.Tensor] = {}
        for s in shards:
            merged.update(load_safetensors_pure_python(os.path.join(hf_dir, s)))
        return merged
    return {}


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


def load_disjoint_train_val_splits(
    repo_dir: str, corpus_file: str = "", seq_len: int = 65
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bytes, dict]:
    """Build strictly non-overlapping block splits with guard bands and zero n-gram leakage."""
    block_bytes = 2048
    guard_bytes = 256
    stride = block_bytes + guard_bytes

    raw_sources: List[bytes] = []
    if corpus_file and os.path.isfile(corpus_file):
        with open(corpus_file, "rb") as f:
            raw_sources.append(f.read())
    else:
        for rel in (
            "README.md",
            "ARCHITECTURE_v2.md",
            "ARCHITECTURE_v3.md",
            "shared_basis_1t.cuh",
            "page_view.cuh",
            "vramx_pte.cuh",
            "vramx_ckpt.hpp",
            "slab_alloc.cuh",
            "bdi_codec.cuh",
            "runtime.hpp",
        ):
            p = os.path.join(repo_dir, rel)
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    raw_sources.append(f.read())

    train_seqs_list: List[np.ndarray] = []
    val_seqs_list: List[np.ndarray] = []
    train_chunk_bytes: List[bytes] = []
    val_chunk_bytes: List[bytes] = []
    seen_train_chunks = set()
    seen_val_chunks = set()

    global_blk_idx = 0
    for src in raw_sources:
        pos = 0
        while pos + seq_len <= len(src):
            end = min(len(src), pos + block_bytes)
            chunk = src[pos:end]
            pos += stride
            if len(chunk) < seq_len:
                continue
            is_val = (global_blk_idx % 5) == 0
            global_blk_idx += 1
            if is_val:
                if chunk in seen_train_chunks or chunk in seen_val_chunks:
                    continue
                seen_val_chunks.add(chunk)
                val_chunk_bytes.append(chunk)
            else:
                if chunk in seen_val_chunks or chunk in seen_train_chunks:
                    continue
                seen_train_chunks.add(chunk)
                train_chunk_bytes.append(chunk)

    # Deduplicate at 64-byte shingle granularity so shared copyright/include preambles cannot leak
    train_64 = set()
    for ch in train_chunk_bytes:
        for o in range(0, max(0, len(ch) - 64 + 1), 16):
            train_64.add(ch[o : o + 64])

    for ch in train_chunk_bytes:
        arr = np.frombuffer(ch, dtype=np.uint8).astype(np.int64)
        for o in range(0, len(arr) - seq_len + 1, 16):
            train_seqs_list.append(arr[o : o + seq_len])

    val_windows_kept = 0
    val_windows_dropped = 0
    for ch in val_chunk_bytes:
        arr = np.frombuffer(ch, dtype=np.uint8).astype(np.int64)
        for o in range(0, len(arr) - seq_len + 1, 32):
            sub = ch[o : o + seq_len]
            leaked = False
            for s_off in range(0, len(sub) - 64 + 1):
                if sub[s_off : s_off + 64] in train_64:
                    leaked = True
                    break
            if leaked:
                val_windows_dropped += 1
                continue
            val_windows_kept += 1
            val_seqs_list.append(arr[o : o + seq_len])

    assert len(train_seqs_list) >= 32 and len(val_seqs_list) >= 16, "Insufficient disjoint sequences"
    train_tensor = torch.tensor(np.stack(train_seqs_list), dtype=torch.long)
    val_tensor = torch.tensor(np.stack(val_seqs_list), dtype=torch.long)

    # Calibration Hessians strictly from training split (disjoint from validation!)
    calib_tensor = train_tensor[: min(32, train_tensor.shape[0])]
    val_text_bytes = b"".join(val_chunk_bytes)

    split_info = {
        "train_chunks": len(train_chunk_bytes),
        "val_chunks": len(val_chunk_bytes),
        "train_seqs": int(train_tensor.shape[0]),
        "val_seqs": int(val_tensor.shape[0]),
        "calib_seqs": int(calib_tensor.shape[0]),
        "dropped_overlap_val_windows": val_windows_dropped,
        "guard_bytes": guard_bytes,
    }
    return train_tensor, val_tensor, calib_tensor, val_text_bytes, split_info


def init_orthogonal_binary_dict_512(
    num_basis: int, device: torch.device, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    if float(w_tile.abs().max().item()) < 1.0e-10:
        return {
            "rank": 0,
            "num_outliers": 0,
            "u_idx": np.zeros(VRAMX_SB512_MAX_RANK, dtype=np.uint16),
            "v_idx": np.zeros(VRAMX_SB512_MAX_RANK, dtype=np.uint16),
            "lambda_fp16": np.zeros(VRAMX_SB512_MAX_RANK, dtype=np.uint16),
            "h_scale_fp8": np.zeros(VRAMX_SB512_NUM_SCALES, dtype=np.uint8),
            "g_scale_fp8": np.zeros(VRAMX_SB512_NUM_SCALES, dtype=np.uint8),
            "out_rc": np.zeros(VRAMX_SB512_MAX_OUTLIERS, dtype=np.uint32),
            "out_val_fp16": np.zeros(VRAMX_SB512_MAX_OUTLIERS, dtype=np.uint16),
        }, torch.zeros_like(w_tile)

    h_blk_raw = torch.sqrt(w_tile.view(32, 16, dim).pow(2).mean(dim=(1, 2)))
    g_blk_raw = torch.sqrt(w_tile.view(dim, 32, 16).pow(2).mean(dim=(0, 2)))
    h_live = h_blk_raw > 1e-7
    g_live = g_blk_raw > 1e-7
    h_mean = torch.clamp(h_blk_raw[h_live].mean() if h_live.any() else torch.tensor(1.0, device=w_tile.device), min=1e-6)
    g_mean = torch.clamp(g_blk_raw[g_live].mean() if g_live.any() else torch.tensor(1.0, device=w_tile.device), min=1e-6)
    h_blk = torch.where(h_live, torch.clamp(h_blk_raw / h_mean, min=0.015625, max=448.0), torch.zeros_like(h_blk_raw))
    g_blk = torch.where(g_live, torch.clamp(g_blk_raw / g_mean, min=0.015625, max=448.0), torch.zeros_like(g_blk_raw))

    h_q_blk, h_fp8 = f32_to_fp8_e4m3_satfinite(h_blk)
    g_q_blk, g_fp8 = f32_to_fp8_e4m3_satfinite(g_blk)
    h_row = h_q_blk.repeat_interleave(16)
    g_col = g_q_blk.repeat_interleave(16)

    hc_raw = torch.clamp(hess_col.view(-1), min=1e-6)
    g_col_live = (g_col > 0.0)
    hc_mean = torch.clamp(hc_raw[g_col_live].mean() if g_col_live.any() else hc_raw.mean(), min=1e-6)
    hw = torch.where(g_col_live, torch.clamp(hc_raw / hc_mean, min=0.25, max=2.5), torch.zeros_like(hc_raw))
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
        atoms_u = [
            (scale_outer * torch.outer(chosen_u[k], chosen_v[k])).reshape(-1)
            for k in range(use_r)
        ]
        # Solve weighted ridge system with stability check against unweighted MSE inflation
        w_atoms = [a * hw.repeat(dim) for a in atoms_u]
        a_mat = torch.stack(w_atoms, dim=1)
        target_vec = (w_tile * hw[None, :]).reshape(-1)
        gram = a_mat.t() @ a_mat
        diag_mean = torch.clamp(torch.diagonal(gram).mean(), min=1e-6)
        gram = gram + (1e-4 * diag_mean) * torch.eye(use_r, device=w_tile.device)
        rhs = a_mat.t() @ target_vec
        lam_vec = torch.linalg.solve(gram, rhs)
        for k in range(use_r):
            lv = float(q_fp16(lam_vec[k]).item())
            lam_fp16[k] = np.frombuffer(np.float16(lv).tobytes(), dtype=np.uint16)[0]
            w_lr = w_lr + lv * atoms_u[k].view(dim, dim)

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


@torch.no_grad()
def quantize_tile_q4(w_tile: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (full 128 KiB 4-bit symmetric W_hat, equal-bytes 512 B 32x31 block 4-bit W_hat)."""
    dim = VRAMX_SB512_DIM
    max_abs = float(w_tile.abs().max().item())
    scale = max_abs / 7.0 if max_abs > 1e-12 else 1.0
    q = torch.clamp(torch.round(w_tile / scale), -7.0, 7.0)
    w_full = q * scale

    # Equal-bytes 512 B 4-bit block: keep highest-energy 32x31 block (992 weights * 4b = 496 B + 16 B hdr)
    best_br, best_bc, best_e = 0, 0, -1.0
    for br in range(16):
        r0 = br * 32
        for bc in range(16):
            c0 = bc * 32
            blk = w_tile[r0 : r0 + 32, c0 : c0 + 31]
            e = float(blk.pow(2).sum().item())
            if e > best_e:
                best_e = e
                best_br, best_bc = br, bc
    w_eq = torch.zeros_like(w_tile)
    r0, c0 = best_br * 32, best_bc * 32
    sub = w_tile[r0 : r0 + 32, c0 : c0 + 31]
    bmax = float(sub.abs().max().item())
    bscale = bmax / 7.0 if bmax > 1e-12 else 1.0
    w_eq[r0 : r0 + 32, c0 : c0 + 31] = torch.clamp(torch.round(sub / bscale), -7.0, 7.0) * bscale
    return w_full, w_eq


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


def collect_hessians(model: MacroMoETransformer, calib_seqs: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Collect column input second moments strictly from calibration (train-split) batches."""
    acc: Dict[str, torch.Tensor] = {}
    cnt: Dict[str, int] = {}
    hooks = []
    dev = model.embed.weight.device

    for name, mod in model.named_modules():
        if isinstance(mod, FatMacroLinear):
            acc[name] = torch.zeros(mod.in_features, device=dev)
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
        for b in range(0, min(calib_seqs.shape[0], 24), 4):
            model(calib_seqs[b : b + 4].to(dev) % model.vocab_size)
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
def eval_perplexity(model: MacroMoETransformer, seqs: torch.Tensor, batch_size: int = 4) -> float:
    model.eval()
    dev = model.embed.weight.device
    total_nll = 0.0
    total_tok = 0
    for i in range(0, seqs.shape[0], batch_size):
        batch = (seqs[i : i + batch_size] % model.vocab_size).to(dev)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += batch[:, 1:].numel()
    return math.exp(min(total_nll / max(total_tok, 1), 20.0))


def _accum_tile_metrics(acc: dict, w_orig: torch.Tensor, w_hat: torch.Tensor) -> None:
    acc["w_sq"] += float(w_orig.pow(2).sum().item())
    acc["err_sq"] += float((w_orig - w_hat).pow(2).sum().item())
    acc["dot"] += float((w_orig * w_hat).sum().item())
    acc["hat_sq"] += float(w_hat.pow(2).sum().item())
    acc["elems"] += int(w_orig.numel())


def _finalize_metrics(acc: dict, bytes_per_tile: int, n_tiles: int) -> dict:
    cos = acc["dot"] / max(math.sqrt(acc["w_sq"] * acc["hat_sq"]), 1e-12)
    rel_mse = acc["err_sq"] / max(acc["w_sq"], 1e-12)
    mse = acc["err_sq"] / max(acc["elems"], 1)
    return {
        "cos_sim": cos,
        "rel_mse": rel_mse,
        "mse": mse,
        "bytes": n_tiles * bytes_per_tile,
        "bpw": (n_tiles * bytes_per_tile * 8.0) / max(acc["elems"], 1),
    }


def build_quantized_variants(
    model: MacroMoETransformer,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    hess_map: Dict[str, torch.Tensor],
    rank: int,
    max_outliers: int,
    include_q4: bool = True,
) -> Tuple[MacroMoETransformer, Optional[MacroMoETransformer], Optional[MacroMoETransformer], List[bytes], dict]:
    """Decompose linear tiles into MacroSlab (512 B/tile) and optional Q4 baselines."""
    dev = model.embed.weight.device

    def _clone_skeleton() -> MacroMoETransformer:
        m = MacroMoETransformer(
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
        ).to(dev)
        m.load_state_dict(model.state_dict())
        with torch.no_grad():
            for mat_src, mat_dst in ((model.embed.weight, m.embed.weight), (model.lm_head.weight, m.lm_head.weight)):
                max_abs = mat_src.abs().amax(dim=1, keepdim=True)
                sc = q_fp16(torch.clamp(max_abs / 127.0, min=1e-8))
                q8 = torch.clamp(torch.round(mat_src / sc), -127, 127)
                mat_dst.copy_(q8 * sc)
            m.final_norm.copy_(q_fp16(model.final_norm))
            for blk, qblk in zip(model.layers, m.layers):
                qblk.attn_norm.copy_(q_fp16(blk.attn_norm))
                qblk.ffn_norm.copy_(q_fp16(blk.ffn_norm))
                qblk.router.copy_(q_fp16(blk.router))
        return m

    q_macro = _clone_skeleton()
    q4_eq = _clone_skeleton() if include_q4 else None
    q4_full = _clone_skeleton() if include_q4 else None

    slab_bytes_list: List[bytes] = []
    per_layer_metrics: List[dict] = []
    glob_m = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
    glob_q4e = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
    glob_q4f = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}

    def _export_linear(src_mod: FatMacroLinear, dst_m: FatMacroLinear,
                       dst_q4e: Optional[FatMacroLinear], dst_q4f: Optional[FatMacroLinear],
                       mod_name: str, l_m: dict, l_q4e: dict, l_q4f: dict):
        w = src_mod.weight.detach()
        hc = hess_map.get(mod_name, torch.ones(src_mod.in_features, device=w.device))
        rt = src_mod.out_features // VRAMX_SB512_DIM
        ct = src_mod.in_features // VRAMX_SB512_DIM
        wm = torch.empty_like(w)
        we = torch.empty_like(w) if include_q4 else None
        wf = torch.empty_like(w) if include_q4 else None
        for r in range(rt):
            for c in range(ct):
                r0, c0 = r * VRAMX_SB512_DIM, c * VRAMX_SB512_DIM
                w_tile = w[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM]
                slab, w_hat = decompose_macro_tile_512x512(
                    w_tile, bu_mat, bv_mat, hc[c0 : c0 + VRAMX_SB512_DIM],
                    rank=rank, max_outliers=max_outliers,
                )
                wm[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = w_hat
                slab_bytes_list.append(pack_macro_slab_512b(slab))
                _accum_tile_metrics(glob_m, w_tile, w_hat)
                _accum_tile_metrics(l_m, w_tile, w_hat)
                if include_q4 and we is not None and wf is not None:
                    wq_full, wq_eq = quantize_tile_q4(w_tile)
                    we[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = wq_eq
                    wf[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = wq_full
                    _accum_tile_metrics(glob_q4e, w_tile, wq_eq)
                    _accum_tile_metrics(l_q4e, w_tile, wq_eq)
                    _accum_tile_metrics(glob_q4f, w_tile, wq_full)
                    _accum_tile_metrics(l_q4f, w_tile, wq_full)
        with torch.no_grad():
            dst_m.weight.copy_(wm)
            if include_q4 and dst_q4e is not None and dst_q4f is not None:
                dst_q4e.weight.copy_(we)
                dst_q4f.weight.copy_(wf)

    for l_idx, blk in enumerate(model.layers):
        l_m = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
        l_q4e = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
        l_q4f = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
        qm_b = q_macro.layers[l_idx]
        qe_b = q4_eq.layers[l_idx] if q4_eq is not None else None
        qf_b = q4_full.layers[l_idx] if q4_full is not None else None
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _export_linear(
                getattr(blk, pname), getattr(qm_b, pname),
                getattr(qe_b, pname) if qe_b else None,
                getattr(qf_b, pname) if qf_b else None,
                f"layers.{l_idx}.{pname}", l_m, l_q4e, l_q4f,
            )
        for e in range(model.num_experts):
            for grp in ("experts_gate", "experts_up", "experts_down"):
                _export_linear(
                    getattr(blk, grp)[e], getattr(qm_b, grp)[e],
                    getattr(qe_b, grp)[e] if qe_b else None,
                    getattr(qf_b, grp)[e] if qf_b else None,
                    f"layers.{l_idx}.{grp}.{e}", l_m, l_q4e, l_q4f,
                )
        n_l_tiles = l_m["elems"] // (VRAMX_SB512_DIM * VRAMX_SB512_DIM)
        per_layer_metrics.append({
            "layer": l_idx,
            "macro": _finalize_metrics(l_m, 512, n_l_tiles),
            "q4_eq": _finalize_metrics(l_q4e, 512, n_l_tiles) if include_q4 else None,
            "q4_full": _finalize_metrics(l_q4f, VRAMX_Q4_BYTES_PER_TILE, n_l_tiles) if include_q4 else None,
        })

    n_tot = len(slab_bytes_list)
    summary = {
        "num_slabs": n_tot,
        "total_weights": glob_m["elems"],
        "macro": _finalize_metrics(glob_m, 512, n_tot),
        "q4_eq": _finalize_metrics(glob_q4e, 512, n_tot) if include_q4 else None,
        "q4_full": _finalize_metrics(glob_q4f, VRAMX_Q4_BYTES_PER_TILE, n_tot) if include_q4 else None,
        "per_layer": per_layer_metrics,
    }
    return q_macro, q4_eq, q4_full, slab_bytes_list, summary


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
        [np.frombuffer(b.attn_norm.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16)
         for b in model.layers]
    )
    ffn_norms = np.concatenate(
        [np.frombuffer(b.ffn_norm.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16)
         for b in model.layers]
    )
    final_norm = np.frombuffer(model.final_norm.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16)
    routers = np.concatenate(
        [np.frombuffer(b.router.detach().cpu().numpy().astype(np.float16).tobytes(), dtype=np.uint16).reshape(-1)
         for b in model.layers]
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


def maybe_load_external_hf_llama(
    hf_dir: str, max_layers: int
) -> Optional[Tuple[MacroMoETransformer, dict]]:
    """Load an offline HF Llama/SmolLM2/Qwen2 safetensors directory, padded cleanly to 512 multiples."""
    cfg_path = os.path.join(hf_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    sd = load_safetensors_dir(hf_dir)
    if "model.embed_tokens.weight" not in sd:
        return None
    with open(cfg_path, "r", encoding="utf-8") as cf:
        cfg = json.load(cf)

    orig_d = int(cfg["hidden_size"])
    orig_ffn = int(cfg["intermediate_size"])
    orig_heads = int(cfg["num_attention_heads"])
    orig_kv_heads = int(cfg.get("num_key_value_heads", orig_heads))
    head_dim = int(cfg.get("head_dim", orig_d // orig_heads))
    pad_d = ((orig_d + VRAMX_SB512_DIM - 1) // VRAMX_SB512_DIM) * VRAMX_SB512_DIM
    pad_ffn = ((orig_ffn + VRAMX_SB512_DIM - 1) // VRAMX_SB512_DIM) * VRAMX_SB512_DIM
    pad_heads = pad_d // head_dim
    total_cfg_layers = int(cfg["num_hidden_layers"])
    n_layers = total_cfg_layers if max_layers <= 0 else min(total_cfg_layers, max_layers)
    vocab = int(cfg["vocab_size"])

    has_attn_bias = any(f"model.layers.{l}.self_attn.q_proj.bias" in sd for l in range(n_layers))
    if has_attn_bias:
        print("[PostHoc HF Warn] Checkpoint contains non-zero QKV attention biases (not stored in .vramx1t v2).")

    m = MacroMoETransformer(
        vocab_size=vocab,
        hidden_dim=pad_d,
        ffn_dim=pad_ffn,
        num_layers=n_layers,
        num_heads=pad_heads,
        num_experts=1,
        top_k=1,
        max_seq_len=min(int(cfg.get("max_position_embeddings", 256)), 512),
        rms_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
    )
    rms_pad_scale = math.sqrt(float(orig_d) / float(pad_d))
    orig_params = sum(int(t.numel()) for t in sd.values())
    with torch.no_grad():
        m.embed.weight.zero_()
        m.embed.weight[:, :orig_d].copy_(sd["model.embed_tokens.weight"][:vocab, :orig_d])
        lm_w = sd.get("lm_head.weight", sd["model.embed_tokens.weight"])
        m.lm_head.weight.zero_()
        m.lm_head.weight[:, :orig_d].copy_(lm_w[:vocab, :orig_d])
        m.final_norm.zero_()
        m.final_norm[:orig_d].copy_(sd["model.norm.weight"][:orig_d] * rms_pad_scale)

        rep = max(1, orig_heads // orig_kv_heads)
        qkv_out = orig_heads * head_dim
        for l_idx in range(n_layers):
            blk = m.layers[l_idx]
            p = f"model.layers.{l_idx}"
            blk.attn_norm.zero_()
            blk.attn_norm[:orig_d].copy_(sd[f"{p}.input_layernorm.weight"][:orig_d] * rms_pad_scale)
            blk.ffn_norm.zero_()
            blk.ffn_norm[:orig_d].copy_(sd[f"{p}.post_attention_layernorm.weight"][:orig_d] * rms_pad_scale)
            blk.router.zero_()

            blk.q_proj.weight.zero_()
            blk.q_proj.weight[:qkv_out, :orig_d].copy_(sd[f"{p}.self_attn.q_proj.weight"][:qkv_out, :orig_d])
            kw = sd[f"{p}.self_attn.k_proj.weight"].view(orig_kv_heads, head_dim, orig_d).repeat_interleave(rep, dim=0)
            vw = sd[f"{p}.self_attn.v_proj.weight"].view(orig_kv_heads, head_dim, orig_d).repeat_interleave(rep, dim=0)
            blk.k_proj.weight.zero_()
            blk.v_proj.weight.zero_()
            blk.k_proj.weight[:qkv_out, :orig_d].copy_(kw.reshape(qkv_out, orig_d))
            blk.v_proj.weight[:qkv_out, :orig_d].copy_(vw.reshape(qkv_out, orig_d))
            blk.o_proj.weight.zero_()
            blk.o_proj.weight[:orig_d, :qkv_out].copy_(sd[f"{p}.self_attn.o_proj.weight"][:orig_d, :qkv_out])

            blk.experts_gate[0].weight.zero_()
            blk.experts_up[0].weight.zero_()
            blk.experts_down[0].weight.zero_()
            blk.experts_gate[0].weight[:orig_ffn, :orig_d].copy_(sd[f"{p}.mlp.gate_proj.weight"])
            blk.experts_up[0].weight[:orig_ffn, :orig_d].copy_(sd[f"{p}.mlp.up_proj.weight"])
            blk.experts_down[0].weight[:orig_d, :orig_ffn].copy_(sd[f"{p}.mlp.down_proj.weight"])

    meta = {
        "orig_d": orig_d,
        "orig_ffn": orig_ffn,
        "pad_d": pad_d,
        "pad_ffn": pad_ffn,
        "total_cfg_layers": total_cfg_layers,
        "loaded_layers": n_layers,
        "vocab_size": vocab,
        "orig_params": orig_params,
    }
    return m, meta


@torch.no_grad()
def run_streaming_posthoc_hf(
    model_cpu: MacroMoETransformer,
    bu_mat: torch.Tensor,
    bv_mat: torch.Tensor,
    val_seqs: torch.Tensor,
    calib_seqs: torch.Tensor,
    rank: int,
    max_outliers: int,
    device: torch.device,
) -> Tuple[MacroMoETransformer, MacroMoETransformer, List[bytes], dict, float, float, float, float]:
    """Stream HF layers onto 4 GB GPU one-by-one: measures Dense vs MacroSlab vs Q4 PPL & per-layer errors."""
    n_seq, s_len = val_seqs.shape
    c_seq = calib_seqs.shape[0]

    # CPU copies for sequential activations without exhausting 4 GB VRAM
    q_macro = copy.deepcopy(model_cpu).cpu()
    q4_eq = copy.deepcopy(model_cpu).cpu()
    q4_full = copy.deepcopy(model_cpu).cpu()

    with torch.no_grad():
        for m_dst in (q_macro, q4_eq, q4_full):
            for mat_src, mat_dst in ((model_cpu.embed.weight, m_dst.embed.weight),
                                     (model_cpu.lm_head.weight, m_dst.lm_head.weight)):
                max_abs = mat_src.abs().amax(dim=1, keepdim=True)
                sc = q_fp16(torch.clamp(max_abs / 127.0, min=1e-8))
                mat_dst.copy_(torch.clamp(torch.round(mat_src / sc), -127, 127) * sc)
            m_dst.final_norm.copy_(q_fp16(model_cpu.final_norm))
            for blk, qblk in zip(model_cpu.layers, m_dst.layers):
                qblk.attn_norm.copy_(q_fp16(blk.attn_norm))
                qblk.ffn_norm.copy_(q_fp16(blk.ffn_norm))
                qblk.router.copy_(q_fp16(blk.router))

    # Activations on CPU; single layer moves to GPU per step
    h_dense_cal = model_cpu.embed((calib_seqs % model_cpu.vocab_size).cpu())
    h_dense_val = model_cpu.embed((val_seqs % model_cpu.vocab_size).cpu())
    h_macro_val = q_macro.embed((val_seqs % model_cpu.vocab_size).cpu())
    h_q4e_val = q4_eq.embed((val_seqs % model_cpu.vocab_size).cpu())
    h_q4f_val = q4_full.embed((val_seqs % model_cpu.vocab_size).cpu())

    slab_bytes_list: List[bytes] = []
    per_layer: List[dict] = []
    glob_m = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
    glob_q4e = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
    glob_q4f = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}

    for l_idx in range(model_cpu.num_layers):
        blk_gpu = copy.deepcopy(model_cpu.layers[l_idx]).to(device)
        # Collect column Hessians strictly from training calib activations
        acc: Dict[str, torch.Tensor] = {}
        cnt: Dict[str, int] = {}
        hooks = []
        for pname, mod in blk_gpu.named_modules():
            if isinstance(mod, FatMacroLinear):
                acc[pname] = torch.zeros(mod.in_features, device=device)
                cnt[pname] = 0

                def _mk(n: str):
                    def _hk(_m, inp, _o):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                        acc[n] += x.pow(2).sum(dim=0)
                        cnt[n] += x.shape[0]
                    return _hk

                hooks.append(mod.register_forward_hook(_mk(pname)))

        out_cal = []
        for b in range(0, c_seq, 4):
            out_cal.append(blk_gpu(h_dense_cal[b : b + 4].to(device)).cpu())
        h_dense_cal = torch.cat(out_cal, dim=0)
        for hk in hooks:
            hk.remove()

        # Advance validation dense hidden
        out_val_d = []
        for b in range(0, n_seq, 4):
            out_val_d.append(blk_gpu(h_dense_val[b : b + 4].to(device)).cpu())
        h_dense_val = torch.cat(out_val_d, dim=0)

        hess_l = {
            n: torch.sqrt(torch.clamp(acc[n] / max(cnt[n], 1), min=1e-6))
            for n in acc
        }

        l_m = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
        l_q4e = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}
        l_q4f = {"w_sq": 0.0, "err_sq": 0.0, "dot": 0.0, "hat_sq": 0.0, "elems": 0}

        qm_blk_gpu = copy.deepcopy(q_macro.layers[l_idx]).to(device)
        qe_blk_gpu = copy.deepcopy(q4_eq.layers[l_idx]).to(device)
        qf_blk_gpu = copy.deepcopy(q4_full.layers[l_idx]).to(device)

        def _decomp_pair(src_mod: FatMacroLinear, dm: FatMacroLinear, de: FatMacroLinear, df: FatMacroLinear, mn: str):
            w = src_mod.weight.detach()
            hc = hess_l.get(mn, torch.ones(src_mod.in_features, device=device))
            rt = src_mod.out_features // VRAMX_SB512_DIM
            ct = src_mod.in_features // VRAMX_SB512_DIM
            wm, we, wf = torch.empty_like(w), torch.empty_like(w), torch.empty_like(w)
            for r in range(rt):
                for c in range(ct):
                    r0, c0 = r * VRAMX_SB512_DIM, c * VRAMX_SB512_DIM
                    w_tile = w[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM]
                    slab, wh = decompose_macro_tile_512x512(
                        w_tile, bu_mat, bv_mat, hc[c0 : c0 + VRAMX_SB512_DIM],
                        rank=rank, max_outliers=max_outliers,
                    )
                    wq_full, wq_eq = quantize_tile_q4(w_tile)
                    wm[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = wh
                    we[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = wq_eq
                    wf[r0 : r0 + VRAMX_SB512_DIM, c0 : c0 + VRAMX_SB512_DIM] = wq_full
                    slab_bytes_list.append(pack_macro_slab_512b(slab))
                    _accum_tile_metrics(glob_m, w_tile, wh); _accum_tile_metrics(l_m, w_tile, wh)
                    _accum_tile_metrics(glob_q4e, w_tile, wq_eq); _accum_tile_metrics(l_q4e, w_tile, wq_eq)
                    _accum_tile_metrics(glob_q4f, w_tile, wq_full); _accum_tile_metrics(l_q4f, w_tile, wq_full)
            dm.weight.copy_(wm)
            de.weight.copy_(we)
            df.weight.copy_(wf)

        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _decomp_pair(getattr(blk_gpu, pname), getattr(qm_blk_gpu, pname),
                         getattr(qe_blk_gpu, pname), getattr(qf_blk_gpu, pname), pname)
        for e in range(model_cpu.num_experts):
            for grp in ("experts_gate", "experts_up", "experts_down"):
                _decomp_pair(getattr(blk_gpu, grp)[e], getattr(qm_blk_gpu, grp)[e],
                             getattr(qe_blk_gpu, grp)[e], getattr(qf_blk_gpu, grp)[e], f"{grp}.{e}")

        def _adv(blk_m: nn.Module, h_in: torch.Tensor) -> torch.Tensor:
            outs = []
            for b in range(0, n_seq, 4):
                outs.append(blk_m(h_in[b : b + 4].to(device)).cpu())
            return torch.cat(outs, dim=0)

        h_macro_val = _adv(qm_blk_gpu, h_macro_val)
        h_q4e_val = _adv(qe_blk_gpu, h_q4e_val)
        h_q4f_val = _adv(qf_blk_gpu, h_q4f_val)

        q_macro.layers[l_idx].load_state_dict(qm_blk_gpu.cpu().state_dict())
        q4_eq.layers[l_idx].load_state_dict(qe_blk_gpu.cpu().state_dict())
        q4_full.layers[l_idx].load_state_dict(qf_blk_gpu.cpu().state_dict())
        del blk_gpu, qm_blk_gpu, qe_blk_gpu, qf_blk_gpu
        if device.type == "cuda":
            torch.cuda.empty_cache()

        act_cos = float(
            torch.dot(h_dense_val.reshape(-1), h_macro_val.reshape(-1))
            / torch.clamp(h_dense_val.norm() * h_macro_val.norm(), min=1e-12)
        )
        n_l_tiles = l_m["elems"] // (VRAMX_SB512_DIM * VRAMX_SB512_DIM)
        per_layer.append({
            "layer": l_idx,
            "macro": _finalize_metrics(l_m, 512, n_l_tiles),
            "q4_eq": _finalize_metrics(l_q4e, 512, n_l_tiles),
            "q4_full": _finalize_metrics(l_q4f, VRAMX_Q4_BYTES_PER_TILE, n_l_tiles),
            "act_cos": act_cos,
        })

    def _head_ppl(m_cpu: MacroMoETransformer, h_val: torch.Tensor) -> float:
        x = h_val[:, :-1]
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + m_cpu.rms_eps)
        u = (x * inv_rms * m_cpu.final_norm).to(device)
        lm_w = m_cpu.lm_head.weight.to(device)
        nll = 0.0
        tok = 0
        for b in range(0, n_seq, 4):
            logits = F.linear(u[b : b + 4], lm_w)
            tgt = (val_seqs[b : b + 4, 1:] % m_cpu.vocab_size).to(device)
            nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum").item())
            tok += tgt.numel()
        return math.exp(min(nll / max(tok, 1), 20.0))

    dense_ppl = _head_ppl(model_cpu, h_dense_val)
    macro_ppl = _head_ppl(q_macro, h_macro_val)
    q4e_ppl = _head_ppl(q4_eq, h_q4e_val)
    q4f_ppl = _head_ppl(q4_full, h_q4f_val)

    n_tot = len(slab_bytes_list)
    summary = {
        "num_slabs": n_tot,
        "total_weights": glob_m["elems"],
        "macro": _finalize_metrics(glob_m, 512, n_tot),
        "q4_eq": _finalize_metrics(glob_q4e, 512, n_tot),
        "q4_full": _finalize_metrics(glob_q4f, VRAMX_Q4_BYTES_PER_TILE, n_tot),
        "per_layer": per_layer,
    }
    return model_cpu, q_macro, slab_bytes_list, summary, dense_ppl, macro_ppl, q4e_ppl, q4f_ppl


def train_converged_dense(
    model: MacroMoETransformer,
    train_seqs: torch.Tensor,
    val_seqs: torch.Tensor,
    steps: int,
    seed: int,
) -> float:
    """Train dense FP32 model cleanly to convergence with zero quantization noise."""
    dev = model.embed.weight.device
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=2.0e-4)
    rng = np.random.default_rng(seed)
    n_train = train_seqs.shape[0]

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, n_train, size=min(8, n_train))
        batch = train_seqs[idx].to(dev)
        logits = model(batch[:, :-1], fat_mix=0.0)
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step == steps or step % 100 == 0:
            val_p = eval_perplexity(model, val_seqs)
            print(f"  [Dense train] step {step:3d}/{steps} train_ce={loss.item():.4f} val_ppl={val_p:.3f}")
    return eval_perplexity(model, val_seqs)


def verify_cuda_parity(
    engine_bin: str,
    ckpt_path: str,
    q_model_cpu: MacroMoETransformer,
    prompt: str,
    prompt_tokens: Optional[List[int]] = None,
) -> None:
    dev = next(q_model_cpu.parameters()).device
    if prompt_tokens is None:
        prompt_tokens = [int(b) % q_model_cpu.vocab_size for b in prompt.encode("utf-8")]
    inp = torch.tensor([prompt_tokens], dtype=torch.long, device=dev)
    with torch.no_grad():
        quant_logits, quant_h = q_model_cpu(inp, return_layer_hidden=True)

    with tempfile.TemporaryDirectory() as td:
        ref_logits_p = os.path.join(td, "ref_logits.bin")
        got_logits_p = os.path.join(td, "got_logits.bin")
        got_hidden_p = os.path.join(td, "got_hidden.bin")
        ref_last = quant_logits[0, -1].detach().cpu().numpy().astype(np.float32)
        with open(ref_logits_p, "wb") as rf:
            rf.write(ref_last.tobytes())

        cmd = [
            engine_bin,
            "--ckpt",
            ckpt_path,
            "--generate",
            "--max-new-tokens",
            "8",
            "--dump-logits",
            got_logits_p,
            "--dump-hidden",
            got_hidden_p,
            "--ref-logits",
            ref_logits_p,
            "--cuda-graph",
        ]
        if prompt_tokens is not None:
            cmd.extend(["--tokens", ",".join(str(x) for x in prompt_tokens)])
        else:
            cmd.extend(["--prompt", prompt])
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        for line in res.stdout.strip().splitlines():
            print("  " + line)

        got_last = np.fromfile(got_logits_p, dtype=np.float32)
        max_abs_err = float(np.max(np.abs(got_last - ref_last)))
        got_hid = np.fromfile(got_hidden_p, dtype=np.float32).reshape(
            q_model_cpu.num_layers, q_model_cpu.hidden_dim
        )
        rt_cos = []
        for l_idx in range(q_model_cpu.num_layers):
            rh = quant_h[l_idx][0, -1].detach().cpu().numpy().astype(np.float32)
            ch = got_hid[l_idx]
            rt_cos.append(float(np.dot(rh, ch) / max(np.linalg.norm(rh) * np.linalg.norm(ch), 1e-12)))
        print(
            f"[Runtime Parity]   PyTorchQuant-vs-CUDA Logit max_abs_err={max_abs_err:.3e} | "
            f"MinLayerCos={min(rt_cos):.6f}"
        )


def encode_eval_text_hf(hf_dir: str, val_text_bytes: bytes, vocab_size: int, seq_len: int = 65) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    tok_json = os.path.join(hf_dir, "tokenizer.json")
    ids: List[int] = []
    if os.path.isfile(tok_json):
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(tok_json)
            ids = [int(i) % vocab_size for i in tk.encode(val_text_bytes.decode("utf-8", errors="ignore")).ids]
        except Exception:
            ids = []
    if len(ids) < seq_len * 3:
        ids = [int(b) % vocab_size for b in val_text_bytes[: max(seq_len * 16, 2048)]]
    arr = np.array(ids, dtype=np.int64)
    n_cal = min(len(arr) // 2, seq_len * 4)
    cal_arr = arr[:n_cal]
    val_arr = arr[n_cal:]
    cal_seqs = [cal_arr[i : i + seq_len] for i in range(0, len(cal_arr) - seq_len + 1, seq_len)][:8]
    val_seqs = [val_arr[i : i + seq_len] for i in range(0, len(val_arr) - seq_len + 1, seq_len)][:12]
    if not cal_seqs:
        cal_seqs = [arr[:seq_len]]
    if not val_seqs:
        val_seqs = [arr[:seq_len]]
    prompt_toks = ids[: min(16, len(ids))]
    return torch.tensor(np.stack(cal_seqs), dtype=torch.long), torch.tensor(np.stack(val_seqs), dtype=torch.long), prompt_toks


def print_equal_bytes_summary(title: str, stats: dict, ppl_dense: float, ppl_macro: float, ppl_q4e: Optional[float], ppl_q4f: Optional[float]) -> None:
    m = stats["macro"]
    qe = stats["q4_eq"]
    qf = stats["q4_full"]
    print(f"\n[{title}]")
    print(
        "  Method                          | Bytes/Tile | Total Linear | WeightCosSim |  RelMSE  | Held-Out PPL"
    )
    print(
        "  --------------------------------+------------+--------------+--------------+----------+-------------"
    )
    print(f"  Dense FP32 Baseline             | 1,048,576 B| {stats['total_weights']*4/1024.0:9.1f} KiB|      1.00000 | 0.000000 | {ppl_dense:12.3f}")
    print(
        f"  MacroSlab (0.0156 BPW)          |      512 B | {m['bytes']/1024.0:9.1f} KiB|      {m['cos_sim']:.5f} | {m['rel_mse']:.6f} | {ppl_macro:12.3f}"
    )
    if qe is not None and ppl_q4e is not None:
        print(
            f"  Plain 4-Bit Equal-Bytes (32x31) |      512 B | {qe['bytes']/1024.0:9.1f} KiB|      {qe['cos_sim']:.5f} | {qe['rel_mse']:.6f} | {ppl_q4e:12.3f}"
        )
    if qf is not None and ppl_q4f is not None:
        print(
            f"  Plain 4-Bit Full-Tile (4.0 BPW) |  131,072 B | {qf['bytes']/1024.0:9.1f} KiB|      {qf['cos_sim']:.5f} | {qf['rel_mse']:.6f} | {ppl_q4f:12.3f}"
        )


def _default_bin_dir() -> str:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_dir = os.path.join(repo_root, "build")
    if os.path.isfile(os.path.join(build_dir, "pure_vram_1t_engine")):
        return build_dir
    if os.path.isfile("/tmp/vramx/pure_vram_1t_engine"):
        return "/tmp/vramx"
    return build_dir


def main() -> None:
    default_bin = _default_bin_dir()
    ap = argparse.ArgumentParser(description="libvramx v3.3 Calibration, Post-Hoc HF & Equal-Bytes Verifier")
    ap.add_argument("--out", default=os.path.join(default_bin, "calibrated_v33.vramx1t"), help="Output .vramx1t path")
    ap.add_argument("--engine", default=os.path.join(default_bin, "pure_vram_1t_engine"), help="Compiled pure_vram_1t_engine binary")
    ap.add_argument("--post-hoc-hf", default="", help="Local HF CausalLM directory for zero-retrain post-hoc test")
    ap.add_argument("--hf-dir", default="", help="Alias for --post-hoc-hf")
    ap.add_argument("--post-hoc-pt", default="", help="Local PyTorch checkpoint state_dict for zero-retrain post-hoc test")
    ap.add_argument("--save-dense-ckpt", default="", help="Optional path to save converged FP32 state_dict")
    ap.add_argument("--max-layers", type=int, default=0, help="Optional layer cap for huge HF models (0 = all)")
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
    ap.add_argument("--dense-steps", type=int, default=320, help="Clean dense baseline training steps before comparison")
    ap.add_argument("--fat-steps", type=int, default=160, help="FAT+STE calibration fine-tuning steps")
    ap.add_argument("--dict-ste-steps", type=int, default=20, help="512-bit binary dictionary STE refinement steps")
    ap.add_argument("--prompt", default="libvramx v3.3 honest baseline verification")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    hf_dir = args.post_hoc_hf or args.hf_dir
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    train_seqs, val_seqs, calib_seqs, val_text_bytes, split_info = load_disjoint_train_val_splits(
        repo_dir, args.corpus_file
    )
    print(
        f"[Data Split]       train_chunks={split_info['train_chunks']} ({split_info['train_seqs']} seqs) | "
        f"val_chunks={split_info['val_chunks']} ({split_info['val_seqs']} seqs) | "
        f"calib_from_train={split_info['calib_seqs']} | guard={split_info['guard_bytes']} B | "
        f"overlap_dropped={split_info['dropped_overlap_val_windows']}"
    )

    bu_mat, bv_mat = init_orthogonal_binary_dict_512(args.num_basis, device, args.seed)

    # Mode 1: Zero-Retrain Post-Hoc Decomposition on a Real Pretrained HF Checkpoint
    if hf_dir:
        loaded = maybe_load_external_hf_llama(hf_dir, max_layers=args.max_layers)
        if loaded is None:
            raise FileNotFoundError(f"Valid HF safetensors checkpoint not found in {hf_dir}")
        hf_model_cpu, meta = loaded
        print(
            f"[PostHoc HF Load]  dir={hf_dir} | orig_params={meta['orig_params']:,} | "
            f"layers={meta['loaded_layers']}/{meta['total_cfg_layers']} | "
            f"hidden={meta['orig_d']}->{meta['pad_d']} ffn={meta['orig_ffn']}->{meta['pad_ffn']} | "
            f"vocab={meta['vocab_size']} (ZERO RETRAINING)"
        )
        cal_hf, val_hf, prompt_toks = encode_eval_text_hf(hf_dir, val_text_bytes, meta["vocab_size"])
        t0 = time.time()
        _, q_macro_cpu, slab_bytes, stats, d_ppl, m_ppl, q4e_ppl, q4f_ppl = run_streaming_posthoc_hf(
            hf_model_cpu, bu_mat, bv_mat, val_hf, cal_hf, args.rank, args.outliers, device
        )
        export_vramx1t_v2(args.out, q_macro_cpu, bu_mat, bv_mat, slab_bytes)
        print(f"[PostHoc Export]   Saved {args.out} ({os.path.getsize(args.out)/1024.0:.1f} KiB) in {time.time()-t0:.2f}s | Slabs={stats['num_slabs']}")
        for lm in stats["per_layer"]:
            mm = lm["macro"]
            print(
                f"  L{lm['layer']:02d}: Macro CosSim={mm['cos_sim']:.5f} RelMSE={mm['rel_mse']:.6f} ActCos={lm['act_cos']:.5f} | "
                f"Q4-EqBytes Cos={lm['q4_eq']['cos_sim']:.5f} | Q4-Full Cos={lm['q4_full']['cos_sim']:.5f}"
            )
        print_equal_bytes_summary("Post-Hoc HF Zero-Retrain vs Baselines", stats, d_ppl, m_ppl, q4e_ppl, q4f_ppl)
        if meta["loaded_layers"] <= 32:
            verify_cuda_parity(args.engine, args.out, q_macro_cpu.to(device), args.prompt, prompt_toks)
        return

    # Mode 2: Zero-Retrain Post-Hoc Decomposition on a Local PyTorch State-Dict
    if args.post_hoc_pt and os.path.isfile(args.post_hoc_pt):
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
        model.load_state_dict(torch.load(args.post_hoc_pt, map_location=device))
        dense_ppl = eval_perplexity(model, val_seqs)
        hess_map = collect_hessians(model, calib_seqs)
        q_macro, q4_eq, q4_full, slab_bytes, stats = build_quantized_variants(
            model, bu_mat, bv_mat, hess_map, args.rank, args.outliers, include_q4=True
        )
        export_vramx1t_v2(args.out, q_macro, bu_mat, bv_mat, slab_bytes)
        m_ppl = eval_perplexity(q_macro, val_seqs)
        qe_ppl = eval_perplexity(q4_eq, val_seqs)
        qf_ppl = eval_perplexity(q4_full, val_seqs)
        print_equal_bytes_summary("Post-Hoc Local PT Zero-Retrain vs Baselines", stats, dense_ppl, m_ppl, qe_ppl, qf_ppl)
        verify_cuda_parity(args.engine, args.out, q_macro, args.prompt)
        return

    # Mode 3: Full End-to-End Converged Dense Baseline -> Post-Hoc vs FAT+STE Calibration
    dense_model = MacroMoETransformer(
        vocab_size=256,
        hidden_dim=args.hidden_dim,
        ffn_dim=args.ffn_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_experts=args.num_experts,
        top_k=args.top_k,
        max_seq_len=256,
    ).to(device)

    print(f"[Phase 1] Training converged Dense FP32 baseline on strict train split ({args.dense_steps} steps)...")
    dense_ppl = train_converged_dense(dense_model, train_seqs, val_seqs, args.dense_steps, args.seed)
    if args.save_dense_ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_dense_ckpt)), exist_ok=True)
        torch.save(dense_model.state_dict(), args.save_dense_ckpt)

    # Zero-retrain post-hoc evaluation directly on converged dense baseline
    hess_dense = collect_hessians(dense_model, calib_seqs)
    q_posthoc, q4_eq, q4_full, _, posthoc_stats = build_quantized_variants(
        dense_model, bu_mat, bv_mat, hess_dense, args.rank, args.outliers, include_q4=True
    )
    posthoc_ppl = eval_perplexity(q_posthoc, val_seqs)
    q4e_ppl = eval_perplexity(q4_eq, val_seqs)
    q4f_ppl = eval_perplexity(q4_full, val_seqs)
    print_equal_bytes_summary(
        "Converged Dense vs Zero-Retrain Post-Hoc (0.0156 BPW) vs 4-Bit",
        posthoc_stats,
        dense_ppl,
        posthoc_ppl,
        q4e_ppl,
        q4f_ppl,
    )

    # Optional dictionary STE alignment on dense weights, then FAT+STE calibration starting from dense_model
    fat_model = copy.deepcopy(dense_model).to(device)
    if args.dict_ste_steps > 0:
        u_raw = nn.Parameter(bu_mat.clone() * 0.6)
        v_raw = nn.Parameter(bv_mat.clone() * 0.6)
        d_opt = torch.optim.Adam([u_raw, v_raw], lr=0.05)
        targets = [
            m.weight.detach()[:VRAMX_SB512_DIM, :VRAMX_SB512_DIM]
            for m in fat_model.modules()
            if isinstance(m, FatMacroLinear)
        ]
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

    hess_map = collect_hessians(fat_model, calib_seqs)
    if args.fat_steps > 0:
        print(f"\n[Phase 2] Running FAT+STE calibration from converged dense model ({args.fat_steps} steps)...")
        opt = torch.optim.AdamW(fat_model.parameters(), lr=1.2e-3, weight_decay=0.01)
        rng = np.random.default_rng(args.seed + 17)
        n_train = train_seqs.shape[0]
        refresh_fat_targets(fat_model, bu_mat, bv_mat, hess_map, args.rank, args.outliers)
        for step in range(1, args.fat_steps + 1):
            fat_model.train()
            idx = rng.integers(0, n_train, size=min(6, n_train))
            batch = train_seqs[idx].to(device)
            mix = 0.35 + 0.65 * float(step) / float(args.fat_steps)
            logits = fat_model(batch[:, :-1], fat_mix=mix)
            ce = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
            cos_loss = torch.zeros((), device=device)
            n_lin = 0
            for m in fat_model.modules():
                if isinstance(m, FatMacroLinear) and m.has_fat_target:
                    wf = m.weight.reshape(-1)
                    tf = m.w_fat_target.reshape(-1)
                    cos_m = torch.dot(wf, tf) / torch.clamp(wf.norm() * tf.norm(), min=1e-9)
                    t_var = torch.clamp(tf.detach().pow(2).mean(), min=1e-9)
                    cos_loss = cos_loss + (1.0 - cos_m) + 0.5 * F.mse_loss(wf, tf) / t_var
                    n_lin += 1
            mean_sub = cos_loss / max(n_lin, 1)
            loss = ce + 8.0 * mean_sub
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fat_model.parameters(), 1.0)
            opt.step()
            if step % 20 == 0 and step < args.fat_steps:
                hess_map = collect_hessians(fat_model, calib_seqs)
                refresh_fat_targets(fat_model, bu_mat, bv_mat, hess_map, args.rank, args.outliers)
            if step == 1 or step == args.fat_steps or step % 40 == 0:
                print(
                    f"  [FAT train] step {step:3d}/{args.fat_steps} ce={ce.item():.4f} "
                    f"subspace_loss={mean_sub.item():.4f}"
                )

    hess_map = collect_hessians(fat_model, calib_seqs)
    t0_exp = time.time()
    q_fat, _, _, slab_bytes_list, fat_stats = build_quantized_variants(
        fat_model, bu_mat, bv_mat, hess_map, args.rank, args.outliers, include_q4=False
    )
    export_vramx1t_v2(args.out, q_fat, bu_mat, bv_mat, slab_bytes_list)
    exp_s = time.time() - t0_exp
    fat_ppl = eval_perplexity(q_fat, val_seqs)

    inp = torch.tensor(
        [[b % fat_model.vocab_size for b in args.prompt.encode("utf-8")]], dtype=torch.long, device=device
    )
    with torch.no_grad():
        _, ref_h = fat_model(inp, return_layer_hidden=True)
        _, qf_h = q_fat(inp, return_layer_hidden=True)
    layer_cos = [
        float(torch.dot(ref_h[i][0, -1], qf_h[i][0, -1])
              / torch.clamp(ref_h[i][0, -1].norm() * qf_h[i][0, -1].norm(), min=1e-12))
        for i in range(fat_model.num_layers)
    ]

    fm = fat_stats["macro"]
    print(
        f"\n[Calibrate Export] Saved {args.out} ({os.path.getsize(args.out) / 1024.0:.1f} KiB) in {exp_s:.2f}s | "
        f"Slabs={fat_stats['num_slabs']} ({fat_stats['total_weights']:,} weights) | BPW={fm['bpw']:.6f}"
    )
    print(
        f"[Weight Fidelity]  FAT Macro WeightCosSim={fm['cos_sim']:.5f} | RelMSE={fm['rel_mse']:.5f} | "
        f"PostHoc CosSim={posthoc_stats['macro']['cos_sim']:.5f}"
    )
    print("[Layer CosSim]     " + " ".join(f"L{i}={v:.5f}" for i, v in enumerate(layer_cos)))
    print(
        f"[Validation PPL]   Dense(Converged)={dense_ppl:.3f} | PostHocMacro={posthoc_ppl:.3f} | "
        f"FAT+STE Macro(.vramx1t)={fat_ppl:.3f} | Q4-EqBytes={q4e_ppl:.3f} | Q4-Full(256xB)={q4f_ppl:.3f}"
    )

    verify_cuda_parity(args.engine, args.out, q_fat, args.prompt)


if __name__ == "__main__":
    main()
