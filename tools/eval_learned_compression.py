#!/usr/bin/env python3
"""[EXPERIMENTAL] Empirical evaluation of deterministic & learned weight compression on a trained Causal Transformer.

Never confuses synthetic 1T macro-slots (`pure_vram_1t_engine`) with a genuinely trained network:
first trains a real 4-layer Transformer (~1.8M params) on a structured sequence modeling task,
then evaluates dense, INT8, NF4, FP8, 4-bit Codebook VQ, Low-Rank SVD, and Shared-Basis Macro-Tile
compression on the actual trained parameters (measuring ratio, weight error, perplexity, next-token
accuracy, and inference speed).
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from vramx.learned import (
    CodebookVQCompressor,
    LowRankSVDCompressor,
    SharedBasisTileCompressor,
)
from vramx.quantization import (
    dequantize_fp8,
    dequantize_int8,
    dequantize_nf4,
    measure_reconstruction_error,
    quantize_fp8,
    quantize_int8,
    quantize_nf4,
)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 192, n_heads: int = 6, n_layers: int = 4, max_len: int = 128) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(t, t, device=idx.device, dtype=torch.bool), diagonal=1)
        for layer in self.layers:
            x = layer(x, src_mask=causal_mask, is_causal=True)
        return self.lm_head(self.norm(x))


def _make_structured_corpus(vocab: int, seq_len: int, num_seqs: int, seed: int, device: str) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.empty((num_seqs, seq_len + 1), dtype=torch.long)
    for i in range(num_seqs):
        period = int(torch.randint(4, 15, (1,), generator=g).item())
        offset = int(torch.randint(0, vocab, (1,), generator=g).item())
        stride = int(torch.randint(1, 7, (1,), generator=g).item())
        base = torch.arange(seq_len + 1, dtype=torch.long)
        tokens = (offset + (base % period) * stride + (base // period) * 3) % vocab
        # Mix deterministic grammar transitions with small controlled noise on 5% positions
        noise_mask = torch.rand(seq_len + 1, generator=g) < 0.05
        noise = torch.randint(0, vocab, (seq_len + 1,), generator=g)
        data[i] = torch.where(noise_mask, noise, tokens)
    return data.to(device)


@torch.no_grad()
def _eval_lm(model: nn.Module, val_data: torch.Tensor) -> Dict[str, float]:
    model.eval()
    x = val_data[:, :-1]
    y = val_data[:, 1:]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = model(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    ppl = float(math.exp(min(20.0, float(loss.item()))))
    acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    tok_s = float(x.numel()) / dt
    return {"loss": float(loss.item()), "ppl": ppl, "acc": acc, "tok_s": tok_s}


def _apply_weight_compressor(base_model: TinyCausalLM, method: str) -> Dict[str, Any]:
    m = copy.deepcopy(base_model)
    total_fp32_bytes = 0
    total_comp_bytes = 0
    rmses: List[float] = []
    cossims: List[float] = []

    vq = CodebookVQCompressor(num_centroids=16, subvec_dim=2, iters=12, enable_experimental=True)
    svd = LowRankSVDCompressor(rank_ratio=0.25, enable_experimental=True)
    sb = SharedBasisTileCompressor(tile_dim=16, num_bases=32, enable_experimental=True)

    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim != 2 or p.numel() < 1024:
                continue
            w = p.data
            fp32_b = int(w.numel()) * 4
            total_fp32_bytes += fp32_b

            if method == "dense_fp32":
                recon = w
                cb = fp32_b
            elif method == "int8_per_block":
                q = quantize_int8(w, group_size=64)
                recon = dequantize_int8(q)
                cb = q.compressed_bytes
            elif method == "fp8_e4m3":
                q = quantize_fp8(w)
                recon = dequantize_fp8(q)
                cb = q.compressed_bytes
            elif method == "nf4_grouped":
                q = quantize_nf4(w, group_size=64)
                recon = dequantize_nf4(q)
                cb = q.compressed_bytes
            elif method == "codebook_vq_4bit":
                c = vq.compress(w)
                recon = vq.decompress(c)
                cb = c.compressed_bytes
            elif method == "low_rank_svd_25pct":
                c = svd.compress(w)
                recon = svd.decompress(c)
                cb = c.compressed_bytes
            elif method == "shared_basis_tile":
                c = sb.compress(w)
                recon = sb.decompress(c)
                cb = c.compressed_bytes
            else:
                raise ValueError(f"Unknown method: {method}")

            err = measure_reconstruction_error(w, recon)
            rmses.append(err["rmse"])
            cossims.append(err["cosine_sim"])
            total_comp_bytes += cb
            p.data.copy_(recon)

    return {
        "model": m,
        "fp32_bytes": total_fp32_bytes,
        "comp_bytes": total_comp_bytes,
        "ratio": float(total_fp32_bytes) / max(1.0, float(total_comp_bytes)),
        "mean_rmse": sum(rmses) / max(1, len(rmses)),
        "mean_cossim": sum(cossims) / max(1, len(cossims)),
    }


def main() -> int:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    train_data = _make_structured_corpus(vocab=128, seq_len=96, num_seqs=512, seed=101, device=dev)
    val_data = _make_structured_corpus(vocab=128, seq_len=96, num_seqs=128, seed=202, device=dev)

    model = TinyCausalLM(vocab=128, d_model=192, n_heads=6, n_layers=4, max_len=128).to(dev)
    param_count = sum(p.numel() for p in model.parameters())
    init_metrics = _eval_lm(model, val_data)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    batch_size = 64
    steps = 360
    t_train0 = time.perf_counter()
    train_losses: List[float] = []
    for step in range(steps):
        idx = torch.randint(0, train_data.shape[0], (batch_size,), device=dev)
        batch = train_data[idx]
        x, y = batch[:, :-1], batch[:, 1:]
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 90 == 0 or step == steps - 1:
            train_losses.append(float(loss.item()))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_train0
    trained_metrics = _eval_lm(model, val_data)

    methods = [
        "dense_fp32",
        "int8_per_block",
        "fp8_e4m3",
        "nf4_grouped",
        "codebook_vq_4bit",
        "low_rank_svd_25pct",
        "shared_basis_tile",
    ]
    rows: List[Dict[str, Any]] = []
    for meth in methods:
        info = _apply_weight_compressor(model, meth)
        ev = _eval_lm(info["model"], val_data)
        rows.append({
            "method": meth,
            "fp32_mib": round(info["fp32_bytes"] / (1024 ** 2), 3),
            "comp_mib": round(info["comp_bytes"] / (1024 ** 2), 3),
            "ratio_vs_fp32": round(info["ratio"], 2),
            "mean_rmse": round(info["mean_rmse"], 6),
            "mean_cossim": round(info["mean_cossim"], 6),
            "val_ppl": round(ev["ppl"], 3),
            "val_acc": round(ev["acc"] * 100.0, 2),
            "eval_tok_s": round(ev["tok_s"], 0),
        })

    print(f"=== [EXPERIMENTAL] Learned Weight Compression Evaluation ({dev}, params={param_count:,}) ===")
    print(f"Training {steps} steps in {train_s:.2f}s | init val PPL={init_metrics['ppl']:.2f} (acc={init_metrics['acc']*100:.1f}%) "
          f"-> trained val PPL={trained_metrics['ppl']:.2f} (acc={trained_metrics['acc']*100:.1f}%)")
    print(f"{'Method':<22} {'Ratio':>6} {'CompMiB':>8} {'RMSE':>10} {'CosSim':>9} {'ValPPL':>8} {'ValAcc%':>8} {'Tok/s':>10}")
    for r in rows:
        print(
            f"{r['method']:<22} {r['ratio_vs_fp32']:5.2f}x {r['comp_mib']:8.3f} "
            f"{r['mean_rmse']:10.6f} {r['mean_cossim']:9.6f} {r['val_ppl']:8.3f} {r['val_acc']:7.2f}% {r['eval_tok_s']:10.0f}"
        )

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "learned_eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "device": dev,
        "params": param_count,
        "train_steps": steps,
        "train_sec": round(train_s, 3),
        "init_val": init_metrics,
        "trained_val": trained_metrics,
        "rows": rows,
        "note": (
            "Evaluated on genuinely trained TinyCausalLM weights. "
            "Distinct from `pure_vram_1t_engine`, which demonstrates shared-basis macro-tile page indexing over synthetic tiles."
        ),
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
